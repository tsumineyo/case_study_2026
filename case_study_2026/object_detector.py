#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
object_detector.py

「Bring Me」タスクの物体検出フェーズの部品（自前 YOLO 推論 + 3D 化）。

役割:
  grasp_detecting_pose にした状態で、ヘッドカメラのカラー画像から目的の物体
  (chips/coal/sponge/tea) を YOLO(bringme.pt) で検出し、深度画像と TF を使って
  base_footprint 基準の 3D 座標 (x, y, z) を求める。
  この座標を get_hand_to_coord サービスに渡せば、逆運動学で把持できる。

処理の流れ:
  1. カラー画像を1枚取得 -> YOLO で目的物体を2D検出（bbox中心ピクセル u,v）
  2. aligned_depth_to_color の深度画像から (u,v) の奥行き d[m] を取得
  3. camera_info の内部パラメータ (fx,fy,cx,cy) で
       X = (u-cx)*d/fx,  Y = (v-cy)*d/fy,  Z = d   （カメラ光学座標系）
  4. TF で カメラ光学フレーム -> base_footprint に変換
  5. base_footprint 基準の (x,y,z) を返す

  ※ 「推論」= YOLO の物体認識のみ。3D 化はカメラモデルと TF による幾何計算。

使い方（bring_me_node から）:
  detector = ObjectDetector(node, weight_path=".../bringme.pt", device="cpu")
  point = detector.detect_object_coord("tea")   # geometry_msgs Point 相当 or None
"""

import time
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PointStamped
from cv_bridge import CvBridge

# TF 関連（無い環境も考慮して読み込みを保護する）
TF2_AVAILABLE = True
try:
    import tf2_ros
    from tf2_geometry_msgs import do_transform_point
except Exception:
    TF2_AVAILABLE = False

from ultralytics import YOLO


# SOBIT LIGHT ヘッドカメラのトピック
COLOR_TOPIC = "/sobit_light/head_camera/color/image_raw"
DEPTH_TOPIC = "/sobit_light/head_camera/aligned_depth_to_color/image_raw"
CAMERA_INFO_TOPIC = "/sobit_light/head_camera/color/camera_info"

# 変換先フレーム（把持の基準）
TARGET_FRAME = "sobit_light/base_footprint"

# 競技対象の物体クラス
ITEM_CLASSES = ['chips', 'coal', 'sponge', 'tea']

# 把持点の縦方向オフセット（bbox中心から下へ、bbox高さに対する割合）。
# 背の高い物体は bbox 中心が高すぎてアームが届かないため、下寄りを狙う。
#   tea: 0.25 = bbox中心と下端のちょうど中間を狙う
#   他 : 0.0  = bbox中心のまま
GRASP_V_OFFSET_RATIO = {
    'chips': 0.0,
    'coal': 0.0,
    'sponge': 0.0,
    'tea': 0.25,
}


class ObjectDetector:
    """目的物体を検出し、base_footprint 基準の3D座標を返す。"""

    def __init__(self, node: Node, weight_path: str,
                 device: str = "cpu", conf: float = 0.35):
        self.node = node
        self.device = device
        self.conf = conf

        self._bridge = CvBridge()
        self._color = None
        self._depth = None
        self._depth_encoding = ""
        self._camera_info = None

        # カメラは RELIABLE 配信。購読側も揃える。
        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            durability=DurabilityPolicy.VOLATILE,
        )
        node.create_subscription(Image, COLOR_TOPIC, self._color_cb, qos)
        node.create_subscription(Image, DEPTH_TOPIC, self._depth_cb, qos)
        node.create_subscription(CameraInfo, CAMERA_INFO_TOPIC,
                                 self._info_cb, qos)

        # TF リスナー
        self._tf_buffer = None
        self._tf_listener = None
        if TF2_AVAILABLE:
            self._tf_buffer = tf2_ros.Buffer()
            self._tf_listener = tf2_ros.TransformListener(self._tf_buffer, node)
        else:
            self.node.get_logger().error(
                'tf2 が使えません。TF 変換ができないため3D座標を出せません。')

        # モデルロード
        self.node.get_logger().info(f"物体検出モデルをロード: {weight_path} on {device}")
        self.model = YOLO(weight_path)
        self.node.get_logger().info("物体検出モデルのロード完了。")

    # ---------- コールバック ----------

    def _color_cb(self, msg):
        try:
            self._color = self._bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:
            self.node.get_logger().error(f'color cv_bridge error: {e}')

    def _depth_cb(self, msg):
        try:
            # 深度は 16UC1(mm) か 32FC1(m) のことが多い。passthrough で受ける。
            self._depth = self._bridge.imgmsg_to_cv2(msg, desired_encoding="passthrough")
            self._depth_encoding = msg.encoding
        except Exception as e:
            self.node.get_logger().error(f'depth cv_bridge error: {e}')

    def _info_cb(self, msg):
        self._camera_info = msg

    # ---------- 取得補助 ----------

    def _wait_data(self, timeout_sec=5.0):
        """カラー・深度・camera_info が揃うまで spin して待つ。"""
        self._color = None
        deadline = time.time() + timeout_sec
        while rclpy.ok() and time.time() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.1)
            if (self._color is not None and self._depth is not None
                    and self._camera_info is not None):
                return True
        return False

    def _depth_at(self, u, v):
        """深度画像の (u,v) の奥行きを [m] で返す。無効なら None。"""
        if self._depth is None:
            return None
        h, w = self._depth.shape[:2]
        if not (0 <= u < w and 0 <= v < h):
            return None
        # bbox中心が無効(0)なこともあるので、周囲7x7の中央値で頑健にする
        vs = slice(max(0, v - 3), min(h, v + 4))
        us = slice(max(0, u - 3), min(w, u + 4))
        patch = self._depth[vs, us].astype(np.float32)

        # エンコーディングで単位を合わせる（16UC1=mm, 32FC1=m）
        if self._depth_encoding == '16UC1':
            patch = patch / 1000.0  # mm -> m

        valid = patch[(patch > 0.05) & (patch < 5.0)]  # 5cm〜5m を有効とみなす
        if valid.size == 0:
            return None
        return float(np.median(valid))

    # ---------- 3D 化 ----------

    def _pixel_to_camera_point(self, u, v, d):
        """(u,v) ピクセル + 深度 d[m] を カメラ光学座標系の3D点に。"""
        k = self._camera_info.k  # [fx,0,cx, 0,fy,cy, 0,0,1]
        fx, fy = k[0], k[4]
        cx, cy = k[2], k[5]
        x = (u - cx) * d / fx
        y = (v - cy) * d / fy
        z = d
        return x, y, z

    def _to_base_footprint(self, x, y, z, src_frame):
        """カメラ光学座標の点を base_footprint 基準に TF 変換する。"""
        if self._tf_buffer is None:
            return None
        pt = PointStamped()
        pt.header.frame_id = src_frame
        pt.header.stamp = rclpy.time.Time().to_msg()
        pt.point.x, pt.point.y, pt.point.z = x, y, z
        try:
            tf = self._tf_buffer.lookup_transform(
                TARGET_FRAME, src_frame, rclpy.time.Time(),
                timeout=rclpy.duration.Duration(seconds=1.0))
            out = do_transform_point(pt, tf)
            return out.point
        except Exception as e:
            self.node.get_logger().error(f'TF 変換に失敗: {e}')
            return None

    # ---------- 検出本体 ----------

    def _detect_target_2d(self, cv_image, target):
        """
        target の物体を検出し、把持を狙うピクセル (u,v) と score を返す。
        背の高い物体（GRASP_V_OFFSET_RATIO>0）は、bbox中心より下を狙う。
        """
        results = self.model(cv_image, device=self.device,
                             conf=self.conf, verbose=False)
        result = results[0]
        offset_ratio = GRASP_V_OFFSET_RATIO.get(target, 0.0)
        best = None
        for box in result.boxes:
            label = result.names[int(box.cls[0])]
            if label != target:
                continue
            score = float(box.conf[0])
            cx = float(box.xywh[0][0])      # bbox中心 x
            cy = float(box.xywh[0][1])      # bbox中心 y
            bh = float(box.xywh[0][3])      # bbox 高さ
            u = int(cx)
            # 中心から下へ bbox高さ×割合 だけ下げる（画像は下が +v）
            v = int(cy + bh * offset_ratio)
            if best is None or score > best[2]:
                best = (u, v, score)
        return best

    def detect_object_coord(self, target, max_tries=10, wait_between=0.5):
        """
        目的物体 target の base_footprint 基準3D座標を返す。
        検出できるまで最大 max_tries 回撮り直す。
        戻り値: geometry_msgs Point（x,y,z 属性）または None
        """
        if target not in ITEM_CLASSES:
            self.node.get_logger().warn(f'未知の物体: {target}')

        for attempt in range(1, max_tries + 1):
            if not self._wait_data():
                self.node.get_logger().warn('カメラ/深度/情報が揃いません。')
                time.sleep(wait_between)
                continue

            src_frame = self._camera_info.header.frame_id

            found = self._detect_target_2d(self._color, target)
            if found is None:
                self.node.get_logger().info(
                    f'"{target}" が見つかりません（試行{attempt}/{max_tries}）。')
                time.sleep(wait_between)
                continue

            u, v, score = found
            d = self._depth_at(u, v)
            if d is None:
                self.node.get_logger().warn(
                    f'(u={u},v={v}) の深度が無効。撮り直します。')
                time.sleep(wait_between)
                continue

            cx, cy, cz = self._pixel_to_camera_point(u, v, d)
            point = self._to_base_footprint(cx, cy, cz, src_frame)
            if point is None:
                self.node.get_logger().warn('TF変換に失敗。撮り直します。')
                time.sleep(wait_between)
                continue

            self.node.get_logger().info(
                f'"{target}" 検出 (score={score:.2f}, depth={d:.3f}m) -> '
                f'base_footprint: x={point.x:.3f}, y={point.y:.3f}, z={point.z:.3f}')
            return point

        self.node.get_logger().warn(f'"{target}" を検出できませんでした。')
        return None


# ============================================================
# 単体テスト用 main
#   実機（カメラ+TF）を起動し、grasp_detecting_pose にした状態で:
#     python3 object_detector.py tea
# ============================================================

def main():
    import os
    import sys

    target = sys.argv[1] if len(sys.argv) > 1 else "tea"

    # bringme.pt を探す（install -> src -> 学習出力 の順）
    candidates = [
        os.path.expanduser("~/colcon_ws/install/yolo_ros/share/yolo_ros/weights/bringme.pt"),
        os.path.expanduser("~/colcon_ws/src/yolo_ros/weights/bringme.pt"),
        os.path.expanduser("~/colcon_ws/src/yolo_dataset/runs/detect/train-2/weights/best.pt"),
    ]
    weight = candidates[0]
    for c in candidates:
        if os.path.exists(c):
            weight = c
            break

    rclpy.init()
    node = rclpy.create_node("object_detector_test")
    detector = ObjectDetector(node, weight_path=weight, device="cpu")

    try:
        point = detector.detect_object_coord(target, max_tries=10)
        if point is None:
            node.get_logger().warn(f'"{target}" を検出できませんでした。')
        else:
            node.get_logger().info(
                f'結果: {target} の base_footprint 座標 = '
                f'({point.x:.3f}, {point.y:.3f}, {point.z:.3f})')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()