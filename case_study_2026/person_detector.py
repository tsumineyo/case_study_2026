#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
person_detector.py

「Bring Me」タスクの人検出フェーズの部品（選択肢B: 自前YOLO推論）。

設計思想（オンデマンド推論）:
  yolo_ros の連続購読・毎フレーム推論は使わず、必要なときにカメラから
  1枚だけ取得して推論する。CPU でも 1枚ずつなら問題なく、競技の
  「静止して認識」に合う。検出できるまで撮り直すループも自分で制御できる。

このフェーズの役割:
  横並びの2つの instruction point のうち、どちらに人が座っているかを、
  観察位置から正面を撮影し、人(person)が画像の左半分にいるか右半分にいるかで
  判断する。
    - 左半分に人 -> point1 (instruction_point1 = L03)
    - 右半分に人 -> point2 (instruction_point2 = L02)

  ※ 観察位置への移動は外部（move_to_location）で行う。この部品は
    「撮影 + 推論 + 左右判断」に集中する。

使い方（bring_me_node から）:
  detector = PersonDetector(node, weight_path=".../yolo11n.pt", device="cpu")
  side = detector.detect_person_side()   # 'left' / 'right' / None
  # side を見て、対応する point へ move_to_location する
"""

import time

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from sensor_msgs.msg import Image
from cv_bridge import CvBridge

from ultralytics import YOLO


# SOBIT LIGHT ヘッドカメラ カラー画像トピック
DEFAULT_IMAGE_TOPIC = "/sobit_light/head_camera/color/image_raw"

# 左右判断 -> point 対応（competition の配置に合わせる）
#   左 = point1 = instruction_point1 = L03
#   右 = point2 = instruction_point2 = L02
SIDE_TO_POINT = {
    "left":  {"point": 1, "name": "instruction_point1", "location_id": "L03"},
    "right": {"point": 2, "name": "instruction_point2", "location_id": "L02"},
}


class PersonDetector:
    """カメラから1枚取得して人を検出し、左右どちらにいるか判断する。"""

    def __init__(self, node: Node, weight_path: str,
                 device: str = "cpu", conf: float = 0.25,
                 image_topic: str = DEFAULT_IMAGE_TOPIC):
        self.node = node
        self.device = device
        self.conf = conf
        self.image_topic = image_topic

        self._bridge = CvBridge()
        self._latest_image = None

        # カメラは RELIABLE 配信なので、購読側も RELIABLE で揃える
        # （best_effort だと画像を受け取れないことがある）
        qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
            durability=DurabilityPolicy.VOLATILE,
        )
        self._sub = node.create_subscription(
            Image, self.image_topic, self._image_cb, qos)

        # モデルは一度だけロード（人検出用 yolo11n.pt を想定）
        self.node.get_logger().info(f"人検出モデルをロード: {weight_path} on {device}")
        self.model = YOLO(weight_path)
        self.node.get_logger().info("人検出モデルのロード完了。")

    def _image_cb(self, msg: Image):
        try:
            self._latest_image = self._bridge.imgmsg_to_cv2(
                msg, desired_encoding="bgr8")
        except Exception as e:
            self.node.get_logger().error(f"cv_bridge error: {e}")

    def _grab_image(self, timeout_sec: float = 5.0):
        """最新のカメラ画像を1枚取得する。来るまで spin して待つ。"""
        self._latest_image = None
        deadline = time.time() + timeout_sec
        while rclpy.ok() and time.time() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.1)
            if self._latest_image is not None:
                return self._latest_image
        self.node.get_logger().warn("カメラ画像を取得できませんでした。")
        return None

    def _detect_persons(self, cv_image):
        """1枚の画像から person を検出し、[(cx, score, box), ...] を返す。"""
        # device, conf を指定して1枚だけ推論（オンデマンド）
        results = self.model(cv_image, device=self.device,
                             conf=self.conf, verbose=False)
        result = results[0]
        persons = []
        for box in result.boxes:
            cls_idx = int(box.cls[0])
            label = result.names[cls_idx]
            if label != "person":
                continue
            score = float(box.conf[0])
            cx = float(box.xywh[0][0])   # bbox 中心の x（画像座標）
            persons.append((cx, score, box))
        return persons, result

    def detect_person_side(self, max_tries: int = 10,
                           wait_between: float = 0.5):
        """
        観察位置から撮影し、人が左半分か右半分かを判断する。
        検出できるまで最大 max_tries 回 撮り直す。

        戻り値: 'left' / 'right' / None（規定回数で見つからず）
        """
        for attempt in range(1, max_tries + 1):
            img = self._grab_image()
            if img is None:
                time.sleep(wait_between)
                continue

            persons, _ = self._detect_persons(img)

            if persons:
                # 最も信頼度の高い person を採用
                persons.sort(key=lambda p: p[1], reverse=True)
                cx, score, _ = persons[0]
                width = img.shape[1]
                side = "left" if cx < width / 2.0 else "right"
                self.node.get_logger().info(
                    f"人を検出（試行{attempt}）: cx={cx:.0f}/{width}, "
                    f"score={score:.2f} -> {side}")
                return side

            self.node.get_logger().info(
                f"人が見つかりません（試行{attempt}/{max_tries}）。撮り直します。")
            time.sleep(wait_between)

        self.node.get_logger().warn("規定回数で人を検出できませんでした。")
        return None

    def detect_person_point(self, max_tries: int = 10):
        """
        人がいる側を判断し、対応する instruction point の情報を返す。
        戻り値: SIDE_TO_POINT の dict（point番号/name/location_id）または None
        """
        side = self.detect_person_side(max_tries=max_tries)
        if side is None:
            return None
        info = SIDE_TO_POINT[side]
        self.node.get_logger().info(
            f"人がいるのは {side} -> point{info['point']} "
            f"({info['name']}, {info['location_id']})")
        return info


# ============================================================
# 単体テスト用 main
#   ros2 launch sobit_light_bringup real_minimal.launch.py でカメラを出した状態で
#   python3 person_detector.py
# 観察位置への移動はせず、今カメラに写っている範囲で左右判断する。
# ============================================================

def main():
    import os
    weight = os.path.expanduser(
        "~/colcon_ws/install/yolo_ros/share/yolo_ros/weights/yolo11n.pt")

    rclpy.init()
    node = rclpy.create_node("person_detector_test")
    detector = PersonDetector(node, weight_path=weight, device="cpu")

    try:
        info = detector.detect_person_point(max_tries=10)
        if info is None:
            node.get_logger().warn("人を検出できませんでした。")
        else:
            node.get_logger().info(
                f"結果: point{info['point']} "
                f"({info['name']}, {info['location_id']})")
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()