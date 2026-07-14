#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
photo_saver.py

SOBIT LIGHT のヘッドカメラ映像を見ながら、キー操作で画像を保存する撮影ツール。
yolo_dataset の素材（物体画像 / 背景画像）を撮るために使う。

競技物体（chips, coal, sponge, tea）をあらかじめ登録し、数字キーで即切り替え。
クラス名は bring_me_node の ITEM_KEYWORDS と揃えてある（後の統合で混乱しないため）。

操作（プレビューウィンドウをアクティブにして）:
  s または スペース : 現在の映像を1枚保存
  1..N             : 物体クラスを切り替え（画面下の一覧の番号）
  b                : 背景クラス(background)に切り替え（会場のテーブル等を撮る用）
  c                : 任意のクラス名を手入力で指定
  q または ESC     : 終了

保存先: ~/yolo_images/<クラス名>/  に <クラス名>_<日時>.jpg で保存
"""

import os
import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge
from datetime import datetime


# === 競技で使う物体クラス（bring_me_node の ITEM_KEYWORDS と一致させる） ===
ITEM_CLASSES = ['chips', 'coal', 'sponge', 'tea']

# 背景撮影用のクラス名（yolo_dataset の input/backgrounds 用に後で振り分け）
BACKGROUND_CLASS = 'background'


class PhotoSaver(Node):
    def __init__(self):
        super().__init__('photo_saver')

        # === SOBIT LIGHT のヘッドカメラ カラー画像トピック ===
        self.image_topic = '/sobit_light/head_camera/color/image_raw'

        # 保存先のベースディレクトリ
        self.base_dir = os.path.expanduser('~/yolo_images')

        # クラスごとの撮影枚数を記録
        self.counts = {}

        # 起動時のクラスは最初の物体
        self.class_name = ITEM_CLASSES[0]

        self.bridge = CvBridge()
        self.latest_image = None

        self.subscription = self.create_subscription(
            Image, self.image_topic, self.image_callback, 10)

        self._ensure_dir()
        self.get_logger().info(f'画像トピック: {self.image_topic}')
        self.get_logger().info(f'保存先ベース: {self.base_dir}')
        self.get_logger().info(f'物体クラス: {ITEM_CLASSES}')
        self.get_logger().info(f'現在のクラス: {self.class_name}')
        self.get_logger().info('s/スペース=保存, 数字=物体切替, b=背景, c=手入力, q/ESC=終了')

    def _ensure_dir(self):
        self.save_dir = os.path.join(self.base_dir, self.class_name)
        os.makedirs(self.save_dir, exist_ok=True)
        # 既存ファイル数を数えて、撮影済み枚数の初期値にする
        if self.class_name not in self.counts:
            existing = [f for f in os.listdir(self.save_dir)
                        if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
            self.counts[self.class_name] = len(existing)

    def set_class(self, name):
        self.class_name = name
        self._ensure_dir()
        self.get_logger().info(
            f'クラスを "{self.class_name}" に変更（撮影済み {self.counts[self.class_name]} 枚）')

    def image_callback(self, msg):
        try:
            self.latest_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as e:
            self.get_logger().error(f'cv_bridge error: {e}')

    def save_photo(self):
        if self.latest_image is None:
            self.get_logger().warn('まだ画像を受信していません。')
            return
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        filename = f'{self.class_name}_{timestamp}.jpg'
        filepath = os.path.join(self.save_dir, filename)
        cv2.imwrite(filepath, self.latest_image)
        self.counts[self.class_name] += 1
        self.get_logger().info(
            f'保存: {filepath}  （{self.class_name}: {self.counts[self.class_name]} 枚）')

    def change_class_manual(self):
        new_name = input('\n新しいクラス名を入力してEnter: ').strip()
        if new_name:
            self.set_class(new_name)
        else:
            self.get_logger().info('変更をキャンセルしました。')


def main(args=None):
    rclpy.init(args=args)
    node = PhotoSaver()
    window = 'SOBIT LIGHT head camera'
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.01)

            if node.latest_image is not None:
                disp = node.latest_image.copy()
                h = disp.shape[0]

                # 上部: 現在のクラスと撮影枚数
                cur = node.class_name
                cur_count = node.counts.get(cur, 0)
                cv2.putText(disp, f'NOW: {cur}  (saved: {cur_count})',
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

                # 下部: 数字キーと物体クラスの対応一覧
                legend = '  '.join(
                    [f'[{i+1}]{name}' for i, name in enumerate(ITEM_CLASSES)])
                legend += '   [b]background'
                cv2.putText(disp, legend, (10, h - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

                cv2.imshow(window, disp)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord('s'), ord(' ')):
                node.save_photo()
            elif key == ord('b'):
                node.set_class(BACKGROUND_CLASS)
            elif key == ord('c'):
                node.change_class_manual()
            elif key in (ord('q'), 27):  # q または ESC
                node.get_logger().info('終了します。')
                break
            elif ord('1') <= key <= ord('9'):
                idx = key - ord('1')  # '1' -> 0
                if idx < len(ITEM_CLASSES):
                    node.set_class(ITEM_CLASSES[idx])

    except KeyboardInterrupt:
        pass
    finally:
        cv2.destroyAllWindows()
        # 終了時に各クラスの撮影枚数サマリを表示
        if node.counts:
            node.get_logger().info('=== 撮影枚数サマリ ===')
            for name, n in node.counts.items():
                node.get_logger().info(f'  {name}: {n} 枚')
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()