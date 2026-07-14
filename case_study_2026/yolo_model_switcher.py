#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
yolo_model_switcher.py

yolo_node（lifecycle node）のモデルと検出フィルタを、ROS2 サービス経由で
切り替える部品。「Bring Me」タスクのフェーズに応じて:
  - 人検出フェーズ : weight_file=yolo11n.pt, filter_classes=['person']
  - 物体検出フェーズ: weight_file=bringme.pt, filter_classes=['']
のように切り替える。

仕組み（weight_file は inactive 時のみ変更可のため）:
  1. /yolo_node/change_state で DEACTIVATE
  2. /yolo_node/set_parameters で weight_file と filter_classes を変更
  3. /yolo_node/change_state で ACTIVATE

使うサービス:
  /yolo_node/change_state   : lifecycle_msgs/srv/ChangeState
  /yolo_node/set_parameters : rcl_interfaces/srv/SetParameters

このファイルは単体テストもできる（末尾の main 参照）。
後で bring_me_node から import して switch_yolo_model() を呼ぶ想定。
"""

import sys

import rclpy
from rclpy.node import Node

from lifecycle_msgs.srv import ChangeState, GetState
from lifecycle_msgs.msg import Transition, State
from rcl_interfaces.srv import SetParameters
from rcl_interfaces.msg import Parameter, ParameterValue, ParameterType


# yolo_node のサービス名（namespace なしの yolo_node 前提）
CHANGE_STATE_SRV = "/yolo_node/change_state"
GET_STATE_SRV = "/yolo_node/get_state"
SET_PARAM_SRV = "/yolo_node/set_parameters"

# サービス応答待ちのタイムアウト秒
SRV_TIMEOUT = 10.0


class YoloModelSwitcher:
    """yolo_node のモデル/フィルタ切り替えを担うヘルパー。

    bring_me_node など既存の rclpy ノードを受け取り、その上に
    サービスクライアントを作る（専用ノードを別途立てない）。
    """

    def __init__(self, node: Node):
        self.node = node
        self._cli_change = node.create_client(ChangeState, CHANGE_STATE_SRV)
        self._cli_getstate = node.create_client(GetState, GET_STATE_SRV)
        self._cli_setparam = node.create_client(SetParameters, SET_PARAM_SRV)

    # ---------- 低レベル: サービス呼び出し ----------

    def _wait_clients(self, timeout_sec=SRV_TIMEOUT) -> bool:
        """3つのサービスが利用可能になるまで待つ。"""
        for cli, name in (
            (self._cli_change, CHANGE_STATE_SRV),
            (self._cli_getstate, GET_STATE_SRV),
            (self._cli_setparam, SET_PARAM_SRV),
        ):
            if not cli.wait_for_service(timeout_sec=timeout_sec):
                self.node.get_logger().error(f"サービスが見つかりません: {name}")
                return False
        return True

    def _call(self, client, request):
        """サービスを呼んで結果を返す（同期的に待つ）。失敗時 None。"""
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=SRV_TIMEOUT)
        if not future.done():
            self.node.get_logger().error("サービス応答がタイムアウトしました。")
            return None
        return future.result()

    def _change_state(self, transition_id: int, label: str) -> bool:
        """lifecycle 遷移を1つ実行する。"""
        req = ChangeState.Request()
        req.transition = Transition(id=transition_id)
        res = self._call(self._cli_change, req)
        if res is None or not res.success:
            self.node.get_logger().error(f"遷移に失敗: {label}")
            return False
        self.node.get_logger().info(f"遷移成功: {label}")
        return True

    def _get_state_id(self):
        """現在の lifecycle 状態 ID を取得する。失敗時 None。"""
        res = self._call(self._cli_getstate, GetState.Request())
        if res is None:
            return None
        return res.current_state.id

    def _set_string_array_param(self, name: str, values) -> bool:
        """文字列配列のパラメータを1つ設定する（filter_classes 用）。"""
        p = Parameter()
        p.name = name
        p.value = ParameterValue(
            type=ParameterType.PARAMETER_STRING_ARRAY,
            string_array_value=list(values),
        )
        req = SetParameters.Request()
        req.parameters = [p]
        res = self._call(self._cli_setparam, req)
        if res is None or not res.results or not res.results[0].successful:
            self.node.get_logger().error(f"パラメータ設定に失敗: {name}")
            return False
        return True

    def _set_string_param(self, name: str, value: str) -> bool:
        """文字列パラメータを1つ設定する（weight_file 用）。"""
        p = Parameter()
        p.name = name
        p.value = ParameterValue(
            type=ParameterType.PARAMETER_STRING,
            string_value=value,
        )
        req = SetParameters.Request()
        req.parameters = [p]
        res = self._call(self._cli_setparam, req)
        if res is None or not res.results or not res.results[0].successful:
            self.node.get_logger().error(f"パラメータ設定に失敗: {name}")
            return False
        return True

    # ---------- 高レベル: モデル切り替え ----------

    def switch(self, weight_file: str, filter_classes) -> bool:
        """
        yolo_node のモデルとフィルタを切り替える。

        weight_file    : 例 'yolo11n.pt'（人検出） / 'bringme.pt'（物体検出）
        filter_classes : 例 ['person'] / ['']（空配列相当 = 全クラス）

        手順: deactivate -> set weight_file -> set filter_classes -> activate
        成功なら True。
        """
        if not self._wait_clients():
            return False

        self.node.get_logger().info(
            f"YOLO モデル切り替え開始: weight={weight_file}, filter={filter_classes}")

        # 現在 active なら deactivate（inactive 時のみ weight_file 変更可のため）
        current = self._get_state_id()
        if current == State.PRIMARY_STATE_ACTIVE:
            if not self._change_state(Transition.TRANSITION_DEACTIVATE, "DEACTIVATE"):
                return False

        # weight_file（inactive 時のみ変更可）
        if not self._set_string_param("weight_file", weight_file):
            return False

        # filter_classes（いつでも変更可だが、ここでまとめて設定）
        if not self._set_string_array_param("filter_classes", filter_classes):
            return False

        # activate
        if not self._change_state(Transition.TRANSITION_ACTIVATE, "ACTIVATE"):
            return False

        self.node.get_logger().info("YOLO モデル切り替え完了。")
        return True

    # よく使う2フェーズのショートカット
    def switch_to_person(self) -> bool:
        """人検出フェーズ（COCO 済みモデルで person のみ）。"""
        return self.switch("yolo11n.pt", ["person"])

    def switch_to_items(self) -> bool:
        """物体検出フェーズ（自作モデルで全クラス chips/coal/sponge/tea）。"""
        return self.switch("bringme.pt", [""])


# ============================================================
# 単体テスト用 main
#   使い方:
#     ros2 launch yolo_ros yolo.launch.py ... で yolo_node を起動した状態で
#     python3 yolo_model_switcher.py person   # 人検出に切替
#     python3 yolo_model_switcher.py items    # 物体検出に切替
# ============================================================

def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "items"

    rclpy.init()
    node = rclpy.create_node("yolo_model_switcher_test")
    switcher = YoloModelSwitcher(node)

    try:
        if mode == "person":
            ok = switcher.switch_to_person()
        elif mode == "items":
            ok = switcher.switch_to_items()
        else:
            node.get_logger().error("引数は person か items を指定してください。")
            ok = False

        if ok:
            node.get_logger().info(f"切り替え成功: {mode}")
        else:
            node.get_logger().error(f"切り替え失敗: {mode}")
        sys.exit(0 if ok else 1)
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()