
import sys

import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from rclpy.qos import (
    QoSProfile,
    QoSDurabilityPolicy,
    QoSReliabilityPolicy,
    QoSHistoryPolicy,
)

from kachaka_interfaces.action import ExecKachakaCommand
from kachaka_interfaces.msg import KachakaCommand, LocationList


# 移動命令のコマンドタイプ（KachakaCommand の定義より）
MOVE_TO_LOCATION_COMMAND = 7

# locations/list を待つ秒数
LOCATION_WAIT_SEC = 10.0


class MoveToLocation(Node):
    def __init__(self):
        super().__init__("move_to_location")

        # 地点名 -> 地点ID の対応表（locations/list から埋める）
        self._name_to_id = {}
        self._got_locations = False

        # locations/list は latched (TRANSIENT_LOCAL) で配信されるため
        # 購読側 QoS を配信側に合わせる（でないと配信済みの値を受け取れない）
        latched_qos = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST,
        )
        self._sub = self.create_subscription(
            LocationList,
            "/kachaka/layout/locations/list",
            self._on_locations,
            latched_qos,
        )

        # 移動命令のアクションクライアント
        self._action_client = ActionClient(
            self,
            ExecKachakaCommand,
            "/kachaka/kachaka_command/execute",
        )

        # 地点名を ROS パラメータで受け取る（ros2 run -p location:=kitchen）
        self.declare_parameter("location", "")

    def _on_locations(self, msg: LocationList):
        table = {}
        for loc in msg.locations:
            # loc.name（例: kitchen） -> loc.id（例: L05）
            table[loc.name] = loc.id
        self._name_to_id = table
        self._got_locations = True

    def wait_for_locations(self, timeout_sec: float) -> bool:
        """locations/list が届くまで spin して待つ。"""
        end = self.get_clock().now().nanoseconds + int(timeout_sec * 1e9)
        while rclpy.ok() and not self._got_locations:
            rclpy.spin_once(self, timeout_sec=0.2)
            if self.get_clock().now().nanoseconds > end:
                return False
        return True

    def resolve_id(self, location_name: str):
        """地点名を地点IDに変換する。見つからなければ None。"""
        # 完全一致を優先
        if location_name in self._name_to_id:
            return self._name_to_id[location_name]
        # 万一 ID をそのまま渡された場合も許容（L05 など）
        if location_name in self._name_to_id.values():
            return location_name
        return None

    def known_location_names(self):
        return list(self._name_to_id.keys())

    def send_move_goal(self, location_id: str) -> bool:
        """指定IDへの移動命令を送り、結果が返るまで待つ。成功なら True。"""
        if not self._action_client.wait_for_server(timeout_sec=10.0):
            self.get_logger().error("アクションサーバーが見つかりません。ブリッジは起動していますか？")
            return False

        goal = ExecKachakaCommand.Goal()
        command = KachakaCommand()
        command.command_type = MOVE_TO_LOCATION_COMMAND
        command.move_to_location_command_target_location_id = location_id
        goal.kachaka_command = command

        self.get_logger().info(f"移動命令を送信: location_id={location_id}")
        send_future = self._action_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future)
        goal_handle = send_future.result()

        if goal_handle is None or not goal_handle.accepted:
            self.get_logger().error("ゴールが拒否されました。")
            return False

        self.get_logger().info("ゴールが受理されました。移動中...")
        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        result = result_future.result().result

        if result.success:
            self.get_logger().info("移動成功。")
            return True
        else:
            self.get_logger().error(
                f"移動失敗。error_code={result.error_code} message='{result.message}'"
            )
            return False


def main():
    rclpy.init()
    node = MoveToLocation()

    # パラメータから地点名を取得
    location_name = node.get_parameter("location").get_parameter_value().string_value

    if not location_name:
        node.get_logger().error(
            "地点名が指定されていません。 -p location:=<地点名> を付けてください。"
        )
        node.get_logger().error(
            "例: ros2 run case_study_2026 move_to_location --ros-args -p location:=kitchen"
        )
        node.destroy_node()
        rclpy.shutdown()
        sys.exit(1)

    try:
        # 1. 地点リストの取得
        if not node.wait_for_locations(LOCATION_WAIT_SEC):
            node.get_logger().error(
                "locations/list を取得できませんでした。ブリッジの起動と通信を確認してください。"
            )
            sys.exit(1)

        # 2. 地点名 -> ID 変換
        location_id = node.resolve_id(location_name)
        if location_id is None:
            node.get_logger().error(f"地点 '{location_name}' が見つかりません。")
            node.get_logger().error(
                f"登録されている地点名: {node.known_location_names()}"
            )
            sys.exit(1)

        node.get_logger().info(f"'{location_name}' -> ID '{location_id}'")

        # 3. 移動命令の送信
        ok = node.send_move_goal(location_id)
        sys.exit(0 if ok else 1)

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()