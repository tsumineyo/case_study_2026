import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from builtin_interfaces.msg import Duration

# メッセージ・サービス・アクションの型をインポート
from sobits_interfaces.srv import GetHandToTargetCoord
from sobits_interfaces.action import MoveToPose, MoveJoint

class ManipulationSequenceNode(Node):
    def __init__(self):
        super().__init__('manipulation_sequence_node')

        # 1. 座標から関節角度を計算するサービスクライアント
        self.srv_client = self.create_client(
            GetHandToTargetCoord, 
            '/sobit_light/get_hand_to_coord'
        )

        # 2. 準備ポーズに移動するアクションクライアント
        self.pose_action_client = ActionClient(
            self, MoveToPose, '/sobit_light/move_to_pose'
        )

        # 3. 指定した関節角度へ移動するアクションクライアント
        self.joint_action_client = ActionClient(
            self, MoveJoint, '/sobit_light/move_joint'
        )


def main():
    rclpy.init()
    node = ManipulationSequenceNode()

    # 各サーバーが立ち上がっているか確認
    node.get_logger().info('サーバーの起動を待機しています...')
    node.srv_client.wait_for_service()
    node.pose_action_client.wait_for_server()
    node.joint_action_client.wait_for_server()
    node.get_logger().info('すべてのサーバーの起動を確認しました。')

    # =========================================================
    # STEP 1: 目標物体の位置を指定し、必要な関節角度を計算（サービス）
    # =========================================================
    node.get_logger().info('STEP 1: 目標物体の位置から関節角度を計算します...')
    req = GetHandToTargetCoord.Request()
    
    # 座標データの設定
    req.target_coord.header.frame_id = 'sobit_light/base_footprint'
    req.target_coord.transform.translation.x = 2.380
    req.target_coord.transform.translation.y = -0.600
    req.target_coord.transform.translation.z = 0.400
    req.target_coord.transform.rotation.x = 0.0
    req.target_coord.transform.rotation.y = 0.0
    req.target_coord.transform.rotation.z = 0.0
    req.target_coord.transform.rotation.w = 1.0

    # サービスを呼び出して計算結果を待つ
    srv_future = node.srv_client.call_async(req)
    rclpy.spin_until_future_complete(node, srv_future)
    srv_result = srv_future.result()

    # ※もしサービスレスポンスに「成功フラグ(success)」がある場合の安全対策
    if hasattr(srv_result, 'success') and not srv_result.success:
        node.get_logger().error('関節角度の計算に失敗しました。プログラムを終了します。')
        node.destroy_node()
        rclpy.shutdown()
        return

    node.get_logger().info('関節角度の計算に成功しました！')

    # =========================================================
    # STEP 2: 変数で指定したポーズにする（アクション）
    # =========================================================
    node.get_logger().info('STEP 2: 準備ポーズ(pre_table_put_pose)へ移動します...')
    pose_goal = MoveToPose.Goal()
    pose_goal.pose_name = 'pre_table_put_pose'
    pose_goal.time_allowance = Duration(sec=2, nanosec=0)

    # アクションを送信して完了まで待つ
    pose_future = node.pose_action_client.send_goal_async(pose_goal)
    rclpy.spin_until_future_complete(node, pose_future)
    pose_goal_handle = pose_future.result()

    if not pose_goal_handle.accepted:
        node.get_logger().error('準備ポーズの移動が拒否されました。')
        return

    pose_result_future = pose_goal_handle.get_result_async()
    rclpy.spin_until_future_complete(node, pose_result_future)
    node.get_logger().info('準備ポーズへの移動が完了しました。')

    # =========================================================
    # STEP 3: STEP 1の計算結果を使って目標物体へ腕を伸ばす（アクション）
    # =========================================================
    node.get_logger().info('STEP 3: 目標物体へアームを移動させます...')
    joint_goal = MoveJoint.Goal()
    
    # ★ ここが全自動化の最大のポイント！ ★
    # ターミナルの出力結果をコピペするのではなく、STEP 1の計算結果(srv_result)を直接代入します
    joint_goal.target_joint_names = srv_result.target_joint_names
    joint_goal.target_joint_rad = srv_result.target_joint_rad
    joint_goal.time_allowance = Duration(sec=5, nanosec=0)

    # アクションを送信して完了まで待つ
    joint_future = node.joint_action_client.send_goal_async(joint_goal)
    rclpy.spin_until_future_complete(node, joint_future)
    joint_goal_handle = joint_future.result()

    if not joint_goal_handle.accepted:
        node.get_logger().error('目標物体への移動が拒否されました。')
        return

    joint_result_future = joint_goal_handle.get_result_async()
    rclpy.spin_until_future_complete(node, joint_result_future)
    node.get_logger().info('目標物体への移動が完了しました！一連の動作が正常に終了しました。')

    # 終了処理
    node.destroy_node()
    rclpy.shutdown()

if __name__ == '__main__':
    main()