import math
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from builtin_interfaces.msg import Duration
from sobits_interfaces.srv import GetHandToTargetCoord
from sobits_interfaces.action import MoveToPose, MoveJoint





# ロボットの世界座標
ROBOT_X   = 2.41
ROBOT_Y   = -1.18
ROBOT_YAW = math.pi / 2  


# レモンの世界座標
LEMON_X = 2.410
LEMON_Y = -0.600
LEMON_Z = 0.400




class ManipulationSequenceNode(Node):


   def __init__(self):
       super().__init__('manipulation_sequence_node')


       # サービスクライアント（IK計算）
       self.srv_client = self.create_client(
           GetHandToTargetCoord, '/sobit_light/get_hand_to_coord'
       )
       # アクションクライアント（ポーズ移動・関節移動）
       self.pose_client  = ActionClient(self, MoveToPose, '/sobit_light/move_to_pose')
       self.joint_client = ActionClient(self, MoveJoint,  '/sobit_light/move_joint')



   def transform_world_to_local(
       self, robot_x, robot_y, robot_yaw, target_x, target_y
   ):
       dx = target_x - robot_x
       dy = target_y - robot_y
       # ← 回転行列を修正（-yaw → +yaw）
       local_x =  dx * math.cos(robot_yaw) + dy * math.sin(robot_yaw)
       local_y = -dx * math.sin(robot_yaw) + dy * math.cos(robot_yaw)
       self.get_logger().info(
           f'[TF変換] 世界({target_x}, {target_y}) '
           f'-> ローカル({local_x:.3f}, {local_y:.3f})'
       )
       return local_x, local_y



   # サービス通信：Sobitの逆運動学で関節角度を計算

   def calculate_ik(self, x, y, z):
       req = GetHandToTargetCoord.Request()
       req.target_coord.header.frame_id = 'sobit_light/base_footprint'
       req.target_coord.transform.translation.x = float(x)
       req.target_coord.transform.translation.y = float(y)
       req.target_coord.transform.translation.z = float(z)
       req.target_coord.transform.rotation.w    = 1.0


       future = self.srv_client.call_async(req)
       rclpy.spin_until_future_complete(self, future)
       return future.result()


   # アクション通信：ポーズ名を指定してアームを動かす

   def send_pose_goal(self, pose_name: str, time_sec: int) -> bool:
       self.get_logger().info(f'[MoveToPose] "{pose_name}" へ移動中...')


       goal = MoveToPose.Goal()
       goal.pose_name      = pose_name
       goal.time_allowance = Duration(sec=time_sec, nanosec=0)


       send_future = self.pose_client.send_goal_async(goal)
       rclpy.spin_until_future_complete(self, send_future)
       goal_handle = send_future.result()


       if not goal_handle or not goal_handle.accepted:
           self.get_logger().error(f'[MoveToPose] ゴールが拒否されました: "{pose_name}"')
           return False


       result_future = goal_handle.get_result_async()
       rclpy.spin_until_future_complete(self, result_future)


       self.get_logger().info(f'[MoveToPose] 完了: "{pose_name}"')


       for _ in range(20):
           rclpy.spin_once(self, timeout_sec=0.05)


       return True


 
   # アクション通信：関節角度を指定してアームを動かす
  
   def send_joint_goal(
       self, joint_names: list, joint_rads: list, time_sec: int
   ) -> bool:
       self.get_logger().info(
           f'[MoveJoint] {len(joint_names)} 関節を移動中...'
       )


       goal = MoveJoint.Goal()
       goal.target_joint_names = joint_names
       goal.target_joint_rad   = joint_rads
       goal.time_allowance     = Duration(sec=time_sec, nanosec=0)


       send_future = self.joint_client.send_goal_async(goal)
       rclpy.spin_until_future_complete(self, send_future)
       goal_handle = send_future.result()


       if not goal_handle or not goal_handle.accepted:
           self.get_logger().error('[MoveJoint] ゴールが拒否されました')
           return False


       result_future = goal_handle.get_result_async()
       rclpy.spin_until_future_complete(self, result_future)


       result = result_future.result().result
       if result.success:
           self.get_logger().info('[MoveJoint] 完了')
       else:
           self.get_logger().error(f'[MoveJoint] 失敗: {result.message}')


       return result.success





# メイン関数

def main(args=None):
   rclpy.init(args=args)
   node = ManipulationSequenceNode()


   try:
       # ----- サーバー起動待ち -----
       node.get_logger().info('サーバーの起動を待機中...')
       node.srv_client.wait_for_service()
       node.pose_client.wait_for_server()
       node.joint_client.wait_for_server()
       node.get_logger().info('すべてのサーバーを確認しました。')


       # =====================================================================
       # STEP 1: 準備ポーズへ移動（アクション通信）
       # =====================================================================
       node.get_logger().info('STEP 1: 準備ポーズへ移動します...')
       ok = node.send_pose_goal('pre_table_put_pose', time_sec=3)
       if not ok:
           node.get_logger().error('STEP 1 失敗。終了します。')
           return
      
       # =====================================================================
       # STEP 2: 世界座標 → ローカル座標（TF変換）
       # =====================================================================
       node.get_logger().info('STEP 2: 座標変換を行います...')
       local_x, local_y = node.transform_world_to_local(
           ROBOT_X, ROBOT_Y, ROBOT_YAW,
           LEMON_X, LEMON_Y,
       )


       # =====================================================================
       # STEP 3: Sobitの逆運動学で関節角度を計算（サービス通信）
       # =====================================================================
       node.get_logger().info('STEP 3: 逆運動学で関節角度を計算します...')
       result = node.calculate_ik(local_x, local_y, LEMON_Z)


       if not result or not result.target_joint_names:
           node.get_logger().error(
               'STEP 3 失敗: IKの計算結果が不正です。'
               '座標がアームの可動域外の可能性があります。'
           )
           return


       q_str = ', '.join(f'{v:.4f}' for v in result.target_joint_rad)
       node.get_logger().info(f'計算された関節角度 [rad]: [{q_str}]')


       # =====================================================================
       # STEP 4: 計算された関節角度へアームを移動（アクション通信）
       # =====================================================================
       node.get_logger().info('STEP 4: アームを目標位置へ移動します...')
       node.send_joint_goal(
           joint_names=result.target_joint_names,
           joint_rads=result.target_joint_rad,
           time_sec=5,
       )


       node.get_logger().info('全工程が完了しました！')


   except KeyboardInterrupt:
       node.get_logger().info('ユーザーによって中断されました。')
   finally:
       node.destroy_node()
       rclpy.shutdown()




if __name__ == '__main__':
   main()



