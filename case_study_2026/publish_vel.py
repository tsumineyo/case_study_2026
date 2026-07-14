import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TwistStamped
import math

class SmoothTrapezoidalNode(Node):
    def __init__(self):
        super().__init__('smooth_trapezoidal_publisher')
        self.publisher = self.create_publisher(TwistStamped, '/sobit_light/wheel_controller/cmd_vel', 10)
        self.subscription = self.create_subscription(Odometry, '/sobit_light/odometry/odometry', self.odom_callback, 10)

        # パラメータ設定
        self.goal_dist = 1.0      # 目標距離 (m)
        self.max_vel = 0.5        # 最高巡航速度 (m/s)
        self.accel = 0.3          # 加速度 (m/s^2)
        self.min_vel = 0.05       # 最小速度
        
        # 状態管理変数
        self.start_x = None
        self.goal_x = None        # 目標とする絶対座標
        self.finished = False
        self.prev_vel = 0.0       # 前回の指令速度を保存

    def odom_callback(self, msg):
        current_x = msg.pose.pose.position.x
        
        # スタート地点と目標地点の計算（最初の1回だけ）
        if self.start_x is None:
            self.start_x = current_x
            self.goal_x = self.start_x + self.goal_dist
            self.get_logger().info('==================================')
            self.get_logger().info(f'スタート地点: {self.start_x:.3f} m')
            self.get_logger().info(f'目標到達地点: {self.goal_x:.3f} m')
            self.get_logger().info('==================================')
            return

        dist_moved = abs(current_x - self.start_x)
        dist_left = self.goal_dist - dist_moved

        vel_msg = TwistStamped()
        vel_msg.header.stamp = self.get_clock().now().to_msg()
        vel_msg.header.frame_id = 'base_link'

        if dist_left <= 0:
            # 【停止】
            vel_msg.twist.linear.x = 0.0
            if not self.finished:
                self.get_logger().info(f'目標到達！ 最終座標: {current_x:.3f}')
                self.finished = True
        else:
            # --- 速度計算ロジック ---
            
            # 1. 加速の計算 (少しずつ速くする)
            # 本来は経過時間(dt)を使いますが、ここでは簡易的に前回の速度 + 加速度で計算
            # コールバックが頻繁に来ることを前提に微増させます
            target_vel_accel = self.prev_vel + (self.accel * 0.05) # 0.05は補正係数
            
            # 2. 減速の計算 (残り距離から限界速度を出す)
            # v = sqrt(2 * a * x)
            decel_limit_vel = math.sqrt(2 * self.accel * dist_left)
            
            # 3. 「加速上限」「減速上限」「最高速度」のうち、一番小さいものを採用
            dispatch_vel = min(target_vel_accel, decel_limit_vel, self.max_vel)
            
            # 4. 最低速度の保証
            dispatch_vel = max(dispatch_vel, self.min_vel)

            vel_msg.twist.linear.x = dispatch_vel
            self.prev_vel = dispatch_vel # 次の計算のために保存
            
            # ログ表示 
            self.get_logger().info(f'現在: {current_x:.3f} / 目標: {self.goal_x:.3f} (速さ: {dispatch_vel:.2f} m/s)')

        self.publisher.publish(vel_msg)

def main():
    rclpy.init()
    node = SmoothTrapezoidalNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()