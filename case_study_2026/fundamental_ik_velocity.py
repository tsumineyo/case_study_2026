import math
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from builtin_interfaces.msg import Duration
from sensor_msgs.msg import JointState
from sobits_interfaces.action import MoveToPose, MoveJoint

# =============================================================================
# パラメータ
# =============================================================================
ROBOT_X   = 2.41
ROBOT_Y   = -1.18
ROBOT_YAW = math.pi / 2  # [rad]

# 目標①：レモン（世界座標）
LEMON_X = 2.410
LEMON_Y = -0.600
LEMON_Z = 0.400

# 目標②：アップル（世界座標）
APPLE_X = 2.410
APPLE_Y = -0.486
APPLE_Z = 0.400

# IKソルバのパラメータ
IK_GAIN      = 0.2    # スピード調整係数 k
IK_TOLERANCE = 0.005  # 収束判定の閾値 [m]（5mm）
IK_MAX_ITER  = 100    # 最大反復回数

# 安全チェック：1つの関節が一度に動いてよい最大角度 [rad]
MAX_JOINT_DELTA = math.radians(45)  # 45度


class CustomIKManipulationNode(Node):

    def __init__(self):
        super().__init__('custom_ik_manipulation_node')

        self.pose_client  = ActionClient(self, MoveToPose, '/sobit_light/move_to_pose')
        self.joint_client = ActionClient(self, MoveJoint,  '/sobit_light/move_joint')

        self.joint_sub = self.create_subscription(
            JointState, '/sobit_light/joint_states', self.joint_cb, 10
        )
        self.q_curr = None
        self.joint_names = [
            'arm_shoulder_roll_joint',
            'arm_shoulder_pitch_joint',
            'arm_elbow_pitch_joint',
            'arm_forearm_roll_joint',
            'arm_wrist_pitch_joint',
            'arm_wrist_roll_joint',
        ]

        # URDFから抽出した関節間の3次元並進距離 (x, y, z)
        self.trans_1_to_2   = [0.0,    0.0, 0.05095]
        self.trans_2_to_3   = [0.022,  0.0, 0.128  ]
        self.trans_3_to_4   = [0.0835, 0.0, 0.0    ]
        self.trans_4_to_5   = [0.0405, 0.0, 0.0    ]
        self.trans_5_to_6   = [0.064,  0.0, 0.0    ]
        gripper_length      = 0.130  # 手先の長さ（仮）
        self.trans_6_to_end = [gripper_length, 0.0, 0.0]

    # -------------------------------------------------------------------------
    # 関節角度のコールバック
    # -------------------------------------------------------------------------
    def joint_cb(self, msg):
        positions = []
        for name in self.joint_names:
            if name in msg.name:
                positions.append(msg.position[msg.name.index(name)])
        if len(positions) == 6:
            self.q_curr = np.array(positions)

    # -------------------------------------------------------------------------
    # TF変換：世界座標 → base_footprint ローカル座標
    # -------------------------------------------------------------------------
    def transform_world_to_local(
        self, robot_x, robot_y, robot_yaw, target_x, target_y
    ):
        dx = target_x - robot_x
        dy = target_y - robot_y
        local_x =  dx * math.cos(robot_yaw) + dy * math.sin(robot_yaw)
        local_y = -dx * math.sin(robot_yaw) + dy * math.cos(robot_yaw)
        self.get_logger().info(
            f'[TF変換] 世界({target_x}, {target_y}) '
            f'-> ローカル({local_x:.3f}, {local_y:.3f})'
        )
        return local_x, local_y

    # -------------------------------------------------------------------------
    # 同次変換行列
    # -------------------------------------------------------------------------
    def trans_xyz(self, x, y, z):
        return np.array([
            [1, 0, 0, x],
            [0, 1, 0, y],
            [0, 0, 1, z],
            [0, 0, 0, 1],
        ])

    def rot_x(self, q):
        c, s = math.cos(q), math.sin(q)
        return np.array([[1,0,0,0],[0,c,-s,0],[0,s,c,0],[0,0,0,1]])

    def rot_y(self, q):
        c, s = math.cos(q), math.sin(q)
        return np.array([[c,0,s,0],[0,1,0,0],[-s,0,c,0],[0,0,0,1]])

    def rot_z(self, q):
        c, s = math.cos(q), math.sin(q)
        return np.array([[c,-s,0,0],[s,c,0,0],[0,0,1,0],[0,0,0,1]])

    # -------------------------------------------------------------------------
    # 順運動学 (FK)
    # -------------------------------------------------------------------------
    def forward_kinematics(self, q):
        T1 = self.rot_z(q[0]) @ self.trans_xyz(*self.trans_1_to_2)
        T2 = self.rot_y(q[1]) @ self.trans_xyz(*self.trans_2_to_3)
        T3 = self.rot_y(q[2]) @ self.trans_xyz(*self.trans_3_to_4)
        T4 = self.rot_x(q[3]) @ self.trans_xyz(*self.trans_4_to_5)
        T5 = self.rot_y(q[4]) @ self.trans_xyz(*self.trans_5_to_6)
        T6 = self.rot_x(q[5]) @ self.trans_xyz(*self.trans_6_to_end)
        T_total = T1 @ T2 @ T3 @ T4 @ T5 @ T6
        return T_total[0:3, 3]

    # -------------------------------------------------------------------------
    # ヤコビ行列（数値微分）
    # -------------------------------------------------------------------------
    def compute_jacobian(self, q):
        dq = 1e-5
        J  = np.zeros((3, 6))
        r0 = self.forward_kinematics(q)
        for i in range(6):
            qi      = np.copy(q)
            qi[i]  += dq
            J[:, i] = (self.forward_kinematics(qi) - r0) / dq
        return J

 
    def solve_ik(
        self,
        target_pos: np.ndarray,
        q_start: np.ndarray,
        label: str = 'IK',
    ):
        """
        Parameters
        ----------
        target_pos : 目標手先位置 [x, y, z]（base_footprint 基準）
        q_start    : 計算の初期値（前の計算結果を渡すと安定する）
        label      : ログ表示用ラベル
        """
        q = q_start.copy()

        for i in range(IK_MAX_ITER):
            r_curr = self.forward_kinematics(q)
            err    = target_pos - r_curr
            norm   = np.linalg.norm(err)

            if norm < IK_TOLERANCE:
                self.get_logger().info(
                    f'[{label}] {i}回で収束（誤差 {norm*1000:.1f}mm）'
                )
                return q

            J  = self.compute_jacobian(q)
            dq = np.linalg.pinv(J) @ (IK_GAIN * err)
            q += dq

        final_err = np.linalg.norm(target_pos - self.forward_kinematics(q))
        self.get_logger().warn(
            f'[{label}] 最大反復到達（最終誤差 {final_err*1000:.1f}mm）'
        )
        return q

    # -------------------------------------------------------------------------
    # 安全チェック：関節角度の変化量が大きすぎないか確認
    # -------------------------------------------------------------------------
    def check_joint_delta(
        self, q_before: np.ndarray, q_after: np.ndarray, label: str = ''
    ) -> bool:
        delta = np.abs(q_after - q_before)
        safe  = True
        for name, d in zip(self.joint_names, delta):
            if d > MAX_JOINT_DELTA:
                self.get_logger().warn(
                    f'[安全チェック{label}] {name} の変化量が大きすぎます: '
                    f'{math.degrees(d):.1f}度（上限 {math.degrees(MAX_JOINT_DELTA):.0f}度）'
                )
                safe = False
        return safe

    # -------------------------------------------------------------------------
    # アクション通信：ポーズ移動
    # -------------------------------------------------------------------------
    def send_pose_goal(self, pose_name: str, time_sec: int) -> bool:
        self.get_logger().info(f'[MoveToPose] "{pose_name}" へ移動中...')
        goal = MoveToPose.Goal()
        goal.pose_name      = pose_name
        goal.time_allowance = Duration(sec=time_sec, nanosec=0)

        send_future = self.pose_client.send_goal_async(goal)
        rclpy.spin_until_future_complete(self, send_future)
        goal_handle = send_future.result()

        if not goal_handle or not goal_handle.accepted:
            self.get_logger().error(
                f'[MoveToPose] ゴールが拒否されました: "{pose_name}"'
            )
            return False

        result_future = goal_handle.get_result_async()
        rclpy.spin_until_future_complete(self, result_future)
        self.get_logger().info(f'[MoveToPose] 完了: "{pose_name}"')

        # アームの物理的な静止を待つ
        for _ in range(20):
            rclpy.spin_once(self, timeout_sec=0.05)

        return True

    # -------------------------------------------------------------------------
    # アクション通信：関節角度移動（Sobitのアクションサーバーを使用）
    # -------------------------------------------------------------------------
    def send_joint_goal(
        self, joint_names: list, joint_rads: list, time_sec: int
    ) -> bool:
        self.get_logger().info('[MoveJoint] 計算された関節角度へ移動中...')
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


# =============================================================================
# メイン関数
# =============================================================================
def main(args=None):
    rclpy.init(args=args)
    node = CustomIKManipulationNode()

    try:
        node.get_logger().info('サーバーの起動を待機中...')
        node.pose_client.wait_for_server()
        node.joint_client.wait_for_server()

        # =====================================================================
        # STEP 1: 準備ポーズへ移動（アクション通信）
        # =====================================================================
        node.get_logger().info('STEP 1: 準備ポーズへ移動します...')
        if not node.send_pose_goal('pre_table_put_pose', time_sec=3):
            node.get_logger().error('STEP 1 失敗。終了します。')
            return

        # 準備ポーズ完了後、関節角度トピックが届くまで待機
        node.get_logger().info('関節角度データを待機中...')
        while rclpy.ok() and node.q_curr is None:
            rclpy.spin_once(node, timeout_sec=0.1)
        node.get_logger().info('関節角度の取得完了。')

        # 準備ポーズの関節角度を記録（IK計算の起点 & 安全チェックの基準）
        q_pose = node.q_curr.copy()

        # =====================================================================
        # STEP 2: 世界座標 → ローカル座標（TF変換）× 2目標
        # =====================================================================
        node.get_logger().info('STEP 2: 座標変換を行います...')

        # 目標①：レモン
        lemon_lx, lemon_ly = node.transform_world_to_local(
            ROBOT_X, ROBOT_Y, ROBOT_YAW, LEMON_X, LEMON_Y
        )
        target_lemon = np.array([lemon_lx, lemon_ly, LEMON_Z])

        # 目標②：アップル
        apple_lx, apple_ly = node.transform_world_to_local(
            ROBOT_X, ROBOT_Y, ROBOT_YAW, APPLE_X, APPLE_Y
        )
        target_apple = np.array([apple_lx, apple_ly, APPLE_Z])

        # =====================================================================
        # STEP 3-a: 目標①（レモン）へのIK計算
        #   q_start = q_pose（準備ポーズ）を起点として計算する
        # =====================================================================
        node.get_logger().info('STEP 3-a: 目標①レモンへのIK計算...')
        q_lemon = node.solve_ik(
            target_lemon,
            q_start=q_pose,
            label='目標①レモン',
        )

        if q_lemon is None:
            node.get_logger().error('STEP 3-a 失敗。終了します。')
            return

        node.check_joint_delta(q_pose, q_lemon, label='（準備ポーズ→レモン）')
        q_str = ', '.join(f'{v:.4f}' for v in q_lemon)
        node.get_logger().info(f'目標①関節角度 [rad]: [{q_str}]')

        # =====================================================================
        # STEP 3-b: 目標②（アップル）へのIK計算
        #   q_start = q_lemon（目標①の結果）を起点として計算する
        #   → 角度ジャンプが小さくなり転倒リスクが下がる（繰り返し演算）
        # =====================================================================
        node.get_logger().info('STEP 3-b: 目標②アップルへのIK計算...')
        q_apple = node.solve_ik(
            target_apple,
            q_start=q_lemon,   # ← 目標①の結果を初期値として渡す
            label='目標②アップル',
        )

        if q_apple is None:
            node.get_logger().error('STEP 3-b 失敗。終了します。')
            return

        node.check_joint_delta(q_lemon, q_apple, label='（レモン→アップル）')
        q_str = ', '.join(f'{v:.4f}' for v in q_apple)
        node.get_logger().info(f'目標②関節角度 [rad]: [{q_str}]')

        # =====================================================================
        # STEP 4-a: 目標①（レモン）へアームを移動
        # =====================================================================
        node.get_logger().info('STEP 4-a: 目標①レモンへ移動します...')
        node.send_joint_goal(
            joint_names=node.joint_names,
            joint_rads=q_lemon.tolist(),
            time_sec=7,
        )

        # =====================================================================
        # STEP 4-b: 目標②（アップル）へアームを移動
        # =====================================================================
        node.get_logger().info('STEP 4-b: 目標②アップルへ移動します...')
        node.send_joint_goal(
            joint_names=node.joint_names,
            joint_rads=q_apple.tolist(),
            time_sec=7,
        )

        node.get_logger().info('全工程が完了しました！')

    except KeyboardInterrupt:
        node.get_logger().info('中断されました。')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()