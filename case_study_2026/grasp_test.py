import sys
import time
import rclpy
from rclpy.node import Node
from rclpy.action import ActionClient
from sobits_interfaces.action import MoveToPose, MoveJoint
from sobits_interfaces.srv import GetHandToTargetCoord
from geometry_msgs.msg import TransformStamped, Point, Twist
from sensor_msgs.msg import JointState
from kachaka_interfaces.action import ExecKachakaCommand
from kachaka_interfaces.msg import KachakaCommand
try:
    from case_study_2026.object_detector import ObjectDetector
except ImportError:
    from object_detector import ObjectDetector


HAND_OPEN = 0.0247
HAND_CLOSE_PER_OBJECT = {
    'coal': 0.0500, 'chips': 0.0500, 'sponge': 0.0500, 'tea': 0.0500,
}
HAND_CLOSE_DEFAULT = 0.0500
GRASP_FAIL_TH = 0.045
GRASP_CHECK_TRIES = 3           
CAMERA_CHECK_SKIP = {'tea'}      

ARM_JOINT_NAMES = [
    'arm_shoulder_roll_joint', 'arm_shoulder_pitch_joint',
    'arm_elbow_pitch_joint', 'arm_forearm_roll_joint',
    'arm_wrist_pitch_joint', 'arm_wrist_roll_joint',
]

POSE_PRE_TABLE_GRASP = 'pre_table_grasp_pose'
BASE_FRAME = 'sobit_light/base_footprint'
CMD_VEL_TOPIC = '/kachaka/manual_control/cmd_vel'
JOINT_STATES_TOPIC = '/sobit_light/joint_states'


CENTER_TARGET_Y = 0.0
CENTER_TOL = 0.01
ROT_SPEED = 0.3
ROT_STEP_SEC = 0.4
SETTLE_SEC = 0.5
MAX_CENTER_TRIES = 40


RIGHT_SIDE_TH = -0.13
RIGHT_SIDE_LOCATION_BY_ROOM = {
    'kitchen': 'L08',
    'living_room': 'L09',
}


SWEEP_RIGHT = 0.785
SWEEP_LEFT = 1.57


FWD_SPEED = 0.1
FWD_MAX_TOTAL = 0.5
BACK_DIST = 0.10
FWD_MARGIN = 0.02 


MAX_GRASP_ATTEMPTS = 5

GRASP_CHECK_TRIES = 3    

def _log_speak(node, text):
    node.get_logger().info(f'[発話] {text}')


class MoveTracker:
    def __init__(self, node, cmd_vel_pub):
        self.node = node
        self.cmd_vel_pub = cmd_vel_pub
        self.total_rot = 0.0     
        self.total_fwd = 0.0     

    def rotate(self, angular_z, duration):
        _publish_rotate(self.node, self.cmd_vel_pub, angular_z, duration)
        self.total_rot += angular_z * duration

    def forward(self, speed, duration):
        _publish_linear(self.node, self.cmd_vel_pub, speed, duration)
        self.total_fwd += speed * duration

    def reset(self):
        self.total_rot = 0.0
        self.total_fwd = 0.0

    def undo(self):
        self.node.get_logger().info(
            f'[案2] 逆算移動: 前進累積={self.total_fwd:.3f}m, '
            f'回転累積={self.total_rot:.3f}rad を打ち消します。')
        # 前進した分を後退（先に並進を戻す）
        if abs(self.total_fwd) > 1e-3:
            _publish_linear(self.node, self.cmd_vel_pub,
                            -FWD_SPEED if self.total_fwd > 0 else FWD_SPEED,
                            abs(self.total_fwd) / FWD_SPEED)
            time.sleep(SETTLE_SEC)
        # 回転した分を逆回転
        if abs(self.total_rot) > 1e-3:
            _publish_rotate(self.node, self.cmd_vel_pub,
                            -ROT_SPEED if self.total_rot > 0 else ROT_SPEED,
                            abs(self.total_rot) / ROT_SPEED)
            time.sleep(SETTLE_SEC)
        self.reset()
        self.node.get_logger().info('[案2] 逆算移動 完了。元の位置に戻りました。')


def move_to_pose(node, pose_name, sec=3):
    client = ActionClient(node, MoveToPose, '/sobit_light/move_to_pose')
    if not client.wait_for_server(timeout_sec=10.0):
        node.get_logger().error('move_to_pose サーバーが見つかりません。')
        return False
    goal = MoveToPose.Goal()
    goal.pose_name = pose_name
    goal.time_allowance.sec = sec
    node.get_logger().info(f'ポーズへ移動: {pose_name}')
    fut = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, fut)
    gh = fut.result()
    if gh is None or not gh.accepted:
        node.get_logger().error('move_to_pose ゴールが拒否されました。')
        return False
    rf = gh.get_result_async()
    rclpy.spin_until_future_complete(node, rf)
    node.get_logger().info(f'ポーズ移動完了: {pose_name}')
    return True


def move_hand(node, hand_value, sec=3):
    client = ActionClient(node, MoveJoint, '/sobit_light/move_joint')
    if not client.wait_for_server(timeout_sec=10.0):
        node.get_logger().error('move_joint サーバーが見つかりません。')
        return False
    goal = MoveJoint.Goal()
    goal.target_joint_names = ['hand_joint']
    goal.target_joint_rad = [float(hand_value)]
    goal.time_allowance.sec = sec
    node.get_logger().info(f'グリッパー -> {hand_value}')
    fut = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, fut)
    gh = fut.result()
    if gh is None or not gh.accepted:
        node.get_logger().error('グリッパー ゴールが拒否されました。')
        return False
    rf = gh.get_result_async()
    rclpy.spin_until_future_complete(node, rf)
    node.get_logger().info('グリッパー移動完了。')
    return True


def move_to_location(node, location_id):
    client = ActionClient(node, ExecKachakaCommand, '/kachaka/kachaka_command/execute')
    if not client.wait_for_server(timeout_sec=10.0):
        node.get_logger().error('kachaka 移動アクションサーバーが見つかりません。')
        return False
    goal = ExecKachakaCommand.Goal()
    command = KachakaCommand()
    command.command_type = 7
    command.move_to_location_command_target_location_id = location_id
    goal.kachaka_command = command
    node.get_logger().info(f'地点へ移動: {location_id}')
    fut = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, fut)
    gh = fut.result()
    if gh is None or not gh.accepted:
        node.get_logger().error('移動ゴールが拒否されました。')
        return False
    rf = gh.get_result_async()
    rclpy.spin_until_future_complete(node, rf)
    res = rf.result().result
    if res.success:
        node.get_logger().info('移動成功。')
        return True
    node.get_logger().error(f'移動失敗: {res.message}')
    return False


def read_hand_joint(node, timeout_sec=3.0):
    result = {'val': None}

    def cb(msg):
        if 'hand_joint' in msg.name:
            idx = msg.name.index('hand_joint')
            result['val'] = msg.position[idx]

    sub = node.create_subscription(JointState, JOINT_STATES_TOPIC, cb, 10)
    deadline = time.time() + timeout_sec
    while rclpy.ok() and time.time() < deadline and result['val'] is None:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_subscription(sub)
    return result['val']


def _publish_rotate(node, cmd_vel_pub, angular_z, duration):
    twist = Twist()
    twist.angular.z = float(angular_z)
    end = time.time() + duration
    while rclpy.ok() and time.time() < end:
        cmd_vel_pub.publish(twist)
        time.sleep(0.05)
    stop = Twist()
    for _ in range(5):
        cmd_vel_pub.publish(stop)
        time.sleep(0.02)


def _publish_linear(node, cmd_vel_pub, speed, duration):
    twist = Twist()
    twist.linear.x = float(speed)
    end = time.time() + duration
    while rclpy.ok() and time.time() < end:
        cmd_vel_pub.publish(twist)
        time.sleep(0.05)
    stop = Twist()
    for _ in range(5):
        cmd_vel_pub.publish(stop)
        time.sleep(0.02)


def detect_once(node, detector, target):
    return detector.detect_object_coord(target, max_tries=1)


def sweep_search(node, detector, tracker, target):
    point = detect_once(node, detector, target)
    if point is not None:
        return point

    node.get_logger().info('--- 探索: 右へスイープ(45度) ---')
    swept = 0.0
    while point is None and swept < SWEEP_RIGHT:
        tracker.rotate(-ROT_SPEED, ROT_STEP_SEC)
        swept += ROT_SPEED * ROT_STEP_SEC
        time.sleep(SETTLE_SEC)
        point = detect_once(node, detector, target)
    if point is not None:
        return point

    node.get_logger().info('--- 探索: 左へスイープ(90度) ---')
    swept = 0.0
    while point is None and swept < SWEEP_LEFT:
        tracker.rotate(ROT_SPEED, ROT_STEP_SEC)
        swept += ROT_SPEED * ROT_STEP_SEC
        time.sleep(SETTLE_SEC)
        point = detect_once(node, detector, target)
    return point


def center_only(node, detector, tracker, target, point):
    tol = CENTER_TOL
    node.get_logger().info(f'--- 正面合わせ（許容 {tol}m）---')

    last_direction = ROT_SPEED
    for i in range(MAX_CENTER_TRIES):
        if point is None:
            node.get_logger().info('  一時的に見失い。回転を続けて再検出。')
            tracker.rotate(last_direction, ROT_STEP_SEC)
            time.sleep(SETTLE_SEC)
            point = detect_once(node, detector, target)
            continue
        dy = point.y - CENTER_TARGET_Y
        if abs(dy) < tol:
            node.get_logger().info(
                f'正面合わせ完了: y={point.y:.3f}（目標 {CENTER_TARGET_Y}±{tol}）')
            return point
        direction = ROT_SPEED if dy > 0 else -ROT_SPEED
        last_direction = direction
        node.get_logger().info(
            f'  y={point.y:.3f} (dy={dy:+.3f}) -> {"左" if dy > 0 else "右"}へ微調整')
        tracker.rotate(direction, ROT_STEP_SEC)
        time.sleep(SETTLE_SEC)
        point = detect_once(node, detector, target)

    node.get_logger().warn('正面合わせが規定回数で収束しませんでした。')
    return point


def get_ik(node, point):
    client = node.create_client(GetHandToTargetCoord, '/sobit_light/get_hand_to_coord')
    if not client.wait_for_service(timeout_sec=10.0):
        node.get_logger().error('get_hand_to_coord サービスが見つかりません。')
        return None, None, None
    req = GetHandToTargetCoord.Request()
    tf = TransformStamped()
    tf.header.frame_id = BASE_FRAME
    tf.transform.translation.x = float(point.x)
    tf.transform.translation.y = float(point.y)
    tf.transform.translation.z = float(point.z)
    tf.transform.rotation.w = 1.0
    req.target_coord = tf
    node.get_logger().info(
        f'IK要求: x={point.x:.3f}, y={point.y:.3f}, z={point.z:.3f}')
    fut = client.call_async(req)
    rclpy.spin_until_future_complete(node, fut)
    res = fut.result()
    if res is None or not res.success:
        msg = res.message if res is not None else 'no response'
        node.get_logger().error(f'IK 失敗: {msg}')
        return None, None, None
    move_x = res.move_pose.position.x
    node.get_logger().info(
        f'IK 成功: 前進距離 move_x={move_x:.3f}m, joints={list(res.target_joint_rad)}')
    return list(res.target_joint_names), list(res.target_joint_rad), move_x


def move_arm(node, joint_names, joint_rad, sec=5):
    client = ActionClient(node, MoveJoint, '/sobit_light/move_joint')
    if not client.wait_for_server(timeout_sec=10.0):
        node.get_logger().error('move_joint サーバーが見つかりません。')
        return False
    names = joint_names if joint_names else ARM_JOINT_NAMES
    goal = MoveJoint.Goal()
    goal.target_joint_names = names
    goal.target_joint_rad = [float(r) for r in joint_rad]
    goal.time_allowance.sec = sec
    node.get_logger().info('アームを移動')
    fut = client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, fut)
    gh = fut.result()
    if gh is None or not gh.accepted:
        node.get_logger().error('アーム ゴールが拒否されました。')
        return False
    rf = gh.get_result_async()
    rclpy.spin_until_future_complete(node, rf)
    node.get_logger().info('アーム移動完了。')
    return True


def find_weight():
    import os
    for c in [
        os.path.expanduser("~/colcon_ws/install/yolo_ros/share/yolo_ros/weights/bringme.pt"),
        os.path.expanduser("~/colcon_ws/src/yolo_ros/weights/bringme.pt"),
        os.path.expanduser("~/colcon_ws/src/yolo_dataset/runs/detect/train-2/weights/best.pt"),
    ]:
        if os.path.exists(c):
            return c
    return os.path.expanduser("~/colcon_ws/install/yolo_ros/share/yolo_ros/weights/bringme.pt")


def do_forward(node, detector, tracker, target, move_x, total_advanced):
    """move_x 分前進（tracker 経由で記録）。見失ったら後退。"""
    move_x = move_x - FWD_MARGIN
    if move_x <= 0.0:
        node.get_logger().info(f'前進不要（move_x={move_x:.3f}）。')
        return True, total_advanced
    allowed = max(0.0, FWD_MAX_TOTAL - total_advanced)
    fwd = min(move_x, allowed)
    if fwd < move_x:
        node.get_logger().warn(f'前進 {move_x:.3f}m は上限で {fwd:.3f}m に制限。')
    if fwd <= 0.0:
        return True, total_advanced
    node.get_logger().info(f'前進 {fwd:.3f}m（累積 {total_advanced:.2f}m）')
    tracker.forward(FWD_SPEED, fwd / FWD_SPEED)
    total_advanced += fwd
    time.sleep(SETTLE_SEC)
    if detect_once(node, detector, target) is None:
        node.get_logger().warn('前進後に物体を見失いました。後退します。')
        tracker.forward(-FWD_SPEED, BACK_DIST / FWD_SPEED)
        total_advanced = max(0.0, total_advanced - BACK_DIST)
        time.sleep(SETTLE_SEC)
        return False, total_advanced
    return True, total_advanced


def grasp_and_check(node, detector, tracker, target):
    """正面合わせ2 -> IK2 -> アーム -> 掴む -> 判定。成功なら True。"""
    point = detect_once(node, detector, target)
    if point is None:
        point = sweep_search(node, detector, tracker, target)
        if point is None:
            node.get_logger().warn('正面合わせ2: 物体を再検出できません。')
            return False
    point = center_only(node, detector, tracker, target, point)
    if point is None:
        return False

    names, rads, _ = get_ik(node, point)
    if rads is None:
        node.get_logger().warn('IK2 失敗。')
        return False

    if not move_arm(node, names, rads):
        return False
    time.sleep(1.0)

    close_val = HAND_CLOSE_PER_OBJECT.get(target, HAND_CLOSE_DEFAULT)
    node.get_logger().info(f'グリッパーを閉じる (close={close_val})')
    if not move_hand(node, close_val):
        return False
    time.sleep(1.0)

    node.get_logger().info('持ち上げてから把持判定します。')
    move_to_pose(node, POSE_PRE_TABLE_GRASP)
    time.sleep(1.0)

    hj = read_hand_joint(node)
    if hj is None:
        node.get_logger().warn('hand_joint を読めず。把持判定できません。')
        return False
    node.get_logger().info(
        f'把持判定({target}): 持ち上げ後 hand_joint={hj:.5f} (閾値 {GRASP_FAIL_TH})')
    if hj >= GRASP_FAIL_TH:
        node.get_logger().warn('グリッパーが閉じきった = 把持失敗。')
        return False
    node.get_logger().info('グリッパーが物体を保持している = 把持成功。')
    return True


def _grasp_once_sequence(node, detector, tracker, target, room, speak_fn):
    if not move_to_pose(node, POSE_PRE_TABLE_GRASP):
        return False
    time.sleep(1.0)
    move_hand(node, HAND_OPEN)
    time.sleep(0.5)

    node.get_logger().info('=== 把持: 探索＋正面合わせ1 ===')
    right_loc = RIGHT_SIDE_LOCATION_BY_ROOM.get(room)
    moved_to_right = False
    point = None
    while True:
        found = sweep_search(node, detector, tracker, target)
        if found is None:
            speak_fn(node, "I could not find the object. Restarting.")
            node.get_logger().error('物体を検出できませんでした。')
            return False
        node.get_logger().info(
            f'物体発見: x={found.x:.3f}, y={found.y:.3f}, z={found.z:.3f}')

        if found.y < RIGHT_SIDE_TH and not moved_to_right and right_loc is not None:
            node.get_logger().info(
                f'右手側(y={found.y:.3f} < {RIGHT_SIDE_TH})。'
                f'{right_loc}（{room}右）へ移動して捉え直します。')
            moved_to_right = True

            tracker.undo()
            if not move_to_location(node, right_loc):
                node.get_logger().warn('右手側地点への移動に失敗。そのまま続行します。')
                point = center_only(node, detector, tracker, target, found)
                break
            move_to_pose(node, POSE_PRE_TABLE_GRASP)
            time.sleep(0.5)
            move_hand(node, HAND_OPEN)
            time.sleep(0.5)
            continue

        point = center_only(node, detector, tracker, target, found)
        break

    if point is None:
        speak_fn(node, "I could not find the object. Restarting.")
        return False

    total_advanced = 0.0

    node.get_logger().info('=== 把持: IK計算1 ===')
    names, rads, move_x = get_ik(node, point)
    if rads is None:
        node.get_logger().warn('IK1 失敗。前進せず把持ループへ。')
    else:
        node.get_logger().info('=== 把持: 前進 ===')
        ok, total_advanced = do_forward(
            node, detector, tracker, target, move_x, total_advanced)
        if not ok:
            node.get_logger().warn('前進で見失い後退。把持ループから再開。')

    for attempt in range(1, MAX_GRASP_ATTEMPTS + 1):
        node.get_logger().info(
            f'##### 把持試行 {attempt}/{MAX_GRASP_ATTEMPTS} #####')
        if grasp_and_check(node, detector, tracker, target):
            node.get_logger().info('=== 把持成功 -> 持ち上げ ===')
            move_to_pose(node, POSE_PRE_TABLE_GRASP)
            return True

        speak_fn(node,
                 "I could not grasp the object. Please place it back to its "
                 "initial position. I will try again.")
        node.get_logger().warn(f'試行 {attempt} 失敗。ポーズを戻してやり直します。')
        move_to_pose(node, POSE_PRE_TABLE_GRASP)
        time.sleep(0.5)
        move_hand(node, HAND_OPEN)
        time.sleep(0.5)

    return False


def run_grasp(node, detector, cmd_vel_pub, target, room, speak_fn=None):
    if speak_fn is None:
        speak_fn = _log_speak

    tracker = MoveTracker(node, cmd_vel_pub)

    while rclpy.ok():
        tracker.reset()
        node.get_logger().info('=== 把持シーケンス開始 ===')
        ok = _grasp_once_sequence(node, detector, tracker, target, room, speak_fn)

        if ok:
            tracker.undo()
            return True

        speak_fn(node,
                 "I could not grasp it three times. "
                 "Please place it back to its initial position. "
                 "I will restart in five seconds.")
        node.get_logger().warn('3回失敗。案2で元の位置に戻り、再スタートします。')
        tracker.undo()
        time.sleep(5.0)

    return False


def main():
    target = sys.argv[1] if len(sys.argv) > 1 else "coal"
    room = sys.argv[2] if len(sys.argv) > 2 else "kitchen"

    rclpy.init()
    node = rclpy.create_node('grasp_test')
    detector = ObjectDetector(node, weight_path=find_weight(), device='cpu')
    cmd_vel_pub = node.create_publisher(Twist, CMD_VEL_TOPIC, 10)

    try:
        ok = run_grasp(node, detector, cmd_vel_pub, target, room, speak_fn=None)
        if ok:
            node.get_logger().info('=== 把持テスト成功 ===')
        else:
            node.get_logger().error('=== 把持テスト失敗 ===')
    except KeyboardInterrupt:
        cmd_vel_pub.publish(Twist())
        print('\n中断されました。')
    finally:
        cmd_vel_pub.publish(Twist())
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()