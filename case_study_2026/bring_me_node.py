import difflib

import rclpy
from rclpy.action import ActionClient
from rclpy.qos import (
    QoSProfile,
    QoSDurabilityPolicy,
    QoSReliabilityPolicy,
    QoSHistoryPolicy,
)

from sobits_interfaces.action import SpeechRecognition, TextToSpeech, MoveJoint, MoveToPose
from kachaka_interfaces.action import ExecKachakaCommand
from kachaka_interfaces.msg import KachakaCommand, LocationList
from geometry_msgs.msg import Twist

# 人検出フェーズ（自前 YOLO 推論）。
from case_study_2026.person_detector import PersonDetector
# 物体検出（把持で使う）と 把持一連。
from case_study_2026.object_detector import ObjectDetector
from case_study_2026.grasp_test import run_grasp, find_weight, CMD_VEL_TOPIC

import os
import time
from enum import Enum, auto


ROOM_KEYWORDS = {
    'living_room': ['living room', 'living'],
    'kitchen': ['kitchen'],
}

ITEM_KEYWORDS = {
    'chips': ['chips'],
    'coal': ['coal'],
    'sponge': ['sponge'],
    'tea': ['tea'],
}

ROOM_FUZZY = {
    'living_room': ['living', 'leaving', 'living room'],
    'kitchen': ['kitchen', 'chicken', 'kitchin', 'kit'],
}

ITEM_FUZZY = {
    'chips': ['chips', 'ships', 'chip', 'cheaps', 'tips'],
    'coal': ['coal', 'cole', 'cold', 'call', 'coyle','corn'],
    'sponge': ['sponge', 'spunch', 'sponch', 'spange'],
    'tea': ['tea', 'tee', 'ti', 'tie', 'key', 't', 'sea'],
}

ROOM_SPOKEN = {
    'living_room': 'living room',
    'kitchen': 'kitchen',
}

MOVE_TO_LOCATION_COMMAND = 7
LOCATION_WAIT_SEC = 10.0


def _fuzzy_find(words, fuzzy_map, cutoff=0.8):
    for canonical, variants in fuzzy_map.items():
        for variant in variants:
            if ' ' in variant:
                if variant in ' '.join(words):
                    return canonical
                continue
            matches = difflib.get_close_matches(variant, words, n=1, cutoff=cutoff)
            if matches:
                return canonical
    return None


def parse_command(text):
    text_lower = text.lower()
    words = text_lower.replace('.', ' ').replace(',', ' ').split()

    room = None
    for room_name, keywords in ROOM_KEYWORDS.items():
        if any(kw.lower() in text_lower for kw in keywords):
            room = room_name
            break

    item = None
    for item_name, keywords in ITEM_KEYWORDS.items():
        if any(kw.lower() in text_lower for kw in keywords):
            item = item_name
            break

    if room is None:
        room = _fuzzy_find(words, ROOM_FUZZY)
    if item is None:
        item = _fuzzy_find(words, ITEM_FUZZY)

    return room, item


def speech_recognition_action(node, timeout_sec=10, silent_mode=False):
    action_client = ActionClient(node, SpeechRecognition, 'speech_recognition')
    node.get_logger().info('Waiting for the speech_recognition action server...')
    action_client.wait_for_server()

    goal_msg = SpeechRecognition.Goal()
    goal_msg.timeout_sec = timeout_sec
    goal_msg.silent_mode = silent_mode
    goal_msg.feedback_rate = 0.5

    def feedback_callback(feedback_msg):
        node.get_logger().info(f'[Feedback] interim text: "{feedback_msg.feedback.addition_text}"')

    node.get_logger().info('Sending goal: listening for the command...')
    node.get_logger().info('==== 話してください（NOW SPEAKING） ====')
    future = action_client.send_goal_async(goal_msg, feedback_callback=feedback_callback)
    rclpy.spin_until_future_complete(node, future)

    goal_handle = future.result()
    if not goal_handle.accepted:
        node.get_logger().error('Goal was rejected.')
        return None

    result_future = goal_handle.get_result_async()
    rclpy.spin_until_future_complete(node, result_future)
    result = result_future.result().result
    return result.result_text


def tts_action(node, text):
    action_client = ActionClient(node, TextToSpeech, '/speech_word')
    node.get_logger().info('Waiting for the tts action server...')
    action_client.wait_for_server()

    goal_msg = TextToSpeech.Goal()
    goal_msg.text = text

    def feedback_callback(feedback_msg):
        node.get_logger().info(f'Received feedback: Remaining time = {feedback_msg.feedback.remaining_time:.2f}s')

    node.get_logger().info(f'Sending goal: "{text}"')
    future = action_client.send_goal_async(goal_msg, feedback_callback=feedback_callback)
    rclpy.spin_until_future_complete(node, future)

    goal_handle = future.result()
    if not goal_handle.accepted:
        node.get_logger().error('Goal was rejected.')
        return

    result_future = goal_handle.get_result_async()
    rclpy.spin_until_future_complete(node, result_future)
    result = result_future.result().result

    if result.success:
        node.get_logger().info(f'Text-to-speech succeeded! Total time: {result.total_time:.2f}s')
    else:
        node.get_logger().error('Text-to-speech failed.')


def build_confirmation_sentence(room, item):
    if room is None or item is None:
        return ('Sorry, I could not understand the room or the item. '
                'Could you repeat the command?')
    room_spoken = ROOM_SPOKEN.get(room, room)
    return f'Okay. I will go to the {room_spoken} and bring you the {item}.'


YES_KEYWORDS = ['yes', 'yeah', 'yep', 'yup', 'correct', 'right', 'okay', 'ok', 'sure']
NO_KEYWORDS = ['no', 'nope', 'nah', 'wrong', 'incorrect', 'not']


def parse_yes_no(text):
    if not text:
        return None
    text_lower = text.lower()
    cleaned = ''.join(c if c.isalpha() or c.isspace() else ' ' for c in text_lower)
    words = cleaned.split()

    for w in words:
        if w in NO_KEYWORDS:
            return False
        if difflib.get_close_matches(w, NO_KEYWORDS, n=1, cutoff=0.8):
            return False
    for w in words:
        if w in YES_KEYWORDS:
            return True
        if difflib.get_close_matches(w, YES_KEYWORDS, n=1, cutoff=0.8):
            return True
    return None


def confirm_command(node):
    while True:
        tts_action(node, 'Is that correct? Please answer yes or no.')
        answer_text = speech_recognition_action(node, timeout_sec=10, silent_mode=False)
        node.get_logger().info(f'[確認応答] {answer_text}')

        result = parse_yes_no(answer_text)
        if result is True:
            return True
        elif result is False:
            return False
        else:
            tts_action(node, 'Sorry, I did not catch that.')
            node.get_logger().info('[確認] Yes/No を判定できませんでした．聞き直します．')


def get_command(node):
    room, item = None, None
    while True:
        tts_action(node, 'Please give me a command.')
        recognized_text = speech_recognition_action(node, timeout_sec=20, silent_mode=False)
        if not recognized_text:
            node.get_logger().error('Speech recognition failed or returned no result.')
            continue

        node.get_logger().info(f'[音声認識結果] {recognized_text}')

        new_room, new_item = parse_command(recognized_text)
        node.get_logger().info(f'[解析結果] room: {new_room}, item: {new_item}')

        if new_room is not None:
            room = new_room
        if new_item is not None:
            item = new_item
        node.get_logger().info(f'[保持中] room: {room}, item: {item}')

        if room is None or item is None:
            if room is not None and item is None:
                tts_action(node,
                           f'I got the room, {ROOM_SPOKEN.get(room, room)}. '
                           'Please say the command again.')
            elif item is not None and room is None:
                tts_action(node,
                           f'I got the item, {item}. '
                           'Please say the command again.')
            else:
                tts_action(node, 'Sorry, I could not understand. '
                                 'Please say the command again.')
            continue

        confirmation = build_confirmation_sentence(room, item)
        node.get_logger().info(f'[復唱文] {confirmation}')
        tts_action(node, confirmation)

        confirmed = confirm_command(node)
        if confirmed:
            node.get_logger().info('[確認] ユーザが Yes と回答．コマンドを確定します．')
            return room, item
        else:

            node.get_logger().info('[確認] ユーザが No と回答．両方リセットして聞き直します．')
            room, item = None, None



class _Locations:
    def __init__(self, node):
        self.node = node
        self.name_to_id = {}
        self.got = False
        latched_qos = QoSProfile(
            depth=1,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
            history=QoSHistoryPolicy.KEEP_LAST,
        )
        self.sub = node.create_subscription(
            LocationList, '/kachaka/layout/locations/list', self._cb, latched_qos)

    def _cb(self, msg):
        self.name_to_id = {loc.name: loc.id for loc in msg.locations}
        self.got = True

    def wait(self, timeout_sec=LOCATION_WAIT_SEC):
        end = self.node.get_clock().now().nanoseconds + int(timeout_sec * 1e9)
        while rclpy.ok() and not self.got:
            rclpy.spin_once(self.node, timeout_sec=0.2)
            if self.node.get_clock().now().nanoseconds > end:
                return False
        return True

    def resolve(self, name):
        if name in self.name_to_id:
            return self.name_to_id[name]
        if name in self.name_to_id.values():
            return name
        return None


def move_to_location(node, locations, location_name):
    location_id = locations.resolve(location_name)
    if location_id is None:
        node.get_logger().error(f"地点 '{location_name}' が見つかりません。")
        node.get_logger().error(f"登録地点名: {list(locations.name_to_id.keys())}")
        return False

    node.get_logger().info(f"'{location_name}' -> ID '{location_id}'")
    action_client = ActionClient(node, ExecKachakaCommand, '/kachaka/kachaka_command/execute')
    if not action_client.wait_for_server(timeout_sec=10.0):
        node.get_logger().error('移動アクションサーバーが見つかりません。')
        return False

    goal = ExecKachakaCommand.Goal()
    command = KachakaCommand()
    command.command_type = MOVE_TO_LOCATION_COMMAND
    command.move_to_location_command_target_location_id = location_id
    goal.kachaka_command = command

    node.get_logger().info(f'移動命令を送信: location_id={location_id}')
    send_future = action_client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, send_future)
    goal_handle = send_future.result()
    if goal_handle is None or not goal_handle.accepted:
        node.get_logger().error('移動ゴールが拒否されました。')
        return False

    node.get_logger().info('移動ゴール受理。移動中...')
    result_future = goal_handle.get_result_async()
    rclpy.spin_until_future_complete(node, result_future)
    result = result_future.result().result
    if result.success:
        node.get_logger().info('移動成功。')
        return True
    node.get_logger().error(
        f"移動失敗。error_code={result.error_code} message='{result.message}'")
    return False


HAND_OPEN = 0.0247    
POSE_INITIAL_MOVING = 'initial_moving_pose'   


def move_hand(node, hand_value, sec=3):
    action_client = ActionClient(node, MoveJoint, '/sobit_light/move_joint')
    if not action_client.wait_for_server(timeout_sec=10.0):
        node.get_logger().error('move_joint サーバーが見つかりません。')
        return False
    goal = MoveJoint.Goal()
    goal.target_joint_names = ['hand_joint']
    goal.target_joint_rad = [float(hand_value)]
    goal.time_allowance.sec = sec
    node.get_logger().info(f'グリッパー -> {hand_value}')
    fut = action_client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, fut)
    gh = fut.result()
    if gh is None or not gh.accepted:
        node.get_logger().error('グリッパー ゴールが拒否されました。')
        return False
    rf = gh.get_result_async()
    rclpy.spin_until_future_complete(node, rf)
    node.get_logger().info('グリッパー移動完了。')
    return True


def move_to_pose(node, pose_name, sec=3):
    action_client = ActionClient(node, MoveToPose, '/sobit_light/move_to_pose')
    if not action_client.wait_for_server(timeout_sec=10.0):
        node.get_logger().error('move_to_pose サーバーが見つかりません。')
        return False
    goal = MoveToPose.Goal()
    goal.pose_name = pose_name
    goal.time_allowance.sec = sec
    node.get_logger().info(f'ポーズへ移動: {pose_name}')
    fut = action_client.send_goal_async(goal)
    rclpy.spin_until_future_complete(node, fut)
    gh = fut.result()
    if gh is None or not gh.accepted:
        node.get_logger().error('move_to_pose ゴールが拒否されました。')
        return False
    rf = gh.get_result_async()
    rclpy.spin_until_future_complete(node, rf)
    node.get_logger().info(f'ポーズ移動完了: {pose_name}')
    return True


LOC_START = 'L01'
LOC_OBSERVE = 'L07'
LOC_POINT1 = 'L03'
LOC_POINT2 = 'L02'
LOC_FINISH = 'L06'
LOC_FINISH2 = 'L10'        

PERSON_MODEL_CANDIDATES = [
    os.path.expanduser('~/colcon_ws/src/yolo_ros/weights/yolo11n.pt'),
    os.path.expanduser('~/colcon_ws/install/yolo_ros/share/yolo_ros/weights/yolo11n.pt'),
    os.path.expanduser('~/colcon_ws/src/yolo_dataset/yolo11n.pt'),
]

MAX_RETRY = 2
DOOR_WAIT_SEC = 5.0


def _find_person_model():
    for p in PERSON_MODEL_CANDIDATES:
        if os.path.exists(p):
            return p
    return PERSON_MODEL_CANDIDATES[0]

class State(Enum):
    START = auto()
    GO_OBSERVE = auto()
    DETECT_PERSON = auto()
    GO_TO_PERSON = auto()
    LISTEN_ORDER = auto()
    GO_TO_ROOM = auto()
    DETECT_OBJECT = auto()
    GRASP = auto()
    RETURN_TO_PERSON = auto()
    HANDOVER = auto()
    GO_FINISH = auto()
    GO_START = auto()
    DONE = auto()
    FAILED = auto()


class BringMeStateMachine:

    def __init__(self, node, locations):
        self.node = node
        self.locations = locations
        self.person_detector = None
        try:
            model = _find_person_model()
            self.person_detector = PersonDetector(node, weight_path=model, device='cpu')
        except Exception as e:
            self.node.get_logger().error(f'PersonDetector 初期化に失敗: {e}')

        self.object_detector = None
        try:
            self.object_detector = ObjectDetector(
                node, weight_path=find_weight(), device='cpu')
        except Exception as e:
            self.node.get_logger().error(f'ObjectDetector 初期化に失敗: {e}')
        self.cmd_vel_pub = node.create_publisher(Twist, CMD_VEL_TOPIC, 10)

        self.room = None
        self.item = None
        self.person_location_id = None

        self.handlers = {
            State.START: self._handle_start,
            State.GO_OBSERVE: self._handle_go_observe,
            State.DETECT_PERSON: self._handle_detect_person,
            State.GO_TO_PERSON: self._handle_go_to_person,
            State.LISTEN_ORDER: self._handle_listen_order,
            State.GO_TO_ROOM: self._handle_go_to_room,
            State.DETECT_OBJECT: self._handle_detect_object,
            State.GRASP: self._handle_grasp,
            State.RETURN_TO_PERSON: self._handle_return_to_person,
            State.HANDOVER: self._handle_handover,
            State.GO_FINISH: self._handle_go_finish,
            State.GO_START: self._handle_go_start,
        }

    def run(self):
        state = State.START
        while rclpy.ok() and state not in (State.DONE, State.FAILED):
            self.node.get_logger().info(f'===== 状態: {state.name} =====')
            handler = self.handlers.get(state)
            if handler is None:
                self.node.get_logger().error(f'未知の状態: {state}')
                state = State.FAILED
                break
            state = handler()

        if state == State.DONE:
            self.node.get_logger().info('===== タスク完了 (DONE) =====')
            tts_action(self.node, 'Task completed. Thank you.')
        else:
            self.node.get_logger().error('===== タスク失敗 (FAILED) =====')

    def _move_with_retry(self, location_id, spoken=None):
        if spoken:
            tts_action(self.node, spoken)
        for attempt in range(1, MAX_RETRY + 2):
            ok = move_to_location(self.node, self.locations, location_id)
            if ok:
                return True
            self.node.get_logger().warn(f'移動失敗（{attempt}回目）: {location_id}')
            time.sleep(1.0)
        return False

    def _handle_start(self):
        move_to_pose(self.node, POSE_INITIAL_MOVING)
        tts_action(self.node, 'Hello. Please open the door for me.')
        self.node.get_logger().info(
            f'ドア開放を依頼。{DOOR_WAIT_SEC:.0f} 秒待ってから移動を開始します。')
        time.sleep(DOOR_WAIT_SEC)
        return State.GO_OBSERVE

    def _handle_go_observe(self):
        if self._move_with_retry(LOC_OBSERVE, 'I will look for the person.'):
            return State.DETECT_PERSON
        tts_action(self.node, 'I could not reach the observation point.')
        return State.FAILED

    def _handle_detect_person(self):
        if self.person_detector is None:
            self.node.get_logger().error('人検出器が使えません。')
            return State.FAILED
        info = self.person_detector.detect_person_point(max_tries=10)
        if info is None:
            tts_action(self.node, 'I could not find the person.')
            return State.FAILED
        self.person_location_id = info['location_id']
        self.node.get_logger().info(
            f"人がいるのは point{info['point']} "
            f"({info['name']}, {info['location_id']})")
        return State.GO_TO_PERSON

    def _handle_go_to_person(self):
        if self._move_with_retry(self.person_location_id,
                                 'I found you. I am coming to you.'):
            return State.LISTEN_ORDER
        tts_action(self.node, 'I could not reach you.')
        return State.FAILED

    def _handle_listen_order(self):
        self.room, self.item = get_command(self.node)
        self.node.get_logger().info(
            f'[注文確定] room={self.room}, item={self.item}')
        return State.GO_TO_ROOM

    def _handle_go_to_room(self):
        spoken = f'Now moving to the {ROOM_SPOKEN.get(self.room, self.room)}.'
        if self._move_with_retry(self.room, spoken):
            tts_action(self.node, 'I have arrived.')
            return State.DETECT_OBJECT
        tts_action(self.node, 'Sorry, I could not reach the destination.')
        return State.FAILED

    def _handle_detect_object(self):
        self.node.get_logger().info('物体検出は把持フェーズ内で実施。')
        return State.GRASP

    def _handle_grasp(self):
        if self.object_detector is None:
            self.node.get_logger().error('物体検出器が使えません。')
            return State.FAILED

        ok = run_grasp(
            self.node, self.object_detector, self.cmd_vel_pub,
            self.item, self.room, speak_fn=tts_action)

        if ok:
            return State.RETURN_TO_PERSON
        return State.FAILED

    def _handle_return_to_person(self):
        if self._move_with_retry(self.person_location_id,
                                 'I am bringing the item to you.'):
            return State.HANDOVER
        return State.FAILED

    def _handle_handover(self):
        tts_action(
            self.node,
            f'I brought you the {self.item}. I will release it in three seconds.')
        for n in range(3, 0, -1):
            self.node.get_logger().info(f'受け渡しカウントダウン: {n}')
            tts_action(self.node, str(n))
            time.sleep(1.0)
        move_hand(self.node, HAND_OPEN)
        tts_action(self.node, 'Please take it.')
        return State.GO_FINISH

    def _handle_go_finish(self):
        if not self._move_with_retry(LOC_FINISH, 'I am going to the exit.'):
            return State.FAILED
        tts_action(self.node, 'Please open the door for me.')
        self.node.get_logger().info(
            f'ドア開放を依頼。{DOOR_WAIT_SEC:.0f} 秒待ってから移動を開始します。')
        time.sleep(DOOR_WAIT_SEC)
        return State.GO_START

    def _handle_go_start(self):
        if self._move_with_retry(LOC_FINISH2):
            return State.DONE
        return State.FAILED


def main():
    rclpy.init()
    node = rclpy.create_node('bring_me_node')

    locations = _Locations(node)

    try:
        if not locations.wait():
            node.get_logger().error(
                'locations/list を取得できませんでした。ブリッジを確認してください。')
            return

        sm = BringMeStateMachine(node, locations)
        sm.run()

    except KeyboardInterrupt:
        print('\nProgram interrupted by user.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()