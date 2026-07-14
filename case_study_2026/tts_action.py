#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bring_me_node.py

「Bring Me」タスク統合ノード（音声 -> 移動）。

設計方針:
    - 音声認識まわり（speech_recognition_action / tts_action / parse_command /
      parse_yes_no / get_command / confirm_command）は、動作実績のある
      voice_command_node の関数をそのまま流用する（挙動を変えない）。
    - 移動は move_to_location() 関数として新規に足す。
    - main() で「get_command() -> move_to_location()」と順次つなぐ。
      将来この main() を BringMeStateMachine に置き換える。

前提:
    別ターミナルで kachaka ブリッジが起動していること
        kachaka 192.168.11.120 sobit_light no yes
    sobits_speech_recognition / sobits_tts の Action Server が起動していること

依存: rclpy, difflib, sobits_interfaces, kachaka_interfaces（外部ライブラリ不要）
"""

import difflib

import rclpy
from rclpy.action import ActionClient
from rclpy.qos import (
    QoSProfile,
    QoSDurabilityPolicy,
    QoSReliabilityPolicy,
    QoSHistoryPolicy,
)

from sobits_interfaces.action import SpeechRecognition, TextToSpeech
from kachaka_interfaces.action import ExecKachakaCommand
from kachaka_interfaces.msg import KachakaCommand, LocationList


# --- 「Bring Me」タスクの部屋・物体キーワード（部屋は kachaka 登録地点名に統一） ---
# 部屋のキー = kachaka 登録地点名（移動に渡す値）。lobby は削除済み。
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

# あいまい一致用に，誤認識されやすい音の近い単語も候補に加える．
ROOM_FUZZY = {
    'living_room': ['living', 'leaving', 'living room'],
    'kitchen': ['kitchen', 'chicken', 'kitchin', 'kit'],
}

ITEM_FUZZY = {
    'chips': ['chips', 'ships', 'chip', 'cheaps'],
    'coal': ['coal', 'cole', 'cold', 'call', 'coyle'],
    'sponge': ['sponge', 'spunch', 'sponch', 'spange'],
    'tea': ['tea', 'tee', 'ti', 'tie', 'key', 't'],
}

# 復唱・発話用の表示名（アンダースコアを自然な言い方に戻す）
ROOM_SPOKEN = {
    'living_room': 'living room',
    'kitchen': 'kitchen',
}

# kachaka 移動コマンドタイプ / locations 取得待ち秒
MOVE_TO_LOCATION_COMMAND = 7
LOCATION_WAIT_SEC = 10.0


def _fuzzy_find(words, fuzzy_map, cutoff=0.8):
    """認識テキストの各単語を候補とあいまい比較し、最も近いキーを返す。"""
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
    """認識結果のテキストから「部屋」と「物体」を抽出する。"""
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
    """
    SpeechRecognition ActionServer ('speech_recognition') にゴールを送り，
    認識結果(result_text)を取得する．
    （voice_command_node からそのまま流用：毎回 ActionClient を作る）
    """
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
    """
    TextToSpeech ActionServer ('/speech_word') にテキストを送り読み上げさせる．
    （voice_command_node からそのまま流用）
    """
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
    """抽出した部屋名・物体名から，ユーザへの復唱用の確認文を作る。"""
    if room is None or item is None:
        return ('Sorry, I could not understand the room or the item. '
                'Could you repeat the command?')
    room_spoken = ROOM_SPOKEN.get(room, room)
    return f'Okay. I will go to the {room_spoken} and bring you the {item}.'


YES_KEYWORDS = ['yes', 'yeah', 'yep', 'yup', 'correct', 'right', 'okay', 'ok', 'sure']
NO_KEYWORDS = ['no', 'nope', 'nah', 'wrong', 'incorrect', 'not']


def parse_yes_no(text):
    """確認応答のテキストから Yes / No を判定する。True/False/None。"""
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
    """「合っていますか？」と尋ね，Yes/No が聞き取れるまで繰り返す。True/False。"""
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
    """
    音声認識→解析→復唱→Yes/No確認 を，ユーザが Yes と答えるまで繰り返す．
    戻り値: (room, item)．room は kachaka 登録地点名（living_room / kitchen）．
    """
    while True:
        tts_action(node, 'Please give me a command.')

        recognized_text = speech_recognition_action(node, timeout_sec=20, silent_mode=False)
        if not recognized_text:
            node.get_logger().error('Speech recognition failed or returned no result.')
            continue

        node.get_logger().info(f'[音声認識結果] {recognized_text}')

        room, item = parse_command(recognized_text)
        node.get_logger().info(f'[解析結果] room: {room}, item: {item}')

        if room is None or item is None:
            tts_action(node, 'Sorry, I could not understand the room or the item. '
                             'Could you repeat the command?')
            continue

        confirmation = build_confirmation_sentence(room, item)
        node.get_logger().info(f'[復唱文] {confirmation}')
        tts_action(node, confirmation)

        confirmed = confirm_command(node)
        if confirmed:
            node.get_logger().info('[確認] ユーザが Yes と回答．コマンドを確定します．')
            return room, item
        else:
            node.get_logger().info('[確認] ユーザが No と回答．もう一度命令を聞き直します．')


# =====================================================================
# 移動パート（新規）
# =====================================================================

class _Locations:
    """locations/list を購読して 地点名->ID 表を保持する補助。"""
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
    """部品: 登録地点名へ移動する。成功なら True。"""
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


# =====================================================================
# main（将来 BringMeStateMachine に置き換える）
# =====================================================================

def main():
    rclpy.init()
    node = rclpy.create_node('bring_me_node')

    # 移動用の地点リストを準備（音声の前に購読を開始しておく）
    locations = _Locations(node)

    try:
        # 0. 地点リスト取得を待つ
        if not locations.wait():
            node.get_logger().error('locations/list を取得できませんでした。ブリッジを確認してください。')
            return

        # 1. 音声でコマンド取得（room は kachaka 登録地点名）
        room, item = get_command(node)
        node.get_logger().info(f'[最終結果] room={room}, item={item}')

        # 2. 確定した部屋へ移動
        tts_action(node, f'Now moving to the {ROOM_SPOKEN.get(room, room)}.')
        ok = move_to_location(node, locations, room)

        if ok:
            tts_action(node, 'I have arrived.')
            node.get_logger().info(f'[完了] {room} へ移動しました。次は item={item} の物体認識へ（今後実装）。')
        else:
            tts_action(node, 'Sorry, I could not reach the destination.')
            node.get_logger().error('移動に失敗しました。')

    except KeyboardInterrupt:
        print('\nProgram interrupted by user.')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()