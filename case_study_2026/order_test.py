import difflib
import rclpy
from rclpy.action import ActionClient
from sobits_interfaces.action import SpeechRecognition, TextToSpeech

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
    'coal': ['coal', 'cole', 'cold', 'call', 'coyle'],
    'sponge': ['sponge', 'spunch', 'sponch', 'spange'],
    'tea': ['tea', 'tee', 'ti', 'tie', 'key', 't', 'sea'],
}

ROOM_SPOKEN = {
    'living_room': 'living room',
    'kitchen': 'kitchen',
}

YES_KEYWORDS = ['yes', 'yeah', 'yep', 'yup', 'correct', 'right', 'okay', 'ok', 'sure']
NO_KEYWORDS = ['no', 'nope', 'nah', 'wrong', 'incorrect', 'not']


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


def main():
    rclpy.init()
    node = rclpy.create_node('order_test')
    try:
        room, item = get_command(node)
        node.get_logger().info(f'=== 注文確定: room={room}, item={item} ===')
    except KeyboardInterrupt:
        print('\n中断されました。')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()