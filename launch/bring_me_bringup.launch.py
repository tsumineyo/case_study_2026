from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    # 1. ロボット本体 + Gazeboシミュレータ
    #    (sobit_light_bringup/gz_minimal.launch.py の内部で
    #     joint_action_server, wheel_action_server も一緒に立ち上がる)
    robot_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('sobit_light_bringup'),
                'launch',
                'gz_minimal.launch.py'
            ])
        ]),
    )

    # 2. 音声認識サーバ (Whisper)
    stt_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('sobits_speech_recognition'),
                'launch',
                'whisper.launch.py'
            ])
        ]),
        launch_arguments={
            'language': 'en',
        }.items()
    )

    # 3. 音声合成サーバ (Kokoro)
    tts_launch = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([
            PathJoinSubstitution([
                FindPackageShare('sobits_tts'),
                'launch',
                'kokoro.launch.py'
            ])
        ]),
        launch_arguments={
            'kokoro_lang_code': 'a',   # 'a': アメリカ英語
            'kokoro_voice': 'af_heart',
        }.items()
    )

    return LaunchDescription([
        robot_launch,
        stt_launch,
        tts_launch,
    ])

