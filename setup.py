from setuptools import find_packages, setup

package_name = 'case_study_2026'

setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='su-yonemitsu',
    maintainer_email='lizimiman@gmail.com',
    description='TODO: Package description',
    license='TODO: License declaration',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'move_robot = case_study_2026.move_robot:main',
            'talker = case_study_2026.talker:main',
            'listener = case_study_2026.listener:main',
            'publish_vel = case_study_2026.publish_vel:main',
            'subscribe_odom = case_study_2026.subscribe_odom:main',
            'server = case_study_2026.server:main',
            'client = case_study_2026.client:main',
            'move_joint_client = case_study_2026.move_joint_client:main',
            'auto_manipulation = case_study_2026.auto_manipulation:main',
            'fundamental_ik = case_study_2026.fundamental_ik_velocity:main',
            'tts_action = case_study_2026.tts_action:main',
            'audio_action_server = case_study_2026.audio_action_server:main',
            'move_to_location = case_study_2026.move_to_location:main',
            'bring_me_node = case_study_2026.bring_me_node:main',
            'photo_saver = case_study_2026.photo_saver:main',
            'yolo_model_switcher = case_study_2026.yolo_model_switcher:main',
            'person_detector = case_study_2026.person_detector:main',
            'object_detector = case_study_2026.object_detector:main',
            'grasp_test = case_study_2026.grasp_test:main',
            'order_test = case_study_2026.order_test:main',

        ],
    },
)
