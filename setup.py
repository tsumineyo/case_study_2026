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
        ],
    },
)
