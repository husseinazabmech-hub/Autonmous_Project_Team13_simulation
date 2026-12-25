import os
from glob import glob

from setuptools import setup

package_name = 'ugv_control'
setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
         glob('launch/*.launch.py')),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='UGV Team',
    maintainer_email='ugv@example.com',
    description='Task 1 lane following and Task 2 mission control',
    license='MIT',
    entry_points={
        'console_scripts': [
            'lane_change_visual_test = ugv_control.lane_change_visual_test:main',
            'lane_change_test = ugv_control.lane_change_test:main',
            'task2_controller = ugv_control.task2_controller:main',
            'task1_lane_follower = ugv_control.task1_lane_follower:main',
            'task2_fast = ugv_control.task2_fast:main',
            'task2_autonomous_full = ugv_control.task2_autonomous_full:main',
        ],
    },
)
