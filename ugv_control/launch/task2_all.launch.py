"""One command for everything: Gazebo + Task 2 world + robot + the Task 2
software stack + GUI.

    ros2 launch ugv_control task2_all.launch.py task:=1   (or task:=2)

The stack starts 8 s after Gazebo so the robot has been spawned and the
sensor topics are alive. Use the GUI's START RUN button to begin.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, IncludeLaunchDescription, TimerAction,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    description_share = get_package_share_directory('ugv_description')
    control_share = get_package_share_directory('ugv_control')

    competition = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(description_share, 'launch',
                         'competition.launch.py')),
        launch_arguments={'task': LaunchConfiguration('task'),
                          'gui': LaunchConfiguration('gazebo_gui')}.items())
    stack = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(control_share, 'launch', 'task2_stack.launch.py')),
        launch_arguments={'gui': LaunchConfiguration('gui'),
                          'task': LaunchConfiguration('task')}.items())

    return LaunchDescription([
        DeclareLaunchArgument('task', default_value='2'),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('gazebo_gui', default_value='true'),
        competition,
        TimerAction(period=8.0, actions=[stack]),
    ])
