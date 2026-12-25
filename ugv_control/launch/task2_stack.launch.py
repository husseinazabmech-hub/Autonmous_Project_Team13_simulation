"""Software stack for Task 1 and Task 2: lane detector, obstacle detector,
mission controller and the control GUI. Gazebo is started separately:

    Terminal 1:  ros2 launch ugv_description competition.launch.py task:=2
    Terminal 2:  ros2 launch ugv_control task2_stack.launch.py task:=2

For Task 1 use task:=1 in BOTH terminals (Gazebo world and this stack).
The GUI also has a Task 1 / Task 2 switch; the world itself can only be
chosen when Gazebo is launched.

Arguments:
    task:=1|2                1 = lane following only, 2 = with obstacle avoidance
    gui:=true|false          open the control GUI (default true)
    use_sim_time:=true|false (default true; set false on the real robot)
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    use_sim_time = LaunchConfiguration('use_sim_time')
    avoidance = ParameterValue(
        PythonExpression(["'", LaunchConfiguration('task'), "' == '2'"]),
        value_type=bool)
    return LaunchDescription([
        DeclareLaunchArgument('task', default_value='2'),
        DeclareLaunchArgument('gui', default_value='true'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),

        Node(package='ugv_perception', executable='lane_detector_v2',
             name='lane_detector_v2', output='screen'),
        Node(package='ugv_perception', executable='obstacle_detector_v2',
             name='obstacle_detector_v2', output='screen',
             parameters=[{'use_sim_time': use_sim_time}]),
        Node(package='ugv_control', executable='task2_fast',
             name='task2_fast', output='screen',
             parameters=[{'use_sim_time': use_sim_time,
                          'avoidance_enabled': avoidance}]),
        Node(package='ugv_dashboard', executable='ugv_gui',
             name='task2_gui', output='screen',
             condition=IfCondition(LaunchConfiguration('gui'))),
    ])
