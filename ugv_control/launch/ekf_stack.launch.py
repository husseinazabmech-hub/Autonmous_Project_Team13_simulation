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
        DeclareLaunchArgument('noise_seed', default_value='444'),
        DeclareLaunchArgument('motion_seed', default_value='1444'),
        DeclareLaunchArgument('motion_std', default_value='0.02'),
        DeclareLaunchArgument('gyro_calibration_s', default_value='10.0'),
        DeclareLaunchArgument('use_sim_time', default_value='true'),

        Node(package='ugv_perception', executable='lane_detector_v2',
             name='lane_detector_v2', output='screen'),
        Node(package='ugv_perception', executable='obstacle_detector_v2',
             name='obstacle_detector_v2', output='screen',
             parameters=[{'use_sim_time': use_sim_time,
                          'detection_distance_m': 0.90}]),
        Node(package='ugv_localization',
             executable='noise_node',
             name='sensor_noise',
             output='screen',
             parameters=[{
                 'use_sim_time': use_sim_time,
                 'seed': ParameterValue(
                     LaunchConfiguration('noise_seed'),
                     value_type=int),
                 'wheel_linear_std': 0.008,
                 'wheel_angular_std': 0.012,
                 'gyro_std': 0.005,
                 'gyro_bias': 0.030
             }]),

        Node(package='ugv_localization',
             executable='ekf_node',
             name='ekf_localization',
             output='screen',
             parameters=[{
                 'use_sim_time': use_sim_time,
                 'odom_topic': '/odom/noisy',
                 'imu_topic': '/imu/noisy',
                 'wheel_linear_std': 0.008,
                 'wheel_angular_std': 0.012,
                 'gyro_std': 0.005,
                 'gyro_calibration_s': ParameterValue(
                     LaunchConfiguration('gyro_calibration_s'),
                     value_type=float),
                 'calibrate_gyro_bias': True
             }]),

        Node(package='ugv_localization',
             executable='motion_noise_node',
             name='motion_noise',
             output='screen',
             parameters=[{
                 'use_sim_time': use_sim_time,
                 'seed': ParameterValue(
                     LaunchConfiguration('motion_seed'),
                     value_type=int),
                 'wheel_gain_std': ParameterValue(
                     LaunchConfiguration('motion_std'),
                     value_type=float),
                 'wheel_separation': 0.1863,
                 'correlation_time': 0.20
             }]),

        Node(package='ugv_control', executable='task2_fast',
             name='task2_fast', output='screen',
             remappings=[('/cmd_vel', '/cmd_vel/nominal')],
             parameters=[{'use_sim_time': use_sim_time,
                          'avoidance_enabled': avoidance,
                          'external_pose': True,
                          'require_camera_lane': True,
                          'use_imu_yaw': False}]),
        Node(package='ugv_dashboard', executable='ugv_gui',
             name='task2_gui', output='screen',
             remappings=[('/cmd_vel', '/cmd_vel/nominal')],
             condition=IfCondition(LaunchConfiguration('gui'))),
    ])
