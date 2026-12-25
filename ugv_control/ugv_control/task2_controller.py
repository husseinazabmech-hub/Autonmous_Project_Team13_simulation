#!/usr/bin/env python3

"""Task 2 autonomous navigation FSM — monitoring stage.

This version:
- Reads lane perception.
- Reads obstacle perception.
- Reads odometry and IMU.
- Evaluates obstacle-triggered lane-switching decisions.
- Publishes FSM status and the requested target lane.

It does NOT publish /cmd_vel.
Motion control will be enabled in a later verified stage.
"""

import math
import time

import rclpy
from rclpy.node import Node

from std_msgs.msg import Bool, Float32, String
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu


class Task2Controller(Node):

    def __init__(self):
        super().__init__('task2_controller')

        self.declare_parameter('sensor_timeout_s', 0.75)

        self.sensor_timeout = float(
            self.get_parameter('sensor_timeout_s').value
        )

        self.state = 'FOLLOW_RIGHT'
        self.target_lane = 'right'

        self.data = {}
        self.last_update = {}

        self.latest_odom = None
        self.latest_imu = None

        # -------------------------
        # Obstacle perception
        # -------------------------

        self.create_subscription(
            Bool,
            '/perception/obstacle/detected',
            lambda m: self.update('obstacle', m.data),
            10,
        )

        self.create_subscription(
            Float32,
            '/perception/obstacle/distance',
            lambda m: self.update('distance', m.data),
            10,
        )

        self.create_subscription(
            Bool,
            '/perception/obstacle/left_clear',
            lambda m: self.update('left_clear', m.data),
            10,
        )

        self.create_subscription(
            Bool,
            '/perception/obstacle/right_clear',
            lambda m: self.update('right_clear', m.data),
            10,
        )

        # -------------------------
        # Lane perception
        # -------------------------

        self.create_subscription(
            String,
            '/perception/lane_v2/current_lane',
            lambda m: self.update('current_lane', m.data),
            10,
        )

        self.create_subscription(
            Float32,
            '/perception/lane_v2/target_error',
            lambda m: self.update('target_error', m.data),
            10,
        )

        self.create_subscription(
            Float32,
            '/perception/lane_v2/lateral_displacement',
            lambda m: self.update('lateral', m.data),
            10,
        )

        # -------------------------
        # State estimation inputs
        # -------------------------

        self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10,
        )

        self.create_subscription(
            Imu,
            '/imu/data',
            self.imu_callback,
            10,
        )

        # -------------------------
        # Publishers
        # -------------------------

        self.state_pub = self.create_publisher(
            String,
            '/control/task2/state',
            10,
        )

        self.status_pub = self.create_publisher(
            String,
            '/control/task2/status',
            10,
        )

        self.target_pub = self.create_publisher(
            String,
            '/control/target_lane',
            10,
        )

        self.timer = self.create_timer(
            0.1,
            self.control_loop,
        )

        self.get_logger().info(
            'Task 2 FSM started in MONITORING MODE. '
            'No movement commands will be published.'
        )

    def update(self, key, value):
        self.data[key] = value
        self.last_update[key] = time.monotonic()

    def fresh(self, key):
        if key not in self.last_update:
            return False

        return (
            time.monotonic() - self.last_update[key]
            <= self.sensor_timeout
        )

    def odom_callback(self, msg):
        self.latest_odom = msg
        self.update('odom', True)

    def imu_callback(self, msg):
        self.latest_imu = msg
        self.update('imu', True)

    def transition(self, new_state):
        if new_state != self.state:
            self.get_logger().info(
                f'FSM: {self.state} -> {new_state}'
            )
            self.state = new_state

    def control_loop(self):

        required = [
            'obstacle',
            'distance',
            'left_clear',
            'right_clear',
            'current_lane',
            'lateral',
            'odom',
            'imu',
        ]

        missing = [
            key for key in required
            if not self.fresh(key)
        ]

        if missing:
            status = (
                'WAITING_FOR_DATA: '
                + ', '.join(missing)
            )

            self.publish_status(status)
            return

        obstacle = bool(
            self.data['obstacle']
        )

        left_clear = bool(
            self.data['left_clear']
        )

        right_clear = bool(
            self.data['right_clear']
        )

        current_lane = self.data['current_lane']

        distance = float(
            self.data['distance']
        )

        # -------------------------
        # Finite State Machine
        # -------------------------

        if self.state == 'FOLLOW_RIGHT':

            self.target_lane = 'right'

            if obstacle:
                self.transition(
                    'WAIT_LEFT_CLEARANCE'
                )

        elif self.state == 'WAIT_LEFT_CLEARANCE':

            self.target_lane = 'right'

            # We intentionally do not enter CHANGE_LEFT
            # yet. This stage must not initiate movement.

            if not obstacle:
                self.transition('FOLLOW_RIGHT')

        elif self.state == 'FOLLOW_LEFT':

            self.target_lane = 'left'

            if obstacle:
                self.transition(
                    'WAIT_RIGHT_CLEARANCE'
                )

        elif self.state == 'WAIT_RIGHT_CLEARANCE':

            self.target_lane = 'left'

            if not obstacle:
                self.transition('FOLLOW_LEFT')

        elif self.state == 'CHANGE_LEFT':
            self.target_lane = 'left'

        elif self.state == 'CHANGE_RIGHT':
            self.target_lane = 'right'

        # -------------------------
        # Diagnostic status
        # -------------------------

        if self.state == 'WAIT_LEFT_CLEARANCE':

            if left_clear:
                decision = (
                    'LEFT SENSOR REPORTS CLEAR; '
                    'LANE-CHANGE CONTROLLER NOT ENABLED'
                )
            else:
                decision = (
                    'LEFT CLEARANCE NOT CONFIRMED'
                )

        elif self.state == 'WAIT_RIGHT_CLEARANCE':

            if right_clear:
                decision = (
                    'RIGHT SENSOR REPORTS CLEAR; '
                    'LANE-CHANGE CONTROLLER NOT ENABLED'
                )
            else:
                decision = (
                    'RIGHT CLEARANCE NOT CONFIRMED'
                )

        else:
            decision = 'MONITORING'

        status = (
            f'state={self.state}, '
            f'target={self.target_lane}, '
            f'current_lane={current_lane}, '
            f'obstacle={obstacle}, '
            f'distance={distance:.3f}, '
            f'left_clear={left_clear}, '
            f'right_clear={right_clear}, '
            f'decision={decision}'
        )

        self.publish_status(status)

    def publish_status(self, status):

        state_msg = String()
        state_msg.data = self.state
        self.state_pub.publish(state_msg)

        status_msg = String()
        status_msg.data = status
        self.status_pub.publish(status_msg)

        target_msg = String()
        target_msg.data = self.target_lane
        self.target_pub.publish(target_msg)


def main(args=None):

    rclpy.init(args=args)

    node = Task2Controller()

    try:
        rclpy.spin(node)

    except (
        KeyboardInterrupt,
        rclpy.executors.ExternalShutdownException,
    ):
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
