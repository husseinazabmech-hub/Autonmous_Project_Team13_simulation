#!/usr/bin/env python3

"""Controlled lane-change test for MCT443 Task 2.

Standalone test controller:
- Starts disarmed.
- Executes one smooth lane change.
- Uses odometry feedback.
- Monitors front sonar for emergency stopping.
- Publishes /cmd_vel only while actively testing.
- Stops after completing the maneuver or detecting a fault.

Not connected to the Task 2 obstacle-triggered FSM.
"""

import math
import time

import rclpy

from rclpy.node import Node
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Range
from geometry_msgs.msg import Twist
from std_msgs.msg import String
from std_srvs.srv import SetBool


def normalize_angle(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw_from_quaternion(q):
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    )


class LaneChangeTest(Node):

    def __init__(self):
        super().__init__('lane_change_test')

        self.declare_parameter('direction', 'left')
        self.declare_parameter('lane_width_m', 0.419)
        self.declare_parameter('change_length_m', 1.60)
        self.declare_parameter('speed_mps', 0.10)
        self.declare_parameter('max_angular_rad_s', 0.65)
        self.declare_parameter('emergency_distance_m', 0.50)
        self.declare_parameter('odom_timeout_s', 0.75)
        self.declare_parameter('sonar_timeout_s', 0.75)
        self.declare_parameter('max_test_duration_s', 40.0)

        direction = str(
            self.get_parameter('direction').value
        ).lower()

        if direction not in ('left', 'right'):
            raise ValueError('direction must be left or right')

        lane_width = float(
            self.get_parameter('lane_width_m').value
        )

        self.dy = lane_width if direction == 'left' else -lane_width

        self.length = float(
            self.get_parameter('change_length_m').value
        )

        self.speed = float(
            self.get_parameter('speed_mps').value
        )

        self.max_angular = float(
            self.get_parameter('max_angular_rad_s').value
        )

        self.emergency_distance = float(
            self.get_parameter('emergency_distance_m').value
        )

        self.odom_timeout = float(
            self.get_parameter('odom_timeout_s').value
        )

        self.sonar_timeout = float(
            self.get_parameter('sonar_timeout_s').value
        )

        self.max_duration = float(
            self.get_parameter('max_test_duration_s').value
        )

        if (
            self.length <= 0
            or self.speed <= 0
            or self.max_angular <= 0
            or self.emergency_distance <= 0
            or self.odom_timeout <= 0
            or self.sonar_timeout <= 0
            or self.max_duration <= 0
        ):
            raise ValueError('Invalid controller parameters')

        self.direction = direction

        self.state = 'DISARMED'

        self.pose = None
        self.pose_time = None

        self.front_range = math.inf
        self.sonar_time = None

        self.start_pose = None
        self.start_time = None

        self.cmd_pub = self.create_publisher(
            Twist,
            '/cmd_vel',
            10
        )

        self.state_pub = self.create_publisher(
            String,
            '/control/lane_change/state',
            10
        )

        self.status_pub = self.create_publisher(
            String,
            '/control/lane_change/status',
            10
        )

        self.odom_sub = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10
        )

        self.sonar_sub = self.create_subscription(
            Range,
            '/sonar/front',
            self.sonar_callback,
            10
        )

        self.enable_srv = self.create_service(
            SetBool,
            '/lane_change_test/enable',
            self.enable_callback
        )

        self.timer = self.create_timer(
            0.05,
            self.control_loop
        )

        self.get_logger().info(
            f'Lane-change test READY | direction={direction} | '
            f'lateral={self.dy:.3f} m | '
            f'forward={self.length:.2f} m | '
            f'speed={self.speed:.2f} m/s | DISARMED'
        )

    def odom_callback(self, msg):

        p = msg.pose.pose.position
        q = msg.pose.pose.orientation

        values = (
            p.x,
            p.y,
            q.x,
            q.y,
            q.z,
            q.w,
        )

        if not all(math.isfinite(v) for v in values):
            return

        self.pose = (
            float(p.x),
            float(p.y),
            yaw_from_quaternion(q)
        )

        self.pose_time = time.monotonic()

    def sonar_callback(self, msg):

        self.front_range = float(msg.range)
        self.sonar_time = time.monotonic()

    def stop_robot(self):

        self.cmd_pub.publish(Twist())

    def set_state(self, state):

        if state != self.state:
            self.get_logger().info(
                f'{self.state} -> {state}'
            )

        self.state = state

    def enable_callback(self, request, response):

        if not request.data:

            self.stop_robot()
            self.set_state('DISARMED')

            response.success = True
            response.message = 'Lane-change test disabled'
            return response

        if self.state == 'RUNNING':

            response.success = False
            response.message = 'Test already running'
            return response

        now = time.monotonic()

        if (
            self.pose is None
            or self.pose_time is None
            or now - self.pose_time > self.odom_timeout
        ):

            response.success = False
            response.message = 'Fresh odometry unavailable'
            return response

        if (
            self.sonar_time is None
            or now - self.sonar_time > self.sonar_timeout
        ):

            response.success = False
            response.message = 'Fresh front sonar unavailable'
            return response

        if not (
            math.isinf(self.front_range)
            and self.front_range > 0
        ) and (
            not math.isfinite(self.front_range)
            or self.front_range <= self.emergency_distance
        ):

            response.success = False
            response.message = 'Front sensor unsafe'
            return response

        # Capture the initial pose when arming.
        self.start_pose = self.pose
        self.start_time = now

        self.set_state('RUNNING')

        response.success = True
        response.message = (
            f'Lane change started: {self.direction}'
        )

        return response

    @staticmethod
    def trajectory(s):

        # Quintic smoothstep.
        f = 10*s**3 - 15*s**4 + 6*s**5

        df = 30*s**2 - 60*s**3 + 30*s**4

        ddf = 60*s - 180*s**2 + 120*s**3

        return f, df, ddf

    def control_loop(self):

        state_msg = String()
        state_msg.data = self.state
        self.state_pub.publish(state_msg)

        if self.state != 'RUNNING':
            return

        now = time.monotonic()

        if (
            self.pose is None
            or self.pose_time is None
            or now - self.pose_time > self.odom_timeout
        ):
            self.stop_robot()
            self.set_state('FAULT_ODOM')
            return

        if (
            self.sonar_time is None
            or now - self.sonar_time > self.sonar_timeout
        ):
            self.stop_robot()
            self.set_state('FAULT_SONAR')
            return

        if not (
            math.isinf(self.front_range)
            and self.front_range > 0
        ) and (
            not math.isfinite(self.front_range)
            or self.front_range <= self.emergency_distance
        ):
            self.stop_robot()
            self.set_state('FAULT_OBSTACLE')
            return

        if now - self.start_time > self.max_duration:
            self.stop_robot()
            self.set_state('FAULT_TIMEOUT')
            return

        x, y, yaw = self.pose
        x0, y0, yaw0 = self.start_pose

        dx = x - x0
        dy = y - y0

        # Transform odometry into initial robot coordinates.
        forward = (
            math.cos(yaw0) * dx
            + math.sin(yaw0) * dy
        )

        lateral = (
            -math.sin(yaw0) * dx
            + math.cos(yaw0) * dy
        )

        heading = normalize_angle(yaw - yaw0)

        s = max(
            0.0,
            min(1.0, forward / self.length)
        )

        f, df, ddf = self.trajectory(s)

        desired_y = self.dy * f

        slope = self.dy * df / self.length

        second_derivative = (
            self.dy * ddf / (self.length**2)
        )

        desired_heading = math.atan(slope)

        curvature = (
            second_derivative
            / (1.0 + slope*slope)**1.5
        )

        lateral_error = desired_y - lateral

        heading_error = normalize_angle(
            desired_heading - heading
        )

        # Feedforward curvature plus feedback corrections.
        angular = (
            self.speed * curvature
            + 1.8 * heading_error
            + 1.2 * lateral_error
        )

        angular = max(
            -self.max_angular,
            min(self.max_angular, angular)
        )

        if (
            forward >= self.length
            and abs(lateral - self.dy) < 0.06
            and abs(heading) < 0.12
        ):

            self.stop_robot()
            self.set_state('DONE')

            self.get_logger().info(
                f'LANE CHANGE COMPLETE | '
                f'forward={forward:.3f} m | '
                f'lateral={lateral:.3f} m | '
                f'heading={heading:.3f} rad'
            )

            return

        if (
            forward > self.length + 0.60
            or abs(lateral) > abs(self.dy) + 0.20
            or abs(heading) > 0.90
        ):

            self.stop_robot()
            self.set_state('FAULT_TRACKING')
            return

        cmd = Twist()
        cmd.linear.x = self.speed
        cmd.angular.z = angular

        self.cmd_pub.publish(cmd)

        status = String()
        status.data = (
            f'state={self.state}, '
            f'direction={self.direction}, '
            f'forward={forward:.3f}, '
            f'lateral={lateral:.3f}, '
            f'target_lateral={desired_y:.3f}, '
            f'heading={heading:.3f}, '
            f'angular={angular:.3f}'
        )

        self.status_pub.publish(status)

    def destroy_node(self):

        self.stop_robot()
        super().destroy_node()


def main(args=None):

    rclpy.init(args=args)

    node = LaneChangeTest()

    try:
        rclpy.spin(node)

    except (
        KeyboardInterrupt,
        rclpy.executors.ExternalShutdownException
    ):
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
