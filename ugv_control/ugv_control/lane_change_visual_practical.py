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
from std_msgs.msg import Float32, Int32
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


class LaneChangeVisualTest(Node):

    def __init__(self):
        super().__init__('lane_change_visual_test')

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

        # Visual alignment measurements
        self.camera_center = None
        self.camera_time = None
        self.line_count = 0
        self.line_count_time = None

        self.alignment_start = None
        self.alignment_start_pose = None
        self.alignment_good_frames = 0
        self.alignment_last_camera_seq = 0
        self.camera_seq = 0

        self.image_width = 640.0

        # Final visual steering: steer toward the visible lane center,
        # then straighten as the pixel error approaches zero.
        self.visual_kp = 1.8
        self.heading_kp = 1.6
        self.alignment_max_heading = math.radians(8.0)
        self.alignment_max_angular = 0.30

        self.alignment_speed = 0.06
        self.alignment_timeout = 30.0
        self.alignment_max_travel = 1.20

        # Practical Task 2 completion gate, validated against the
        # observed left-lane placement. Keep the stricter precision
        # controller available for later experiments.
        self.pixel_tolerance_px = 10.0
        self.alignment_pixel_deadband_px = 5.0
        self.heading_tolerance = math.radians(2.0)
        self.alignment_stable_frames = 5

        self.cmd_pub = self.create_publisher(
            Twist,
            '/cmd_vel',
            10
        )

        self.state_pub = self.create_publisher(
            String,
            '/control/lane_change_visual/state',
            10
        )

        self.status_pub = self.create_publisher(
            String,
            '/control/lane_change_visual/status',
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

        self.camera_sub = self.create_subscription(
            Float32,
            '/perception/lane_v2/visible_center',
            self.camera_callback,
            10
        )

        self.line_sub = self.create_subscription(
            Int32,
            '/perception/lane_v2/line_count',
            self.line_callback,
            10
        )

        self.enable_srv = self.create_service(
            SetBool,
            '/lane_change_visual_test/enable',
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

    def camera_callback(self, msg):
        self.camera_center = float(msg.data)
        self.camera_time = time.monotonic()
        self.camera_seq += 1

    def line_callback(self, msg):
        self.line_count = int(msg.data)
        self.line_count_time = time.monotonic()

    def camera_valid(self):
        now = time.monotonic()

        return (
            self.camera_center is not None
            and self.camera_time is not None
            and self.line_count_time is not None
            and now - self.camera_time < 0.75
            and now - self.line_count_time < 0.75
            and self.line_count == 2
            and math.isfinite(self.camera_center)
            and 0 <= self.camera_center < self.image_width
        )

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

        if not self.camera_valid():
            response.success = False
            response.message = (
                'Camera lane measurements unavailable '
                'or unreliable'
            )
            return response

        # Capture the initial pose when arming.
        self.start_pose = self.pose
        self.start_time = now

        self.alignment_start = None
        self.alignment_start_pose = None
        self.alignment_good_frames = 0
        self.alignment_last_camera_seq = self.camera_seq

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

    def visual_alignment(self, now):

        if self.alignment_start is None:
            self.alignment_start = now
            self.alignment_start_pose = self.pose

        if not self.camera_valid():
            self.stop_robot()
            self.set_state('FAULT_CAMERA')
            return

        if now - self.alignment_start > self.alignment_timeout:
            self.stop_robot()
            self.set_state('FAULT_ALIGNMENT_TIMEOUT')
            return

        x, y, yaw = self.pose
        x0, y0, yaw0 = self.start_pose

        ax, ay, _ = self.alignment_start_pose

        travelled = math.hypot(x - ax, y - ay)

        if travelled > self.alignment_max_travel:
            self.stop_robot()
            self.set_state('FAULT_ALIGNMENT_DISTANCE')
            return

        heading_error = normalize_angle(yaw - yaw0)

        pixel_error = self.camera_center - self.image_width / 2.0

        # Count new camera measurements, not repeated timer ticks.
        new_camera_frame = self.camera_seq != self.alignment_last_camera_seq
        if new_camera_frame:
            self.alignment_last_camera_seq = self.camera_seq
            if (
                abs(pixel_error) <= self.pixel_tolerance_px
                and abs(heading_error) <= self.heading_tolerance
            ):
                self.alignment_good_frames += 1
            else:
                self.alignment_good_frames = 0

        if (
            new_camera_frame
            and self.alignment_good_frames >= self.alignment_stable_frames
            and abs(pixel_error) <= self.pixel_tolerance_px
            and abs(heading_error) <= self.heading_tolerance
        ):
            self.stop_robot()
            self.set_state('DONE')

            self.get_logger().info(
                'VISUAL ALIGNMENT COMPLETE | '
                f'pixel_error={pixel_error:+.1f} px | '
                f'heading_error={math.degrees(heading_error):+.2f} deg | '
                f'correction_travel={travelled:.3f} m'
            )
            return

        # Pixel error near the lane center is partly caused by camera
        # lookahead and small image fluctuations. Once the center is
        # within tolerance, request zero heading instead of holding
        # a residual steering angle indefinitely.
        effective_pixel_error = math.copysign(
            max(abs(pixel_error) - self.alignment_pixel_deadband_px, 0.0),
            pixel_error
        )
        target_heading = max(
            -self.alignment_max_heading,
            min(
                self.alignment_max_heading,
                -self.visual_kp * effective_pixel_error
                / (self.image_width / 2.0)
            )
        )
        angular = self.heading_kp * normalize_angle(
            target_heading - heading_error
        )
        angular = max(
            -self.alignment_max_angular,
            min(self.alignment_max_angular, angular)
        )

        cmd = Twist()
        cmd.linear.x = self.alignment_speed
        cmd.angular.z = angular

        self.cmd_pub.publish(cmd)

        status = String()
        status.data = (
            f'state=ALIGNING, '
            f'camera_center={self.camera_center:.1f}, '
            f'pixel_error={pixel_error:+.1f} px, '
            f'heading_error={math.degrees(heading_error):+.2f} deg, '
            f'good_frames={self.alignment_good_frames}, '
            f'target_heading={math.degrees(target_heading):+.2f} deg, '
            f'correction_travel={travelled:.3f} m, '
            f'angular={angular:+.3f} rad/s'
        )

        self.status_pub.publish(status)

    def control_loop(self):

        state_msg = String()
        state_msg.data = self.state
        self.state_pub.publish(state_msg)

        if self.state not in ('RUNNING', 'ALIGNING'):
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

        if now - self.start_time > (
            self.max_duration
            + self.alignment_timeout
        ):
            self.stop_robot()
            self.set_state('FAULT_TIMEOUT')
            return

        if self.state == 'ALIGNING':
            self.visual_alignment(now)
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
            self.alignment_start = now
            self.alignment_start_pose = self.pose
            self.alignment_good_frames = 0
            self.alignment_last_camera_seq = self.camera_seq
            self.set_state('ALIGNING')

            self.get_logger().info(
                f'TRAJECTORY COMPLETE | '
                f'forward={forward:.3f} m | '
                f'lateral={lateral:.3f} m | '
                f'heading={heading:.3f} rad | '
                'Starting camera alignment'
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

    node = LaneChangeVisualTest()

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
