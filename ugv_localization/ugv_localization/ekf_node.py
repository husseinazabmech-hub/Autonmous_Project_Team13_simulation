import math
import heapq
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu
from std_msgs.msg import Float64

from ugv_localization.ekf_core import RobotEKF


class EKFNode(Node):

    def __init__(self):

        super().__init__('ekf_localization')

        # Input and output topics
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('imu_topic', '/imu/data')

        # Process noise parameters
        self.declare_parameter('linear_process_std', 0.15)
        self.declare_parameter('angular_process_std', 0.30)
        self.declare_parameter('bias_process_std', 0.002)

        # Measurement noise parameters
        self.declare_parameter('wheel_linear_std', 0.02)
        self.declare_parameter('wheel_angular_std', 0.06)
        self.declare_parameter('gyro_std', 0.015)
        self.declare_parameter(
            'calibrate_gyro_bias', False
        )

        self.declare_parameter('gyro_calibration_s', 3.0)

        self.filter = None
        self.queue = []
        self.sequence = 0

        self.last_stamp = None
        self.last_wheel = None
        self.last_imu = None
        self.last_clock = None
        self.failed = False

        self.frame_id = 'odom'
        self.child_frame_id = 'base_footprint'

        self.odom_pub = self.create_publisher(
            Odometry, '/odometry/filtered', 10
        )

        self.bias_pub = self.create_publisher(
            Float64, '/localization/gyro_bias', 10
        )

        self.bias_variance_pub = self.create_publisher(
            Float64, '/localization/gyro_bias_variance', 10
        )

        self.create_subscription(
            Odometry,
            self.get_parameter('odom_topic').value,
            self.odom_callback,
            qos_profile_sensor_data
        )

        self.create_subscription(
            Imu,
            self.get_parameter('imu_topic').value,
            self.imu_callback,
            qos_profile_sensor_data
        )

        self.create_timer(0.02, self.process_measurements)

        self.get_logger().info(
            'EKF localization started in independent mode'
        )

    def parameter(self, name):

        value = float(self.get_parameter(name).value)

        if not math.isfinite(value) or value <= 0:
            raise ValueError(f'Invalid parameter: {name}')

        return value

    def initialize_filter(self, msg):

        self.filter = RobotEKF()

        self.bias_samples = []
        self.stationary_since = None
        self.stationary = False

        q = msg.pose.pose.orientation
        p = msg.pose.pose.position

        yaw = math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        )

        self.filter.state[:3] = [p.x, p.y, yaw]

        self.filter.process_noise = np.diag([
            self.parameter('linear_process_std')**2,
            self.parameter('angular_process_std')**2,
            self.parameter('bias_process_std')**2
        ])

        self.filter.R_wheel = np.diag([
            self.parameter('wheel_linear_std')**2,
            self.parameter('wheel_angular_std')**2
        ])

        self.filter.R_gyro = np.array([
            [self.parameter('gyro_std')**2]
        ])

        self.frame_id = msg.header.frame_id
        self.child_frame_id = msg.child_frame_id

        self.get_logger().info('EKF state initialized')

    @staticmethod
    def timestamp(msg):

        return (
            msg.header.stamp.sec * 10**9
            + msg.header.stamp.nanosec
        )

    def enqueue(self, msg, kind):

        self.sequence += 1

        heapq.heappush(
            self.queue,
            (
                self.timestamp(msg),
                kind,
                self.sequence,
                msg
            )
        )

    def odom_callback(self, msg):

        values = [
            msg.twist.twist.linear.x,
            msg.twist.twist.angular.z,
            msg.pose.pose.position.x,
            msg.pose.pose.position.y
        ]

        if all(math.isfinite(v) for v in values):
            self.enqueue(msg, 0)

    def imu_callback(self, msg):

        if math.isfinite(msg.angular_velocity.z):
            self.enqueue(msg, 1)

    def process_measurements(self):

        now = self.get_clock().now().nanoseconds

        if now <= 0:
            return

        # Handle a Gazebo simulation time reset
        if self.last_clock is not None and now < self.last_clock:

            self.queue.clear()
            self.filter = None
            self.last_stamp = None
            self.last_wheel = None
            self.last_imu = None
            self.failed = False

            self.get_logger().warning(
                'Simulation clock reset; reinitializing EKF'
            )

        self.last_clock = now

        if self.failed:
            self.queue.clear()
            return

        # Small buffer for timestamp ordering
        cutoff = now - 50_000_000
        processed = False

        while self.queue and self.queue[0][0] <= cutoff:

            stamp, kind, _, msg = heapq.heappop(self.queue)

            if self.filter is None:

                if kind != 0:
                    continue

                self.initialize_filter(msg)
                self.last_stamp = stamp

            if stamp < self.last_stamp:
                continue

            dt = (stamp - self.last_stamp) * 1e-9

            if dt > 0.5:

                self.failed = True

                self.get_logger().error(
                    'Sensor time gap too large. Restart EKF.'
                )

                return

            if dt > 0:
                self.filter.predict(dt)

            if kind == 0:

                self.filter.update_wheel(
                    msg.twist.twist.linear.x,
                    msg.twist.twist.angular.z
                )

                self.last_wheel = stamp

                self.stationary = (
                    abs(msg.twist.twist.linear.x) < 0.025
                    and abs(msg.twist.twist.angular.z) < 0.05
                )

                if not self.stationary:
                    self.bias_samples = []
                    self.stationary_since = None

            else:

                self.filter.update_gyro(
                    msg.angular_velocity.z
                )

                self.last_imu = stamp

                if (
                    self.get_parameter('calibrate_gyro_bias').value
                    and not self.filter.gyro_bias_locked
                    and self.stationary
                ):

                    if self.stationary_since is None:
                        self.stationary_since = stamp

                    self.bias_samples.append(
                        float(msg.angular_velocity.z)
                    )

                    elapsed = (
                        stamp - self.stationary_since
                    ) * 1e-9

                    if (
                        elapsed >= self.parameter('gyro_calibration_s')
                        and len(self.bias_samples) >= 50
                    ):

                        bias = float(
                            np.mean(self.bias_samples)
                        )

                        variance = max(
                            1e-6,
                            float(np.var(self.bias_samples))
                            / len(self.bias_samples),
                            self.parameter('gyro_std')**2
                            / len(self.bias_samples)
                        )

                        self.filter.lock_gyro_bias(
                            bias, variance
                        )

                        self.get_logger().info(
                            f'Gyro bias calibrated: '
                            f'{bias:+.6f} rad/s'
                        )

            self.last_stamp = stamp
            processed = True

        if not processed:
            return

        if self.last_wheel is None or self.last_imu is None:
            return

        # Do not publish when either sensor is stale
        if now - min(self.last_wheel, self.last_imu) > 500_000_000:
            return

        if (
            self.get_parameter('calibrate_gyro_bias').value
            and not self.filter.gyro_bias_locked
        ):
            return

        self.publish_estimate()

    def publish_estimate(self):

        x, y, yaw, v, omega, bias = self.filter.get_state()

        out = Odometry()

        out.header.stamp.sec = self.last_stamp // 10**9
        out.header.stamp.nanosec = self.last_stamp % 10**9

        out.header.frame_id = self.frame_id
        out.child_frame_id = self.child_frame_id

        out.pose.pose.position.x = float(x)
        out.pose.pose.position.y = float(y)

        out.pose.pose.orientation.z = math.sin(yaw / 2)
        out.pose.pose.orientation.w = math.cos(yaw / 2)

        out.twist.twist.linear.x = float(v)
        out.twist.twist.angular.z = float(omega)

        # ROS uses 6x6 pose and twist covariance matrices
        pose_cov = np.eye(6) * 1e6
        twist_cov = np.eye(6) * 1e6

        pose_indices = [0, 1, 5]
        twist_indices = [0, 5]

        pose_cov[np.ix_(pose_indices, pose_indices)] = \
            self.filter.P[np.ix_([0, 1, 2], [0, 1, 2])]

        twist_cov[np.ix_(twist_indices, twist_indices)] = \
            self.filter.P[np.ix_([3, 4], [3, 4])]

        out.pose.covariance = pose_cov.flatten().tolist()
        out.twist.covariance = twist_cov.flatten().tolist()

        self.odom_pub.publish(out)

        bias_msg = Float64()
        bias_msg.data = float(bias)
        self.bias_pub.publish(bias_msg)

        variance_msg = Float64()
        variance_msg.data = float(self.filter.P[5, 5])
        self.bias_variance_pub.publish(variance_msg)


def main(args=None):

    rclpy.init(args=args)
    node = EKFNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
