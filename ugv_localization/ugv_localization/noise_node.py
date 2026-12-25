import copy
import math

import numpy as np
import rclpy

from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Imu


class SensorNoiseNode(Node):

    def __init__(self):

        super().__init__('sensor_noise')

        self.declare_parameter('seed', 443)
        self.declare_parameter('wheel_linear_std', 0.02)
        self.declare_parameter('wheel_angular_std', 0.06)
        self.declare_parameter('gyro_std', 0.015)
        self.declare_parameter('gyro_bias', 0.03)

        # Optional systematic odometry errors
        self.declare_parameter('wheel_linear_scale', 1.0)
        self.declare_parameter('wheel_angular_scale', 1.0)

        seed = self.get_parameter('seed').value

        self.wheel_rng = np.random.default_rng(seed)
        self.imu_rng = np.random.default_rng(seed + 1)

        self.pose = None
        self.last_stamp = None
        self.P = np.zeros((3, 3))

        self.odom_pub = self.create_publisher(
            Odometry, '/odom/noisy', 10
        )

        self.imu_pub = self.create_publisher(
            Imu, '/imu/noisy', 10
        )

        self.create_subscription(
            Odometry, '/odom',
            self.on_odom,
            qos_profile_sensor_data
        )

        self.create_subscription(
            Imu, '/imu/data',
            self.on_imu,
            qos_profile_sensor_data
        )

        self.get_logger().info(
            'Sensor noise simulation active'
        )

    def param(self, name):
        return float(self.get_parameter(name).value)

    def on_odom(self, msg):

        out = copy.deepcopy(msg)

        stamp = (
            msg.header.stamp.sec * 10**9
            + msg.header.stamp.nanosec
        )

        v_std = self.param('wheel_linear_std')
        w_std = self.param('wheel_angular_std')

        v = (
            msg.twist.twist.linear.x
            * self.param('wheel_linear_scale')
            + self.wheel_rng.normal(0.0, v_std)
        )

        w = (
            msg.twist.twist.angular.z
            * self.param('wheel_angular_scale')
            + self.wheel_rng.normal(0.0, w_std)
        )

        if self.pose is None or stamp < self.last_stamp:

            p = msg.pose.pose.position
            q = msg.pose.pose.orientation

            yaw = math.atan2(
                2 * (q.w * q.z + q.x * q.y),
                1 - 2 * (q.y * q.y + q.z * q.z)
            )

            self.pose = np.array([p.x, p.y, yaw])
            self.last_stamp = stamp
            self.P = np.zeros((3, 3))

        dt = (stamp - self.last_stamp) * 1e-9

        if dt > 0.5:

            self.get_logger().warning(
                'Odometry time gap; restart noise node'
            )

            return

        if dt > 0:

            x, y, yaw = self.pose

            mid = yaw + 0.5 * w * dt
            c = math.cos(mid)
            s = math.sin(mid)

            self.pose = np.array([
                x + v * c * dt,
                y + v * s * dt,
                math.atan2(
                    math.sin(yaw + w * dt),
                    math.cos(yaw + w * dt)
                )
            ])

            F = np.eye(3)

            F[0, 2] = -v * s * dt
            F[1, 2] = v * c * dt

            G = np.array([
                [c * dt, -0.5 * v * s * dt**2],
                [s * dt,  0.5 * v * c * dt**2],
                [0.0, dt]
            ])

            R = np.diag([v_std**2, w_std**2])

            self.P = F @ self.P @ F.T + G @ R @ G.T

        self.last_stamp = stamp

        x, y, yaw = self.pose

        out.pose.pose.position.x = float(x)
        out.pose.pose.position.y = float(y)

        out.pose.pose.orientation.x = 0.0
        out.pose.pose.orientation.y = 0.0
        out.pose.pose.orientation.z = math.sin(yaw / 2)
        out.pose.pose.orientation.w = math.cos(yaw / 2)

        out.twist.twist.linear.x = float(v)
        out.twist.twist.angular.z = float(w)

        pose_cov = np.eye(6) * 1e6
        pose_cov[np.ix_([0, 1, 5], [0, 1, 5])] = self.P

        twist_cov = np.eye(6) * 1e6
        twist_cov[0, 0] = v_std**2
        twist_cov[5, 5] = w_std**2

        out.pose.covariance = pose_cov.flatten().tolist()
        out.twist.covariance = twist_cov.flatten().tolist()

        self.odom_pub.publish(out)

    def on_imu(self, msg):

        out = copy.deepcopy(msg)

        std = self.param('gyro_std')
        bias = self.param('gyro_bias')

        out.angular_velocity.z += (
            bias + self.imu_rng.normal(0.0, std)
        )

        covariance = list(out.angular_velocity_covariance)

        if covariance[0] >= 0:
            covariance[8] = std**2
            out.angular_velocity_covariance = covariance

        self.imu_pub.publish(out)


def main(args=None):

    rclpy.init(args=args)
    node = SensorNoiseNode()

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
