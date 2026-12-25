import math

import numpy as np
import rclpy

from rclpy.node import Node
from geometry_msgs.msg import Twist


class MotionNoiseNode(Node):

    def __init__(self):

        super().__init__('motion_noise')

        self.declare_parameter('seed', 1443)
        self.declare_parameter('wheel_gain_std', 0.02)
        self.declare_parameter('wheel_separation', 0.1863)
        self.declare_parameter('correlation_time', 0.20)

        seed = self.get_parameter('seed').value

        self.rng = np.random.default_rng(seed)
        self.errors = np.zeros(2)

        self.last_noise_time = None
        self.last_command_time = None
        self.watchdog_stopped = True

        self.publisher = self.create_publisher(
            Twist, '/cmd_vel', 10
        )

        self.subscription = self.create_subscription(
            Twist,
            '/cmd_vel/nominal',
            self.on_command,
            10
        )

        self.create_timer(0.1, self.watchdog)

        self.get_logger().info(
            'Motion disturbance simulation active'
        )

    def on_command(self, msg):

        now = self.get_clock().now().nanoseconds * 1e-9

        self.last_command_time = now
        self.watchdog_stopped = False

        v = float(msg.linear.x)
        w = float(msg.angular.z)

        out = Twist()

        # Never introduce motion when stopping.
        if (
            not math.isfinite(v)
            or not math.isfinite(w)
            or (abs(v) < 1e-9 and abs(w) < 1e-9)
        ):
            self.errors[:] = 0.0
            self.last_noise_time = None
            self.publisher.publish(out)
            return

        L = float(
            self.get_parameter('wheel_separation').value
        )

        sigma = float(
            self.get_parameter('wheel_gain_std').value
        )

        tau = float(
            self.get_parameter('correlation_time').value
        )

        # Convert body velocities to wheel velocities.
        left = v - L * w / 2.0
        right = v + L * w / 2.0

        # Generate temporally correlated Gaussian noise.
        if (
            self.last_noise_time is None
            or now < self.last_noise_time
        ):
            self.errors = self.rng.normal(0.0, sigma, 2)

        else:
            dt = now - self.last_noise_time
            alpha = math.exp(-dt / tau)

            self.errors = (
                alpha * self.errors
                + math.sqrt(max(0.0, 1.0 - alpha**2))
                * self.rng.normal(0.0, sigma, 2)
            )

        self.errors = np.clip(
            self.errors, -3.0 * sigma, 3.0 * sigma
        )

        self.last_noise_time = now

        # Independent disturbances for both wheels.
        left_noisy = left * (1.0 + self.errors[0])
        right_noisy = right * (1.0 + self.errors[1])

        # Convert disturbed wheel velocities back
        # to body linear and angular velocities.
        out.linear.x = (right_noisy + left_noisy) / 2.0
        out.angular.z = (right_noisy - left_noisy) / L

        self.publisher.publish(out)

    def watchdog(self):

        if self.last_command_time is None:
            return

        now = self.get_clock().now().nanoseconds * 1e-9
        dt = now - self.last_command_time

        if (dt > 0.5 or dt < 0.0) and not self.watchdog_stopped:

            self.publisher.publish(Twist())

            self.errors[:] = 0.0
            self.last_noise_time = None
            self.watchdog_stopped = True


def main(args=None):

    rclpy.init(args=args)
    node = MotionNoiseNode()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        if rclpy.ok():
            node.publisher.publish(Twist())

        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
