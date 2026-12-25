import math
import time

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, Float32
from std_srvs.srv import SetBool


class Task1LaneFollower(Node):
    def __init__(self):
        super().__init__('task1_lane_follower')
        self.declare_parameter('speed_mps', 0.12)
        self.declare_parameter('steering_gain', 0.8)
        self.declare_parameter('distance_limit_m', 0.8)
        self.speed = float(self.get_parameter('speed_mps').value)
        self.gain = float(self.get_parameter('steering_gain').value)
        self.limit = float(self.get_parameter('distance_limit_m').value)

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.create_subscription(Bool, '/perception/lane/detected', self.got_detection, 10)
        self.create_subscription(Float32, '/perception/lane/error', self.got_error, 10)
        self.create_subscription(Odometry, '/odom', self.got_odometry, 10)
        self.create_service(SetBool, '/lane_autonomy/enable', self.on_enable)
        self.create_timer(0.1, self.update)

        self.enabled = False
        self.detected = False
        self.error = 0.0
        self.last_detection = 0.0
        self.last_error = 0.0
        self.last_odometry = 0.0
        self.position = None
        self.previous_position = None
        self.distance = 0.0
        self.last_log = 0.0
        self.get_logger().info('Task 1 controller READY but DISARMED.')

    def got_detection(self, msg):
        self.detected = bool(msg.data)
        self.last_detection = time.monotonic()

    def got_error(self, msg):
        if math.isfinite(msg.data):
            self.error = float(msg.data)
            self.last_error = time.monotonic()

    def got_odometry(self, msg):
        now = time.monotonic()
        point = msg.pose.pose.position
        position = (float(point.x), float(point.y))
        if self.enabled and self.previous_position is not None:
            delta = math.dist(position, self.previous_position)
            if delta > 0.35:  # teleport/reset guard
                self.disarm('Odometry jump detected')
            else:
                self.distance += delta
        self.position = position
        self.previous_position = position
        self.last_odometry = now

    def fresh(self):
        now = time.monotonic()
        return (
            self.detected
            and now - self.last_detection < 0.45
            and now - self.last_error < 0.45
            and now - self.last_odometry < 0.7
            and abs(self.error) < 0.7
            and self.position is not None
        )

    def on_enable(self, request, response):
        if not request.data:
            self.disarm('Stopped by operator')
            response.success = True
            response.message = 'Stopped'
            return response
        if self.enabled:
            response.success = True
            response.message = 'Already running'
            return response
        if not self.fresh():
            self.publish_stop()
            response.success = False
            response.message = 'Cannot start: lane/error/odometry missing, stale, or invalid'
            return response
        self.distance = 0.0
        self.previous_position = self.position
        self.enabled = True
        self.get_logger().info(f'ARMED: speed={self.speed:.2f} m/s, limit={self.limit:.2f} m')
        response.success = True
        response.message = 'Autonomous lane following started'
        return response

    def publish_stop(self):
        self.cmd_pub.publish(Twist())

    def disarm(self, reason):
        if self.enabled:
            self.get_logger().warn(f'STOP: {reason}; travelled={self.distance:.2f} m')
        self.enabled = False
        self.publish_stop()

    def update(self):
        if not self.enabled:
            self.publish_stop()
            return
        if not self.fresh():
            self.disarm('Lane signal lost or odometry stale')
            return
        if self.distance >= self.limit:
            self.disarm('Distance test completed')
            return

        command = Twist()
        command.linear.x = max(0.04, self.speed * (1.0 - min(abs(self.error), 0.6)))
        command.angular.z = max(-0.5, min(0.5, -self.gain * self.error))
        self.cmd_pub.publish(command)

        now = time.monotonic()
        if now - self.last_log > 2.0:
            self.last_log = now
            self.get_logger().info(
                f'distance={self.distance:.2f}/{self.limit:.2f} m | '
                f'error={self.error:+.3f} | '
                f'v={command.linear.x:.2f} | w={command.angular.z:+.2f}'
            )


def main(args=None):
    rclpy.init(args=args)
    node = Task1LaneFollower()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            if rclpy.ok():
                for _ in range(3):
                    node.publish_stop()
                    time.sleep(0.05)
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
