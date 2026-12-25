
import math
import threading

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image, Range, Imu
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist

from cv_bridge import CvBridge


class UGVROSNode(Node):

    def __init__(self):
        super().__init__('ugv_dashboard_node')

        self.bridge = CvBridge()
        self.lock = threading.Lock()

        # Latest sensor data
        self.rgb_image = None
        self.depth_image = None

        self.front_range = None
        self.left_range = None
        self.right_range = None

        self.position = (0.0, 0.0)
        self.yaw = 0.0

        self.linear_velocity = 0.0
        self.angular_velocity = 0.0

        self.acceleration = (0.0, 0.0, 0.0)
        self.angular_rate = (0.0, 0.0, 0.0)

        # Movement publisher
        self.cmd_pub = self.create_publisher(
            Twist,
            '/cmd_vel',
            10
        )

        # Camera subscribers
        self.create_subscription(
            Image,
            '/camera/image_raw',
            self.rgb_callback,
            10
        )

        self.create_subscription(
            Image,
            '/camera/depth/image_raw',
            self.depth_callback,
            10
        )

        # Ultrasonic subscribers
        self.create_subscription(
            Range,
            '/sonar/front',
            self.front_callback,
            10
        )

        self.create_subscription(
            Range,
            '/sonar/left',
            self.left_callback,
            10
        )

        self.create_subscription(
            Range,
            '/sonar/right',
            self.right_callback,
            10
        )

        # Odometry subscriber
        self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10
        )

        # IMU subscriber
        self.create_subscription(
            Imu,
            '/imu/data',
            self.imu_callback,
            10
        )

        self.get_logger().info('UGV Dashboard ROS node started.')

    def rgb_callback(self, msg):
        try:
            image = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8'
            )
            with self.lock:
                self.rgb_image = image
        except Exception as error:
            self.get_logger().error(f'RGB conversion: {error}')

    def depth_callback(self, msg):
        try:
            image = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='passthrough'
            )
            with self.lock:
                self.depth_image = image
        except Exception as error:
            self.get_logger().error(f'Depth conversion: {error}')

    def front_callback(self, msg):
        with self.lock:
            self.front_range = msg.range

    def left_callback(self, msg):
        with self.lock:
            self.left_range = msg.range

    def right_callback(self, msg):
        with self.lock:
            self.right_range = msg.range

    def odom_callback(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation

        sin_yaw = 2.0 * (q.w * q.z + q.x * q.y)
        cos_yaw = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)

        yaw = math.atan2(sin_yaw, cos_yaw)

        with self.lock:
            self.position = (p.x, p.y)
            self.yaw = math.degrees(yaw)

            self.linear_velocity = msg.twist.twist.linear.x
            self.angular_velocity = msg.twist.twist.angular.z

    def imu_callback(self, msg):
        a = msg.linear_acceleration
        w = msg.angular_velocity

        with self.lock:
            self.acceleration = (a.x, a.y, a.z)
            self.angular_rate = (w.x, w.y, w.z)

    def move(self, linear, angular):
        msg = Twist()
        msg.linear.x = float(linear)
        msg.angular.z = float(angular)
        self.cmd_pub.publish(msg)

    def stop(self):
        self.move(0.0, 0.0)

