#!/usr/bin/env python3

"""Task 2 ultrasonic obstacle perception.

Publishes measurements and detection status only.
This node never sends robot movement commands.
"""

import math
import time

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Range
from std_msgs.msg import Bool, Float32, String


class ObstacleDetector(Node):

    def __init__(self):
        super().__init__('obstacle_detector')

        # Parameters
        self.declare_parameter('detection_distance_m', 1.20)
        self.declare_parameter('side_clearance_m', 0.60)
        self.declare_parameter('confirmation_frames', 3)
        self.declare_parameter('sensor_timeout_s', 0.50)

        self.detection_distance = float(
            self.get_parameter('detection_distance_m').value
        )
        self.side_clearance = float(
            self.get_parameter('side_clearance_m').value
        )
        self.confirmation_frames = int(
            self.get_parameter('confirmation_frames').value
        )
        self.sensor_timeout = float(
            self.get_parameter('sensor_timeout_s').value
        )

        if (
            self.detection_distance <= 0
            or self.side_clearance <= 0
            or self.confirmation_frames < 1
            or self.sensor_timeout <= 0
        ):
            raise ValueError('Invalid obstacle detector parameters')

        # Sensor storage
        self.measurements = {
            'front': None,
            'left': None,
            'right': None,
        }

        self.last_received = {
            'front': None,
            'left': None,
            'right': None,
        }

        self.confirmation_counter = 0

        # Subscribers
        self.front_sub = self.create_subscription(
            Range,
            '/sonar/front',
            lambda msg: self.sensor_callback(msg, 'front'),
            10,
        )

        self.left_sub = self.create_subscription(
            Range,
            '/sonar/left',
            lambda msg: self.sensor_callback(msg, 'left'),
            10,
        )

        self.right_sub = self.create_subscription(
            Range,
            '/sonar/right',
            lambda msg: self.sensor_callback(msg, 'right'),
            10,
        )

        # Publishers
        self.detected_pub = self.create_publisher(
            Bool,
            '/perception/obstacle/detected',
            10,
        )

        self.distance_pub = self.create_publisher(
            Float32,
            '/perception/obstacle/distance',
            10,
        )

        self.left_clear_pub = self.create_publisher(
            Bool,
            '/perception/obstacle/left_clear',
            10,
        )

        self.right_clear_pub = self.create_publisher(
            Bool,
            '/perception/obstacle/right_clear',
            10,
        )

        self.status_pub = self.create_publisher(
            String,
            '/perception/obstacle/status',
            10,
        )

        # Publish at 10 Hz
        self.timer = self.create_timer(
            0.1,
            self.process_sensors,
        )

        self.get_logger().info(
            'Obstacle detector started | '
            f'threshold={self.detection_distance:.2f} m | '
            f'confirmation={self.confirmation_frames} frames'
        )

    def sensor_callback(self, msg, sensor_name):
        self.measurements[sensor_name] = msg
        self.last_received[sensor_name] = time.monotonic()

    def get_sensor_state(self, sensor_name):
        msg = self.measurements[sensor_name]
        last = self.last_received[sensor_name]

        if msg is None or last is None:
            return 'UNKNOWN', math.nan

        if time.monotonic() - last > self.sensor_timeout:
            return 'STALE', math.nan

        distance = float(msg.range)

        if math.isinf(distance) and distance > 0:
            return 'NO_ECHO', math.inf

        if not math.isfinite(distance):
            return 'INVALID', math.nan

        if distance < msg.min_range or distance > msg.max_range:
            return 'INVALID', math.nan

        return 'VALID', distance

    def side_is_clear(self, sensor_name, state, distance):
        if state == 'VALID':
            return distance >= self.side_clearance

        if state != 'NO_ECHO':
            return False

        # The state is NO_ECHO only for a fresh positive infinity reading.
        # Check the range limits before treating it as free space.
        msg = self.measurements[sensor_name]
        minimum = float(msg.min_range)
        maximum = float(msg.max_range)
        return (
            math.isfinite(minimum)
            and math.isfinite(maximum)
            and 0.0 <= minimum <= self.side_clearance <= maximum
        )

    def process_sensors(self):
        front_state, front_distance = self.get_sensor_state('front')
        left_state, left_distance = self.get_sensor_state('left')
        right_state, right_distance = self.get_sensor_state('right')

        # Confirm obstacle only from fresh, valid measurements.
        obstacle_candidate = (
            front_state == 'VALID'
            and front_distance <= self.detection_distance
        )

        if obstacle_candidate:
            self.confirmation_counter = min(
                self.confirmation_counter + 1,
                self.confirmation_frames,
            )
        else:
            self.confirmation_counter = 0

        obstacle_detected = (
            self.confirmation_counter >= self.confirmation_frames
        )

        # A fresh +Inf reading means no return within the sensor's usable
        # range. It supports local side clearance only if the sensor covers
        # the requested distance. Unknown, stale, invalid, and -Inf stay false.
        left_clear = self.side_is_clear('left', left_state, left_distance)
        right_clear = self.side_is_clear('right', right_state, right_distance)

        # Publish detection result
        detected_msg = Bool()
        detected_msg.data = obstacle_detected
        self.detected_pub.publish(detected_msg)

        # NaN means no trustworthy numeric distance.
        distance_msg = Float32()
        distance_msg.data = float(front_distance)
        self.distance_pub.publish(distance_msg)

        left_msg = Bool()
        left_msg.data = left_clear
        self.left_clear_pub.publish(left_msg)

        right_msg = Bool()
        right_msg.data = right_clear
        self.right_clear_pub.publish(right_msg)

        status_msg = String()

        status_msg.data = (
            f'front={front_state}, '
            f'distance={front_distance:.3f}, '
            f'left={left_state}, '
            f'right={right_state}, '
            f'left_clear={left_clear}, '
            f'right_clear={right_clear}, '
            f'detected={obstacle_detected}, '
            f'confirmation={self.confirmation_counter}'
        )

        self.status_pub.publish(status_msg)


def main(args=None):
    rclpy.init(args=args)

    node = ObstacleDetector()

    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
