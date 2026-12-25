#!/usr/bin/env python3

"""Task 2 camera-based lane marking detector.

Detects black tape markings in the lower camera image.

This node publishes perception information only.
It does not control the robot.
"""

import math
from collections import deque

import cv2
import numpy as np

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32, Int32, String
from nav_msgs.msg import Odometry
from cv_bridge import CvBridge


class LaneDetectorV2(Node):

    def __init__(self):
        super().__init__('lane_detector_v2')

        self.declare_parameter('threshold', 80)
        self.declare_parameter('scanline_fraction', 0.72)
        self.declare_parameter('scan_band_height', 16)
        self.declare_parameter('min_line_separation_px', 35)
        self.declare_parameter('min_peak_strength', 5.0)

        self.threshold = int(
            self.get_parameter('threshold').value
        )
        self.scanline_fraction = float(
            self.get_parameter('scanline_fraction').value
        )
        self.scan_band_height = int(
            self.get_parameter('scan_band_height').value
        )
        self.min_separation = int(
            self.get_parameter('min_line_separation_px').value
        )
        self.min_peak_strength = float(
            self.get_parameter('min_peak_strength').value
        )

        if not 0.0 < self.scanline_fraction < 1.0:
            raise ValueError('scanline_fraction must be between 0 and 1')

        if self.scan_band_height < 1 or self.min_separation < 1:
            raise ValueError('Invalid scan band or separation')

        self.bridge = CvBridge()

        # Robot starts in the right lane.
        # Positive lateral movement means moving left.
        self.start_x = None
        self.start_y = None
        self.start_yaw = None
        self.lateral_displacement = None

        self.lane_width_m = 0.419
        self.lane_center_tolerance_m = 0.12

        self.target_lane = 'right'

        self.adjacent_history = deque(maxlen=5)
        self.last_adjacent_option = 'unknown'

        self.adjacent_pub = self.create_publisher(
            String,
            '/perception/lane_v2/adjacent_lane',
            10
        )

        self.odom_sub = self.create_subscription(
            Odometry,
            '/odom',
            self.odom_callback,
            10,
        )

        self.target_sub = self.create_subscription(
            String,
            '/control/target_lane',
            self.target_callback,
            10,
        )

        self.lane_id_pub = self.create_publisher(
            String,
            '/perception/lane_v2/current_lane',
            10,
        )

        self.target_lane_pub = self.create_publisher(
            String,
            '/perception/lane_v2/target_lane',
            10,
        )

        self.target_error_pub = self.create_publisher(
            Float32,
            '/perception/lane_v2/target_error',
            10,
        )

        self.lateral_pub = self.create_publisher(
            Float32,
            '/perception/lane_v2/lateral_displacement',
            10,
        )

        self.image_sub = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10,
        )

        self.count_pub = self.create_publisher(
            Int32,
            '/perception/lane_v2/line_count',
            10,
        )

        self.visible_center_pub = self.create_publisher(
            Float32,
            '/perception/lane_v2/visible_center',
            10,
        )

        self.left_center_pub = self.create_publisher(
            Float32,
            '/perception/lane_v2/left_center',
            10,
        )

        self.right_center_pub = self.create_publisher(
            Float32,
            '/perception/lane_v2/right_center',
            10,
        )

        self.three_lines_pub = self.create_publisher(
            Bool,
            '/perception/lane_v2/three_lines_detected',
            10,
        )

        self.image_pub = self.create_publisher(
            Image,
            '/perception/lane_v2/image',
            10,
        )

        self.get_logger().info(
            'Task 2 lane detector started — camera-based detection'
        )

    def target_callback(self, msg):
        requested = msg.data.strip().lower()

        if requested not in ('left', 'right'):
            self.get_logger().warn(
                f'Invalid target lane: {requested}'
            )
            return

        self.target_lane = requested

        self.get_logger().info(
            f'Target lane requested: {requested}'
        )

    @staticmethod
    def quaternion_yaw(q):
        return math.atan2(
            2.0 * (q.w * q.z + q.x * q.y),
            1.0 - 2.0 * (q.y * q.y + q.z * q.z),
        )

    def odom_callback(self, msg):
        pose = msg.pose.pose

        x = pose.position.x
        y = pose.position.y

        if not (
            math.isfinite(x)
            and math.isfinite(y)
        ):
            return

        if self.start_x is None:
            self.start_x = x
            self.start_y = y
            self.start_yaw = self.quaternion_yaw(
                pose.orientation
            )

        dx = x - self.start_x
        dy = y - self.start_y

        # Lateral displacement in the initial robot frame.
        self.lateral_displacement = (
            -math.sin(self.start_yaw) * dx
            + math.cos(self.start_yaw) * dy
        )

    def current_lane(self):
        displacement = self.lateral_displacement

        if displacement is None:
            return 'unknown'

        if abs(displacement) <= self.lane_center_tolerance_m:
            return 'right'

        if abs(
            displacement - self.lane_width_m
        ) <= self.lane_center_tolerance_m:
            return 'left'

        return 'transition'

    @staticmethod
    def publish_float(publisher, value):
        msg = Float32()
        msg.data = float(value)
        publisher.publish(msg)

    def find_markings(self, gray, scan_y):
        height, width = gray.shape

        half_band = max(1, self.scan_band_height // 2)

        y0 = max(0, scan_y - half_band)
        y1 = min(height, scan_y + half_band)

        band = gray[y0:y1, :]

        # Black tape should be darker than the beige road.
        binary = (band < self.threshold).astype(np.uint8)

        # Count dark pixels in each image column.
        histogram = binary.sum(axis=0).astype(np.float32)

        # Smooth the histogram to reduce pixel-level noise.
        histogram = cv2.GaussianBlur(
            histogram.reshape(1, -1),
            (1, 1),
            0,
        ).flatten()

        kernel_size = 9
        kernel = np.ones(kernel_size, dtype=np.float32)
        kernel /= kernel_size

        histogram = np.convolve(
            histogram,
            kernel,
            mode='same',
        )

        # Candidate local maxima.
        candidates = []

        for x in range(1, width - 1):
            if (
                histogram[x] >= self.min_peak_strength
                and histogram[x] >= histogram[x - 1]
                and histogram[x] > histogram[x + 1]
            ):
                candidates.append(
                    (float(histogram[x]), int(x))
                )

        # Prefer strongest peaks, suppressing nearby duplicates.
        candidates.sort(reverse=True)

        selected = []

        for strength, x in candidates:
            if all(
                abs(x - previous) >= self.min_separation
                for previous in selected
            ):
                selected.append(x)

            if len(selected) == 3:
                break

        selected.sort()

        return selected

    def detect_adjacent_lane(self, gray):

        height, width = gray.shape
        votes = []

        # Search at several image depths.
        for fraction in (
            0.540, 0.545, 0.550, 0.555,
            0.560, 0.565, 0.570
        ):

            row = int(height * fraction)

            band = gray[
                max(0, row - 2):min(height, row + 3),
                :
            ]

            dark = np.mean(
                band < self.threshold,
                axis=0
            ) >= 0.25

            pixels = np.flatnonzero(dark)

            if len(pixels) == 0:
                continue

            groups = np.split(
                pixels,
                np.where(np.diff(pixels) > 5)[0] + 1
            )

            markings = [
                float(np.mean(group))
                for group in groups
                if len(group) > 0
                and 1 <= group[-1] - group[0] + 1 <= 24
                and group[0] > 3
                and group[-1] < width - 4
            ]

            if len(markings) < 3:
                continue

            best = None

            for i in range(len(markings) - 2):

                a, b, c = markings[i:i + 3]

                gap1 = b - a
                gap2 = c - b

                if min(gap1, gap2) < 15:
                    continue

                ratio = max(gap1, gap2) / min(gap1, gap2)

                if ratio > 1.35:
                    continue

                left_center = (a + b) / 2.0
                right_center = (b + c) / 2.0

                image_center = width / 2.0

                left_error = abs(left_center - image_center)
                right_error = abs(right_center - image_center)

                nearest = min(left_error, right_error)

                if nearest > 0.45 * min(gap1, gap2):
                    continue

                option = (
                    'right'
                    if left_error < right_error
                    else 'left'
                )

                if best is None or nearest < best[0]:
                    best = (nearest, option)

            if best is not None:
                votes.append(best[1])

        # Require agreement across multiple image scanlines.
        result = 'unknown'

        if votes.count('left') >= 2 and votes.count('right') == 0:
            result = 'left'

        elif votes.count('right') >= 2 and votes.count('left') == 0:
            result = 'right'

        self.adjacent_history.append(result)

        # Require repeated confirmation across camera frames.
        confirmed = 'unknown'

        if self.adjacent_history.count('left') >= 3                 and self.adjacent_history.count('right') == 0:
            confirmed = 'left'

        elif self.adjacent_history.count('right') >= 3                 and self.adjacent_history.count('left') == 0:
            confirmed = 'right'

        message = String()
        message.data = confirmed

        self.adjacent_pub.publish(message)

        if confirmed != self.last_adjacent_option:

            self.get_logger().info(
                f'Camera adjacent lane: {confirmed}'
            )

            self.last_adjacent_option = confirmed

    def image_callback(self, msg):

        try:
            image = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='bgr8',
            )

        except Exception as exc:
            self.get_logger().error(
                f'Camera conversion failed: {exc}'
            )
            return

        height, width = image.shape[:2]

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY,
        )

        scan_y = int(
            height * self.scanline_fraction
        )

        lines = self.find_markings(
            gray,
            scan_y,
        )

        self.detect_adjacent_lane(gray)

        visible_center = math.nan
        left_center = math.nan
        right_center = math.nan

        # Two visible markings define one observed corridor.
        if len(lines) >= 2:
            visible_center = (
                lines[0] + lines[1]
            ) / 2.0

        # Three visible markings define two lane corridors.
        if len(lines) == 3:
            left_center = (
                lines[0] + lines[1]
            ) / 2.0

            right_center = (
                lines[1] + lines[2]
            ) / 2.0

        # Identify the robot's lane from odometry.
        current = self.current_lane()

        current_msg = String()
        current_msg.data = current
        self.lane_id_pub.publish(current_msg)

        target_msg = String()
        target_msg.data = self.target_lane
        self.target_lane_pub.publish(target_msg)

        self.publish_float(
            self.lateral_pub,
            self.lateral_displacement
            if self.lateral_displacement is not None
            else math.nan,
        )

        # Target lane error is available only when the
        # relevant markings can be identified.
        target_center = math.nan

        if len(lines) == 3:
            if self.target_lane == 'left':
                target_center = left_center
            else:
                target_center = right_center

        elif len(lines) == 2:
            # With only two visible lines, accept the
            # observed corridor only when the robot is
            # near the center of its requested lane.
            #
            # This is a conservative prototype rule,
            # not full lane-boundary association.
            if (
                current == self.target_lane
                and math.isfinite(visible_center)
                and abs(visible_center - width / 2.0)
                    < width * 0.25
            ):
                target_center = visible_center

        if math.isfinite(target_center):
            target_error = (
                target_center - width / 2.0
            ) / (width / 2.0)
        else:
            target_error = math.nan

        self.publish_float(
            self.target_error_pub,
            target_error,
        )

        # Publish measurements.
        count_msg = Int32()
        count_msg.data = len(lines)
        self.count_pub.publish(count_msg)

        self.publish_float(
            self.visible_center_pub,
            visible_center,
        )

        self.publish_float(
            self.left_center_pub,
            left_center,
        )

        self.publish_float(
            self.right_center_pub,
            right_center,
        )

        detected_msg = Bool()
        detected_msg.data = len(lines) == 3
        self.three_lines_pub.publish(detected_msg)

        # Diagnostic visualization.
        annotated = image.copy()

        cv2.line(
            annotated,
            (0, scan_y),
            (width - 1, scan_y),
            (255, 255, 0),
            1,
        )

        for index, x in enumerate(lines):

            cv2.circle(
                annotated,
                (int(x), scan_y),
                7,
                (0, 0, 255),
                -1,
            )

            cv2.putText(
                annotated,
                f'L{index + 1}',
                (int(x) - 15, scan_y - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                2,
            )

        if math.isfinite(visible_center):
            cv2.circle(
                annotated,
                (int(visible_center), scan_y),
                6,
                (0, 255, 0),
                -1,
            )

        if math.isfinite(left_center):
            cv2.circle(
                annotated,
                (int(left_center), scan_y),
                6,
                (255, 0, 0),
                -1,
            )

        if math.isfinite(right_center):
            cv2.circle(
                annotated,
                (int(right_center), scan_y),
                6,
                (255, 0, 0),
                -1,
            )

        cv2.putText(
            annotated,
            f'Visible markings: {len(lines)}',
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
        )

        cv2.putText(
            annotated,
            'TASK 2 - LANE PERCEPTION',
            (15, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )

        annotated_msg = self.bridge.cv2_to_imgmsg(
            annotated,
            encoding='bgr8',
        )
        annotated_msg.header = msg.header

        self.image_pub.publish(
            annotated_msg
        )


def main(args=None):

    rclpy.init(args=args)

    node = LaneDetectorV2()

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
