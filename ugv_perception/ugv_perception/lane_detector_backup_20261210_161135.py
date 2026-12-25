import cv2
import numpy as np

import rclpy
from rclpy.node import Node

from sensor_msgs.msg import Image
from std_msgs.msg import Float32, Bool

from cv_bridge import CvBridge


class LaneDetector(Node):

    def __init__(self):
        super().__init__('lane_detector')

        self.bridge = CvBridge()

        # Detection parameters
        self.declare_parameter('threshold', 80)
        self.declare_parameter('roi_top', 0.55)
        self.declare_parameter('min_peak', 15)

        self.threshold = self.get_parameter(
            'threshold'
        ).value

        self.roi_top = self.get_parameter(
            'roi_top'
        ).value

        self.min_peak = self.get_parameter(
            'min_peak'
        ).value

        # Camera subscriber
        self.subscription = self.create_subscription(
            Image,
            '/camera/image_raw',
            self.image_callback,
            10
        )

        # Publishers
        self.image_pub = self.create_publisher(
            Image,
            '/perception/lane/image',
            10
        )

        self.mask_pub = self.create_publisher(
            Image,
            '/perception/lane/mask',
            10
        )

        self.center_pub = self.create_publisher(
            Float32,
            '/perception/lane/center',
            10
        )

        self.error_pub = self.create_publisher(
            Float32,
            '/perception/lane/error',
            10
        )

        self.detected_pub = self.create_publisher(
            Bool,
            '/perception/lane/detected',
            10
        )

        self.get_logger().info(
            'Lane detector initialized.'
        )

    def image_callback(self, msg):

        try:
            rgb = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding='rgb8'
            )

            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            height, width = gray.shape

            # Region of interest
            roi_start = int(height * self.roi_top)
            roi = gray[roi_start:, :]

            # Preprocessing
            blurred = cv2.GaussianBlur(roi, (5, 5), 0)

            _, mask = cv2.threshold(
                blurred, self.threshold, 255,
                cv2.THRESH_BINARY_INV
            )

            kernel = np.ones((3, 3), np.uint8)
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_OPEN, kernel
            )

            roi_height = mask.shape[0]
            midpoint = width // 2

            # Find lane pixels
            nonzeroy, nonzerox = mask.nonzero()

            histogram = np.sum(
                mask[roi_height // 2:, :] > 0,
                axis=0
            )

            left_current = int(np.argmax(histogram[:midpoint]))
            right_current = midpoint + int(
                np.argmax(histogram[midpoint:])
            )

            # Sliding window parameters
            windows = 9
            margin = 55
            min_pixels = 15
            window_height = roi_height // windows

            left_indices = []
            right_indices = []

            for window in range(windows):

                y_low = roi_height - (window + 1) * window_height
                y_high = roi_height - window * window_height

                left_good = (
                    (nonzeroy >= y_low) &
                    (nonzeroy < y_high) &
                    (nonzerox >= left_current - margin) &
                    (nonzerox < left_current + margin)
                ).nonzero()[0]

                right_good = (
                    (nonzeroy >= y_low) &
                    (nonzeroy < y_high) &
                    (nonzerox >= right_current - margin) &
                    (nonzerox < right_current + margin)
                ).nonzero()[0]

                left_indices.append(left_good)
                right_indices.append(right_good)

                if len(left_good) > min_pixels:
                    left_current = int(
                        np.mean(nonzerox[left_good])
                    )

                if len(right_good) > min_pixels:
                    right_current = int(
                        np.mean(nonzerox[right_good])
                    )

            left_indices = np.concatenate(left_indices)
            right_indices = np.concatenate(right_indices)

            left_x = nonzerox[left_indices]
            left_y = nonzeroy[left_indices]

            right_x = nonzerox[right_indices]
            right_y = nonzeroy[right_indices]

            output = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            detected = (
                len(left_x) >= 80 and
                len(right_x) >= 80
            )

            if detected:

                # Fit quadratic lane boundaries
                left_fit = np.polyfit(left_y, left_x, 2)
                right_fit = np.polyfit(right_y, right_x, 2)

                plot_y = np.arange(roi_height)

                left_curve = np.polyval(left_fit, plot_y)
                right_curve = np.polyval(right_fit, plot_y)

                left_bottom = left_curve[-1]
                right_bottom = right_curve[-1]

                lane_width = right_bottom - left_bottom

                detected = (
                    100 < lane_width < width * 0.95
                )

                if detected:

                    lane_center = (
                        left_bottom + right_bottom
                    ) / 2.0

                    error = (
                        lane_center - midpoint
                    ) / midpoint

                    # Convert to image coordinates
                    left_points = np.column_stack((
                        left_curve,
                        plot_y + roi_start
                    )).astype(np.int32)

                    right_points = np.column_stack((
                        right_curve,
                        plot_y + roi_start
                    )).astype(np.int32)

                    # Fill lane area
                    polygon = np.vstack((
                        left_points,
                        right_points[::-1]
                    ))

                    overlay = output.copy()

                    cv2.fillPoly(
                        overlay, [polygon], (0, 180, 0)
                    )

                    output = cv2.addWeighted(
                        overlay, 0.25, output, 0.75, 0
                    )

                    # Draw boundaries
                    cv2.polylines(
                        output, [left_points],
                        False, (0, 255, 0), 3
                    )

                    cv2.polylines(
                        output, [right_points],
                        False, (0, 255, 0), 3
                    )

                    # Draw centerline
                    center_x = int(lane_center)

                    cv2.line(
                        output,
                        (center_x, roi_start),
                        (center_x, height - 1),
                        (0, 0, 255), 2
                    )

                    cv2.putText(
                        output,
                        f"Lane error: {error:.3f}",
                        (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (0, 255, 0), 2
                    )

                    self.center_pub.publish(
                        Float32(data=float(lane_center))
                    )

                    self.error_pub.publish(
                        Float32(data=float(error))
                    )

            # Publish detection status
            self.detected_pub.publish(
                Bool(data=bool(detected))
            )

            # Publish annotated camera image
            self.image_pub.publish(
                self.bridge.cv2_to_imgmsg(
                    cv2.cvtColor(
                        output, cv2.COLOR_BGR2RGB
                    ),
                    encoding='rgb8'
                )
            )

            # Publish binary mask
            self.mask_pub.publish(
                self.bridge.cv2_to_imgmsg(
                    mask, encoding='mono8'
                )
            )

        except Exception as error:
            self.get_logger().error(
                f'Lane detection error: {error}'
            )


def main(args=None):

    rclpy.init(args=args)

    node = LaneDetector()

    try:
        rclpy.spin(node)

    except KeyboardInterrupt:
        pass

    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
