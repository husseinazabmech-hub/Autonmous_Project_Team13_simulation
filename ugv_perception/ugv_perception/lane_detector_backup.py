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
            # Convert ROS image to OpenCV RGB
            rgb = self.bridge.imgmsg_to_cv2(
                msg,
                desired_encoding='rgb8'
            )

            # Convert RGB to grayscale
            gray = cv2.cvtColor(
                rgb,
                cv2.COLOR_RGB2GRAY
            )

            height, width = gray.shape

            # Region of interest
            roi_start = int(height * self.roi_top)

            roi = gray[roi_start:, :]

            # Gaussian smoothing
            blurred = cv2.GaussianBlur(
                roi,
                (5, 5),
                0
            )

            # Detect dark tape
            _, mask = cv2.threshold(
                blurred,
                self.threshold,
                255,
                cv2.THRESH_BINARY_INV
            )

            # Remove small noise
            kernel = np.ones((3, 3), np.uint8)

            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_OPEN,
                kernel
            )

            # Histogram of detected pixels
            histogram = np.sum(
                mask[mask.shape[0] // 2:, :] > 0,
                axis=0
            )

            # Smooth histogram
            histogram = cv2.GaussianBlur(
                histogram.astype(np.float32).reshape(1, -1),
                (1,  nine := 9),
                0
            ).flatten()

            midpoint = width // 2

            left_histogram = histogram[:midpoint]
            right_histogram = histogram[midpoint:]

            left_x = int(np.argmax(left_histogram))
            right_x = (
                midpoint + int(np.argmax(right_histogram))
            )

            left_strength = left_histogram[left_x]
            right_strength = right_histogram[right_x - midpoint]
            self.get_logger().info(
                f"Left: x={left_x}, strength={left_strength:.1f} | "
                f"Right: x={right_x}, strength={right_strength:.1f} | "
                f"Gap: {right_x - left_x}"
            )
            detected = (
                left_strength >= self.min_peak
                and right_strength >= self.min_peak
                and right_x - left_x > 20
            )

            # Visualization
            output = cv2.cvtColor(
                rgb,
                cv2.COLOR_RGB2BGR
            )

            cv2.rectangle(
                output,
                (0, roi_start),
                (width - 1, height - 1),
                (255, 255, 0),
                2
            )

            if detected:

                lane_center = (left_x + right_x) / 2.0

                # Normalized lateral error
                error = (
                    lane_center - midpoint
                ) / midpoint

                # Draw detected boundaries
                cv2.line(
                    output,
                    (left_x, roi_start),
                    (left_x, height - 1),
                    (0, 255, 0),
                    2
                )

                cv2.line(
                    output,
                    (right_x, roi_start),
                    (right_x, height - 1),
                    (0, 255, 0),
                    2
                )

                cv2.line(
                    output,
                    (int(lane_center), roi_start),
                    (int(lane_center), height - 1),
                    (0, 0, 255),
                    2
                )

                cv2.putText(
                    output,
                    f'Lane center: {lane_center:.1f}',
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

                self.center_pub.publish(
                    Float32(data=float(lane_center))
                )

                self.error_pub.publish(
                    Float32(data=float(error))
                )

            self.detected_pub.publish(
                Bool(data=bool(detected))
            )

            # Publish processed images
            annotated = cv2.cvtColor(
                output,
                cv2.COLOR_BGR2RGB
            )

            self.image_pub.publish(
                self.bridge.cv2_to_imgmsg(
                    annotated,
                    encoding='rgb8'
                )
            )

            self.mask_pub.publish(
                self.bridge.cv2_to_imgmsg(
                    mask,
                    encoding='mono8'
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
