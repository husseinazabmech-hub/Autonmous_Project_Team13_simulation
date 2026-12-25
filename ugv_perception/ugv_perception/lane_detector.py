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

        # Temporal lane tracking
        self.required_valid_frames = 1
        self.max_missed_frames = 5

        self.valid_streak = 0
        self.missed_frames = 0

        self.smoothed_left_curve = None
        self.smoothed_right_curve = None
        self.smoothed_center = None
        self.last_error = None

        # Rows where BOTH lane markings were observed in the ROI.
        self.visible_y_min = 0
        self.visible_y_max = 0
        self.curve_alpha = 0.35
        self.center_alpha = 0.25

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

            # Temporary mask diagnostics
            if not hasattr(self, "_mask_debug_done"):
                self._mask_debug_done = True

                self.get_logger().info(
                    f"IMAGE: {width}x{height} | "
                    f"ROI start: {roi_start} | "
                    f"ROI height: {roi_height}"
                )

                self.get_logger().info(
                    f"MASK: nonzero pixels={len(nonzerox)} | "
                    f"Y range={nonzeroy.min() if len(nonzeroy) else 'none'}"
                    f"-{nonzeroy.max() if len(nonzeroy) else 'none'}"
                )

                for i in range(8):
                    y1 = i * roi_height // 8
                    y2 = (i + 1) * roi_height // 8
                    count = np.count_nonzero(mask[y1:y2, :])

                    self.get_logger().info(
                        f"ROI band {i+1}: rows {y1}-{y2}, "
                        f"white pixels={count}"
                    )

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

            self.get_logger().info(
                f"Base L/R: {left_current}/{right_current} | "
                f"Selected pixels L/R: "
                f"{len(left_x)}/{len(right_x)} | "
                f"Left X range: "
                f"{left_x.min() if len(left_x) else 'None'}-"
                f"{left_x.max() if len(left_x) else 'None'} | "
                f"Right X range: "
                f"{right_x.min() if len(right_x) else 'None'}-"
                f"{right_x.max() if len(right_x) else 'None'}"
            )

            output = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            # Check whether enough lane pixels were found
            raw_detected = (
                len(left_x) >= 80 and
                len(right_x) >= 80
            )

            candidate_left = None
            candidate_right = None
            candidate_center = None

            lane_width = float('nan')

            # Fit lane curves
            if raw_detected:
                try:
                    left_fit = np.polyfit(left_y, left_x, 2)
                    right_fit = np.polyfit(right_y, right_x, 2)

                    self.get_logger().info(
                        f"Polynomial L={left_fit} | R={right_fit} | "
                        f"Y range L={left_y.min()}-{left_y.max()} | "
                        f"Y range R={right_y.min()}-{right_y.max()}"
                    )

                    plot_y = np.arange(roi_height)

                    candidate_left = np.polyval(left_fit, plot_y)
                    candidate_right = np.polyval(right_fit, plot_y)

                    # Never estimate the lane width at unobserved ROI rows.
                    visible_y_min = max(int(left_y.min()), int(right_y.min()))
                    visible_y_max = min(int(left_y.max()), int(right_y.max()))
                    left_bottom = candidate_left[visible_y_max]
                    right_bottom = candidate_right[visible_y_max]

                    lane_width = right_bottom - left_bottom

                    self.get_logger().info(
                        f"Bottom L={left_bottom:.1f}, "
                        f"R={right_bottom:.1f}, "
                        f"Width={lane_width:.1f} | "
                        f"Left range=[{candidate_left.min():.1f}, "
                        f"{candidate_left.max():.1f}] | "
                        f"Right range=[{candidate_right.min():.1f}, "
                        f"{candidate_right.max():.1f}]"
                    )

                    # Validate only the region where both lines exist.
                    left_visible = candidate_left[visible_y_min:visible_y_max + 1]
                    right_visible = candidate_right[visible_y_min:visible_y_max + 1]
                    raw_detected = (
                        visible_y_max - visible_y_min >= 25 and
                        np.all(np.isfinite(left_visible)) and
                        np.all(np.isfinite(right_visible)) and
                        100 < lane_width < width * 0.95 and
                        np.all(left_visible >= -width * 0.05) and
                        np.all(right_visible <= width * 1.05) and
                        np.all(right_visible - left_visible > 25)
                    )

                    if raw_detected:
                        self.visible_y_min = visible_y_min
                        self.visible_y_max = visible_y_max
                        candidate_center = (
                            left_bottom + right_bottom
                        ) / 2.0

                except (ValueError, np.linalg.LinAlgError):
                    raw_detected = False

            self.get_logger().info(
                f"Pixels L/R: {len(left_x)}/{len(right_x)} | "
                f"Lane width: {lane_width:.1f} | "
                f"Raw detection: {raw_detected}"
            )

            # Temporal confirmation
            if raw_detected:
                self.valid_streak += 1
                self.missed_frames = 0

                if self.valid_streak >= self.required_valid_frames:

                    if self.smoothed_left_curve is None:
                        self.smoothed_left_curve = candidate_left.copy()
                        self.smoothed_right_curve = candidate_right.copy()
                        self.smoothed_center = float(candidate_center)

                    else:
                        a = self.curve_alpha

                        self.smoothed_left_curve = (
                            a * candidate_left +
                            (1.0 - a) * self.smoothed_left_curve
                        )

                        self.smoothed_right_curve = (
                            a * candidate_right +
                            (1.0 - a) * self.smoothed_right_curve
                        )

                        self.smoothed_center = (
                            self.center_alpha * candidate_center +
                            (1.0 - self.center_alpha) * self.smoothed_center
                        )

                    self.last_error = (
                        self.smoothed_center - midpoint
                    ) / midpoint

                    detected = True

                else:
                    detected = False

            else:
                self.valid_streak = 0
                self.missed_frames += 1
                detected = False

                # Discard stale tracking after the grace period
                if self.missed_frames > self.max_missed_frames:
                    self.smoothed_left_curve = None
                    self.smoothed_right_curve = None
                    self.smoothed_center = None
                    self.last_error = None

            # Display current or temporarily retained lane
            display_valid = (
                self.smoothed_left_curve is not None and
                self.smoothed_right_curve is not None and
                (detected or self.missed_frames <= self.max_missed_frames)
            )

            if display_valid:

                # Draw only the interval with actual lane pixels.
                plot_y = np.arange(self.visible_y_min, self.visible_y_max + 1)

                left_curve = self.smoothed_left_curve[plot_y]
                right_curve = self.smoothed_right_curve[plot_y]

                left_points = np.column_stack((
                    np.clip(left_curve, 0, width - 1),
                    plot_y + roi_start
                )).astype(np.int32)

                right_points = np.column_stack((
                    np.clip(right_curve, 0, width - 1),
                    plot_y + roi_start
                )).astype(np.int32)

                color = (0, 255, 0) if detected else (0, 165, 255)

                if detected:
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

                cv2.polylines(
                    output, [left_points],
                    False, color, 3
                )

                cv2.polylines(
                    output, [right_points],
                    False, color, 3
                )

                center_x = int(self.smoothed_center)

                cv2.line(
                    output,
                    (center_x, roi_start),
                    (center_x, height - 1),
                    (0, 0, 255), 2
                )

                if detected:
                    status_text = "LANE TRACKING"
                else:
                    status_text = (
                        f" HOLDING LAST LANE: "
                        f"{self.missed_frames}/{self.max_missed_frames}"
                    )

                cv2.putText(
                    output,
                    status_text,
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    color,
                    2
                )

            else:
                cv2.putText(
                    output,
                    "LANE NOT DETECTED",
                    (20, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 0, 255),
                    2
                )

            # Publish fresh measurements only after confirmation
            if detected:
                self.center_pub.publish(
                    Float32(data=float(self.smoothed_center))
                )

                self.error_pub.publish(
                    Float32(data=float(self.last_error))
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
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
