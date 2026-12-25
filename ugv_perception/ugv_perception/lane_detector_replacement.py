#!/usr/bin/env python3
"""
ROS 2 Jazzy lane perception node for a simulated UGV road scene.

Input:
    /camera/image_raw  (sensor_msgs/msg/Image)

Outputs:
    /perception/lane/image     (sensor_msgs/msg/Image, bgr8)
    /perception/lane/mask      (sensor_msgs/msg/Image, mono8)
    /perception/lane/center    (std_msgs/msg/Float32, pixel x-coordinate)
    /perception/lane/error     (std_msgs/msg/Float32, normalized lateral error)
    /perception/lane/detected  (std_msgs/msg/Bool)

The detector is designed for the shown simulator scene: a relatively bright road
surface with two dark lane boundaries. It fits each boundary only over the
vertical range where that boundary is actually visible.
"""

import cv2
import numpy as np

import rclpy
from rclpy.node import Node

from cv_bridge import CvBridge
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, Float32


def fit_boundary_component(mask, side, image_width, top_exclusion_ratio=0.12):
    """
    Find the strongest elongated dark component on one side and fit x = m*y + b.

    Coordinates are local to the ROI. The top of the ROI is y=0.
    Returns a dictionary or None.
    """
    roi_height = mask.shape[0]
    midpoint = image_width // 2

    search = mask.copy()
    excluded_rows = int(roi_height * top_exclusion_ratio)
    if excluded_rows > 0:
        search[:excluded_rows, :] = 0

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(
        search, connectivity=8
    )

    candidates = []

    for label in range(1, count):
        x, y, box_width, box_height, area = stats[label]

        if area < 60 or box_height < 25 or box_width < 8:
            continue

        cx, _ = centroids[label]

        # Ignore components around the image centre (e.g. a central obstacle).
        centre_guard = max(12, int(image_width * 0.035))
        if abs(cx - midpoint) < centre_guard:
            continue

        if side == "left" and cx >= midpoint:
            continue
        if side == "right" and cx <= midpoint:
            continue

        ys, xs = np.where(labels == label)
        if len(xs) < 30 or int(ys.max()) - int(ys.min()) < 25:
            continue

        points = np.column_stack((xs, ys)).astype(np.float32)
        vx, vy, x0, y0 = [
            float(value) for value in cv2.fitLine(
                points, cv2.DIST_L2, 0, 0.01, 0.01
            ).flatten()
        ]

        if abs(vy) < 1e-6:
            continue

        slope = vx / vy  # x change per one-pixel change in y
        intercept = x0 - slope * y0

        # In the camera image, the left boundary moves left down the image;
        # the right boundary moves right down the image.
        if side == "left" and slope >= -0.12:
            continue
        if side == "right" and slope <= 0.12:
            continue

        if abs(slope) > 8.0:
            continue

        score = float(area) * min(float(box_height) / max(roi_height, 1), 1.0)

        candidates.append({
            "score": score,
            "slope": float(slope),
            "intercept": float(intercept),
            "y_min": int(ys.min()),
            "y_max": int(ys.max()),
            "area": int(area),
        })

    if not candidates:
        return None

    return max(candidates, key=lambda item: item["score"])


class LaneDetector(Node):
    def __init__(self):
        super().__init__("lane_detector")

        self.bridge = CvBridge()

        self.declare_parameter("threshold", 80)
        self.declare_parameter("roi_top", 0.55)
        self.declare_parameter("top_exclusion_ratio", 0.22)
        self.declare_parameter("min_lane_width_px", 100.0)
        self.declare_parameter("max_lane_width_ratio", 1.05)
        self.declare_parameter("smoothing_alpha", 0.35)
        self.declare_parameter("required_valid_frames", 2)
        self.declare_parameter("max_missed_frames", 5)
        self.declare_parameter("log_every_n_frames", 30)

        self.threshold = int(self.get_parameter("threshold").value)
        self.roi_top = float(self.get_parameter("roi_top").value)
        self.top_exclusion_ratio = float(
            self.get_parameter("top_exclusion_ratio").value
        )
        self.min_lane_width_px = float(
            self.get_parameter("min_lane_width_px").value
        )
        self.max_lane_width_ratio = float(
            self.get_parameter("max_lane_width_ratio").value
        )
        self.smoothing_alpha = float(
            self.get_parameter("smoothing_alpha").value
        )
        self.required_valid_frames = max(
            1, int(self.get_parameter("required_valid_frames").value)
        )
        self.max_missed_frames = max(
            0, int(self.get_parameter("max_missed_frames").value)
        )
        self.log_every_n_frames = max(
            1, int(self.get_parameter("log_every_n_frames").value)
        )

        self.frame_count = 0
        self.valid_streak = 0
        self.missed_frames = 0

        # Smoothed line models: x = slope*y + intercept (ROI coordinates).
        self.smoothed_left = None
        self.smoothed_right = None

        self.image_pub = self.create_publisher(
            Image, "/perception/lane/image", 10
        )
        self.mask_pub = self.create_publisher(
            Image, "/perception/lane/mask", 10
        )
        self.center_pub = self.create_publisher(
            Float32, "/perception/lane/center", 10
        )
        self.error_pub = self.create_publisher(
            Float32, "/perception/lane/error", 10
        )
        self.detected_pub = self.create_publisher(
            Bool, "/perception/lane/detected", 10
        )

        self.image_sub = self.create_subscription(
            Image,
            "/camera/image_raw",
            self.image_callback,
            10,
        )

        self.get_logger().info(
            "Lane detector ready: dark-boundary component fitting."
        )

    def _smooth_line(self, previous, current):
        if previous is None:
            return {
                "slope": current["slope"],
                "intercept": current["intercept"],
            }

        alpha = self.smoothing_alpha
        return {
            "slope": (
                alpha * current["slope"]
                + (1.0 - alpha) * previous["slope"]
            ),
            "intercept": (
                alpha * current["intercept"]
                + (1.0 - alpha) * previous["intercept"]
            ),
        }

    def _publish_image(self, publisher, image, encoding, header):
        msg = self.bridge.cv2_to_imgmsg(image, encoding=encoding)
        msg.header = header
        publisher.publish(msg)

    def image_callback(self, msg):
        self.frame_count += 1

        try:
            # cv_bridge handles conversion from the camera's original encoding.
            frame = self.bridge.imgmsg_to_cv2(
                msg, desired_encoding="bgr8"
            )

            if frame is None or frame.size == 0:
                raise ValueError("Received an empty camera frame.")

            height, width = frame.shape[:2]
            if height < 80 or width < 80:
                raise ValueError(
                    f"Camera frame is too small: {width}x{height}"
                )

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            roi_start = int(np.clip(self.roi_top, 0.1, 0.9) * height)
            roi = gray[roi_start:, :]

            blurred = cv2.GaussianBlur(roi, (5, 5), 0)

            # Dark lane boundaries become white in the binary mask.
            _, mask = cv2.threshold(
                blurred,
                self.threshold,
                255,
                cv2.THRESH_BINARY_INV,
            )

            # Remove isolated noise and connect tiny gaps in the dark markings.
            open_kernel = np.ones((3, 3), dtype=np.uint8)
            close_kernel = np.ones((5, 5), dtype=np.uint8)
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_OPEN, open_kernel
            )
            mask = cv2.morphologyEx(
                mask, cv2.MORPH_CLOSE, close_kernel
            )

            left = fit_boundary_component(
                mask, "left", width, self.top_exclusion_ratio
            )
            right = fit_boundary_component(
                mask, "right", width, self.top_exclusion_ratio
            )

            raw_valid = left is not None and right is not None
            candidate_left = None
            candidate_right = None
            y_top = None
            y_bottom = None
            lane_width = None
            candidate_center = None
            candidate_error = None

            if raw_valid:
                # Use only the vertical interval visible in BOTH boundaries.
                y_top = max(left["y_min"], right["y_min"])
                y_bottom = min(left["y_max"], right["y_max"])

                if y_bottom - y_top < 25:
                    raw_valid = False
                else:
                    candidate_left = {
                        "slope": left["slope"],
                        "intercept": left["intercept"],
                    }
                    candidate_right = {
                        "slope": right["slope"],
                        "intercept": right["intercept"],
                    }

                    left_top = (
                        candidate_left["slope"] * y_top
                        + candidate_left["intercept"]
                    )
                    right_top = (
                        candidate_right["slope"] * y_top
                        + candidate_right["intercept"]
                    )
                    left_bottom = (
                        candidate_left["slope"] * y_bottom
                        + candidate_left["intercept"]
                    )
                    right_bottom = (
                        candidate_right["slope"] * y_bottom
                        + candidate_right["intercept"]
                    )

                    width_top = right_top - left_top
                    lane_width = right_bottom - left_bottom

                    geometry_valid = (
                        left_bottom < width / 2 < right_bottom
                        and left_top < right_top
                        and width_top > 20
                        and lane_width >= self.min_lane_width_px
                        and lane_width < width * self.max_lane_width_ratio
                        and lane_width > width_top * 1.05
                        and -0.1 * width <= left_bottom <= 1.1 * width
                        and -0.1 * width <= right_bottom <= 1.1 * width
                    )

                    if geometry_valid:
                        candidate_center = (
                            left_bottom + right_bottom
                        ) / 2.0
                        candidate_error = (
                            candidate_center - (width / 2.0)
                        ) / (width / 2.0)
                    else:
                        raw_valid = False

            if raw_valid:
                self.valid_streak += 1
                self.missed_frames = 0

                self.smoothed_left = self._smooth_line(
                    self.smoothed_left, candidate_left
                )
                self.smoothed_right = self._smooth_line(
                    self.smoothed_right, candidate_right
                )

                detected = (
                    self.valid_streak >= self.required_valid_frames
                )
            else:
                self.valid_streak = 0
                self.missed_frames += 1
                detected = False

                if self.missed_frames > self.max_missed_frames:
                    self.smoothed_left = None
                    self.smoothed_right = None

            # Full-size mask keeps it aligned with the original camera image.
            full_mask = np.zeros((height, width), dtype=np.uint8)
            full_mask[roi_start:, :] = mask

            output = frame.copy()

            # Draw the ROI boundary.
            cv2.line(
                output,
                (0, roi_start),
                (width - 1, roi_start),
                (255, 255, 0),
                2,
            )

            display_valid = (
                self.smoothed_left is not None
                and self.smoothed_right is not None
                and self.missed_frames <= self.max_missed_frames
            )

            if display_valid:
                # On a missed frame, retain the last line briefly in orange.
                line_color = (0, 255, 0) if detected else (0, 165, 255)

                if raw_valid:
                    draw_top = y_top
                    draw_bottom = y_bottom
                else:
                    # Reuse the last common visible range only for display.
                    draw_top = max(
                        left["y_min"] if left else 0,
                        right["y_min"] if right else 0,
                    )
                    draw_bottom = min(
                        left["y_max"] if left else mask.shape[0] - 1,
                        right["y_max"] if right else mask.shape[0] - 1,
                    )
                    if draw_bottom - draw_top < 10:
                        draw_top = int(mask.shape[0] * 0.15)
                        draw_bottom = mask.shape[0] - 1

                draw_top = int(np.clip(draw_top, 0, mask.shape[0] - 1))
                draw_bottom = int(
                    np.clip(draw_bottom, draw_top + 1, mask.shape[0] - 1)
                )

                def image_point(line, y_local):
                    x_local = (
                        line["slope"] * y_local + line["intercept"]
                    )
                    return (
                        int(np.clip(round(x_local), 0, width - 1)),
                        int(y_local + roi_start),
                    )

                left_p1 = image_point(self.smoothed_left, draw_top)
                left_p2 = image_point(self.smoothed_left, draw_bottom)
                right_p1 = image_point(self.smoothed_right, draw_top)
                right_p2 = image_point(self.smoothed_right, draw_bottom)

                cv2.line(output, left_p1, left_p2, line_color, 4)
                cv2.line(output, right_p1, right_p2, line_color, 4)

                top_center = (
                    (left_p1[0] + right_p1[0]) // 2,
                    left_p1[1],
                )
                bottom_center = (
                    (left_p2[0] + right_p2[0]) // 2,
                    left_p2[1],
                )
                cv2.line(
                    output, top_center, bottom_center, (0, 0, 255), 3
                )

                if detected and candidate_center is not None:
                    display_text = (
                        f"LANE DETECTED  center={candidate_center:.1f} "
                        f"error={candidate_error:+.3f}"
                    )
                else:
                    display_text = "HOLDING LAST LANE ESTIMATE"

                cv2.putText(
                    output,
                    display_text,
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (0, 180, 0) if detected else (0, 140, 255),
                    2,
                    cv2.LINE_AA,
                )
            else:
                cv2.putText(
                    output,
                    "LANE NOT DETECTED",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2,
                    cv2.LINE_AA,
                )

            # Always publish status. Publish steering values only for a
            # currently valid detection; never publish stale values as current.
            self.detected_pub.publish(Bool(data=bool(detected)))

            if detected and candidate_center is not None:
                self.center_pub.publish(
                    Float32(data=float(candidate_center))
                )
                self.error_pub.publish(
                    Float32(data=float(candidate_error))
                )

            self._publish_image(
                self.image_pub, output, "bgr8", msg.header
            )
            self._publish_image(
                self.mask_pub, full_mask, "mono8", msg.header
            )

            if self.frame_count % self.log_every_n_frames == 0:
                left_area = left["area"] if left else 0
                right_area = right["area"] if right else 0
                width_text = (
                    f"{lane_width:.1f}px"
                    if lane_width is not None else "n/a"
                )
                self.get_logger().info(
                    f"frame={self.frame_count} "
                    f"components L/R={left_area}/{right_area} "
                    f"lane_width={width_text} "
                    f"valid_streak={self.valid_streak} "
                    f"missed={self.missed_frames} "
                    f"detected={detected}"
                )

        except Exception as exc:
            if self.frame_count % self.log_every_n_frames == 1:
                self.get_logger().error(
                    f"Lane perception callback failed: {exc}"
                )


def main(args=None):
    rclpy.init(args=args)
    node = LaneDetector()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Lane detector stopped by user.")
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
