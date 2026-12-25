#!/usr/bin/env python3
"""Task 2 ultrasonic obstacle detector, version 2 (live tunable).

Differences from obstacle_detector.py (kept unchanged):
  * detection range and confirmation frames can be changed while running
    (`ros2 param set /obstacle_detector_v2 detection_distance_m 0.6`, or the
    Task 2 GUI);
  * the decision is made once per sonar message, so a confirmation frame is a
    real new reading (the old node counted its 10 Hz timer ticks);
  * hysteresis on release, so the flag does not chatter at the threshold;
  * a fresh +inf side reading (no echo within range) counts as clear;
  * the active range is published (latched) on /perception/obstacle/threshold
    so the controller can size its slow-down zone from the same number.

Publishes perception only. This node never sends motion commands.

Topics (same names as the first detector):
  /perception/obstacle/detected    std_msgs/Bool
  /perception/obstacle/distance    std_msgs/Float32  (NaN = no trusted value)
  /perception/obstacle/left_clear  std_msgs/Bool
  /perception/obstacle/right_clear std_msgs/Bool
  /perception/obstacle/status      std_msgs/String
  /perception/obstacle/threshold   std_msgs/Float32  (latched)
"""

import rclpy
from rcl_interfaces.msg import (
    FloatingPointRange, IntegerRange, ParameterDescriptor, SetParametersResult,
)
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Range
from std_msgs.msg import Bool, Float32, String

from ugv_control import task2_params as P
from ugv_perception.obstacle_logic import ObstacleLogic, SonarSample


class ObstacleDetectorV2(Node):

    def __init__(self):
        super().__init__(P.DETECTOR_NODE)
        self.logic = ObstacleLogic()
        for spec in P.DETECTOR_SPECS:
            desc = ParameterDescriptor(description=spec.tip or spec.label)
            if spec.kind == 'int':
                desc.integer_range = [IntegerRange(
                    from_value=int(spec.lo), to_value=int(spec.hi), step=1)]
                default = int(spec.default)
            else:
                desc.floating_point_range = [FloatingPointRange(
                    from_value=float(spec.lo), to_value=float(spec.hi),
                    step=0.0)]
                default = float(spec.default)
            self.declare_parameter(spec.name, default, desc)
        self.declare_parameter('sensor_timeout_s', 0.5)
        self.apply_parameters({
            s.name: self.get_parameter(s.name).value
            for s in P.DETECTOR_SPECS})
        self.logic.sensor_timeout = float(
            self.get_parameter('sensor_timeout_s').value)
        self.add_on_set_parameters_callback(self.on_parameters)

        for name in ('front', 'left', 'right'):
            self.create_subscription(
                Range, f'/sonar/{name}',
                lambda msg, name=name: self.on_range(name, msg), 10)

        self.detected_pub = self.create_publisher(
            Bool, '/perception/obstacle/detected', 10)
        self.distance_pub = self.create_publisher(
            Float32, '/perception/obstacle/distance', 10)
        self.left_pub = self.create_publisher(
            Bool, '/perception/obstacle/left_clear', 10)
        self.right_pub = self.create_publisher(
            Bool, '/perception/obstacle/right_clear', 10)
        self.status_pub = self.create_publisher(
            String, '/perception/obstacle/status', 10)
        latched = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.threshold_pub = self.create_publisher(
            Float32, '/perception/obstacle/threshold', latched)
        self.publish_threshold()
        self.create_timer(0.1, self.on_timer)
        self.get_logger().info(
            f'Obstacle detector v2 started | range='
            f'{self.logic.detection_distance:.2f} m | confirmation='
            f'{self.logic.confirmation_frames} frames')

    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def apply_parameters(self, values):
        mapping = {
            'detection_distance_m': 'detection_distance',
            'confirmation_frames': 'confirmation_frames',
            'release_hysteresis_m': 'release_hysteresis',
            'side_clearance_m': 'side_clearance',
            'sensor_timeout_s': 'sensor_timeout',
        }
        kwargs = {}
        for name, attr in mapping.items():
            if name in values:
                value = values[name]
                kwargs[attr] = (int(value) if name == 'confirmation_frames'
                                else float(value))
        self.logic.set(**kwargs)

    def on_parameters(self, params):
        values = {}
        for param in params:
            spec = P.DET_SPEC_BY_NAME.get(param.name)
            if spec is None:
                if param.name == 'sensor_timeout_s':
                    values[param.name] = float(param.value)
                continue
            value = float(param.value)
            if not (spec.lo - 1e-9 <= value <= spec.hi + 1e-9):
                return SetParametersResult(
                    successful=False,
                    reason=f'{param.name} must be between {spec.lo} and '
                           f'{spec.hi}')
            values[param.name] = value
        self.apply_parameters(values)
        if 'detection_distance_m' in values:
            self.publish_threshold()
            self.get_logger().info(
                f'avoidance range set to {values["detection_distance_m"]:.2f} m')
        return SetParametersResult(successful=True)

    def publish_threshold(self):
        msg = Float32()
        msg.data = float(self.logic.detection_distance)
        self.threshold_pub.publish(msg)

    def on_range(self, name, msg):
        now = self.now()
        sample = SonarSample(msg.range, msg.min_range, msg.max_range, now)
        self.logic.on_sample(name, sample, now)
        if name == 'front':
            self.publish_all(now)

    def on_timer(self):
        now = self.now()
        self.logic.refresh(now)
        self.publish_all(now)
        text = String()
        text.data = self.logic.status_text(now)
        self.status_pub.publish(text)

    def publish_all(self, now):
        detected = Bool()
        detected.data = bool(self.logic.detected)
        self.detected_pub.publish(detected)

        _, distance = self.logic.front_distance(now)
        d = Float32()
        d.data = float(distance)
        self.distance_pub.publish(d)

        left = Bool()
        left.data = bool(self.logic.side_clear('left', now))
        self.left_pub.publish(left)
        right = Bool()
        right.data = bool(self.logic.side_clear('right', now))
        self.right_pub.publish(right)


def main(args=None):
    rclpy.init(args=args)
    node = ObstacleDetectorV2()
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
