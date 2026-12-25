#!/usr/bin/env python3
"""Task 2 mission controller node (ROS 2 wrapper around task2_core).

Start it, then arm it:

    ros2 run ugv_control task2_fast --ros-args -p use_sim_time:=true
    ros2 service call /task2_fast/enable std_srvs/srv/SetBool "{data: true}"

All tuning parameters (see task2_params.py) can be changed while it runs:

    ros2 param set /task2_fast follow_speed_mps 0.45

or from the GUI:  ros2 run ugv_dashboard task2_gui

The node publishes /cmd_vel ONLY while a run is active (and for one second
after it ends, to make sure the stop command arrives). While disarmed it
stays silent, so another node (teleop) may use /cmd_vel. Never run two
autonomous nodes at the same time.
"""

import json
import math

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rcl_interfaces.msg import (
    FloatingPointRange, IntegerRange, ParameterDescriptor, SetParametersResult,
)
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data,
)
from sensor_msgs.msg import Imu, Range
from std_msgs.msg import Bool, Float32, Int32, String
from std_srvs.srv import SetBool

from ugv_control import task2_params as P
from ugv_control.task2_core import Task2Core


def yaw_from_quaternion(q):
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


class Task2Fast(Node):
    TICK_S = 0.025

    def __init__(self):
        super().__init__(P.CONTROLLER_NODE)
        self.core = Task2Core()
        self.external_pose = self.declare_parameter(
            'external_pose',
            False,
            ParameterDescriptor(read_only=True)
        ).value

        self.core.require_camera_lane = (
            self.declare_parameter(
                'require_camera_lane',
                False,
                ParameterDescriptor(read_only=True)
            ).value
        )

        self._declare_parameters()

        if self.external_pose and self.core.p['use_imu_yaw']:
            raise RuntimeError(
                'External EKF requires internal IMU fusion disabled'
            )
        self.add_on_set_parameters_callback(self.on_parameters)

        self._idle_publish_until = 0.0
        self._last_state = 'DISARMED'
        self._tick_count = 0
        self._last_target = None
        self._last_target_time = 0.0

        sensor = qos_profile_sensor_data
        pose_topic = (
            '/odometry/filtered'
            if self.external_pose else '/odom'
        )

        self.create_subscription(
            Odometry, pose_topic, self.on_odom, 20
        )

        self.get_logger().info(
            f'Controller pose source: {pose_topic}'
        )
        self.create_subscription(Imu, '/imu/data', self.on_imu, sensor)
        self.create_subscription(Range, '/sonar/front', self.on_front, 10)
        self.create_subscription(
            Bool, '/perception/obstacle/detected',
            lambda m: self.core.on_obstacle(self.now(), m.data), 10)
        self.create_subscription(
            Float32, '/perception/obstacle/distance',
            lambda m: self.core.on_distance(self.now(), m.data), 10)
        for side in ('left', 'right'):
            self.create_subscription(
                Bool, f'/perception/obstacle/{side}_clear',
                lambda m, side=side: self.core.on_side_clear(
                    self.now(), side, m.data), 10)
        latched = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            Float32, '/perception/obstacle/threshold',
            lambda m: self.core.set_detection_distance(m.data), latched)
        self.create_subscription(
            Int32, '/perception/lane_v2/line_count',
            lambda m: self.core.on_lane(self.now(), 'line_count', int(m.data)),
            10)
        for key in ('visible_center', 'left_center', 'right_center'):
            self.create_subscription(
                Float32, f'/perception/lane_v2/{key}',
                lambda m, key=key: self.core.on_lane(
                    self.now(), key, float(m.data)), 10)

        if self.core.require_camera_lane:

            self.create_subscription(
                String,
                '/perception/lane_v2/adjacent_lane',
                lambda msg: self.core.on_adjacent_lane(
                    self.now(), msg.data
                ),
                10
            )

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.state_pub = self.create_publisher(
            String, '/control/task2_fast/state', 10)
        self.status_pub = self.create_publisher(
            String, '/control/task2_fast/status', 10)
        self.target_pub = self.create_publisher(
            String, '/control/target_lane', 10)
        self.create_service(SetBool, '/task2_fast/enable', self.on_enable)
        self.create_timer(self.TICK_S, self.tick)

        self.get_logger().info(
            'Task 2 fast controller READY, DISARMED. Arm with: ros2 service '
            'call /task2_fast/enable std_srvs/srv/SetBool "{data: true}" '
            '(or use the GUI). Tune live with `ros2 param set /task2_fast ...`')

    # ------------------------------------------------------------------
    def now(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def _declare_parameters(self):
        for spec in P.CONTROLLER_SPECS:
            desc = ParameterDescriptor(description=spec.tip or spec.label)
            if spec.kind == 'float':
                desc.floating_point_range = [FloatingPointRange(
                    from_value=float(spec.lo), to_value=float(spec.hi),
                    step=0.0)]
                default = float(spec.default)
            elif spec.kind == 'int':
                desc.integer_range = [IntegerRange(
                    from_value=int(spec.lo), to_value=int(spec.hi), step=1)]
                default = int(spec.default)
            else:
                default = bool(spec.default)
            self.declare_parameter(spec.name, default, desc)
        values = {s.name: self.get_parameter(s.name).value
                  for s in P.CONTROLLER_SPECS}
        self.core.set_params(values)

    def on_parameters(self, params):
        updates = {}
        for param in params:

            if (
                self.external_pose
                and param.name == 'use_imu_yaw'
                and param.value
            ):
                return SetParametersResult(
                    successful=False,
                    reason='External EKF already fuses IMU data'
                )
            spec = P.SPEC_BY_NAME.get(param.name)
            if spec is None:
                continue          # use_sim_time etc.
            try:
                value = param.value
                if spec.kind != 'bool':
                    value = float(value)
                    if not (spec.lo - 1e-9 <= value <= spec.hi + 1e-9):
                        return SetParametersResult(
                            successful=False,
                            reason=f'{param.name} must be between '
                                   f'{spec.lo} and {spec.hi}')
                updates[param.name] = value
            except (TypeError, ValueError):
                return SetParametersResult(
                    successful=False, reason=f'bad value for {param.name}')
        if updates:
            self.core.set_params(updates)
            self.get_logger().info(
                'parameters updated: ' + ', '.join(
                    f'{k}={v}' for k, v in updates.items()))
        return SetParametersResult(successful=True)

    # ------------------------------------------------------------------
    def on_odom(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        if not all(math.isfinite(v) for v in (p.x, p.y, q.x, q.y, q.z, q.w)):
            return
        now = self.now()

        if self.external_pose:

            stamp = (
                msg.header.stamp.sec
                + msg.header.stamp.nanosec * 1e-9
            )

            age = now - stamp

            if age > 0.35 or age < -0.05:
                return

            velocity = msg.twist.twist.linear.x

            if not math.isfinite(velocity):
                return

        self.core.on_odom(
            now,
            float(p.x),
            float(p.y),
            yaw_from_quaternion(q)
        )

        if self.external_pose:
            self.core.v_meas = float(velocity)

    def on_imu(self, msg):
        wz = float(msg.angular_velocity.z)
        if not math.isfinite(wz):
            return
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        self.core.on_gyro(self.now(), stamp, wz)

    def on_front(self, msg):
        self.core.on_front(self.now(), float(msg.range))

    def on_enable(self, request, response):
        if not request.data:
            self.core.disarm()
            self._publish_cmd(0.0, 0.0)
            self._idle_publish_until = self.now() + 1.0
            response.success = True
            response.message = 'Stopped'
            return response
        ok, message = self.core.arm(self.now())
        response.success = ok
        response.message = message
        if ok:
            self.get_logger().info('Task 2 armed: ' + message)
        return response

    # ------------------------------------------------------------------
    def _publish_cmd(self, v, w):
        cmd = Twist()
        cmd.linear.x = float(v)
        cmd.angular.z = float(w)
        self.cmd_pub.publish(cmd)

    def tick(self):
        now = self.now()
        v, w = self.core.tick(now)
        for line in self.core.log:
            if 'FAULT' in line:
                self.get_logger().error(line)
            else:
                self.get_logger().info(line)
        self.core.log.clear()

        state = self.core.state
        if self.core.active() or state == 'FINISHED' and (
                self.core.v_cmd > 0.0):
            self._publish_cmd(v, w)
            self._idle_publish_until = now + 1.0
        elif now < self._idle_publish_until:
            self._publish_cmd(0.0, 0.0)
        self._last_state = state

        lane = self.core.lane_name
        if state == 'CHANGE' and self.core.change:
            lane = self.core.change['side']
        if lane != self._last_target or now - self._last_target_time > 5.0:
            msg = String()
            msg.data = lane
            self.target_pub.publish(msg)
            self._last_target = lane
            self._last_target_time = now

        self._tick_count += 1
        if self._tick_count % 4 == 0:
            s = String()
            s.data = state
            self.state_pub.publish(s)
            status = self.core.status(now)
            status['t'] = now
            status['warnings'] = P.check_consistency(
                self.core.p, self.core.detection_distance)
            out = String()
            out.data = json.dumps(status, default=_json_default)
            self.status_pub.publish(out)

    def destroy_node(self):
        try:
            if rclpy.ok():
                for _ in range(3):
                    self._publish_cmd(0.0, 0.0)
        except Exception:
            pass
        super().destroy_node()


def _json_default(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return str(value)


def main(args=None):
    rclpy.init(args=args)
    node = Task2Fast()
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
