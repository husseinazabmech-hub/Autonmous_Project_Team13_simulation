#!/usr/bin/env python3
"""Task 2 simulation controller: lane following and two obstacle-triggered switches.

Run as a standalone ROS 2 node. It starts DISARMED and is the sole /cmd_vel
publisher during the test. The obstacle detector should use a 1.50 m trigger
for this initial integration test; a late trigger stops with a fault.
"""

import math
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import Imu, Range
from std_msgs.msg import Bool, Float32, Int32, String
from std_srvs.srv import SetBool


def angle_wrap(value):
    return math.atan2(math.sin(value), math.cos(value))


def yaw_from_quaternion(q):
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z),
    )


def clamp(value, limit):
    return max(-limit, min(limit, value))


class Task2AutonomousStage1(Node):
    def __init__(self):
        super().__init__('task2_autonomous_stage1')

        self.declare_parameter('follow_speed_mps', 0.18)
        self.declare_parameter('change_speed_mps', 0.10)
        self.declare_parameter('change_length_m', 1.60)
        self.declare_parameter('lane_width_m', 0.419)
        self.declare_parameter('track_length_m', 10.40)
        self.declare_parameter('min_change_start_distance_m', 1.40)
        self.declare_parameter('emergency_distance_m', 0.50)
        self.declare_parameter('max_run_duration_s', 210.0)
        self.declare_parameter('stop_after_first_change', False)

        self.follow_speed = float(self.get_parameter('follow_speed_mps').value)
        self.change_speed = float(self.get_parameter('change_speed_mps').value)
        self.length = float(self.get_parameter('change_length_m').value)
        self.lane_width = float(self.get_parameter('lane_width_m').value)
        self.track_length = float(self.get_parameter('track_length_m').value)
        self.min_change_distance = float(
            self.get_parameter('min_change_start_distance_m').value
        )
        self.emergency_distance = float(
            self.get_parameter('emergency_distance_m').value
        )
        self.max_run_duration = float(
            self.get_parameter('max_run_duration_s').value
        )
        self.stop_after_first_change = bool(
            self.get_parameter('stop_after_first_change').value
        )
        if min(
            self.follow_speed, self.change_speed, self.length, self.lane_width,
            self.track_length, self.min_change_distance,
            self.emergency_distance, self.max_run_duration,
        ) <= 0:
            raise ValueError('All motion and safety parameters must be positive')
        if self.min_change_distance <= self.emergency_distance:
            raise ValueError('Change trigger must precede emergency stopping')

        self.state = 'DISARMED'
        self.pose = None
        self.pose_time = None
        self.imu_time = None
        self.front_distance = math.nan
        self.front_time = None
        self.values = {}
        self.times = {}
        self.camera_loss_since = None
        self.run_pose = None
        self.run_start = None
        self.change_pose = None
        self.change_start = None
        self.align_pose = None
        self.align_start = None
        self.last_camera_seq = 0
        self.camera_seq = 0
        self.good_frames = 0
        self.left_obstacle_cleared = False
        self.last_target_lane = None
        self.last_target_publish = 0.0
        self.command = Twist()
        self.detail = 'waiting for enable'

        self.create_subscription(Odometry, '/odom', self.on_odom, 10)
        self.create_subscription(Imu, '/imu/data', self.on_imu, 10)
        self.create_subscription(Range, '/sonar/front', self.on_front, 10)
        self.create_subscription(
            Bool, '/perception/obstacle/detected',
            lambda m: self.record('obstacle', bool(m.data)), 10
        )
        self.create_subscription(
            Float32, '/perception/obstacle/distance',
            lambda m: self.record('distance', float(m.data)), 10
        )
        for side in ('left', 'right'):
            self.create_subscription(
                Bool, f'/perception/obstacle/{side}_clear',
                lambda m, side=side: self.record(f'{side}_clear', bool(m.data)),
                10
            )
        self.create_subscription(
            Int32, '/perception/lane_v2/line_count',
            lambda m: self.record('line_count', int(m.data)), 10
        )
        for key in ('visible_center', 'left_center', 'right_center'):
            self.create_subscription(
                Float32, f'/perception/lane_v2/{key}',
                lambda m, key=key: self.on_camera(key, float(m.data)), 10
            )

        self.cmd_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.state_pub = self.create_publisher(
            String, '/control/task2_auto/state', 10
        )
        self.status_pub = self.create_publisher(
            String, '/control/task2_auto/status', 10
        )
        self.target_pub = self.create_publisher(
            String, '/control/target_lane', 10
        )
        self.create_service(SetBool, '/task2_auto/enable', self.on_enable)
        self.create_timer(0.05, self.tick)
        self.get_logger().info(
            'Task 2 integration READY, DISARMED. Only this node may publish '
            '/cmd_vel during its test.'
        )

    def record(self, key, value):
        self.values[key] = value
        self.times[key] = time.monotonic()

    def on_camera(self, key, value):
        self.record(key, value)
        if key == 'visible_center':
            self.camera_seq += 1

    def fresh(self, key, max_age=0.75):
        return (
            key in self.times
            and time.monotonic() - self.times[key] <= max_age
        )

    def on_odom(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        if not all(math.isfinite(v) for v in (
            p.x, p.y, q.x, q.y, q.z, q.w
        )):
            return
        new_pose = (float(p.x), float(p.y), yaw_from_quaternion(q))
        if self.active() and self.pose is not None:
            if math.dist(new_pose[:2], self.pose[:2]) > 0.35:
                self.fault('FAULT_ODOM_JUMP', 'Odometry changed >0.35 m in one message')
                return
        self.pose = new_pose
        self.pose_time = time.monotonic()

    def on_imu(self, _msg):
        self.imu_time = time.monotonic()

    def on_front(self, msg):
        self.front_distance = float(msg.range)
        self.front_time = time.monotonic()

    def active(self):
        return self.state not in (
            'DISARMED', 'CHECKPOINT_LEFT', 'FINISHED'
        ) and not self.state.startswith('FAULT_')

    def stop(self):
        self.command = Twist()
        self.cmd_pub.publish(self.command)

    def transition(self, state, detail):
        if self.state != state:
            self.get_logger().info(f'{self.state} -> {state} | {detail}')
        self.state = state
        self.detail = detail

    def fault(self, state, detail):
        self.stop()
        self.transition(state, detail)

    def target_lane(self):
        if self.state in ('FOLLOW_LEFT', 'CHECKPOINT_LEFT', 'WAIT_RIGHT_CLEARANCE',
                          'CHANGE_LEFT', 'ALIGN_LEFT'):
            return 'left'
        if self.state in ('CHANGE_RIGHT', 'ALIGN_RIGHT'):
            return 'right'
        return 'right'

    def lane_center(self, lane, alignment=False):
        if not self.fresh('line_count'):
            return None
        count = self.values['line_count']
        if count == 2 and self.fresh('visible_center'):
            center = self.values['visible_center']
        elif count == 3 and not alignment:
            key = f'{lane}_center'
            center = self.values.get(key) if self.fresh(key) else None
        else:
            return None
        if center is None or not math.isfinite(center):
            return None
        return center if 0.0 <= center < 640.0 else None

    def camera_ready(self, lane, alignment=False):
        center = self.lane_center(lane, alignment)
        if center is not None:
            self.camera_loss_since = None
            return center
        now = time.monotonic()
        if self.camera_loss_since is None:
            self.camera_loss_since = now
        self.stop()
        if now - self.camera_loss_since > 0.75:
            self.fault('FAULT_CAMERA', 'Lane center missing for >0.75 s')
        return None

    def on_enable(self, request, response):
        if not request.data:
            self.stop()
            self.transition('DISARMED', 'disabled by operator')
            response.success = True
            response.message = 'Stopped'
            return response
        if self.state != 'DISARMED':
            response.success = False
            response.message = 'Stop and reset the simulation before another run'
            return response
        now = time.monotonic()
        missing = []
        if self.pose is None or self.pose_time is None or now - self.pose_time > 0.75:
            missing.append('odom')
        if self.imu_time is None or now - self.imu_time > 0.75:
            missing.append('imu')
        if self.front_time is None or now - self.front_time > 0.75:
            missing.append('front sonar')
        if not self.fresh('obstacle') or not self.fresh('distance'):
            missing.append('obstacle detector')
        if self.lane_center('right') is None:
            missing.append('right-lane camera center')
        if missing:
            response.success = False
            response.message = 'Missing or invalid: ' + ', '.join(missing)
            return response
        if not self.front_safe():
            response.success = False
            response.message = 'Front obstacle is too close'
            return response
        self.run_pose = self.pose
        self.run_start = now
        self.change_pose = None
        self.left_obstacle_cleared = False
        self.camera_loss_since = None
        self.transition('FOLLOW_RIGHT', 'started at right-lane center')
        response.success = True
        response.message = 'Task 2 started'
        return response

    def front_safe(self):
        d = self.front_distance
        return (math.isinf(d) and d > 0) or (
            math.isfinite(d) and d > self.emergency_distance
        )

    def forward_from(self, origin):
        x, y, _ = self.pose
        x0, y0, yaw0 = origin
        return math.cos(yaw0) * (x - x0) + math.sin(yaw0) * (y - y0)

    @staticmethod
    def trajectory(s):
        return (
            10*s**3 - 15*s**4 + 6*s**5,
            30*s**2 - 60*s**3 + 30*s**4,
            60*s - 180*s**2 + 120*s**3,
        )

    def start_change(self, direction):
        if (
            not self.fresh('distance')
            or not math.isfinite(self.values['distance'])
            or self.values['distance'] < self.min_change_distance
        ):
            self.fault(
                'FAULT_LATE_OBSTACLE',
                f'Need >= {self.min_change_distance:.2f} m front clearance '
                'to start a lane change'
            )
            return
        self.change_pose = self.pose
        self.change_start = time.monotonic()
        self.transition(f'CHANGE_{direction.upper()}',
                        f'obstacle-triggered switch {direction.lower()}')

    def follow(self, lane):
        center = self.camera_ready(lane)
        if center is None:
            return
        if self.forward_from(self.run_pose) >= self.track_length:
            if self.state == 'FOLLOW_RIGHT_FINAL':
                self.stop()
                self.transition(
                    'FINISHED',
                    f'completed {self.track_length:.2f} m from start pose'
                )
            else:
                self.fault('FAULT_MISSED_OBSTACLE', 'track ended before both changes')
            return
        if self.state == 'FOLLOW_LEFT':
            if not self.values.get('obstacle', False):
                self.left_obstacle_cleared = True
            if self.left_obstacle_cleared and self.values.get('obstacle', False):
                self.stop()
                self.transition('WAIT_RIGHT_CLEARANCE', 'second obstacle detected')
                return
        elif self.state == 'FOLLOW_RIGHT' and self.values.get('obstacle', False):
            self.stop()
            self.transition('WAIT_LEFT_CLEARANCE', 'first obstacle detected')
            return

        heading = angle_wrap(self.pose[2] - self.run_pose[2])
        pixel_error = (center - 320.0) / 320.0
        cmd = Twist()
        cmd.linear.x = max(
            0.055, self.follow_speed * (1.0 - min(abs(pixel_error), 0.6))
        )
        cmd.angular.z = clamp(
            -0.8 * pixel_error - 1.2 * heading, 0.40
        )
        self.command = cmd
        self.cmd_pub.publish(cmd)
        self.detail = (
            f'follow={lane}, center={center:.1f}, '
            f'heading={math.degrees(heading):+.1f}deg'
        )

    def wait_clearance(self, side):
        self.stop()
        if not self.fresh(f'{side}_clear'):
            self.detail = f'waiting for fresh {side} sonar'
            return
        if self.values[f'{side}_clear']:
            self.start_change(side)
        else:
            self.detail = f'{side} side sonar does not confirm clearance'

    def change(self, side):
        x, y, yaw = self.pose
        x0, y0, yaw0 = self.change_pose
        dx, dy = x - x0, y - y0
        forward = math.cos(yaw0) * dx + math.sin(yaw0) * dy
        lateral = -math.sin(yaw0) * dx + math.cos(yaw0) * dy
        heading = angle_wrap(yaw - yaw0)
        desired_dy = self.lane_width if side == 'left' else -self.lane_width
        s = max(0.0, min(1.0, forward / self.length))
        f, df, ddf = self.trajectory(s)
        desired_y = desired_dy * f
        slope = desired_dy * df / self.length
        desired_heading = math.atan(slope)
        curvature = (desired_dy * ddf / self.length**2) / (
            1.0 + slope*slope
        )**1.5

        if (
            forward >= self.length
            and abs(lateral - desired_dy) < 0.06
            and abs(heading) < 0.12
        ):
            self.stop()
            self.align_pose = self.pose
            self.align_start = time.monotonic()
            self.last_camera_seq = self.camera_seq
            self.good_frames = 0
            self.camera_loss_since = None
            self.transition(f'ALIGN_{side.upper()}',
                            f'S-curve complete, lateral={lateral:+.3f} m')
            return
        if (
            forward > self.length + 0.60
            or abs(lateral) > self.lane_width + 0.20
            or abs(heading) > 0.90
            or time.monotonic() - self.change_start > 40.0
        ):
            self.fault('FAULT_TRACKING', 'S-curve exceeded tracking limits')
            return
        cmd = Twist()
        cmd.linear.x = self.change_speed
        cmd.angular.z = clamp(
            self.change_speed * curvature
            + 1.8 * angle_wrap(desired_heading - heading)
            + 1.2 * (desired_y - lateral),
            0.65
        )
        self.command = cmd
        self.cmd_pub.publish(cmd)
        self.detail = (
            f'change={side}, forward={forward:.3f}, lateral={lateral:+.3f}, '
            f'heading={math.degrees(heading):+.1f}deg'
        )

    def align(self, side):
        center = self.camera_ready(side, alignment=True)
        if center is None:
            return
        now = time.monotonic()
        travelled = math.dist(self.pose[:2], self.align_pose[:2])
        if now - self.align_start > 30.0:
            self.fault('FAULT_ALIGNMENT_TIMEOUT', 'visual alignment timed out')
            return
        if travelled > 1.20:
            self.fault('FAULT_ALIGNMENT_DISTANCE', 'visual alignment travelled >1.20 m')
            return

        pixel_error = center - 320.0
        heading = angle_wrap(self.pose[2] - self.change_pose[2])
        new_frame = self.camera_seq != self.last_camera_seq
        if new_frame:
            self.last_camera_seq = self.camera_seq
            if abs(pixel_error) <= 10.0 and abs(heading) <= math.radians(2.0):
                self.good_frames += 1
            else:
                self.good_frames = 0
        if new_frame and self.good_frames >= 5:
            self.stop()
            if side == 'left':
                next_state = (
                    'CHECKPOINT_LEFT' if self.stop_after_first_change
                    else 'FOLLOW_LEFT'
                )
            else:
                next_state = 'FOLLOW_RIGHT_FINAL'
            self.transition(
                next_state,
                f'aligned: pixel={pixel_error:+.1f}px, '
                f'heading={math.degrees(heading):+.2f}deg'
            )
            return

        effective_error = math.copysign(
            max(abs(pixel_error) - 5.0, 0.0), pixel_error
        )
        target_heading = clamp(-1.8 * effective_error / 320.0,
                               math.radians(8.0))
        cmd = Twist()
        cmd.linear.x = 0.06
        cmd.angular.z = clamp(
            1.6 * angle_wrap(target_heading - heading), 0.30
        )
        self.command = cmd
        self.cmd_pub.publish(cmd)
        self.detail = (
            f'align={side}, pixel={pixel_error:+.1f}px, '
            f'heading={math.degrees(heading):+.2f}deg, '
            f'good_frames={self.good_frames}, travel={travelled:.2f}m'
        )

    def tick(self):
        msg = String()
        msg.data = self.state
        self.state_pub.publish(msg)
        now = time.monotonic()
        lane = self.target_lane()
        # The current lane detector logs every target callback. Publish
        # changes promptly, then only refresh occasionally for late joiners.
        if lane != self.last_target_lane or now - self.last_target_publish > 5.0:
            target = String()
            target.data = lane
            self.target_pub.publish(target)
            self.last_target_lane = lane
            self.last_target_publish = now

        if not self.active():
            self.stop()
            self.publish_status()
            return
        if (
            self.pose_time is None or now - self.pose_time > 0.75
            or self.imu_time is None or now - self.imu_time > 0.75
        ):
            self.fault('FAULT_ESTIMATION', 'odom or IMU is stale')
        elif self.front_time is None or now - self.front_time > 0.75:
            self.fault('FAULT_SONAR', 'front sonar is stale')
        elif not self.front_safe():
            self.fault('FAULT_OBSTACLE', 'front sonar emergency stop')
        elif not self.fresh('obstacle') or not self.fresh('distance'):
            self.fault('FAULT_OBSTACLE_DATA', 'obstacle detector is stale')
        elif now - self.run_start > self.max_run_duration:
            self.fault('FAULT_TIMEOUT', 'run duration exceeded')
        elif self.state.startswith('FOLLOW_'):
            lane = 'left' if self.state == 'FOLLOW_LEFT' else 'right'
            self.follow(lane)
        elif self.state == 'WAIT_LEFT_CLEARANCE':
            self.wait_clearance('left')
        elif self.state == 'WAIT_RIGHT_CLEARANCE':
            self.wait_clearance('right')
        elif self.state == 'CHANGE_LEFT':
            self.change('left')
        elif self.state == 'CHANGE_RIGHT':
            self.change('right')
        elif self.state == 'ALIGN_LEFT':
            self.align('left')
        elif self.state == 'ALIGN_RIGHT':
            self.align('right')
        self.publish_status()

    def publish_status(self):
        msg = String()
        msg.data = (
            f'state={self.state}, target={self.target_lane()}, '
            f'obstacle={self.values.get("obstacle")}, '
            f'front={self.front_distance:.3f}m, '
            f'v={self.command.linear.x:.2f}, '
            f'w={self.command.angular.z:+.3f}, {self.detail}'
        )
        self.status_pub.publish(msg)

    def destroy_node(self):
        self.stop()
        super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = Task2AutonomousStage1()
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
