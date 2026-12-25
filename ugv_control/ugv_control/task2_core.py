"""Task 2 mission controller logic (no ROS dependency).

ROS wrapper: ugv_control/task2_fast.py.  Parameters: task2_params.py.

Mission
-------
  start in the right lane  ->  follow the lane with the camera  ->  front
  sonar reports an obstacle at the avoidance range  ->  S-shaped change into
  the other lane  ->  keep following  ->  next obstacle -> change back ->
  finish after `track_length_m`.

Nothing here knows where the obstacles are. A lane change is started only
when the obstacle detector reports one, and its geometry is planned from the
measured sonar gap.

Pose estimate ("fused pose")
----------------------------
  heading   = integrated IMU gyro yaw (starts from the odometry yaw)
  position  = odometry distance travelled, projected along the fused heading

In Gazebo the DiffDrive odometry under-reports yaw by about 18 % (Version 1
test: odometry 0.419 m vs Gazebo 0.494 m lateral). The IMU measures the real
yaw rate, and distance travelled is not affected by the yaw scale error, so
this combination removes that discrepancy.

Run frame: origin at the arming pose, x forward along the lane, y to the
left. Right lane centre is y = 0, left lane centre is y = lane_width.
"""

import math

from . import task2_params as P


def wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def clamp(value, limit):
    return max(-limit, min(limit, value))


class Task2Core:
    ACTIVE_STATES = ('ARMING', 'FOLLOW', 'WAIT_SIDE', 'CHANGE', 'BRAKE',
                     'FINISHING')
    IDLE_STATES = ('DISARMED', 'FINISHED')

    GYRO_CALIBRATION_S = 0.8
    STALE_S = 0.75
    CAMERA_MAX_AGE_S = 0.40
    CAMERA_GATE_PX = 170.0
    IMAGE_CENTER_PX = 320.0

    def __init__(self, params=None, detection_distance=0.60):
        self.p = dict(P.DEFAULTS)
        if params:
            self.set_params(params)
        self.detection_distance = float(detection_distance)
        self.log = []            # (state_text) lines for the node to print
        self._nominal_key = None
        self._nominal_speed = 0.2
        self._reset_run()
        self.state = 'DISARMED'
        self.detail = 'waiting for enable'

        # raw inputs with receipt time
        self.odom = None         # x, y, yaw
        self.t_odom = None
        self.t_imu = None
        self.front = math.nan
        self.t_front = None
        self.obstacle = False
        self.t_obstacle = None
        self.distance = math.nan
        self.t_distance = None
        self.side_clear = {'left': (False, None), 'right': (False, None)}
        self.lane = {'line_count': (0, None), 'visible_center': (math.nan, None),
                     'left_center': (math.nan, None),
                     'right_center': (math.nan, None)}
        self.frame_seq = 0
        self.t_frame = None

        self.require_camera_lane = False
        self.adjacent_lane = None
        self.t_adjacent_lane = None
        self.t_adjacent_message = None

    # ------------------------------------------------------------------
    # configuration
    # ------------------------------------------------------------------
    def set_params(self, values):
        for name, value in values.items():
            spec = P.SPEC_BY_NAME.get(name)
            if spec is not None:
                self.p[name] = P.coerce(spec, value)
        self._nominal_key = None

    def set_detection_distance(self, value):
        self.detection_distance = float(value)
        self._nominal_key = None

    def nominal_change_speed(self):
        """Speed the planner will allow for an obstacle at the avoidance
        range (the slow-down zone ramps down to this)."""
        key = (tuple(sorted(self.p.items())), self.detection_distance)
        if key != self._nominal_key:
            plan = P.plan_lane_change(
                self.p, self.detection_distance, self.p['change_speed_mps'],
                0.0, 0.0, self.p['lane_width_m'])
            self._nominal_speed = (plan['speed'] if plan['feasible']
                                   else self.p['change_speed_mps'])
            self._nominal_key = key
        return self._nominal_speed

    def _reset_run(self):
        self.est_ready = False
        self.est_mode_imu = True
        self.psi = 0.0
        self.pos = (0.0, 0.0)
        self.origin = (0.0, 0.0, 0.0)
        self.prev_odom = None
        self.odom_yaw_unwrapped = 0.0
        self.odom_yaw0 = 0.0
        self.prev_gyro_stamp = None
        self.gyro_bias = 0.0
        self._bias_sum = 0.0
        self._bias_n = 0
        self.arm_time = None
        self.run_start = None
        self.mission_time = None
        self.v_cmd = 0.0
        self.w_cmd = 0.0
        self.v_meas = 0.0
        self.lane_name = 'right'
        self.lane_offset = 0.0
        self.changes_done = 0
        self.trigger_armed = True
        self.clear_since = None
        self.rearm_x = 0.0
        self.e_f = 0.0
        self.e_prev = 0.0
        self.de_f = 0.0
        self.cam_error_px = math.nan
        self.last_frame_seq = 0
        self.camera_ok_time = None
        self.camera_valid = False
        self.camera_loss_since = None

        self.finish_loss_x = None
        self.finish_loss_time = None
        self.finish_loss_frame = None
        self.finish_target = None
        self.steady_since = None
        self.rebases = 0
        self.plan = None
        self.change = None
        self.wait_since = None
        self.last_tick = None
        self.min_front_seen = math.inf

    # ------------------------------------------------------------------
    # sensor inputs
    # ------------------------------------------------------------------
    def on_odom(self, t, x, y, yaw):
        if self.prev_odom is not None:
            px, py, pyaw = self.prev_odom
            dx, dy = x - px, y - py
            step = math.hypot(dx, dy)
            if self.active() and step > 0.35:
                self.fault('FAULT_ODOM_JUMP',
                           'odometry moved more than 0.35 m in one message')
            self.odom_yaw_unwrapped += wrap(yaw - pyaw)
            if self.est_ready and self.est_mode_imu:
                mid = wrap(pyaw + 0.5 * wrap(yaw - pyaw))
                sign = 1.0 if (dx * math.cos(mid) + dy * math.sin(mid)) >= 0 else -1.0
                ds = sign * step
                self.pos = (self.pos[0] + ds * math.cos(self.psi),
                            self.pos[1] + ds * math.sin(self.psi))
                dt = (t - self.t_odom) if self.t_odom is not None else 0.02
                if dt > 1e-4:
                    self.v_meas = 0.7 * self.v_meas + 0.3 * (ds / dt)
        self.prev_odom = (x, y, yaw)
        self.odom = (x, y, yaw)
        self.t_odom = t
        if self.est_ready and not self.est_mode_imu:
            self.pos = (x, y)
            self.psi = yaw

    def on_gyro(self, t, stamp, wz):
        self.t_imu = t
        if self.prev_gyro_stamp is not None:
            dt = stamp - self.prev_gyro_stamp
            if 0.0 < dt < 0.1:
                if self.state == 'ARMING':
                    self._bias_sum += wz
                    self._bias_n += 1
                elif self.est_ready and self.est_mode_imu:
                    rate = wz - self.gyro_bias
                    self.psi = wrap(self.psi + rate * dt)
                    # complementary drift correction, only on straight driving
                    # (wheel-odometry yaw is scaled wrongly during turns but
                    # is drift free once the robot is straight again)
                    if abs(rate) < 0.08 and self.prev_odom is not None:
                        odom_psi = wrap(self.odom_yaw0 + self.odom_yaw_unwrapped)
                        gain = min(1.0, self.p['heading_blend_per_s'] * dt)
                        self.psi = wrap(self.psi + gain * wrap(odom_psi - self.psi))
        self.prev_gyro_stamp = stamp

    def on_adjacent_lane(self, t, side):

        self.t_adjacent_message = t

        if self.state == 'CHANGE':
            return

        if side in ('left', 'right'):
            self.adjacent_lane = side
            self.t_adjacent_lane = t

    def on_front(self, t, value):
        self.front = float(value)
        self.t_front = t

    def on_obstacle(self, t, detected):
        self.obstacle = bool(detected)
        self.t_obstacle = t

    def on_distance(self, t, value):
        self.distance = float(value)
        self.t_distance = t

    def on_side_clear(self, t, side, clear):
        self.side_clear[side] = (bool(clear), t)

    def on_lane(self, t, key, value):
        self.lane[key] = (value, t)
        if key == 'line_count':
            self.frame_seq += 1
            self.t_frame = t

    # ------------------------------------------------------------------
    # helpers
    # ------------------------------------------------------------------
    def active(self):
        return self.state in self.ACTIVE_STATES

    def is_fault(self):
        return self.state.startswith('FAULT_')

    def fresh(self, t, stamp, max_age=None):
        age = self.STALE_S if max_age is None else max_age
        return stamp is not None and (t - stamp) <= age

    def transition(self, state, detail):
        if state != self.state:
            self.log.append(f'{self.state} -> {state} | {detail}')
        self.state = state
        self.detail = detail

    def fault(self, state, detail):
        self.v_cmd = 0.0
        self.w_cmd = 0.0
        self.transition(state, detail)

    def run_frame(self):
        """Fused pose in the run frame: forward, lateral(left+), heading."""
        x0, y0, yaw0 = self.origin
        dx, dy = self.pos[0] - x0, self.pos[1] - y0
        forward = math.cos(yaw0) * dx + math.sin(yaw0) * dy
        lateral = -math.sin(yaw0) * dx + math.cos(yaw0) * dy
        return forward, lateral, wrap(self.psi - yaw0)

    def odom_heading_deg(self):
        if self.prev_odom is None:
            return math.nan
        return math.degrees(self.odom_yaw_unwrapped)

    def camera_center(self, t):
        """Lane-centre pixel for the current lane, or None if not trusted."""
        count, tc = self.lane['line_count']
        if not self.fresh(t, tc, self.CAMERA_MAX_AGE_S):
            return None
        center = None
        if count == 2:
            value, stamp = self.lane['visible_center']
            if self.fresh(t, stamp, self.CAMERA_MAX_AGE_S):
                center = value
        elif count == 3:
            value, stamp = self.lane[f'{self.lane_name}_center']
            if self.fresh(t, stamp, self.CAMERA_MAX_AGE_S):
                center = value
        if center is None or not math.isfinite(center):
            return None
        if not 0.0 <= center < 640.0:
            return None
        if abs(center - self.IMAGE_CENTER_PX) > self.CAMERA_GATE_PX:
            return None
        return center

    # ------------------------------------------------------------------
    # arming / disarming
    # ------------------------------------------------------------------
    def arm(self, t):
        if self.active():
            return False, 'already running; disable first'
        missing = []
        if not self.fresh(t, self.t_odom):
            missing.append('odom')
        if not self.fresh(t, self.t_imu):
            missing.append('imu')
        if not self.fresh(t, self.t_front):
            missing.append('front sonar')
        if self.p['avoidance_enabled'] and (
                not self.fresh(t, self.t_obstacle)
                or not self.fresh(t, self.t_distance)):
            missing.append('obstacle detector')
        if not (self.fresh(t, self.t_frame, self.CAMERA_MAX_AGE_S)
                and self.lane['line_count'][0] in (2, 3)):
            missing.append('lane camera')
        if missing:
            return False, 'missing or stale: ' + ', '.join(missing)
        if self.p['avoidance_enabled'] and (
                self.obstacle or (math.isfinite(self.front)
                                  and self.front <= self.detection_distance)):
            return False, ('an obstacle is already inside the avoidance '
                           'range; move the robot back to the start')
        self._reset_run()
        self.est_mode_imu = bool(self.p['use_imu_yaw'])
        x, y, yaw = self.odom
        self.pos = (x, y)
        self.psi = yaw
        self.origin = (x, y, yaw)
        self.odom_yaw0 = yaw
        self.odom_yaw_unwrapped = 0.0
        self.arm_time = t
        self.last_tick = t
        self.est_ready = True
        self.transition('ARMING', 'calibrating gyro bias, robot must be still')
        return True, 'arming'

    def disarm(self, reason='disabled by operator'):
        self.v_cmd = 0.0
        self.w_cmd = 0.0
        self.est_ready = False
        self.transition('DISARMED', reason)

    # ------------------------------------------------------------------
    # main loop
    # ------------------------------------------------------------------
    def tick(self, t):
        """Advance the controller. Returns (linear, angular) command."""
        dt = 0.025
        if self.last_tick is not None:
            dt = max(1e-3, min(0.2, t - self.last_tick))
        self.last_tick = t

        if self.state in ('DISARMED',) or self.is_fault():
            self.v_cmd = 0.0
            self.w_cmd = 0.0
            return 0.0, 0.0

        if not self.active() and self.state != 'FINISHED':
            return 0.0, 0.0

        if self.state == 'FINISHED':
            return self._brake_straight(dt)

        # --- safety supervision common to all active states --------------
        if not self.fresh(t, self.t_odom):
            self.fault('FAULT_ESTIMATION', 'odometry is stale')
            return 0.0, 0.0
        if not self.fresh(t, self.t_imu):
            self.fault('FAULT_ESTIMATION', 'IMU is stale')
            return 0.0, 0.0
        if not self.fresh(t, self.t_front):
            self.fault('FAULT_SONAR', 'front sonar is stale')
            return 0.0, 0.0
        if self.p['avoidance_enabled'] and (
                not self.fresh(t, self.t_obstacle)
                or not self.fresh(t, self.t_distance)):
            self.fault('FAULT_OBSTACLE_DATA', 'obstacle detector is stale')
            return 0.0, 0.0
        if math.isfinite(self.front):
            self.min_front_seen = min(self.min_front_seen, self.front)
        if (self.run_start is not None
                and t - self.run_start > self.p['max_run_duration_s']):
            self.fault('FAULT_TIMEOUT', 'run duration exceeded')
            return 0.0, 0.0

        if self.state == 'ARMING':
            return self._arming(t, dt)
        if self.state == 'FOLLOW':
            return self._follow(t, dt)
        if self.state == 'WAIT_SIDE':
            return self._wait_side(t, dt)
        if self.state == 'CHANGE':
            return self._change(t, dt)
        if self.state == 'BRAKE':
            return self._brake_obstacle(t, dt)
        if self.state == 'FINISHING':
            return self._finishing(t, dt)
        return 0.0, 0.0

    # ------------------------------------------------------------------
    def _ramp(self, target, dt):
        if target > self.v_cmd:
            self.v_cmd = min(target, self.v_cmd + self.p['accel_mps2'] * dt)
        else:
            self.v_cmd = max(target, self.v_cmd - self.p['decel_mps2'] * dt)

    def _arming(self, t, dt):
        self.v_cmd = 0.0
        self.w_cmd = 0.0
        if t - self.arm_time < self.GYRO_CALIBRATION_S:
            return 0.0, 0.0
        if self._bias_n >= 20:
            self.gyro_bias = self._bias_sum / self._bias_n
        else:
            self.gyro_bias = 0.0
        self.run_start = t
        self.trigger_armed = True
        self.transition(
            'FOLLOW',
            f'started in the right lane, gyro bias {self.gyro_bias:+.4f} rad/s')
        return 0.0, 0.0

    # ----- lane following ------------------------------------------------
    def _lane_following_command(self, t, dt, speed_cap):
        """Return (v_target, w) for camera lane following with fallbacks."""
        forward, lateral, heading = self.run_frame()
        p = self.p

        new_frame = self.frame_seq != self.last_frame_seq
        center = self.camera_center(t) if new_frame else None
        if new_frame:
            self.last_frame_seq = self.frame_seq
            if center is not None:
                e = (center - self.IMAGE_CENTER_PX) / self.IMAGE_CENTER_PX
                if not self.camera_valid:
                    self.e_f = e
                    self.e_prev = e
                    self.de_f = 0.0
                else:
                    frame_dt = 1.0 / 15.0
                    self.e_f += 0.6 * (e - self.e_f)
                    raw_de = (self.e_f - self.e_prev) / frame_dt
                    self.de_f += 0.5 * (clamp(raw_de, 3.0) - self.de_f)
                    self.e_prev = self.e_f
                self.camera_valid = True
                self.cam_error_px = center - self.IMAGE_CENTER_PX
                self.camera_ok_time = t
            else:
                self.camera_valid = False

        if self.camera_valid and self.camera_ok_time is not None \
                and t - self.camera_ok_time > self.CAMERA_MAX_AGE_S:
            self.camera_valid = False

        v_target = min(p['follow_speed_mps'], speed_cap)
        if self.camera_valid:
            w = (-p['kp_lane'] * self.e_f - p['kd_lane'] * self.de_f
                 - p['kh_lane'] * heading)
            slow = 1.0 - min(abs(self.e_f), 0.6)
            v_target *= max(p['min_speed_fraction'], slow)
            self.camera_loss_since = None
        else:
            # camera cannot see both boundaries: hold heading and use the
            # fused lateral estimate, creep, and stop if it lasts too long
            if self.camera_loss_since is None:
                self.camera_loss_since = t
            lost = t - self.camera_loss_since
            w = (-p['kh_lane'] * heading
                 - p['odom_lateral_gain'] * (lateral - self.lane_offset))
            v_target = min(v_target, 0.15) if lost > 0.4 else v_target
            self.cam_error_px = math.nan
            if lost > p['camera_fault_s']:
                self.fault('FAULT_CAMERA',
                           f'lane centre missing for {lost:.1f} s')
                return 0.0, 0.0
        w = clamp(w, p['omega_follow_max_rad_s'])
        return v_target, w

    def _maybe_rebase(self, t):
        """Use the camera as an absolute reference.

        While the robot drives steadily (camera error constant, almost no
        turning) its lateral speed is zero, so its heading IS the lane
        direction. Re-anchor the run-frame heading to that. If the camera
        error is also small, the robot is on the lane centre, so re-anchor
        the lateral position as well. This removes accumulated gyro/odometry
        drift and start-heading error before the next obstacle.
        """
        steady = (self.camera_valid and abs(self.e_f) < 0.25
                  and abs(self.de_f) < 0.15 and abs(self.w_cmd) < 0.10
                  and self.v_cmd > 0.05)
        if not steady:
            self.steady_since = None
            return
        if self.steady_since is None:
            self.steady_since = t
            return
        if t - self.steady_since < 1.0:
            return
        self.steady_since = t
        forward, lateral, heading = self.run_frame()
        centred = abs(self.e_f) < 0.06
        new_lateral = self.lane_offset if centred else lateral
        if abs(heading) > 0.15 or abs(new_lateral - lateral) > 0.10:
            return          # too far off to be explained by drift
        u = (math.cos(self.psi), math.sin(self.psi))
        n = (-math.sin(self.psi), math.cos(self.psi))
        self.origin = (self.pos[0] - forward * u[0] - new_lateral * n[0],
                       self.pos[1] - forward * u[1] - new_lateral * n[1],
                       self.psi)
        self.odom_yaw0 = wrap(self.psi - self.odom_yaw_unwrapped)
        self.rebases += 1

    def _slow_zone_cap(self, t):
        p = self.p
        cap = p['follow_speed_mps']
        zone, trig = p['slow_zone_m'], self.detection_distance
        d = self.distance
        if (not p['avoidance_enabled'] or zone <= trig
                or not self.fresh(t, self.t_distance, 0.5)):
            return cap
        if math.isfinite(d) and d < zone:
            frac = max(0.0, min(1.0, (d - trig) / (zone - trig)))
            low = min(self.nominal_change_speed(), cap)
            cap = low + frac * (cap - low)
        return cap


    def _lane_end_finish(self, t, dt, forward, lateral, heading):
        p = self.p
        count, stamp = self.lane['line_count']

        # Only consider lane disappearance near the expected finish.
        near_finish = forward >= p['track_length_m'] - 1.30

        fresh_camera = self.fresh(
            t, stamp, self.CAMERA_MAX_AGE_S)

        stable_heading = abs(heading) < 0.15
        stable_lateral = abs(lateral - self.lane_offset) < 0.12

        if self.finish_target is not None:
            if self.obstacle or not fresh_camera:
                self.fault('FAULT_CAMERA',
                           'Finish approach verification lost')
                return 0.0, 0.0

            if count in (2, 3) and self.camera_center(t) is not None:
                self.finish_target = None
                self.finish_loss_x = None
                return None

            remaining = self.finish_target - forward
            speed = max(self.v_cmd, abs(self.v_meas))
            braking = speed ** 2 / (2.0 * p['decel_mps2'])

            if remaining <= braking:
                self.mission_time = t - self.run_start
                self.transition('FINISHING',
                                'Camera + EKF finish reached')
                return self._finishing(t, dt)

            self._ramp(0.12, dt)
            self.w_cmd = clamp(
                -p['kh_lane'] * heading
                -p['odom_lateral_gain'] *
                (lateral - self.lane_offset),
                0.5)

            self.camera_valid = False
            self.cam_error_px = math.nan
            self.detail = (
                f'CAMERA + EKF FINISH | '
                f'Remaining: {remaining:.3f} m')

            return self.v_cmd, self.w_cmd

        valid_end = (
            near_finish and fresh_camera and count == 0
            and not self.obstacle
            and stable_heading and stable_lateral)

        if not valid_end:
            self.finish_loss_x = None
            return None

        if self.finish_loss_x is None:
            self.finish_loss_x = forward
            self.finish_loss_time = t
            self.finish_loss_frame = self.frame_seq
            return None

        if (t - self.finish_loss_time >= 0.25
                and self.frame_seq - self.finish_loss_frame >= 2):

            self.finish_target = p['track_length_m']

        return None

    def _follow(self, t, dt):
        p = self.p
        forward, lateral, heading = self.run_frame()

        if forward >= p['track_length_m']:
            self.mission_time = t - self.run_start
            self.transition(
                'FINISHING',
                f'finish distance reached, mission time {self.mission_time:.1f} s')
            return self._finishing(t, dt)

        # emergency stop: something is close and no avoidance is possible
        if (math.isfinite(self.front)
                and self.front < p['emergency_distance_m']):
            self.fault('FAULT_OBSTACLE',
                       f'front sonar {self.front:.2f} m inside emergency '
                       f'distance {p["emergency_distance_m"]:.2f} m')
            return 0.0, 0.0

        # re-arm logic after a lane change
        if not self.trigger_armed:
            front_clear = (not self.obstacle) and (
                not math.isfinite(self.front)
                or self.front > self.detection_distance + 0.10)
            if front_clear:
                if self.clear_since is None:
                    self.clear_since = t
            else:
                self.clear_since = None
            if (self.clear_since is not None and t - self.clear_since > 0.3
                    and forward - self.rearm_x >= p['rearm_distance_m']):
                self.trigger_armed = True

        if (p['avoidance_enabled'] and self.trigger_armed
                and self.obstacle):
            if self.changes_done >= int(p['max_lane_changes']):
                self.fault('FAULT_TOO_MANY_CHANGES',
                           'lane-change limit reached')
                return 0.0, 0.0
            return self._begin_change(t, dt)


        finish_command = self._lane_end_finish(
            t, dt, forward, lateral, heading)

        if finish_command is not None:
            return finish_command

        v_target, w = self._lane_following_command(t, dt,
                                                   self._slow_zone_cap(t))
        if self.is_fault():
            return 0.0, 0.0
        self._ramp(v_target, dt)
        self.w_cmd = w
        self._maybe_rebase(t)
        self.detail = (f'lane={self.lane_name}, cam={self.cam_error_px:+.0f}px, '
                       f'heading={math.degrees(heading):+.1f}deg')
        return self.v_cmd, self.w_cmd

    # ----- obstacle handling ---------------------------------------------
    def _target_side(self):
        return 'left' if self.lane_name == 'right' else 'right'

    def _camera_target_side(self, t):

        if not self.require_camera_lane:
            return self._target_side()

        if not self.fresh(
            t, self.t_adjacent_message, 0.35
        ):
            return None

        if not self.fresh(
            t, self.t_adjacent_lane, 1.5
        ):
            return None

        if self.adjacent_lane not in ('left', 'right'):
            return None

        if self.adjacent_lane == self.lane_name:
            return None

        return self.adjacent_lane

    def _begin_change(self, t, dt):

        p = self.p

        side = self._camera_target_side(t)

        if side is None:

            self.wait_since = t

            self.transition(
                'WAIT_SIDE',
                'Waiting for camera-confirmed adjacent lane'
            )

            return self._wait_side(t, dt)

        target_offset = (
            p['lane_width_m'] if side == 'left' else 0.0
        )

        if p['require_side_clear']:

            clear, stamp = self.side_clear[side]

            if not (self.fresh(t, stamp) and clear):

                self.wait_since = t

                self.transition(
                    'WAIT_SIDE',
                    'Waiting for clear adjacent lane'
                )

                return self._wait_side(t, dt)

        if self.require_camera_lane:

            self.log.append(
                f'Camera-confirmed adjacent lane: {side}'
            )

        return self._plan_and_start(
            t, dt, side, target_offset
        )

    def _plan_and_start(self, t, dt, side, target_offset):
        p = self.p
        forward, lateral, heading = self.run_frame()
        d = self.distance
        if not (self.fresh(t, self.t_distance, 0.5) and math.isfinite(d)):
            d = self.front
        if not math.isfinite(d):
            self.fault('FAULT_OBSTACLE_DATA',
                       'obstacle flagged but no valid sonar distance')
            return 0.0, 0.0

        v_now = max(self.v_cmd, abs(self.v_meas))
        plan = P.plan_lane_change(p, d, v_now, lateral, self.lane_offset,
                                  target_offset)
        plan.update(distance=d, side=side, v_now=v_now,
                    shift_total=target_offset - lateral)
        self.plan = plan
        if not plan['feasible']:
            self.transition('BRAKE', f'cannot avoid: {plan["reason"]}')
            return self._brake_obstacle(t, dt)

        self.change = {
            'side': side,
            'x0': forward,
            'y0': lateral,
            'total': target_offset - lateral,
            'length': plan['length'],
            'speed': plan['speed'],
            'target_offset': target_offset,
            'start': t,
        }
        self.transition(
            'CHANGE',
            f'obstacle at {d:.2f} m -> {side}; path {plan["length"]:.2f} m, '
            f'peak heading {math.degrees(plan["peak_heading"]):.0f}deg, '
            f'speed {plan["speed"]:.2f} m/s, '
            f'clearance {plan["clearance"] * 100:.0f} cm')
        return self._change(t, dt)

    def _wait_side(self, t, dt):

        self._ramp(0.0, dt)

        _, _, heading = self.run_frame()

        self.w_cmd = clamp(
            -self.p['kh_lane'] * heading,
            0.5
        )

        if (
            math.isfinite(self.front)
            and self.front < self.p['emergency_distance_m']
        ):

            self.fault(
                'FAULT_OBSTACLE',
                'Obstacle too close while waiting'
            )

            return 0.0, 0.0

        side = self._camera_target_side(t)

        if side is not None:

            clear, stamp = self.side_clear[side]

            verified_clear = (
                not self.p['require_side_clear']
                or (self.fresh(t, stamp) and clear)
            )

            if verified_clear:

                target_offset = (
                    self.p['lane_width_m']
                    if side == 'left'
                    else 0.0
                )

                if self.require_camera_lane:

                    self.log.append(
                        f'Camera-confirmed adjacent lane: {side}'
                    )

                return self._plan_and_start(
                    t, dt, side, target_offset
                )

        if t - self.wait_since > 5.0:

            self.fault(
                'FAULT_SIDE_BLOCKED',
                'No verified clear adjacent lane'
            )

            return 0.0, 0.0

        return self.v_cmd, self.w_cmd

    def _brake_obstacle(self, t, dt):
        self._ramp(0.0, dt)
        _, _, heading = self.run_frame()
        self.w_cmd = clamp(-self.p['kh_lane'] * heading, 0.5)
        if self.v_cmd < 0.005:
            reason = self.plan['reason'] if self.plan else 'unknown'
            self.fault('FAULT_OBSTACLE_TOO_CLOSE',
                       f'stopped safely, lane change not possible: {reason}')
            return 0.0, 0.0
        return self.v_cmd, self.w_cmd

    # ----- lane change -----------------------------------------------------
    def _change(self, t, dt):
        p = self.p
        c = self.change
        forward, lateral, heading = self.run_frame()
        progress = forward - c['x0']
        length = c['length']
        s = max(0.0, min(1.0, progress / length))
        f, df, ddf = P.quintic(s)
        total = c['total']
        y_des = c['y0'] + total * f
        slope = total * df / length
        theta_des = math.atan(slope)
        curvature = (total * ddf / length ** 2) / (1.0 + slope * slope) ** 1.5

        y_err = c['target_offset'] - lateral
        if progress >= length:
            if abs(y_err) < 0.06 and abs(heading) < 0.15:
                self.lane_name = c['side']
                self.adjacent_lane = None
                self.t_adjacent_lane = None
                self.lane_offset = c['target_offset']
                self.changes_done += 1
                self.trigger_armed = False
                self.clear_since = None
                self.rearm_x = forward
                self.camera_valid = False
                self.camera_loss_since = None
                self.transition(
                    'FOLLOW',
                    f'now in {self.lane_name} lane (lateral error '
                    f'{y_err * 100:+.1f} cm, heading '
                    f'{math.degrees(heading):+.1f}deg)')
                return self.v_cmd, self.w_cmd
        if (progress > length + 0.8
                or abs(lateral - y_des) > 0.20
                or abs(heading) > 1.30
                or t - c['start'] > 25.0):
            self.fault('FAULT_TRACKING',
                       f'S-curve tracking lost: progress {progress:.2f}/'
                       f'{length:.2f} m, lateral {lateral:+.3f} m, '
                       f'heading {math.degrees(heading):+.0f}deg')
            return 0.0, 0.0

        self._ramp(c['speed'], dt)
        w = (self.v_cmd * curvature
             + 1.8 * wrap(theta_des - heading)
             + 1.2 * (y_des - lateral))
        self.w_cmd = clamp(w, 2.0)
        self.detail = (f'change={c["side"]}, s={s:.2f}, lateral={lateral:+.3f} m, '
                       f'heading={math.degrees(heading):+.1f}deg')
        return self.v_cmd, self.w_cmd

    # ----- finish ----------------------------------------------------------
    def _finishing(self, t, dt):
        out = self._brake_straight(dt)
        if self.v_cmd < 0.005:
            self.transition(
                'FINISHED',
                f'mission time {self.mission_time:.1f} s, '
                f'{self.changes_done} lane changes')
        return out

    def _brake_straight(self, dt):
        self._ramp(0.0, dt)
        _, _, heading = self.run_frame()
        self.w_cmd = clamp(-self.p['kh_lane'] * heading, 0.5) \
            if self.v_cmd > 0 else 0.0
        return self.v_cmd, self.w_cmd

    # ------------------------------------------------------------------
    def status(self, t):
        forward, lateral, heading = self.run_frame()
        return {
            'state': self.state,
            'detail': self.detail,
            'lane': self.lane_name,
            'changes': self.changes_done,
            'rebases': self.rebases,
            'forward': forward,
            'lateral': lateral,
            'heading_fused_deg': math.degrees(heading),
            'heading_odom_deg': self.odom_heading_deg(),
            'v_cmd': self.v_cmd,
            'w_cmd': self.w_cmd,
            'v_meas': self.v_meas,
            'cam_px': self.cam_error_px,
            'cam_ok': bool(self.camera_valid),
            'front': self.front if math.isfinite(self.front) else None,
            'obstacle': bool(self.obstacle),
            'detect_range': self.detection_distance,
            'armed_trigger': bool(self.trigger_armed),
            'elapsed': (t - self.run_start) if (
                self.run_start is not None and self.mission_time is None)
            else (self.mission_time or 0.0),
            'mission_time': self.mission_time,
            'plan': ({k: (round(v, 4) if isinstance(v, float) else v)
                      for k, v in self.plan.items()}
                     if self.plan else None),
            'x': self.pos[0],
            'y': self.pos[1],
            'yaw': self.psi,
        }
