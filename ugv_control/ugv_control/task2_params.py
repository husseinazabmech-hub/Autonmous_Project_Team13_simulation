"""Task 2 tunable parameters and lane-change planning geometry.

This module has NO ROS dependency. It is shared by
  * ugv_control/task2_core.py   (the controller logic),
  * ugv_control/task2_fast.py   (the ROS 2 node, declares these parameters),
  * ugv_dashboard/task2_gui.py  (the GUI, builds its sliders from these specs).

Single source of truth: change a default or a range here and the node, the
`ros2 param` interface and the GUI all follow.
"""

import math
from dataclasses import dataclass

CONTROLLER_NODE = 'task2_fast'
DETECTOR_NODE = 'obstacle_detector_v2'


@dataclass(frozen=True)
class Spec:
    name: str
    default: object
    lo: float = 0.0
    hi: float = 0.0
    step: float = 0.01
    unit: str = ''
    group: str = ''
    label: str = ''
    tip: str = ''
    kind: str = 'float'          # 'float' | 'int' | 'bool'
    node: str = CONTROLLER_NODE  # which node owns the parameter
    basic: bool = True           # shown in the main GUI panel (else Advanced)


# ---------------------------------------------------------------------------
# Controller parameters (node: task2_fast). All can be changed while running.
# Speed parameters act immediately; planning parameters act at the next
# lane change.
# ---------------------------------------------------------------------------
CONTROLLER_SPECS = [
    # --- Speeds -----------------------------------------------------------
    Spec('follow_speed_mps', 0.35, 0.05, 0.60, 0.01, 'm/s', 'Speed',
         'Lane-following speed',
         'Cruise speed between obstacles. The simulated DiffDrive plugin is '
         'capped at 0.60 m/s.'),
    Spec('change_speed_mps', 0.22, 0.08, 0.50, 0.01, 'm/s', 'Speed',
         'Lane-change speed',
         'Speed while driving the S-shaped lane-change path. The planner '
         'lowers it automatically if the available gap needs it.'),
    Spec('accel_mps2', 0.50, 0.10, 1.50, 0.05, 'm/s²', 'Speed',
         'Acceleration limit',
         'Speed ramp-up rate. The simulated plugin limits to 0.5 m/s² '
         'regardless.', basic=False),
    Spec('decel_mps2', 0.50, 0.10, 1.50, 0.05, 'm/s²', 'Speed',
         'Braking limit', 'Speed ramp-down rate.', basic=False),
    Spec('min_speed_fraction', 0.45, 0.20, 1.00, 0.05, '', 'Speed',
         'Min speed in corrections',
         'In lane following the speed is reduced when the camera error is '
         'large, but never below this fraction of the lane speed.',
         basic=False),

    # --- Obstacle avoidance ------------------------------------------------
    Spec('slow_zone_m', 1.30, 0.30, 3.00, 0.05, 'm', 'Obstacle',
         'Slow-down zone start',
         'Distance at which the robot starts blending down to the '
         'lane-change speed. Set equal to the avoidance range to disable.'),
    Spec('emergency_distance_m', 0.22, 0.05, 0.60, 0.01, 'm', 'Obstacle',
         'Emergency stop distance',
         'If the front sonar reads less than this while following a lane, '
         'the robot stops (fault). Must be below the avoidance range.'),
    Spec('latency_comp_s', 0.15, 0.00, 0.50, 0.01, 's', 'Obstacle',
         'Sensor latency allowance',
         'Distance travelled during sonar rate + confirmation delay is '
         'subtracted from the measured gap when planning.', basic=False),
    Spec('gap_safety_m', 0.03, 0.00, 0.20, 0.01, 'm', 'Obstacle',
         'Gap safety margin',
         'The obstacle face is assumed this much closer than the sonar '
         'reports.', basic=False),
    Spec('obstacle_width_m', 0.40, 0.10, 0.60, 0.01, 'm', 'Obstacle',
         'Obstacle width', 'Obstacles fill one lane (0.40 m).',
         basic=False),
    Spec('obstacle_depth_m', 0.30, 0.05, 0.80, 0.05, 'm', 'Obstacle',
         'Assumed obstacle depth',
         'The sonar only sees the front face. The simulated obstacles are '
         '0.20 m deep.', basic=False),
    Spec('clearance_margin_m', 0.06, 0.02, 0.20, 0.005, 'm', 'Obstacle',
         'Required clearance to obstacle',
         'The planner picks the gentlest S-path whose body (including '
         'wheels) stays at least this far from the obstacle.', basic=False),
    Spec('max_change_length_m', 1.60, 0.50, 2.50, 0.05, 'm', 'Obstacle',
         'Max lane-change length',
         'Used when there is plenty of room. With a short avoidance range '
         'the planner uses a shorter, steeper path.', basic=False),
    Spec('omega_plan_limit_rad_s', 1.60, 0.50, 2.00, 0.05, 'rad/s',
         'Obstacle', 'Turn-rate limit for planning',
         'The path is slowed so the needed turn rate stays below this '
         '(simulated plugin max is 2.0 rad/s).', basic=False),
    Spec('alpha_plan_limit_rad_s2', 2.00, 0.50, 4.00, 0.10, 'rad/s²',
         'Obstacle', 'Turn-acceleration limit for planning',
         'The path is slowed so the needed turn acceleration stays below '
         'this (simulated plugin limit is 2.0 rad/s²).', basic=False),
    Spec('peak_heading_limit_rad', 0.95, 0.30, 1.30, 0.05, 'rad',
         'Obstacle', 'Max path heading',
         'Steepest allowed heading relative to the lane during a change.',
         basic=False),
    Spec('rearm_distance_m', 0.80, 0.20, 3.00, 0.05, 'm', 'Obstacle',
         'Re-arm distance',
         'After a lane change, a new obstacle trigger is accepted only '
         'after this much travel and a clear front view.', basic=False),
    Spec('max_lane_changes', 4, 1, 8, 1, '', 'Obstacle',
         'Max lane changes', 'Safety limit per run.', kind='int',
         basic=False),
    Spec('require_side_clear', True, kind='bool', group='Obstacle',
         label='Check target lane with side sonar',
         tip='Wait (stopped) if the side sonar sees something close in '
             'the target lane.', basic=False),

    # --- Lane keeping --------------------------------------------------------
    Spec('kp_lane', 0.80, 0.0, 3.0, 0.05, '', 'Lane keeping',
         'Camera gain (Kp)',
         'Steering per normalised camera error (pixels from image centre '
         '/ 320).'),
    Spec('kd_lane', 0.10, 0.0, 1.0, 0.01, '', 'Lane keeping',
         'Camera damping (Kd)', 'Derivative of the camera error.'),
    Spec('kh_lane', 1.20, 0.0, 4.0, 0.05, '', 'Lane keeping',
         'Heading hold gain (Kh)',
         'Steering per radian of fused heading error (IMU + odometry).'),
    Spec('omega_follow_max_rad_s', 0.80, 0.2, 2.0, 0.05, 'rad/s',
         'Lane keeping', 'Max steering rate (following)', '', basic=False),
    Spec('camera_fault_s', 1.50, 0.3, 5.0, 0.1, 's', 'Lane keeping',
         'Camera loss timeout',
         'Lane centre missing for longer than this stops the robot. '
         'Before that the robot holds heading and uses the odometry.',
         basic=False),
    Spec('odom_lateral_gain', 1.50, 0.0, 4.0, 0.1, 'rad/s per m',
         'Lane keeping', 'Odometry lateral gain (camera lost)',
         'Used only while the camera has no valid lane centre.',
         basic=False),

    # --- Task selection --------------------------------------------------
    Spec('avoidance_enabled', True, kind='bool', group='Mission',
         label='Obstacle avoidance (off = Task 1 lane following)',
         tip='Off: the obstacle detector is not required and no lane change '
             'is ever started, so the robot only follows its lane and '
             'finishes (Task 1). The front-sonar emergency stop stays on.',
         basic=False),
    # --- Mission -------------------------------------------------------------
    Spec('track_length_m', 10.00, 8.0, 12.0, 0.05, 'm', 'Mission',
         'Finish distance from start pose',
         'Run ends when the forward distance since arming reaches this.'),
    Spec('lane_width_m', 0.419, 0.30, 0.60, 0.001, 'm', 'Mission',
         'Lane centre separation', '0.419 m in the simulated world.',
         basic=False),
    Spec('max_run_duration_s', 120.0, 20.0, 600.0, 5.0, 's', 'Mission',
         'Run timeout', 'Safety time-out for one run.', basic=False),
    Spec('heading_blend_per_s', 0.15, 0.0, 1.0, 0.01, '1/s', 'Mission',
         'Gyro drift correction rate',
         'While driving straight the fused heading is pulled toward the '
         'wheel-odometry heading at this rate (removes gyro drift; does '
         'nothing during turns).', basic=False),
    Spec('use_imu_yaw', True, kind='bool', group='Mission',
         label='Fuse IMU gyro yaw with odometry',
         tip='Heading from the integrated gyro; position from odometry '
             'distance travelled along that heading. Corrects the '
             'wheel-odometry yaw scale error seen in Gazebo.',
         basic=False),
]

# ---------------------------------------------------------------------------
# Detector parameters (node: obstacle_detector_v2)
# ---------------------------------------------------------------------------
DETECTOR_SPECS = [
    Spec('detection_distance_m', 0.90, 0.20, 3.00, 0.01, 'm', 'Obstacle',
         'Obstacle avoidance range',
         'Front-sonar distance at which an obstacle is declared and the '
         'lane change is triggered.', node=DETECTOR_NODE),
    Spec('confirmation_frames', 2, 1, 6, 1, 'frames', 'Obstacle',
         'Detection confirmation frames',
         'Consecutive sonar readings (10 Hz) below the range required '
         'before triggering. Each frame costs 0.1 s of reaction time.',
         kind='int', node=DETECTOR_NODE, basic=False),
    Spec('release_hysteresis_m', 0.05, 0.0, 0.30, 0.01, 'm', 'Obstacle',
         'Release hysteresis',
         'Detection is released only above range + this value.',
         node=DETECTOR_NODE, basic=False),
    Spec('side_clearance_m', 0.60, 0.20, 2.00, 0.05, 'm', 'Obstacle',
         'Side clearance distance',
         'Side sonar must read at least this (or no echo) to call the '
         'target lane clear.', node=DETECTOR_NODE, basic=False),
]

ALL_SPECS = CONTROLLER_SPECS + DETECTOR_SPECS
SPEC_BY_NAME = {s.name: s for s in CONTROLLER_SPECS}
DET_SPEC_BY_NAME = {s.name: s for s in DETECTOR_SPECS}
DEFAULTS = {s.name: s.default for s in CONTROLLER_SPECS}
DETECTOR_DEFAULTS = {s.name: s.default for s in DETECTOR_SPECS}


def coerce(spec, value):
    """Return value converted to the spec type and clamped to its range."""
    if spec.kind == 'bool':
        return bool(value)
    if spec.kind == 'int':
        return int(max(spec.lo, min(spec.hi, round(float(value)))))
    return float(max(spec.lo, min(spec.hi, float(value))))


def check_consistency(p, detection_distance_m):
    """Cross-parameter checks. Returns a list of human-readable problems."""
    problems = []
    if p['emergency_distance_m'] >= detection_distance_m:
        problems.append(
            'Emergency stop distance must be smaller than the avoidance '
            'range.')
    if p['slow_zone_m'] < detection_distance_m:
        problems.append(
            'Slow-down zone must be at least the avoidance range.')
    if p['change_speed_mps'] > p['follow_speed_mps'] + 1e-9:
        problems.append(
            'Lane-change speed is above the lane-following speed.')
    return problems


# ---------------------------------------------------------------------------
# Lane-change geometry
# ---------------------------------------------------------------------------
# Robot footprint in the axle frame (x forward, y left), from the CAD meshes:
# chassis 0.2116 m ahead / 0.033 m behind the axle and 0.1716 m wide; wheels
# 0.0886 m diameter, 0.0308 m thick, outer face 0.1086 m from the centre line.
FRONT_OFFSET_M = 0.2113          # front sonar position ahead of the axle
FOOTPRINT = (
    (-0.033, 0.2116, -0.0858, 0.0858),     # chassis
    (-0.0443, 0.0443, 0.0778, 0.1086),     # left wheel
    (-0.0443, 0.0443, -0.1086, -0.0778),   # right wheel
)


def quintic(s):
    """Minimum-jerk blend f(s) and its first two derivatives, s in [0, 1]."""
    s = max(0.0, min(1.0, s))
    return (
        10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5,
        30 * s ** 2 - 60 * s ** 3 + 30 * s ** 4,
        60 * s - 180 * s ** 2 + 120 * s ** 3,
    )


F1_MAX = 1.875        # max of f'(s), at s = 0.5
F2_MAX = 5.7735       # max of |f''(s)|, at s = 0.2113 / 0.7887
F3_MID = 30.0         # |f'''(0.5)|, the turn-acceleration demand mid-path


def _rect_corners(rect, x, y, theta):
    c, s = math.cos(theta), math.sin(theta)
    x0, x1, y0, y1 = rect
    return [(x + c * lx - s * ly, y + s * lx + c * ly)
            for lx, ly in ((x0, y0), (x1, y0), (x1, y1), (x0, y1))]


def _gap_to_box(corners, theta, box):
    """Separating-axis gap between a rotated rectangle and an axis-aligned
    box. Positive = clear by at least this much, negative = overlap. It never
    over-estimates the true distance."""
    bx0, bx1, by0, by1 = box
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    gap = max(bx0 - max(xs), min(xs) - bx1, by0 - max(ys), min(ys) - by1)
    box_pts = ((bx0, by0), (bx1, by0), (bx1, by1), (bx0, by1))
    c, s = math.cos(theta), math.sin(theta)
    for ax, ay in ((c, s), (-s, c)):
        pc = [ax * p[0] + ay * p[1] for p in corners]
        pb = [ax * p[0] + ay * p[1] for p in box_pts]
        gap = max(gap, min(pb) - max(pc), min(pc) - max(pb))
    return gap


def path_clearance(length, total, y0, box, step=0.02):
    """Minimum clearance between the robot footprint and the obstacle box
    while following an S-path of the given length (axle frame, start x = 0)."""
    worst = math.inf
    p = 0.0
    end = max(length, box[1] + 0.06) + 0.05
    while p <= end:
        f, df, _ = quintic(min(p / length, 1.0))
        y = y0 + total * f
        theta = math.atan(total * df / length) if p < length else 0.0
        for rect in FOOTPRINT:
            worst = min(worst, _gap_to_box(
                _rect_corners(rect, p, y, theta), theta, box))
        p += step
    return worst


def plan_lane_change(p, distance_m, v_now, y_start, lane_offset,
                     target_offset):
    """Plan an S-shaped lane change around an obstacle seen at `distance_m`.

    The sonar sits 0.2113 m ahead of the axle and measures to the obstacle
    face. The obstacle is assumed to fill the lane the robot is in
    (`obstacle_width_m`, centred on `lane_offset`). The planner returns the
    gentlest path (longest length) that keeps `clearance_margin_m` between
    every part of the robot and the obstacle, then limits the speed so the
    needed turn rate and turn acceleration stay within the planning limits.

    Returns a dict: feasible, length, speed, peak_heading, omega_peak,
    clearance, reason.
    """
    out = {'feasible': False, 'length': 0.0, 'speed': 0.0,
           'peak_heading': 0.0, 'omega_peak': 0.0, 'clearance': 0.0,
           'reason': ''}
    total = target_offset - y_start
    span = abs(total)
    if span < 1e-3:
        out['reason'] = 'no lateral move requested'
        return out

    face = (FRONT_OFFSET_M + distance_m
            - v_now * p['latency_comp_s'] - p['gap_safety_m'])
    out['face'] = face
    if face <= FRONT_OFFSET_M:
        out['reason'] = 'obstacle too close to start a lane change'
        return out
    half = p['obstacle_width_m'] / 2.0
    box = (face, face + p['obstacle_depth_m'],
           lane_offset - half, lane_offset + half)
    margin = p['clearance_margin_m']

    l_heading = F1_MAX * span / math.tan(p['peak_heading_limit_rad'])
    l_max = max(p['max_change_length_m'], l_heading)

    def clear(length):
        return path_clearance(length, total, y_start, box)

    c_min = clear(l_heading)
    if c_min < margin:
        out['reason'] = (
            f'even the steepest allowed path ({l_heading:.2f} m long, '
            f'{math.degrees(p["peak_heading_limit_rad"]):.0f} deg) keeps '
            f'only {max(c_min, 0.0) * 100:.0f} cm clearance, need '
            f'{margin * 100:.0f} cm')
        out['length'] = l_heading
        out['clearance'] = c_min
        return out
    lo, hi = l_heading, l_max
    if clear(hi) >= margin:
        length = hi
    else:
        for _ in range(14):
            mid = 0.5 * (lo + hi)
            if clear(mid) >= margin:
                lo = mid
            else:
                hi = mid
        length = lo

    cap_w = p['omega_plan_limit_rad_s'] * length ** 2 / (F2_MAX * span)
    cap_a = math.sqrt(p['alpha_plan_limit_rad_s2'] * length ** 3
                      / (F3_MID * span))
    speed = min(p['change_speed_mps'], cap_w, cap_a)
    if speed < 0.08:
        out['reason'] = 'turn limits would need a speed below 0.08 m/s'
        out['length'] = length
        return out

    # the robot must already be slow enough when the high-curvature part of
    # the path begins (first 15 % of the path)
    v_early = math.sqrt(max(
        v_now ** 2 - 2.0 * p['decel_mps2'] * 0.15 * length, 0.0))
    if v_early > 1.15 * speed:
        out['reason'] = (
            f'approach speed {v_now:.2f} m/s is too high for a '
            f'{speed:.2f} m/s lane change; use a larger slow-down zone')
        out['length'] = length
        return out

    slope_peak = F1_MAX * span / length
    out.update(
        feasible=True,
        length=length,
        speed=speed,
        peak_heading=math.atan(slope_peak),
        omega_peak=speed * F2_MAX * span / length ** 2,
        clearance=clear(length),
        reason='ok',
    )
    return out


def preview_plan(p, detection_distance_m):
    """What the planner will do for an obstacle first seen at the avoidance
    range, starting from the right lane. Used by the GUI feasibility
    read-out and by the controller to size the slow-down zone."""
    zone = p['slow_zone_m']
    trial = plan_lane_change(
        p, detection_distance_m, p['change_speed_mps'], 0.0, 0.0,
        p['lane_width_m'])
    v_trigger = p['follow_speed_mps']
    if zone > detection_distance_m:
        v_trigger = min(p['follow_speed_mps'],
                        trial['speed'] if trial['feasible']
                        else p['change_speed_mps'])
    plan = plan_lane_change(
        p, detection_distance_m, v_trigger, 0.0, 0.0, p['lane_width_m'])
    plan['v_at_trigger'] = v_trigger
    return plan
