"""Front-sonar obstacle decision logic (no ROS dependency).

Used by obstacle_detector_v2.py and by the offline simulator test.

Rules
-----
* An obstacle is DETECTED when `confirmation_frames` consecutive valid front
  sonar readings are at or below `detection_distance`.
* It is released when the reading rises above `detection_distance` plus
  `release_hysteresis`, or when the sonar goes stale or invalid.
* A fresh +inf reading means "no echo within sensor range": it counts as free
  space for the side sonars when the sensor's range covers the requested
  clearance. Unknown, stale, invalid and -inf readings never count as clear.
"""

import math

UNKNOWN, STALE, NO_ECHO, INVALID, VALID = (
    'UNKNOWN', 'STALE', 'NO_ECHO', 'INVALID', 'VALID')


class SonarSample:
    __slots__ = ('range', 'min_range', 'max_range', 't')

    def __init__(self, rng, min_range, max_range, t):
        self.range = float(rng)
        self.min_range = float(min_range)
        self.max_range = float(max_range)
        self.t = t


def classify(sample, now, timeout):
    """Return (state, distance) for one sonar sample."""
    if sample is None:
        return UNKNOWN, math.nan
    if now - sample.t > timeout:
        return STALE, math.nan
    d = sample.range
    if math.isinf(d) and d > 0:
        return NO_ECHO, math.inf
    if not math.isfinite(d):
        return INVALID, math.nan
    if d < sample.min_range or d > sample.max_range:
        return INVALID, math.nan
    return VALID, d


class ObstacleLogic:
    def __init__(self, detection_distance=0.60, confirmation_frames=2,
                 release_hysteresis=0.05, side_clearance=0.60,
                 sensor_timeout=0.50):
        self.detection_distance = detection_distance
        self.confirmation_frames = confirmation_frames
        self.release_hysteresis = release_hysteresis
        self.side_clearance = side_clearance
        self.sensor_timeout = sensor_timeout
        self.samples = {'front': None, 'left': None, 'right': None}
        self.count = 0
        self.detected = False

    def set(self, **kwargs):
        for key, value in kwargs.items():
            setattr(self, key, value)

    def on_sample(self, name, sample, now):
        """Store a new sonar sample. For the front sensor this also advances
        the confirmation counter exactly once per message."""
        self.samples[name] = sample
        if name == 'front':
            self._update_front(now)

    def _update_front(self, now):
        state, d = classify(self.samples['front'], now, self.sensor_timeout)
        limit = self.detection_distance + (
            self.release_hysteresis if self.detected else 0.0)
        if state == VALID and d <= limit:
            self.count = min(self.count + 1, max(1, self.confirmation_frames))
        else:
            self.count = 0
        self.detected = self.count >= self.confirmation_frames

    def refresh(self, now):
        """Call periodically so a silent sensor cannot leave a stale 'detected'
        or 'clear' result behind."""
        state, _ = classify(self.samples['front'], now, self.sensor_timeout)
        if state not in (VALID, NO_ECHO):
            self.count = 0
            self.detected = False

    def front_distance(self, now):
        state, d = classify(self.samples['front'], now, self.sensor_timeout)
        return state, d

    def side_clear(self, name, now):
        sample = self.samples[name]
        state, d = classify(sample, now, self.sensor_timeout)
        if state == VALID:
            return d >= self.side_clearance
        if state == NO_ECHO:
            return (math.isfinite(sample.min_range)
                    and math.isfinite(sample.max_range)
                    and 0.0 <= sample.min_range <= self.side_clearance
                    <= sample.max_range)
        return False

    def status_text(self, now):
        fs, fd = self.front_distance(now)
        ls, ld = classify(self.samples['left'], now, self.sensor_timeout)
        rs, rd = classify(self.samples['right'], now, self.sensor_timeout)
        return (f'front={fs} {fd:.3f}, left={ls}, right={rs}, '
                f'left_clear={self.side_clear("left", now)}, '
                f'right_clear={self.side_clear("right", now)}, '
                f'detected={self.detected}, count={self.count}')
