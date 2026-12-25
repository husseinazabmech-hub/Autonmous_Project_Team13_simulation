"""ROS 2 side of the Task 2 GUI.

Everything the GUI needs from ROS goes through `Task2Bridge`:
  * latest status / sonar / camera data (read with `snapshot()`),
  * `enable()` to arm / stop the controller,
  * `set_param()` / `fetch_params()` to change and read live parameters of
    the controller and detector nodes,
  * `estop()` which also publishes zero velocity directly.

The GUI never publishes velocity commands other than the E-STOP zero command.
"""

import json
import math
import threading
import time
from collections import deque

import rclpy
from geometry_msgs.msg import Twist
from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
from rcl_interfaces.srv import GetParameters, SetParameters
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data,
)
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, Imu, Range
from std_msgs.msg import Float32, String
from std_srvs.srv import SetBool

from ugv_control import task2_params as P

try:
    from cv_bridge import CvBridge
except Exception:          # pragma: no cover - cv_bridge is optional here
    CvBridge = None


def _to_parameter_value(value):
    pv = ParameterValue()
    if isinstance(value, bool):
        pv.type = ParameterType.PARAMETER_BOOL
        pv.bool_value = value
    elif isinstance(value, int):
        pv.type = ParameterType.PARAMETER_INTEGER
        pv.integer_value = int(value)
    else:
        pv.type = ParameterType.PARAMETER_DOUBLE
        pv.double_value = float(value)
    return pv


def _from_parameter_value(pv):
    if pv.type == ParameterType.PARAMETER_BOOL:
        return bool(pv.bool_value)
    if pv.type == ParameterType.PARAMETER_INTEGER:
        return int(pv.integer_value)
    if pv.type == ParameterType.PARAMETER_DOUBLE:
        return float(pv.double_value)
    return None


class Task2Bridge(Node):

    def __init__(self):
        super().__init__('task2_gui')
        self.lock = threading.Lock()
        self.status = {}
        self.status_rx = 0.0
        self.ranges = {'front': None, 'left': None, 'right': None}
        self.range_limits = {}                  # side -> (min, max)
        self.imu = {}
        self.odom = {}
        self._rx = {}                           # topic key -> deque of stamps
        self.detector_text = ''
        self.detector_rx = 0.0
        self.threshold = None
        self.lane_image = None
        self.rgb_image = None
        self.messages = deque(maxlen=200)       # text for the GUI log line
        self.fetched = {}                       # node -> {param: value}
        self.param_acks = deque(maxlen=200)     # (node, name, ok, reason)
        self.speed_history = deque(maxlen=900)  # (t, v_cmd, v_meas)
        self.cv = CvBridge() if CvBridge else None

        self.create_subscription(
            String, '/control/task2_fast/status', self.on_status, 10)
        for side in ('front', 'left', 'right'):
            self.create_subscription(
                Range, f'/sonar/{side}',
                lambda m, side=side: self.on_range(side, m), 10)
        self.create_subscription(
            Imu, '/imu/data', self.on_imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, '/odom', self.on_odom, 20)
        self.create_subscription(
            String, '/perception/obstacle/status', self.on_detector_text, 10)
        latched = QoSProfile(
            depth=1, reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            Float32, '/perception/obstacle/threshold', self.on_threshold,
            latched)
        self.create_subscription(
            Image, '/perception/lane_v2/image', self.on_lane_image, 2)
        self.create_subscription(
            Image, '/camera/image_raw', self.on_rgb_image, 2)

        self.stop_pub = self.create_publisher(Twist, '/cmd_vel', 10)
        self.enable_client = self.create_client(
            SetBool, '/task2_fast/enable')
        self.set_clients = {}
        self.get_clients = {}
        for node in (P.CONTROLLER_NODE, P.DETECTOR_NODE):
            self.set_clients[node] = self.create_client(
                SetParameters, f'/{node}/set_parameters')
            self.get_clients[node] = self.create_client(
                GetParameters, f'/{node}/get_parameters')

    # ---- subscriptions ----------------------------------------------------
    def on_status(self, msg):
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        with self.lock:
            self.status = data
            self.status_rx = time.monotonic()
            self.speed_history.append((
                time.monotonic(), data.get('v_cmd') or 0.0,
                data.get('v_meas') or 0.0))

    def _tick_rx(self, key):
        """Record a message arrival (caller holds the lock)."""
        q = self._rx.setdefault(key, deque(maxlen=60))
        q.append(time.monotonic())

    def on_range(self, side, msg):
        with self.lock:
            self.ranges[side] = float(msg.range)
            self.range_limits[side] = (float(msg.min_range),
                                       float(msg.max_range))
            self._tick_rx('sonar_' + side)

    def on_imu(self, msg):
        q = msg.orientation
        norm = q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z
        if norm > 1e-6:
            roll = math.atan2(2.0 * (q.w * q.x + q.y * q.z),
                              1.0 - 2.0 * (q.x * q.x + q.y * q.y))
            sinp = max(-1.0, min(1.0, 2.0 * (q.w * q.y - q.z * q.x)))
            pitch = math.asin(sinp)
            yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                             1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        else:                       # orientation not provided by the sensor
            roll = pitch = yaw = math.nan
        a, g = msg.linear_acceleration, msg.angular_velocity
        with self.lock:
            self.imu = {
                'ax': float(a.x), 'ay': float(a.y), 'az': float(a.z),
                'gx': float(g.x), 'gy': float(g.y), 'gz': float(g.z),
                'roll': math.degrees(roll), 'pitch': math.degrees(pitch),
                'yaw': math.degrees(yaw),
            }
            self._tick_rx('imu')

    def on_odom(self, msg):
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                         1.0 - 2.0 * (q.y * q.y + q.z * q.z))
        t = msg.twist.twist
        with self.lock:
            self.odom = {'x': float(p.x), 'y': float(p.y),
                         'yaw': math.degrees(yaw),
                         'v': float(t.linear.x), 'w': float(t.angular.z)}
            self._tick_rx('odom')

    def on_detector_text(self, msg):
        with self.lock:
            self.detector_text = msg.data
            self.detector_rx = time.monotonic()

    def on_threshold(self, msg):
        with self.lock:
            self.threshold = float(msg.data)

    def _image(self, msg):
        if self.cv is None:
            return None
        try:
            return self.cv.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        except Exception as exc:          # noqa: BLE001
            self.get_logger().warn(f'image conversion: {exc}',
                                   throttle_duration_sec=5.0)
            return None

    def on_lane_image(self, msg):
        image = self._image(msg)
        if image is not None:
            with self.lock:
                self.lane_image = image

    def on_rgb_image(self, msg):
        image = self._image(msg)
        if image is not None:
            with self.lock:
                self.rgb_image = image

    # ---- GUI API ----------------------------------------------------------
    def snapshot(self):
        with self.lock:
            now = time.monotonic()
            return {
                'status': dict(self.status),
                'status_age': now - self.status_rx if self.status_rx else None,
                'ranges': dict(self.ranges),
                'range_limits': dict(self.range_limits),
                'imu': dict(self.imu),
                'odom': dict(self.odom),
                'rates': self._rates(now),
                'detector_text': self.detector_text,
                'detector_age': (now - self.detector_rx
                                 if self.detector_rx else None),
                'threshold': self.threshold,
                'lane_image': (self.lane_image.copy()
                               if self.lane_image is not None else None),
                'rgb_image': (self.rgb_image.copy()
                              if self.rgb_image is not None else None),
                'speed_history': list(self.speed_history),
            }

    def _rates(self, now):
        """(rate in Hz, age of last message in s) per sensor key."""
        out = {}
        for key, q in self._rx.items():
            if not q:
                continue
            age = now - q[-1]
            span = q[-1] - q[0]
            rate = (len(q) - 1) / span if len(q) > 2 and span > 0 else None
            out[key] = (rate, age)
        return out

    def pop_messages(self):
        out = []
        while self.messages:
            out.append(self.messages.popleft())
        return out

    def pop_param_acks(self):
        out = []
        while self.param_acks:
            out.append(self.param_acks.popleft())
        return out

    def pop_fetched(self):
        with self.lock:
            out, self.fetched = self.fetched, {}
        return out

    def alive(self):
        """False once ROS has shut down (e.g. after Ctrl+C)."""
        return rclpy.ok()

    def services_ready(self):
        if not rclpy.ok():
            return {P.CONTROLLER_NODE: False, P.DETECTOR_NODE: False}
        return {
            P.CONTROLLER_NODE: self.set_clients[P.CONTROLLER_NODE]
            .service_is_ready(),
            P.DETECTOR_NODE: self.set_clients[P.DETECTOR_NODE]
            .service_is_ready(),
        }

    def enable(self, flag):
        if not self.enable_client.service_is_ready():
            self.messages.append(
                'Controller not running (service /task2_fast/enable not '
                'found). Start task2_fast first.')
            return
        request = SetBool.Request()
        request.data = bool(flag)
        future = self.enable_client.call_async(request)

        def done(fut):
            try:
                result = fut.result()
                self.messages.append(
                    ('Started: ' if flag else 'Stop: ') + result.message
                    if result.success else
                    'Refused: ' + result.message)
            except Exception as exc:      # noqa: BLE001
                self.messages.append(f'Service call failed: {exc}')
        future.add_done_callback(done)

    def estop(self):
        """Disarm the controller and publish zero velocity directly."""
        for _ in range(3):
            self.stop_pub.publish(Twist())
        if self.enable_client.service_is_ready():
            request = SetBool.Request()
            request.data = False
            self.enable_client.call_async(request)
        self.messages.append('E-STOP sent.')

    def set_param(self, node, name, value):
        client = self.set_clients.get(node)
        if client is None or not client.service_is_ready():
            self.param_acks.append(
                (node, name, False, f'/{node} is not running'))
            return
        request = SetParameters.Request()
        param = Parameter()
        param.name = name
        param.value = _to_parameter_value(value)
        request.parameters = [param]
        future = client.call_async(request)

        def done(fut):
            try:
                result = fut.result().results[0]
                self.param_acks.append(
                    (node, name, bool(result.successful), result.reason))
            except Exception as exc:      # noqa: BLE001
                self.param_acks.append((node, name, False, str(exc)))
        future.add_done_callback(done)

    def fetch_params(self, node, names):
        client = self.get_clients.get(node)
        if client is None or not client.service_is_ready():
            return False
        request = GetParameters.Request()
        request.names = list(names)
        future = client.call_async(request)

        def done(fut):
            try:
                values = fut.result().values
                data = {n: _from_parameter_value(v)
                        for n, v in zip(request.names, values)}
                with self.lock:
                    self.fetched[node] = data
            except Exception as exc:      # noqa: BLE001
                self.messages.append(f'Parameter read failed: {exc}')
        future.add_done_callback(done)
        return True


def finite_or_none(value):
    try:
        return value if value is not None and math.isfinite(value) else None
    except TypeError:
        return None
