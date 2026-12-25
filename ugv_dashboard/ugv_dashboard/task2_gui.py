#!/usr/bin/env python3
"""MCT443 Task 2 control GUI.

Start the Task 2 run, watch it, and change speeds, the obstacle-avoidance
range and the lane-keeping gains while it runs.

    ros2 run ugv_dashboard task2_gui

Every slider is generated from ugv_control/task2_params.py and sends a live
ROS 2 parameter update to the owning node (task2_fast or
obstacle_detector_v2). Nothing in this window publishes velocity commands
except the E-STOP button (a zero command).
"""

import math
import signal
import subprocess
import sys
import threading
import time

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush, QColor, QFont, QImage, QPainter, QPen, QPixmap, QPolygonF,
)
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QDoubleSpinBox, QFrame, QGridLayout, QGroupBox,
    QHBoxLayout, QLabel, QMainWindow, QPlainTextEdit, QProgressBar,
    QPushButton, QScrollArea, QSizePolicy, QSlider, QSplitter, QVBoxLayout,
    QWidget,
)

from ugv_control import task2_params as P

STYLE = """
QMainWindow, QWidget#root, QScrollArea { background: #151a23; }
QWidget { color: #e8edf5; font-size: 12px; }
QGroupBox {
    border: 1px solid #384354; border-radius: 8px; margin-top: 12px;
    padding: 10px 8px 6px 8px; font-weight: bold;
}
QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 5px; }
QPushButton {
    background: #34445b; border-radius: 6px; padding: 7px 10px;
}
QPushButton:hover { background: #48658a; }
QPushButton:pressed { background: #2478c7; }
QPushButton:disabled { background: #232b38; color: #7b8798; }
QSlider::groove:horizontal { background: #34445b; height: 6px; border-radius: 3px; }
QSlider::handle:horizontal {
    background: #39a0ed; width: 14px; margin: -5px 0; border-radius: 7px;
}
QDoubleSpinBox {
    background: #202733; border: 1px solid #384354; border-radius: 4px;
    padding: 2px 4px; min-width: 78px;
}
QPlainTextEdit { background: #10141b; border: 1px solid #384354; font-family: monospace; }
QProgressBar { background: #202733; color: #e8edf5; border: 1px solid #384354; border-radius: 5px; text-align: center; }
QProgressBar::chunk { background: #2e9e6b; }
QScrollArea { border: none; }
"""

STATE_COLORS = {
    'DISARMED': '#8a94a6', 'ARMING': '#e0a93b', 'FOLLOW': '#35d07f',
    'WAIT_SIDE': '#e0a93b', 'CHANGE': '#39a0ed', 'BRAKE': '#e0a93b',
    'FINISHING': '#35d07f', 'FINISHED': '#35d07f',
}

PRESETS = {
    'Safe': (0.20, 0.15),
    'Normal': (0.35, 0.22),
    'Fast': (0.50, 0.28),
    'Max': (0.60, 0.35),
}


def fmt(value, spec='{:.2f}', none='--'):
    try:
        if value is None or not math.isfinite(value):
            return none
        return spec.format(value)
    except (TypeError, ValueError):
        return none


# ---------------------------------------------------------------------------
class ParamControl(QWidget):
    """One live parameter: label, slider, spin box, status dot."""

    committed = Signal(str, str, object)       # node, name, value

    def __init__(self, spec, parent=None):
        super().__init__(parent)
        self.spec = spec
        self._lock = False
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(220)
        self._timer.timeout.connect(self._commit)

        layout = QGridLayout(self)
        layout.setContentsMargins(0, 1, 0, 1)
        layout.setHorizontalSpacing(6)
        self.dot = QLabel('●')
        self.dot.setFixedWidth(14)
        self._dot('#5b6577', 'not synchronised yet')
        self.label = QLabel(spec.label)
        self.label.setToolTip(spec.tip or spec.label)
        if spec.kind == 'bool':
            self.check = QCheckBox(spec.label)
            self.check.setToolTip(spec.tip)
            self.check.setChecked(bool(spec.default))
            self.check.toggled.connect(self._changed)
            layout.addWidget(self.dot, 0, 0)
            layout.addWidget(self.check, 0, 1, 1, 3)
            return
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.steps = max(1, int(round((spec.hi - spec.lo) / spec.step)))
        self.slider.setRange(0, self.steps)
        self.spin = QDoubleSpinBox()
        decimals = 0 if spec.kind == 'int' else max(
            0, min(4, -int(math.floor(math.log10(spec.step)))))
        self.spin.setDecimals(decimals)
        self.spin.setRange(spec.lo, spec.hi)
        self.spin.setSingleStep(spec.step)
        if spec.unit:
            self.spin.setSuffix(' ' + spec.unit)
        self.slider.valueChanged.connect(self._slider_moved)
        self.spin.valueChanged.connect(self._spin_changed)
        layout.addWidget(self.dot, 0, 0)
        layout.addWidget(self.label, 0, 1, 1, 2)
        layout.addWidget(self.spin, 0, 3)
        layout.addWidget(self.slider, 1, 1, 1, 3)
        self.set_value(spec.default)

    # --- helpers --------------------------------------------------------
    def _dot(self, color, tip):
        self.dot.setStyleSheet(f'color: {color};')
        self.dot.setToolTip(tip)

    def mark(self, state, tip=''):
        colors = {'ok': '#35d07f', 'pending': '#e0a93b',
                  'error': '#e5484d', 'idle': '#5b6577'}
        self._dot(colors.get(state, '#5b6577'), tip or state)

    def value(self):
        if self.spec.kind == 'bool':
            return self.check.isChecked()
        v = self.spin.value()
        return int(round(v)) if self.spec.kind == 'int' else float(v)

    def set_value(self, value, silent=True):
        if value is None:
            return
        self._lock = silent
        try:
            if self.spec.kind == 'bool':
                self.check.setChecked(bool(value))
            else:
                v = max(self.spec.lo, min(self.spec.hi, float(value)))
                self.spin.setValue(v)
                self.slider.setValue(int(round(
                    (v - self.spec.lo) / self.spec.step)))
        finally:
            self._lock = False

    # --- events ---------------------------------------------------------
    def _slider_moved(self, i):
        if self._lock:
            return
        v = self.spec.lo + i * self.spec.step
        self._lock = True
        self.spin.setValue(v)
        self._lock = False
        self._changed()

    def _spin_changed(self, v):
        if self._lock:
            return
        self._lock = True
        self.slider.setValue(int(round((v - self.spec.lo) / self.spec.step)))
        self._lock = False
        self._changed()

    def _changed(self, *_):
        if self._lock:
            return
        self.mark('pending', 'sending...')
        self._timer.start()

    def _commit(self):
        self.committed.emit(self.spec.node, self.spec.name, self.value())


# ---------------------------------------------------------------------------
class MapView(QWidget):
    """Top-down strip of the two-lane road (display only)."""

    X0, X1 = -5.7, 5.7
    Y0, Y1 = -0.75, 0.75
    START_X, START_Y = -5.2211, -0.2095

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(190)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,
                           QSizePolicy.Policy.Minimum)
        self.status = {}
        self.front = None
        self.trail = []
        self.detected_hits = []
        self.show_obstacles = True

    def update_state(self, status, front):
        self.status = status or {}
        self.front = front
        if status and status.get('state') in ('FOLLOW', 'CHANGE', 'ARMING',
                                              'WAIT_SIDE', 'BRAKE'):
            pt = self._world(status)
            if pt is not None and (not self.trail or math.hypot(
                    pt[0] - self.trail[-1][0], pt[1] - self.trail[-1][1])
                    > 0.02):
                self.trail.append(pt)
                self.trail = self.trail[-3000:]
        elif status and status.get('state') == 'DISARMED':
            self.trail = []
            self.detected_hits = []

        if (
            self.show_obstacles
            and status
            and status.get('obstacle')
            and status.get('state') in (
                'FOLLOW', 'WAIT_SIDE', 'CHANGE', 'BRAKE'
            )
            and front is not None
            and math.isfinite(front)
            and front > 0.0
        ):

            pt = self._world(status)

            threshold = status.get('detect_range') or 0.6

            if pt is not None and front <= threshold + 0.10:

                yaw = math.radians(
                    status.get('heading_fused_deg') or 0.0
                )

                distance = front + 0.2113

                hit = (
                    pt[0] + distance * math.cos(yaw),
                    pt[1] + distance * math.sin(yaw)
                )

                if not any(
                    math.hypot(
                        hit[0] - old[0],
                        hit[1] - old[1]
                    ) < 0.12
                    for old in self.detected_hits
                ):
                    self.detected_hits.append(hit)

                self.detected_hits = self.detected_hits[-200:]

        self.update()

    def _world(self, status):
        f, l = status.get('forward'), status.get('lateral')
        if f is None or l is None:
            return None
        return (self.START_X + f, self.START_Y + l)

    def _px(self, x, y):
        w, h = self.width(), self.height()
        px = (x - self.X0) / (self.X1 - self.X0) * (w - 20) + 10
        py = (1.0 - (y - self.Y0) / (self.Y1 - self.Y0)) * (h - 30) + 10
        return QPointF(px, py)

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor('#10141b'))
        tl, br = self._px(self.X0, self.Y1), self._px(self.X1, self.Y0)
        p.fillRect(QRectF(tl, br), QColor('#b6a98a'))

        for y in (0.419, 0.0, -0.419):
            p.setPen(QPen(QColor('#101010'), 2))
            p.drawLine(self._px(self.X0, y), self._px(self.X1, y))
        p.setPen(QPen(QColor('#101010'), 2))
        for x in (-5.0, 5.0):
            p.drawLine(self._px(x, 0.43), self._px(x, -0.43))

        p.setPen(QPen(QColor('#8a3b12'), 1))
        p.setBrush(QBrush(QColor(200, 110, 40, 190)))
        for x, y in (
            self.detected_hits if self.show_obstacles else []
        ):
            p.drawEllipse(self._px(x, y), 5.0, 5.0)

        if len(self.trail) > 1:
            p.setPen(QPen(QColor('#39a0ed'), 2))
            p.drawPolyline(QPolygonF([self._px(*pt) for pt in self.trail]))

        pt = self._world(self.status)
        if pt is not None:
            yaw = math.radians(self.status.get('heading_fused_deg') or 0.0)
            c, s = math.cos(yaw), math.sin(yaw)
            # sonar ray and avoidance-range arc
            detect = self.status.get('detect_range')
            p.setPen(QPen(QColor('#e5484d'), 1, Qt.PenStyle.DashLine))
            if detect:
                a = self._px(pt[0] + c * (0.2113 + detect) - s * 0.2,
                             pt[1] + s * (0.2113 + detect) + c * 0.2)
                b = self._px(pt[0] + c * (0.2113 + detect) + s * 0.2,
                             pt[1] + s * (0.2113 + detect) - c * 0.2)
                p.drawLine(a, b)
            if self.front is not None and math.isfinite(self.front):
                p.setPen(QPen(QColor('#ffd166'), 2))
                p.drawLine(self._px(pt[0] + c * 0.2113, pt[1] + s * 0.2113),
                           self._px(pt[0] + c * (0.2113 + self.front),
                                    pt[1] + s * (0.2113 + self.front)))
            poly = []
            for lx, ly in ((0.2116, 0.0858), (0.2116, -0.0858),
                           (-0.033, -0.0858), (-0.033, 0.0858)):
                poly.append(self._px(pt[0] + c * lx - s * ly,
                                     pt[1] + s * lx + c * ly))
            p.setPen(QPen(QColor('#ffffff'), 1))
            p.setBrush(QBrush(QColor('#2e9e6b')))
            p.drawPolygon(QPolygonF(poly))

        p.setPen(QColor('#8a94a6'))
        p.setFont(QFont('sans', 8))
        p.drawText(12, self.height() - 4,
                   'Estimated trajectory and sensor detections. '
                   'Orange: estimated obstacle hit. '
                   'Red: trigger range. Yellow: front sonar.')


class SpeedPlot(QWidget):
    def __init__(self):
        super().__init__()
        self.setMinimumHeight(110)
        self.history = []

    def update_history(self, history):
        self.history = history
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor('#10141b'))
        w, h = self.width() - 40, self.height() - 22
        p.setPen(QPen(QColor('#2a3342'), 1))
        for v in (0.2, 0.4, 0.6):
            y = 8 + h - v / 0.7 * h
            p.drawLine(34, int(y), 34 + w, int(y))
            p.setPen(QColor('#8a94a6'))
            p.drawText(2, int(y) + 4, f'{v:.1f}')
            p.setPen(QPen(QColor('#2a3342'), 1))
        if len(self.history) < 2:
            return
        t_end = self.history[-1][0]
        window = 30.0
        for idx, color in ((1, '#39a0ed'), (2, '#f5a524')):
            pts = [QPointF(34 + (1.0 - (t_end - r[0]) / window) * w,
                           8 + h - max(0.0, min(0.7, r[idx])) / 0.7 * h)
                   for r in self.history if t_end - r[0] <= window]
            p.setPen(QPen(QColor(color), 2))
            if len(pts) > 1:
                p.drawPolyline(QPolygonF(pts))
        p.setPen(QColor('#39a0ed'))
        p.drawText(40, self.height() - 4, 'commanded speed')
        p.setPen(QColor('#f5a524'))
        p.drawText(170, self.height() - 4, 'measured speed (m/s), last 30 s')


# ---------------------------------------------------------------------------
class SonarView(QWidget):
    """Top view of the robot with its three ultrasonic rays drawn to scale."""

    # sensor angle (deg, left positive) and a mount offset in the robot frame
    SENSORS = {'left': 45.0, 'front': 0.0, 'right': -45.0}
    COLORS = {'front': '#ffd166', 'left': '#39a0ed', 'right': '#f5a524'}

    def __init__(self):
        super().__init__()
        self.setMinimumSize(250, 170)
        self.ranges = {}
        self.limits = {}
        self.threshold = None

    def update_data(self, ranges, limits, threshold):
        self.ranges, self.limits, self.threshold = ranges, limits, threshold
        self.update()

    def paintEvent(self, _event):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.fillRect(self.rect(), QColor('#10141b'))
        w, h = self.width(), self.height()
        max_r = 4.0
        for side, (_lo, hi) in self.limits.items():
            if math.isfinite(hi):
                max_r = hi
        cx, cy = w / 2.0, h - 26.0
        scale = (h - 46.0) / max_r
        # range rings
        p.setPen(QPen(QColor('#2a3342'), 1))
        for r in (1.0, 2.0, 3.0, 4.0):
            if r <= max_r:
                p.drawArc(QRectF(cx - r * scale, cy - r * scale,
                                 2 * r * scale, 2 * r * scale),
                          30 * 16, 120 * 16)
                p.setPen(QColor('#6c7689'))
                p.drawText(int(cx + 4), int(cy - r * scale + 12), f'{r:.0f} m')
                p.setPen(QPen(QColor('#2a3342'), 1))
        if self.threshold:
            p.setPen(QPen(QColor('#e5484d'), 1, Qt.PenStyle.DashLine))
            r = self.threshold * scale
            p.drawArc(QRectF(cx - r, cy - r, 2 * r, 2 * r), 60 * 16, 60 * 16)
        for side, ang in self.SENSORS.items():
            value = self.ranges.get(side)
            a = math.radians(ang)
            dx, dy = -math.sin(a), -math.cos(a)
            color = QColor(self.COLORS[side])
            if value is None:
                p.setPen(QPen(QColor('#3a4455'), 1, Qt.PenStyle.DotLine))
                length = max_r * scale
            elif not math.isfinite(value):
                p.setPen(QPen(QColor('#3a4455'), 2))
                length = max_r * scale
            else:
                p.setPen(QPen(color, 3))
                length = min(value, max_r) * scale
            p.drawLine(QPointF(cx, cy), QPointF(cx + dx * length,
                                                cy + dy * length))
            if value is not None and math.isfinite(value):
                p.setBrush(QBrush(color))
                p.drawEllipse(QPointF(cx + dx * length, cy + dy * length),
                              4, 4)
                p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor('#ffffff'), 1))
        p.setBrush(QBrush(QColor('#2e9e6b')))
        p.drawRoundedRect(QRectF(cx - 9, cy - 14, 18, 28), 3, 3)
        p.setPen(QColor('#8a94a6'))
        p.setFont(QFont('sans', 8))
        p.drawText(6, 14, 'Ultrasonic rays (front, left 45°, right 45°); '
                   'red arc = avoidance range')


class HealthRow(QWidget):
    def __init__(self, name):
        super().__init__()
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.dot = QLabel('●')
        self.dot.setFixedWidth(14)
        self.name = QLabel(name)
        self.rate = QLabel('--')
        self.rate.setStyleSheet('color: #cfe3ff; font-weight: bold;')
        lay.addWidget(self.dot)
        lay.addWidget(self.name, 1)
        lay.addWidget(self.rate)
        self.set(None, None)

    def set(self, rate, age):
        if age is None:
            self.dot.setStyleSheet('color: #5b6577;')
            self.rate.setText('no data')
        elif age > 1.0:
            self.dot.setStyleSheet('color: #e5484d;')
            self.rate.setText(f'STALE {age:.1f} s')
        else:
            self.dot.setStyleSheet('color: #35d07f;')
            self.rate.setText('--' if rate is None else f'{rate:.0f} Hz')



class Task2Window(QMainWindow):

    def __init__(self, bridge):
        super().__init__()
        self.bridge = bridge
        self.controls = {}
        self.prev_state = None
        self.synced = {P.CONTROLLER_NODE: False, P.DETECTOR_NODE: False}
        self.last_fetch = {P.CONTROLLER_NODE: 0.0, P.DETECTOR_NODE: 0.0}
        self.task = 2
        self.adv_obstacle = []
        self.setWindowTitle('MCT443 | Mission Control (Task 1 + Task 2)')
        self.resize(1500, 960)
        self.setStyleSheet(STYLE)
        self._build()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(60)
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(120)
        self._preview_timer.timeout.connect(self.update_preview)
        self.select_task(2, from_node=True)
        self.update_preview()

    # ------------------------------------------------------------------
    def _build(self):
        root = QWidget()
        root.setObjectName('root')
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(8, 6, 8, 6)

        header = QHBoxLayout()
        title = QLabel('MCT443 | MISSION CONTROL')
        title.setStyleSheet('font-size: 20px; font-weight: bold;')
        self.conn_label = QLabel('● waiting for controller')
        self.conn_label.setStyleSheet('color: #e0a93b; font-weight: bold;')
        header.addWidget(title)
        header.addSpacing(18)
        self.task_buttons = {}
        for num, text in ((1, 'TASK 1  Lane following'),
                          (2, 'TASK 2  Obstacle avoidance')):
            b = QPushButton(text)
            b.setCheckable(True)
            b.setStyleSheet(
                'QPushButton{padding:7px 14px;font-weight:bold;}'
                'QPushButton:checked{background:#2478c7;}')
            b.clicked.connect(lambda _=False, n=num: self.select_task(n))
            header.addWidget(b)
            self.task_buttons[num] = b
        self.task_hint = QLabel('')
        self.task_hint.setStyleSheet('color: #e0a93b;')
        header.addSpacing(10)
        header.addWidget(self.task_hint)
        header.addStretch()
        header.addWidget(self.conn_label)
        outer.addLayout(header)

        split = QSplitter(Qt.Orientation.Horizontal)
        outer.addWidget(split, 1)
        split.addWidget(self._build_controls())
        split.addWidget(self._build_monitor())
        split.setStretchFactor(0, 0)
        split.setStretchFactor(1, 1)
        split.setSizes([500, 1000])

    def _build_controls(self):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMinimumWidth(470)
        holder = QWidget()
        holder.setObjectName('root')
        lay = QVBoxLayout(holder)

        # --- mission ---
        box = QGroupBox('RUN')
        g = QGridLayout(box)
        self.state_label = QLabel('DISARMED')
        self.state_label.setStyleSheet(
            'font-size: 24px; font-weight: bold; color: #8a94a6;')
        self.detail_label = QLabel('')
        self.detail_label.setWordWrap(True)
        self.timer_label = QLabel('0.0 s')
        self.timer_label.setStyleSheet('font-size: 20px; font-weight: bold;')
        g.addWidget(self.state_label, 0, 0, 1, 2)
        g.addWidget(self.timer_label, 0, 2, 1, 1, Qt.AlignmentFlag.AlignRight)
        g.addWidget(self.detail_label, 1, 0, 1, 3)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFormat('%p %')
        g.addWidget(self.progress, 2, 0, 1, 3)
        self.start_btn = QPushButton('START RUN')
        self.start_btn.setStyleSheet(
            'QPushButton{background:#1f8a5b;font-weight:bold;padding:10px;}'
            'QPushButton:hover{background:#27a76f;}'
            'QPushButton:disabled{background:#232b38;color:#7b8798;}')
        self.stop_btn = QPushButton('STOP')
        self.stop_btn.setStyleSheet(
            'QPushButton{background:#a86d1c;font-weight:bold;padding:10px;}'
            'QPushButton:hover{background:#c78323;}')
        self.estop_btn = QPushButton('E-STOP')
        self.estop_btn.setStyleSheet(
            'QPushButton{background:#c62828;font-weight:bold;padding:10px;}'
            'QPushButton:hover{background:#e53935;}')
        self.start_btn.clicked.connect(lambda: self.bridge.enable(True))
        self.stop_btn.clicked.connect(lambda: self.bridge.enable(False))
        self.estop_btn.clicked.connect(self.bridge.estop)
        g.addWidget(self.start_btn, 3, 0)
        g.addWidget(self.stop_btn, 3, 1)
        g.addWidget(self.estop_btn, 3, 2)
        self.reset_btn = QPushButton('Reset Gazebo world to start (experimental)')
        self.reset_btn.setToolTip(
            'Runs: gz service -s /world/task2_environment/control '
            '--reqtype gz.msgs.WorldControl ... reset all. Stop the run '
            'first. If your odometry does not reset, arming still uses the '
            'current pose as the start.')
        self.reset_btn.clicked.connect(self.reset_world)
        g.addWidget(self.reset_btn, 4, 0, 1, 3)
        lay.addWidget(box)

        # --- presets ---
        pbox = QGroupBox('SPEED PRESETS (lane / lane-change m/s)')
        ph = QHBoxLayout(pbox)
        for name, (f, c) in PRESETS.items():
            b = QPushButton(f'{name}\n{f:.2f} / {c:.2f}')
            b.clicked.connect(lambda _=False, f=f, c=c: self.apply_preset(f, c))
            ph.addWidget(b)
        lay.addWidget(pbox)

        # --- live parameters ---
        order = ['Speed', 'Obstacle', 'Lane keeping', 'Mission']
        titles = {'Speed': 'SPEEDS', 'Obstacle': 'OBSTACLE AVOIDANCE',
                  'Lane keeping': 'LANE KEEPING', 'Mission': 'MISSION'}
        advanced_box = QGroupBox('ADVANCED PARAMETERS')
        advanced_box.setCheckable(True)
        advanced_box.setChecked(False)
        adv_lay = QVBoxLayout(advanced_box)
        adv_container = QWidget()
        adv_inner = QVBoxLayout(adv_container)
        adv_inner.setContentsMargins(0, 0, 0, 0)
        adv_lay.addWidget(adv_container)
        adv_container.setVisible(False)
        advanced_box.toggled.connect(adv_container.setVisible)

        for group in order:
            specs = ([s for s in P.DETECTOR_SPECS if s.group == group]
                     + [s for s in P.CONTROLLER_SPECS if s.group == group])
            specs = [s for s in specs if s.name != 'avoidance_enabled']
            basic = [s for s in specs if s.basic]
            adv = [s for s in specs if not s.basic]
            if basic:
                gb = QGroupBox(titles[group])
                gl = QVBoxLayout(gb)
                for spec in basic:
                    gl.addWidget(self._control(spec))
                if group == 'Obstacle':
                    self.obstacle_box = gb
                    self.plan_label = QLabel('')
                    self.plan_label.setWordWrap(True)
                    self.plan_label.setStyleSheet(
                        'padding: 6px; border-radius: 6px; background: #202733;')
                    gl.addWidget(self.plan_label)
                lay.addWidget(gb)
            if adv:
                head = QLabel(titles[group].title())
                head.setStyleSheet('font-weight: bold; color: #8fb8e8; '
                                   'padding-top: 6px;')
                adv_inner.addWidget(head)
                made = [head]
                for spec in adv:
                    ctrl = self._control(spec)
                    adv_inner.addWidget(ctrl)
                    made.append(ctrl)
                if group == 'Obstacle':
                    self.adv_obstacle = made
        lay.addWidget(advanced_box)

        row = QHBoxLayout()
        reload_btn = QPushButton('Reload values from nodes')
        reload_btn.clicked.connect(self.resync)
        defaults_btn = QPushButton('Restore defaults')
        defaults_btn.clicked.connect(self.restore_defaults)
        row.addWidget(reload_btn)
        row.addWidget(defaults_btn)
        lay.addLayout(row)
        lay.addStretch(1)
        scroll.setWidget(holder)
        return scroll

    def _control(self, spec):
        ctrl = ParamControl(spec)
        ctrl.committed.connect(self.on_commit)
        self.controls[(spec.node, spec.name)] = ctrl
        return ctrl

    def _build_monitor(self):
        holder = QWidget()
        holder.setObjectName('root')
        lay = QVBoxLayout(holder)
        self.map = MapView()
        lay.addWidget(self.map)

        mid = QHBoxLayout()
        cams = QHBoxLayout()
        self.lane_view = QLabel('lane detector image')
        self.rgb_view = QLabel('camera image')
        for v in (self.lane_view, self.rgb_view):
            v.setMinimumSize(300, 225)
            v.setAlignment(Qt.AlignmentFlag.AlignCenter)
            v.setStyleSheet('background: #202733;')
            v.setSizePolicy(QSizePolicy.Policy.Expanding,
                            QSizePolicy.Policy.Expanding)
            cams.addWidget(v)
        mid.addLayout(cams, 3)

        tele = QGroupBox('TELEMETRY')
        tg = QGridLayout(tele)
        self.tele = {}
        fields = ['Lane', 'Lane changes', 'Forward', 'Lateral (fused)',
                  'Heading fused / odom', 'Camera error', 'Speed cmd / meas',
                  'Turn rate cmd', 'Obstacle', 'Avoid range']
        for i, name in enumerate(fields):
            tg.addWidget(QLabel(name), i, 0)
            val = QLabel('--')
            val.setStyleSheet('font-weight: bold; color: #cfe3ff;')
            tg.addWidget(val, i, 1)
            self.tele[name] = val
        mid.addWidget(tele, 2)
        lay.addLayout(mid, 1)

        # --- sensors: ultrasonic, IMU, wheel odometry, data health ----------
        sensors = QHBoxLayout()
        sbox = QGroupBox('ULTRASONIC')
        sl = QVBoxLayout(sbox)
        self.sonar_view = SonarView()
        sl.addWidget(self.sonar_view)
        self.sonar_labels = {}
        srow = QHBoxLayout()
        for side in ('left', 'front', 'right'):
            lab = QLabel(f'{side.title()}: --')
            lab.setStyleSheet('font-weight: bold; color: #cfe3ff;')
            srow.addWidget(lab)
            self.sonar_labels[side] = lab
        sl.addLayout(srow)
        sensors.addWidget(sbox, 3)

        ibox = QGroupBox('IMU')
        ig = QGridLayout(ibox)
        self.imu_labels = {}
        rows = [('Accel X', 'ax', 'm/s²'), ('Accel Y', 'ay', 'm/s²'),
                ('Accel Z', 'az', 'm/s²'), ('Gyro X', 'gx', '°/s'),
                ('Gyro Y', 'gy', '°/s'), ('Gyro Z (yaw rate)', 'gz', '°/s'),
                ('Roll', 'roll', '°'), ('Pitch', 'pitch', '°'),
                ('Yaw', 'yaw', '°')]
        for i, (name, key, unit) in enumerate(rows):
            ig.addWidget(QLabel(name), i, 0)
            val = QLabel('--')
            val.setStyleSheet('font-weight: bold; color: #cfe3ff;')
            ig.addWidget(val, i, 1)
            self.imu_labels[key] = (val, unit)
        sensors.addWidget(ibox, 2)

        obox = QGroupBox('WHEEL ODOMETRY / DATA HEALTH')
        og = QGridLayout(obox)
        self.odom_labels = {}
        for i, (name, key) in enumerate([('X', 'x'), ('Y', 'y'),
                                         ('Yaw', 'yaw'), ('Speed', 'v'),
                                         ('Turn rate', 'w')]):
            og.addWidget(QLabel(name), i, 0)
            val = QLabel('--')
            val.setStyleSheet('font-weight: bold; color: #cfe3ff;')
            og.addWidget(val, i, 1)
            self.odom_labels[key] = val
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        og.addWidget(line, 5, 0, 1, 2)
        self.health = {}
        for i, (key, name) in enumerate([
                ('sonar_front', 'Sonar front'), ('sonar_left', 'Sonar left'),
                ('sonar_right', 'Sonar right'), ('imu', 'IMU'),
                ('odom', 'Wheel odometry')]):
            row = HealthRow(name)
            og.addWidget(row, 6 + i, 0, 1, 2)
            self.health[key] = row
        sensors.addWidget(obox, 2)
        lay.addLayout(sensors)

        self.plot = SpeedPlot()
        lay.addWidget(self.plot)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(500)
        self.log.setMinimumHeight(110)
        lay.addWidget(self.log)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(holder)
        return scroll

    # ------------------------------------------------------------------
    def log_line(self, text):
        self.log.appendPlainText(f'[{time.strftime("%H:%M:%S")}] {text}')

    def apply_preset(self, follow, change):
        for name, value in (('follow_speed_mps', follow),
                            ('change_speed_mps', change)):
            ctrl = self.controls[(P.CONTROLLER_NODE, name)]
            ctrl.set_value(value)
            ctrl.mark('pending', 'sending...')
            self.on_commit(P.CONTROLLER_NODE, name, value)
        self.log_line(f'Preset applied: lane {follow:.2f} m/s, '
                      f'lane change {change:.2f} m/s')

    def restore_defaults(self):
        for (node, name), ctrl in self.controls.items():
            spec = ctrl.spec
            ctrl.set_value(spec.default)
            self.on_commit(node, name, spec.default)
        self.log_line('Defaults restored.')

    def resync(self):
        for node in self.synced:
            self.synced[node] = False
        self.log_line('Reading parameter values from the nodes...')

    def on_commit(self, node, name, value):
        self.bridge.set_param(node, name, value)
        self._preview_timer.start()

    def reset_world(self):
        cmd = ['gz', 'service', '-s', '/world/task2_environment/control',
               '--reqtype', 'gz.msgs.WorldControl',
               '--reptype', 'gz.msgs.Boolean', '--timeout', '3000',
               '--req', 'reset: {all: true}']

        def run():
            try:
                result = subprocess.run(cmd, capture_output=True, text=True,
                                        timeout=8)
                text = (result.stdout + result.stderr).strip()
                self.bridge.messages.append(
                    'World reset requested: ' + (text or 'ok'))
            except Exception as exc:      # noqa: BLE001
                self.bridge.messages.append(f'World reset failed: {exc}')
        threading.Thread(target=run, daemon=True).start()

    def current_values(self):
        values = dict(P.DEFAULTS)
        detection = P.DETECTOR_DEFAULTS['detection_distance_m']
        for (node, name), ctrl in self.controls.items():
            if node == P.CONTROLLER_NODE:
                values[name] = ctrl.value()
            elif name == 'detection_distance_m':
                detection = ctrl.value()
        return values, detection

    def select_task(self, num, from_node=False):
        running = self.prev_state in P_ACTIVE
        if running and not from_node:
            self.log_line('Stop the run before switching task.')
            self.task_buttons[self.task].setChecked(True)
            return
        self.task = int(num)
        for n, b in self.task_buttons.items():
            b.setChecked(n == self.task)
        task2 = self.task == 2
        self.obstacle_box.setVisible(task2)
        for w in self.adv_obstacle:
            w.setVisible(task2)
        self.controls[(P.CONTROLLER_NODE, 'change_speed_mps')].setVisible(task2)
        self.map.show_obstacles = task2
        self.map.trail = []
        self.map.update()
        self.task_hint.setText(
            '' if task2 else
            'Gazebo must be started with: competition.launch.py task:=1')
        if not from_node:
            self.bridge.set_param(P.CONTROLLER_NODE, 'avoidance_enabled',
                                  task2)
            self.log_line('Task 2: obstacle avoidance ON.' if task2 else
                          'Task 1: lane following only, obstacle avoidance OFF.')

    def update_sensors(self, snap):
        ranges, limits = snap['ranges'], snap['range_limits']
        self.sonar_view.update_data(ranges, limits, snap['threshold'])
        for side, lab in self.sonar_labels.items():
            r = ranges.get(side)
            lab.setText(f'{side.title()}: ' + (
                '--' if r is None else
                'no echo' if not math.isfinite(r) else f'{r:.2f} m'))
        imu = snap['imu']
        for key, (lab, unit) in self.imu_labels.items():
            v = imu.get(key)
            if v is not None and key in ('gx', 'gy', 'gz'):
                v = math.degrees(v)
            lab.setText('--' if v is None or not math.isfinite(v)
                        else f'{v:+.2f} {unit}')
        odom = snap['odom']
        for key, lab in self.odom_labels.items():
            v = odom.get(key)
            unit = {'x': 'm', 'y': 'm', 'yaw': '°', 'v': 'm/s',
                    'w': 'rad/s'}[key]
            lab.setText('--' if v is None else f'{v:+.3f} {unit}')
        rates = snap['rates']
        for key, row in self.health.items():
            rate, age = rates.get(key, (None, None))
            row.set(rate, age)

    def update_preview(self):
        if not hasattr(self, 'plan_label'):
            return
        values, detection = self.current_values()
        plan = P.preview_plan(values, detection)
        problems = P.check_consistency(values, detection)
        if plan['feasible']:
            text = (
                f'<b style="color:#35d07f">AVOIDANCE FEASIBLE</b> at '
                f'{detection * 100:.0f} cm: approach '
                f'{plan["v_at_trigger"]:.2f} m/s, path '
                f'{plan["length"]:.2f} m, peak heading '
                f'{math.degrees(plan["peak_heading"]):.0f}°, lane-change '
                f'speed {plan["speed"]:.2f} m/s, clearance '
                f'{plan["clearance"] * 100:.0f} cm.')
        else:
            text = (f'<b style="color:#e5484d">NOT FEASIBLE</b> at '
                    f'{detection * 100:.0f} cm: {plan["reason"]}. The robot '
                    f'would stop instead of avoiding.')
        for item in problems:
            text += f'<br><span style="color:#e0a93b">⚠ {item}</span>'
        self.plan_label.setText(text)

    # ------------------------------------------------------------------
    def to_pixmap(self, image, label):
        if image is None:
            return
        h, w = image.shape[:2]
        qimg = QImage(image.data, w, h, image.strides[0],
                      QImage.Format.Format_BGR888).copy()
        label.setPixmap(QPixmap.fromImage(qimg).scaled(
            label.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation))

    def refresh(self):
        alive = getattr(self.bridge, 'alive', lambda: True)
        if not alive():            # ROS is shutting down (Ctrl+C): close quietly
            self.timer.stop()
            self.close()
            return
        snap = self.bridge.snapshot()
        status = snap['status']
        age = snap['status_age']
        ready = self.bridge.services_ready()

        if age is not None and age < 1.0 and ready.get(P.CONTROLLER_NODE):
            self.conn_label.setText('● controller connected')
            self.conn_label.setStyleSheet('color: #35d07f; font-weight: bold;')
        else:
            self.conn_label.setText('● controller not found (start task2_fast)')
            self.conn_label.setStyleSheet('color: #e5484d; font-weight: bold;')

        # synchronise sliders with the nodes
        now = time.monotonic()
        for node, specs in ((P.CONTROLLER_NODE, P.CONTROLLER_SPECS),
                            (P.DETECTOR_NODE, P.DETECTOR_SPECS)):
            if ready.get(node) and not self.synced[node] \
                    and now - self.last_fetch[node] > 1.5:
                self.last_fetch[node] = now
                self.bridge.fetch_params(node, [s.name for s in specs])
            if not ready.get(node):
                self.synced[node] = False
        for node, values in self.bridge.pop_fetched().items():
            for name, value in values.items():
                if name == 'avoidance_enabled' and value is not None:
                    self.select_task(2 if value else 1, from_node=True)
                ctrl = self.controls.get((node, name))
                if ctrl is not None:
                    ctrl.set_value(value)
                    ctrl.mark('ok', 'value read from node')
            self.synced[node] = True
            self.log_line(f'Parameters read from /{node}.')
            self.update_preview()
        for node, name, ok, reason in self.bridge.pop_param_acks():
            ctrl = self.controls.get((node, name))
            if ctrl is not None:
                ctrl.mark('ok' if ok else 'error',
                          'applied' if ok else reason)
            if not ok:
                self.log_line(f'Parameter {name} rejected: {reason}')
        for line in self.bridge.pop_messages():
            self.log_line(line)

        self.update_sensors(snap)
        if not status:
            return
        state = status.get('state', '?')
        self.state_label.setText(state)
        color = STATE_COLORS.get(state, '#e5484d')
        self.state_label.setStyleSheet(
            f'font-size: 24px; font-weight: bold; color: {color};')
        self.detail_label.setText(status.get('detail', ''))
        if state != self.prev_state:
            self.log_line(f'{self.prev_state or "-"} -> {state}: '
                          f'{status.get("detail", "")}')
            self.prev_state = state
        running = state in P_ACTIVE
        self.start_btn.setEnabled(not running)

        mission = status.get('mission_time')
        elapsed = status.get('elapsed') or 0.0
        self.timer_label.setText(f'{(mission or elapsed):.1f} s')
        track = self.controls[(P.CONTROLLER_NODE, 'track_length_m')].value()
        self.progress.setValue(int(max(0.0, min(
            1.0, (status.get('forward') or 0.0) / track)) * 1000))

        t = self.tele
        t['Lane'].setText(str(status.get('lane', '--')))
        t['Lane changes'].setText(str(status.get('changes', 0)))
        t['Forward'].setText(fmt(status.get('forward'), '{:.2f} m'))
        t['Lateral (fused)'].setText(fmt(status.get('lateral'), '{:+.3f} m'))
        t['Heading fused / odom'].setText(
            f'{fmt(status.get("heading_fused_deg"), "{:+.1f}°")} / '
            f'{fmt(status.get("heading_odom_deg"), "{:+.1f}°")}')
        cam = status.get('cam_px')
        t['Camera error'].setText(
            fmt(cam, '{:+.0f} px') if status.get('cam_ok')
            else 'no valid lane centre')
        t['Speed cmd / meas'].setText(
            f'{fmt(status.get("v_cmd"), "{:.2f}")} / '
            f'{fmt(status.get("v_meas"), "{:.2f}")} m/s')
        t['Turn rate cmd'].setText(fmt(status.get('w_cmd'), '{:+.2f} rad/s'))
        ranges = snap['ranges']
        t['Obstacle'].setText('n/a (Task 1)' if self.task == 1 else (
            'DETECTED' if status.get('obstacle') else 'clear'))
        t['Avoid range'].setText(fmt(snap['threshold'], '{:.2f} m'))

        front = ranges.get('front')
        self.map.update_state(status, front)
        self.plot.update_history(snap['speed_history'])
        self.to_pixmap(snap['lane_image'], self.lane_view)
        self.to_pixmap(snap['rgb_image'], self.rgb_view)

    def closeEvent(self, event):
        self.timer.stop()
        event.accept()


P_ACTIVE = ('ARMING', 'FOLLOW', 'WAIT_SIDE', 'CHANGE', 'BRAKE', 'FINISHING')


def main(args=None):
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from ugv_dashboard.task2_bridge import Task2Bridge

    rclpy.init(args=args)
    bridge = Task2Bridge()
    executor = SingleThreadedExecutor()
    executor.add_node(bridge)
    thread = threading.Thread(target=executor.spin, daemon=True)
    thread.start()

    app = QApplication(sys.argv)
    # Ctrl+C in the terminal (or `ros2 launch` shutting down) closes the window
    signal.signal(signal.SIGINT, lambda *_: app.quit())
    signal.signal(signal.SIGTERM, lambda *_: app.quit())
    wake = QTimer()                 # lets Python handle signals while Qt runs
    wake.start(200)
    wake.timeout.connect(lambda: None)
    window = Task2Window(bridge)
    window.show()
    try:
        code = app.exec()
    finally:
        executor.shutdown()
        bridge.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        thread.join(timeout=2.0)
    sys.exit(code)


if __name__ == '__main__':
    main()
