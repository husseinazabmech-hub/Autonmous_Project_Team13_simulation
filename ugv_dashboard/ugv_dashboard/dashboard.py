
import sys
import threading
import math

import cv2
import rclpy

from rclpy.executors import SingleThreadedExecutor

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QLabel,
    QPushButton, QVBoxLayout, QHBoxLayout,
    QGridLayout, QGroupBox, QSlider
)

from ugv_dashboard.ros_node import UGVROSNode


class Dashboard(QMainWindow):

    def __init__(self, node):
        super().__init__()

        self.node = node
        self.keys = set()
        self.button_command = None
        self.linear_speed = 0.15
        self.angular_speed = 0.5

        self.setWindowTitle("MCT443 | UGV Control Center")
        self.resize(1250, 850)

        self.setStyleSheet("""
            QMainWindow { background: #151a23; }
            QWidget { color: #e8edf5; font-size: 13px; }
            QGroupBox {
                border: 1px solid #384354;
                border-radius: 8px;
                margin-top: 12px;
                padding: 12px;
                font-weight: bold;
            }
            QGroupBox::title {
                subcontrol-origin: margin;
                left: 12px;
                padding: 0 5px;
            }
            QLabel { padding: 3px; }
            QPushButton {
                background: #34445b;
                border-radius: 7px;
                padding: 10px;
                min-width: 65px;
            }
            QPushButton:hover { background: #48658a; }
            QPushButton:pressed { background: #2478c7; }
            QSlider::groove:horizontal {
                background: #34445b;
                height: 6px;
            }
            QSlider::handle:horizontal {
                background: #39a0ed;
                width: 14px;
                margin: -5px 0;
                border-radius: 7px;
            }
        """)

        self.build_ui()

        self.timer = QTimer(self)
        self.timer.timeout.connect(self.update_dashboard)
        self.timer.start(50)

    def build_ui(self):

        root = QWidget()
        self.setCentralWidget(root)

        main = QVBoxLayout(root)

        # Header
        header = QHBoxLayout()

        title = QLabel("MCT443 — UGV CONTROL CENTER")
        title.setStyleSheet("font-size: 23px; font-weight: bold;")

        self.connection = QLabel("● ROS CONNECTED")
        self.connection.setStyleSheet("color: #35d07f; font-weight: bold;")

        header.addWidget(title)
        header.addStretch()
        header.addWidget(self.connection)

        main.addLayout(header)

        # Camera displays
        cameras = QHBoxLayout()

        self.rgb_view = self.create_camera("RGB CAMERA")
        self.depth_view = self.create_camera("DEPTH CAMERA")

        cameras.addWidget(self.rgb_view)
        cameras.addWidget(self.depth_view)

        main.addLayout(cameras)

        # Sensor readings
        sensors = QGroupBox("ULTRASONIC SENSORS")
        sensor_layout = QGridLayout(sensors)

        self.sensor_labels = {}

        sensor_angles = [
            ("Left", "+45 deg"),
            ("Front", "0 deg"),
            ("Right", "-45 deg")
        ]

        for i, (name, angle) in enumerate(sensor_angles):

            label = QLabel("--")
            label.setAlignment(Qt.AlignmentFlag.AlignCenter)
            label.setStyleSheet(
                "font-size: 24px; font-weight: bold; color: #39a0ed;"
            )

            name_label = QLabel(f"{name} ({angle})")
            name_label.setAlignment(Qt.AlignmentFlag.AlignCenter)

            sensor_layout.addWidget(name_label, 0, i)
            sensor_layout.addWidget(label, 1, i)

            self.sensor_labels[name] = label

        main.addWidget(sensors)

        # Robot information
        status = QGroupBox("ROBOT STATUS")
        status_layout = QGridLayout(status)

        self.status_labels = {}

        fields = [
            "Position X", "Position Y",
            "Orientation", "Linear Velocity",
            "Angular Velocity", "Acceleration",
            "Gyroscope"
        ]

        for i, field in enumerate(fields):

            value = QLabel("--")
            status_layout.addWidget(QLabel(field), i // 3, (i % 3) * 2)
            status_layout.addWidget(value, i // 3, (i % 3) * 2 + 1)

            self.status_labels[field] = value

        main.addWidget(status)

        # Controls
        controls = QHBoxLayout()

        movement = QGroupBox("MANUAL CONTROL")
        movement_layout = QGridLayout(movement)

        self.add_control_button(
            movement_layout, "FORWARD (W)", "W", 0, 1
        )
        self.add_control_button(
            movement_layout, "LEFT (A)", "A", 1, 0
        )
        self.add_control_button(
            movement_layout, "STOP", "SPACE", 1, 1
        )
        self.add_control_button(
            movement_layout, "RIGHT (D)", "D", 1, 2
        )
        self.add_control_button(
            movement_layout, "BACKWARD (S)", "S", 2, 1
        )

        controls.addWidget(movement)

        settings = QGroupBox("SPEED SETTINGS")
        settings_layout = QVBoxLayout(settings)

        self.linear_value = QLabel("Linear: 0.15 m/s")
        self.linear_slider = QSlider(Qt.Orientation.Horizontal)
        self.linear_slider.setRange(5, 50)
        self.linear_slider.setValue(15)
        self.linear_slider.valueChanged.connect(
            self.change_linear_speed
        )

        self.angular_value = QLabel("Angular: 0.50 rad/s")
        self.angular_slider = QSlider(Qt.Orientation.Horizontal)
        self.angular_slider.setRange(10, 150)
        self.angular_slider.setValue(50)
        self.angular_slider.valueChanged.connect(
            self.change_angular_speed
        )

        settings_layout.addWidget(self.linear_value)
        settings_layout.addWidget(self.linear_slider)
        settings_layout.addWidget(self.angular_value)
        settings_layout.addWidget(self.angular_slider)

        controls.addWidget(settings)

        main.addLayout(controls)

        # Emergency stop
        self.emergency_button = QPushButton("EMERGENCY STOP")
        self.emergency_button.setMinimumHeight(55)
        self.emergency_button.setStyleSheet("""
            QPushButton {
                background: #c62828;
                color: white;
                font-size: 18px;
                font-weight: bold;
            }
            QPushButton:hover { background: #e53935; }
        """)

        self.emergency_button.clicked.connect(self.emergency_stop)

        main.addWidget(self.emergency_button)

    def create_camera(self, title):

        group = QGroupBox(title)
        layout = QVBoxLayout(group)

        label = QLabel("Waiting for camera...")
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setMinimumSize(400, 260)
        label.setStyleSheet("background: #202733;")

        layout.addWidget(label)

        group.image_label = label

        return group

    def add_control_button(self, layout, text, key, row, col):

        button = QPushButton(text)
        button.setMinimumHeight(45)

        if key == "SPACE":
            button.clicked.connect(self.emergency_stop)
        else:
            button.clicked.connect(
                lambda checked=False, k=key: self.set_movement_command(k)
            )

        layout.addWidget(button, row, col)

    def change_linear_speed(self, value):

        self.linear_speed = value / 100.0
        self.linear_value.setText(
            f"Linear: {self.linear_speed:.2f} m/s"
        )

    def change_angular_speed(self, value):

        self.angular_speed = value / 100.0
        self.angular_value.setText(
            f"Angular: {self.angular_speed:.2f} rad/s"
        )

    def set_movement_command(self, command):

        self.keys.clear()
        self.button_command = command

    def emergency_stop(self):

        self.keys.clear()
        self.button_command = None
        self.node.stop()

    def keyPressEvent(self, event):

        if event.isAutoRepeat():
            return

        key_map = {
            Qt.Key.Key_W: "W",
            Qt.Key.Key_A: "A",
            Qt.Key.Key_S: "S",
            Qt.Key.Key_D: "D"
        }

        if event.key() == Qt.Key.Key_Space:
            self.emergency_stop()
        elif event.key() in key_map:
            self.keys.add(key_map[event.key()])
        else:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, event):

        if event.isAutoRepeat():
            return

        key_map = {
            Qt.Key.Key_W: "W",
            Qt.Key.Key_A: "A",
            Qt.Key.Key_S: "S",
            Qt.Key.Key_D: "D"
        }

        if event.key() in key_map:
            self.keys.discard(key_map[event.key()])
        else:
            super().keyReleaseEvent(event)

    def focusOutEvent(self, event):

        self.keys.clear()
        self.button_command = None
        self.node.stop()
        super().focusOutEvent(event)

    def display_image(self, image, label, depth=False):

        if image is None:
            return

        try:
            if depth:
                image = cv2.normalize(
                    image, None, 0, 255, cv2.NORM_MINMAX
                )
                image = cv2.convertScaleAbs(image)
                image = cv2.applyColorMap(
                    image, cv2.COLORMAP_JET
                )

            height, width = image.shape[:2]

            qimage = QImage(
                image.data,
                width,
                height,
                image.strides[0],
                QImage.Format.Format_BGR888
            ).copy()

            pixmap = QPixmap.fromImage(qimage)

            label.setPixmap(
                pixmap.scaled(
                    label.size(),
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation
                )
            )

        except Exception as error:
            self.node.get_logger().error(str(error))

    def format_range(self, value):

        if value is None:
            return "Waiting..."

        if not math.isfinite(value):
            return "NO ECHO"

        return f"{value:.2f} m"

    def update_dashboard(self):

        # Read sensor data safely
        with self.node.lock:

            rgb = (
                self.node.rgb_image.copy()
                if self.node.rgb_image is not None else None
            )

            depth = (
                self.node.depth_image.copy()
                if self.node.depth_image is not None else None
            )

            front = self.node.front_range
            left = self.node.left_range
            right = self.node.right_range

            x, y = self.node.position
            yaw = self.node.yaw

            linear = self.node.linear_velocity
            angular = self.node.angular_velocity

            acceleration = self.node.acceleration
            gyro = self.node.angular_rate

        # Update cameras
        self.display_image(
            rgb, self.rgb_view.image_label
        )

        self.display_image(
            depth, self.depth_view.image_label, depth=True
        )

        # Update ultrasonic sensors
        for name, value in [
            ("Front", front),
            ("Left", left),
            ("Right", right)
        ]:
            self.sensor_labels[name].setText(
                self.format_range(value)
            )

        # Update robot status
        values = {
            "Position X": f"{x:.3f} m",
            "Position Y": f"{y:.3f} m",
            "Orientation": f"{yaw:.1f} deg",
            "Linear Velocity": f"{linear:.3f} m/s",
            "Angular Velocity": f"{angular:.3f} rad/s",
            "Acceleration": str(tuple(round(v, 2) for v in acceleration)),
            "Gyroscope": str(tuple(round(v, 2) for v in gyro))
        }

        for name, value in values.items():
            self.status_labels[name].setText(value)

        # Calculate movement command
        active = set(self.keys)

        if self.button_command is not None:
            active.add(self.button_command)

        forward = "W" in active
        backward = "S" in active
        left_turn = "A" in active
        right_turn = "D" in active

        linear_command = 0.0
        angular_command = 0.0

        if forward != backward:
            linear_command = (
                self.linear_speed if forward
                else -self.linear_speed
            )

        if left_turn != right_turn:
            angular_command = (
                self.angular_speed if left_turn
                else -self.angular_speed
            )

        self.node.move(linear_command, angular_command)

    def closeEvent(self, event):

        self.keys.clear()
        self.button_command = None
        self.timer.stop()
        self.node.stop()

        event.accept()


def main(args=None):

    rclpy.init(args=args)

    node = UGVROSNode()

    executor = SingleThreadedExecutor()
    executor.add_node(node)

    ros_thread = threading.Thread(
        target=executor.spin,
        daemon=True
    )
    ros_thread.start()

    app = QApplication(sys.argv)

    window = Dashboard(node)
    window.show()

    try:
        exit_code = app.exec()
    finally:
        node.stop()
        executor.shutdown()
        node.destroy_node()
        rclpy.shutdown()
        ros_thread.join(timeout=2.0)

    sys.exit(exit_code)


if __name__ == "__main__":
    main()
