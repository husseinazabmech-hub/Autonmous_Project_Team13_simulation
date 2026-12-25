import math
import numpy as np


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class RobotEKF:
    """
    Differential-drive extended Kalman filter.

    State:
        [x, y, yaw, v, omega, gyro_bias]
    """

    def __init__(self):

        # Initial state estimate
        self.state = np.zeros(6)
        self.gyro_bias_locked = False

        # Initial state covariance
        self.P = np.diag([
            0.01**2,
            0.01**2,
            0.02**2,
            0.03**2,
            0.05**2,
            0.03**2
        ])

        # Process-noise spectral densities
        self.process_noise = np.diag([
            0.15**2,
            0.30**2,
            0.002**2
        ])

        # Wheel-odometry measurement covariance
        self.R_wheel = np.diag([
            0.02**2,
            0.06**2
        ])

        # Gyroscope measurement covariance
        self.R_gyro = np.array([
            [0.015**2]
        ])

    def lock_gyro_bias(self, bias, variance):

        self.state[5] = float(bias)
        self.state[4] = 0.0

        self.P[5, :] = 0.0
        self.P[:, 5] = 0.0
        self.P[5, 5] = float(variance)

        self.process_noise[2, 2] = 0.0
        self.gyro_bias_locked = True

    def predict(self, dt):

        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Invalid prediction interval")

        x, y, yaw, v, omega, bias = self.state

        # Midpoint heading
        mid = yaw + 0.5 * omega * dt

        c = math.cos(mid)
        s = math.sin(mid)

        # Nonlinear differential-drive motion model
        self.state = np.array([
            x + v * c * dt,
            y + v * s * dt,
            wrap_angle(yaw + omega * dt),
            v,
            omega,
            bias
        ])

        # Motion-model Jacobian
        F = np.eye(6)

        F[0, 2] = -v * s * dt
        F[0, 3] = c * dt
        F[0, 4] = -0.5 * v * s * dt**2

        F[1, 2] = v * c * dt
        F[1, 3] = s * dt
        F[1, 4] = 0.5 * v * c * dt**2

        F[2, 4] = dt

        # Map acceleration, angular acceleration
        # and bias disturbances into state uncertainty
        G = np.zeros((6, 3))

        G[0, 0] = 0.5 * c * dt
        G[1, 0] = 0.5 * s * dt
        G[3, 0] = 1.0

        G[2, 1] = 0.5 * dt
        G[4, 1] = 1.0

        G[5, 2] = 1.0

        # Discrete process noise
        Q = G @ self.process_noise @ G.T * dt

        # Covariance prediction
        self.P = F @ self.P @ F.T + Q

        self.P = 0.5 * (self.P + self.P.T)

    def update_wheel(self, linear_velocity,
                     angular_velocity):

        # In calibrated mode, use wheel velocity for
        # translation without trusting its turning scale.
        if self.gyro_bias_locked:

            H = np.zeros((1, 6))
            H[0, 3] = 1.0

            self._update(
                np.array([linear_velocity]),
                H,
                self.R_wheel[:1, :1]
            )

            return

        # Measurement: wheel-derived v and omega
        z = np.array([
            linear_velocity,
            angular_velocity
        ])

        H = np.zeros((2, 6))
        H[0, 3] = 1.0
        H[1, 4] = 1.0

        self._update(z, H, self.R_wheel)

    def update_gyro(self, gyro_z):

        # Gyroscope measurement = omega + bias
        z = np.array([gyro_z])

        H = np.zeros((1, 6))
        H[0, 4] = 1.0
        H[0, 5] = 1.0

        self._update(z, H, self.R_gyro)

    def _update(self, z, H, R):

        if not np.all(np.isfinite(z)):
            return

        # Innovation
        innovation = z - H @ self.state

        # Innovation covariance
        S = H @ self.P @ H.T + R

        # Kalman gain
        K = np.linalg.solve(
            S, H @ self.P
        ).T

        if self.gyro_bias_locked:
            K[5, :] = 0.0

        # State correction
        self.state += K @ innovation
        self.state[2] = wrap_angle(self.state[2])

        # Joseph covariance update
        I = np.eye(6)
        A = I - K @ H

        self.P = A @ self.P @ A.T + K @ R @ K.T

        self.P = 0.5 * (self.P + self.P.T)

    def get_state(self):
        return self.state.copy()


if __name__ == "__main__":

    ekf = RobotEKF()

    for _ in range(500):
        ekf.predict(0.02)
        ekf.update_wheel(0.3, 0.0)
        ekf.update_gyro(0.03)

    print("Estimated state:", ekf.get_state())
    print("Covariance diagonal:", np.diag(ekf.P))

    assert np.all(np.isfinite(ekf.state))
    assert np.allclose(ekf.P, ekf.P.T)
    assert np.min(np.linalg.eigvalsh(ekf.P)) >= -1e-10

    assert abs(ekf.state[0] - 3.0) < 0.1
    assert abs(ekf.state[1]) < 0.1
    assert abs(ekf.state[3] - 0.3) < 0.02
    assert abs(ekf.state[5] - 0.03) < 0.01

    print("EKF CORE TEST PASSED")
