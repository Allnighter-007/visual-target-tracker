"""Constant-velocity Kalman filter on the target's world bearing."""
from __future__ import annotations

from math import exp

import cv2
import numpy as np


class BearingKalman:
    """State [pan, tilt, v_pan, v_tilt] in degrees and deg/s.

    Why bearings and not pixels: when the head pans, a static target moves in the image. Filtering
    pixels would report that as target velocity. Adding the head angle first removes our own motion.
    """

    def __init__(self, measurement_std: float, accel_std: float) -> None:
        self._accel_var = accel_std ** 2
        self._kf = cv2.KalmanFilter(4, 2, 0, cv2.CV_64F)
        self._kf.measurementMatrix = np.eye(2, 4)
        self._kf.measurementNoiseCov = np.eye(2) * measurement_std ** 2
        self._t: float | None = None

    def reset(self, bearing: tuple[float, float], t: float) -> None:
        self._kf.statePost = np.array([[bearing[0]], [bearing[1]], [0.0], [0.0]])
        # Position is known, velocity is not: let the first few measurements set it.
        self._kf.errorCovPost = np.diag([1.0, 1.0, 900.0, 900.0])
        self._t = t

    def _predict(self, t: float, decay_tau: float | None) -> None:
        dt = max(0.0, t - self._t)
        self._t = t
        keep = exp(-dt / decay_tau) if decay_tau else 1.0
        self._kf.transitionMatrix = np.array(
            [[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, keep, 0], [0, 0, 0, keep]], dtype=np.float64)
        q = np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]]) * self._accel_var
        self._kf.processNoiseCov = np.kron(q, np.eye(2))
        self._kf.predict()

    def update(self, bearing: tuple[float, float], t: float) -> None:
        self._predict(t, None)
        self._kf.correct(np.array([[bearing[0]], [bearing[1]]], dtype=np.float64))

    def coast(self, t: float, decay_tau: float) -> None:
        """Advance without a measurement, slowing down so a lost target cannot drag the head away."""
        self._predict(t, decay_tau)
        self._kf.statePost = self._kf.statePre.copy()
        self._kf.errorCovPost = self._kf.errorCovPre.copy()

    @property
    def bearing(self) -> tuple[float, float]:
        return float(self._kf.statePost[0, 0]), float(self._kf.statePost[1, 0])

    @property
    def rate(self) -> tuple[float, float]:
        return float(self._kf.statePost[2, 0]), float(self._kf.statePost[3, 0])
