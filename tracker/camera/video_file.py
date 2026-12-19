"""Replay a recorded video at its own frame rate (open-loop vision testing)."""
from __future__ import annotations

import time

import cv2
import numpy as np

from ..utils.config import Config
from .base import CameraSource


class VideoFileSource(CameraSource):
    def __init__(self, cfg: Config) -> None:
        self._loop = cfg["camera.loop_video"]
        self._cap = cv2.VideoCapture(str(cfg["camera.source"]))
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open video {cfg['camera.source']}")
        self._period = 1.0 / (self._cap.get(cv2.CAP_PROP_FPS) or cfg["camera.fps"])
        self._next = time.monotonic()

    def read(self) -> np.ndarray | None:
        ok, frame = self._cap.read()
        if not ok and self._loop:
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self._cap.read()
        if not ok:
            return None
        self._next = max(self._next + self._period, time.monotonic() - self._period)
        time.sleep(max(0.0, self._next - time.monotonic()))
        return frame

    def close(self) -> None:
        self._cap.release()
