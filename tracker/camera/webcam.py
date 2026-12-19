"""USB webcam through OpenCV."""
from __future__ import annotations

import logging
import sys
import time

import cv2
import numpy as np

from ..utils.config import Config
from .base import CameraSource

log = logging.getLogger(__name__)


class WebcamSource(CameraSource):
    def __init__(self, cfg: Config) -> None:
        c = cfg["camera"]
        # DirectShow opens faster than the Windows default and supports exposure control.
        backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
        self._cap = cv2.VideoCapture(c["source"], backend)
        if not self._cap.isOpened():
            raise RuntimeError(f"cannot open camera {c['source']} (in use, unplugged, or no permission?)")
        for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, c["width"]), (cv2.CAP_PROP_FRAME_HEIGHT, c["height"]),
                            (cv2.CAP_PROP_FPS, c["fps"]), (cv2.CAP_PROP_BUFFERSIZE, 1)):
            self._cap.set(prop, value)
        self._lock_at = time.monotonic() + c["settle_s"] if c["lock_exposure"] else None
        self._exposure = c["exposure"]

    def _lock_exposure(self) -> None:
        """Freeze exposure and white balance: drifting colours break HSV thresholds."""
        cap = self._cap
        exposure = cap.get(cv2.CAP_PROP_EXPOSURE) if self._exposure is None else self._exposure
        manual = 1 if sys.platform.startswith("linux") else 0.25     # V4L2 and DirectShow use different codes
        ok = (cap.set(cv2.CAP_PROP_AUTO_EXPOSURE, manual) and cap.set(cv2.CAP_PROP_EXPOSURE, exposure)
              and cap.set(cv2.CAP_PROP_AUTO_WB, 0))
        if ok:
            log.info("exposure locked at %s", exposure)
        else:
            log.warning("this camera/driver does not allow locking exposure and white balance")

    def read(self) -> np.ndarray:
        if self._lock_at is not None and time.monotonic() > self._lock_at:
            self._lock_at = None
            self._lock_exposure()
        ok, frame = self._cap.read()
        if not ok:
            raise RuntimeError("camera stopped delivering frames")
        return frame

    def close(self) -> None:
        self._cap.release()
