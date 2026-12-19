"""Raspberry Pi Camera Module through picamera2 (not yet tested on real hardware)."""
from __future__ import annotations

import time

import numpy as np

from ..utils.config import Config
from .base import CameraSource


class PiCameraSource(CameraSource):
    def __init__(self, cfg: Config) -> None:
        from picamera2 import Picamera2     # only exists on Raspberry Pi OS

        c = cfg["camera"]
        self._cam = Picamera2()
        # picamera2's "RGB888" is BGR byte order in memory, which is what OpenCV wants.
        self._cam.configure(self._cam.create_video_configuration(
            main={"size": (c["width"], c["height"]), "format": "RGB888"},
            controls={"FrameRate": c["fps"]}, buffer_count=2))
        self._cam.start()
        if c["lock_exposure"]:
            time.sleep(c["settle_s"])
            meta = self._cam.capture_metadata()
            self._cam.set_controls({"AeEnable": False, "AwbEnable": False,
                                    "ExposureTime": int(c["exposure"] or meta["ExposureTime"]),
                                    "AnalogueGain": meta["AnalogueGain"], "ColourGains": meta["ColourGains"]})

    def read(self) -> np.ndarray:
        return self._cam.capture_array("main")

    def close(self) -> None:
        self._cam.stop()
        self._cam.close()
