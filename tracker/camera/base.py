"""Camera interface."""
from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class CameraSource(ABC):
    """`read()` blocks for the next BGR frame, returns None at the end of a file, raises on failure."""

    @abstractmethod
    def read(self) -> np.ndarray | None: ...

    def close(self) -> None: ...


def open_camera(cfg, actuator) -> CameraSource:
    driver = cfg["camera.driver"]
    if driver == "sim":
        from .sim_camera import SimCamera
        return SimCamera(cfg, actuator)
    if driver == "video":
        from .video_file import VideoFileSource
        return VideoFileSource(cfg)
    if driver == "picam":
        from .picam import PiCameraSource
        return PiCameraSource(cfg)
    if driver == "webcam":
        from .webcam import WebcamSource
        return WebcamSource(cfg)
    raise ValueError(f"unknown camera.driver '{driver}'")
