"""Detector interface, id assignment, and the factory that picks detectors for a target."""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from math import hypot

import numpy as np

from ..types import Detection, TargetSpec
from ..utils.config import Config

log = logging.getLogger(__name__)


class Detector(ABC):
    gives_ids = False       # True if track_id is already filled in

    @abstractmethod
    def detect(self, frame: np.ndarray, spec: TargetSpec) -> list[Detection]: ...

    def reset(self) -> None:
        """Forget temporal state (called when the target changes)."""


class IdAssigner:
    """Nearest-neighbour ids for detectors without their own tracker.

    Works in world pixels (image position + head angle), so a fast pan does not scramble the ids.
    """

    def __init__(self, keep_s: float) -> None:
        self._keep_s = keep_s
        self._tracks: dict[int, tuple[float, float, float, str, float]] = {}   # x, y, size, class, last seen
        self._next = 1

    def assign(self, dets: list[Detection], shift: tuple[float, float], t: float) -> None:
        self._tracks = {k: v for k, v in self._tracks.items() if t - v[4] <= self._keep_s}
        pairs = []
        for i, d in enumerate(dets):
            for tid, (x, y, size, cls, seen) in self._tracks.items():
                dist = hypot(d.cx + shift[0] - x, d.cy + shift[1] - y)
                gate = max(size, d.w, d.h) * (1.0 + 2.0 * (t - seen))
                if cls == d.cls and dist < gate:
                    pairs.append((dist, i, tid))
        used: set[int] = set()
        for _, i, tid in sorted(pairs):
            if dets[i].track_id is None and tid not in used:
                dets[i].track_id = tid
                used.add(tid)
        for d in dets:
            if d.track_id is None:
                d.track_id = self._next
                self._next += 1
            self._tracks[d.track_id] = (d.cx + shift[0], d.cy + shift[1], max(d.w, d.h), d.cls, t)


class DetectorBank:
    """Creates detectors on first use (YOLO takes seconds to load) and runs the right ones."""

    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        self._cache: dict[str, Detector] = {}
        self._ids = IdAssigner(cfg["tracker.track_buffer_s"])
        self._spec: TargetSpec | None = None

    def _get(self, name: str) -> Detector:
        if name not in self._cache:
            log.info("loading detector '%s'", name)
            if name == "yolo":
                from .yolo import YoloDetector
                det: Detector = YoloDetector(self._cfg, self._cfg["detector.model"])
            elif name == "robot":
                from .yolo import YoloDetector
                det = YoloDetector(self._cfg, self._cfg["detector.robot_model"])
            elif name == "face":
                from .face_yunet import make_face_detector
                det = make_face_detector(self._cfg)
            elif name == "hsv":
                from .hsv import HsvDetector
                det = HsvDetector(self._cfg)
            elif name == "aruco":
                from .aruco import ArucoDetector
                det = ArucoDetector(self._cfg)
            else:
                raise ValueError(f"unknown detector '{name}'")
            self._cache[name] = det
        return self._cache[name]

    def _names(self, spec: TargetSpec) -> list[str]:
        if spec.kind == "any":
            return self._cfg["detector.any_sources"]
        if spec.kind == "robot":
            return ["aruco", "robot"] if self._cfg["detector.robot_model"] else ["aruco"]
        return [spec.kind]

    def detect(self, frame: np.ndarray, spec: TargetSpec, shift: tuple[float, float], t: float) -> list[Detection]:
        if spec.kind == "click":
            return []           # handled by the single-object tracker
        names = self._names(spec)
        if spec != self._spec:
            self._spec = spec
            for name in names:
                self._get(name).reset()
        dets: list[Detection] = []
        for name in names:
            detector = self._get(name)
            found = detector.detect(frame, spec)
            if len(names) > 1 or not detector.gives_ids:
                for d in found:
                    d.track_id = None       # ids from different sources would collide
            dets += found
        if any(d.track_id is None for d in dets):
            self._ids.assign(dets, shift, t)
        return dets

    def set_fps(self, fps: float) -> None:
        for det in self._cache.values():
            if hasattr(det, "set_fps"):
                det.set_fps(fps)
