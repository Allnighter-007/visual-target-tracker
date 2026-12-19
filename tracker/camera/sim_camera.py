"""Virtual pan-tilt view: crops a window from a large world image at the simulated head angle."""
from __future__ import annotations

import importlib.util
import time
from math import pi, radians, sin
from pathlib import Path

import cv2
import numpy as np

from ..actuators.sim_actuator import SimActuator
from ..control.geometry import CameraModel
from ..utils.config import Config
from .base import CameraSource

MARGIN_DEG = 60          # world beyond 0..180 so the view never leaves the image
BGR = {"red": (30, 30, 210), "green": (50, 170, 40), "blue": (200, 90, 20), "yellow": (30, 210, 230),
       "orange": (20, 130, 240)}
# Photos that ship with the ultralytics package (x0, y0, x1, y1); used so YOLO and YuNet see real objects.
PHOTOS = {"person": ("zidane.jpg", (740, 40, 1140, 710)), "bus": ("bus.jpg", (0, 130, 810, 910))}


class SimCamera(CameraSource):
    def __init__(self, cfg: Config, actuator: SimActuator, clock=time.monotonic, realtime: bool = True) -> None:
        if not isinstance(actuator, SimActuator):
            raise ValueError("camera.driver 'sim' needs actuator 'sim'")
        c = cfg["camera"]
        self._w, self._h = c["width"], c["height"]
        cam = CameraModel.from_fov(self._w, self._h, c["hfov_deg"], c["vfov_deg"])
        self._ppd = radians(cam.fx)             # pixels per degree at the image centre
        self._sim, self._actuator, self._clock = cfg["sim"], actuator, clock
        self._period = 1.0 / c["fps"] if realtime else 0.0
        self._t0 = clock()
        rng = np.random.default_rng(1)
        self._world = self._make_world(rng)
        self._noise = [rng.normal(0, self._sim["noise"], (self._h, self._w, 3)).astype(np.int16) for _ in range(4)]
        self._count = 0
        self.targets = [dict(t) for t in self._sim["targets"]]
        self._sprites = [self._make_sprite(t) for t in self.targets]
        self._next = clock()        # after the slow setup, or the first frames would come in a burst

    def _make_world(self, rng: np.random.Generator) -> np.ndarray:
        """Greyish clutter: texture for the trackers, but no saturated colours."""
        side = int((180 + 2 * MARGIN_DEG) * self._ppd)
        coarse = rng.integers(70, 180, (side // 60, side // 60, 1), dtype=np.uint8)
        tint = rng.integers(0, 14, (side // 60, side // 60, 3), dtype=np.uint8)
        world = cv2.resize(cv2.add(np.repeat(coarse, 3, 2), tint), (side, side), interpolation=cv2.INTER_CUBIC)
        for _ in range(400):
            x, y = rng.integers(0, side, 2)
            w, h = rng.integers(20, 120, 2)
            g = int(rng.integers(50, 200))
            cv2.rectangle(world, (int(x), int(y)), (int(x + w), int(y + h)), (g, g, g), int(rng.choice([-1, 2])))
        return world

    def _make_sprite(self, t: dict) -> tuple[np.ndarray, np.ndarray] | None:
        """(image, mask), or None if the photo package is missing."""
        size = max(8, int(t["size_deg"] * self._ppd))
        if t["type"] == "ball":
            img = np.zeros((size, size, 3), np.uint8)
            mask = np.zeros((size, size), np.uint8)
            img[:] = BGR[t["colour"]]
            cv2.circle(mask, (size // 2, size // 2), size // 2 - 1, 255, -1)
            cv2.circle(img, (size // 3, size // 3), size // 8, tuple(min(255, v + 40) for v in BGR[t["colour"]]), -1)
            return img, mask
        if t["type"] == "marker":
            quiet = size // 6                   # the white border is required for detection
            code = cv2.aruco.generateImageMarker(
                cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), t["id"], size)
            img = cv2.copyMakeBorder(code, *[quiet] * 4, cv2.BORDER_CONSTANT, value=255)
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif t["type"] == "image":
            spec = importlib.util.find_spec("ultralytics")     # finds the folder without importing torch
            if spec is None:
                return None
            name, (x0, y0, x1, y1) = PHOTOS[t["asset"]]
            photo = cv2.imread(str(Path(spec.origin).parent / "assets" / name))
            if photo is None:
                return None
            crop = photo[y0:y1, x0:x1]
            img = cv2.resize(crop, (size * crop.shape[1] // crop.shape[0], size), interpolation=cv2.INTER_AREA)
        else:
            raise ValueError(f"unknown sim target type '{t['type']}'")
        return img, np.full(img.shape[:2], 255, np.uint8)

    def target_angles(self, t: dict, when: float) -> tuple[float, float]:
        s = when - self._t0
        return tuple(t[a] + t.get(f"{a}_amp", 0) * sin(2 * pi * s / t.get(f"{a}_period", 1)) for a in ("pan", "tilt"))

    def render(self, when: float) -> np.ndarray:
        """The view as it was at time `when`."""
        pan, tilt = self._actuator.true_pose_at(when)
        x0 = int(round((pan + MARGIN_DEG) * self._ppd - self._w / 2))
        y0 = int(round((tilt + MARGIN_DEG) * self._ppd - self._h / 2))
        view = self._world[y0:y0 + self._h, x0:x0 + self._w].copy()
        for t, sprite in zip(self.targets, self._sprites):
            if sprite is None or t.get("hidden"):
                continue
            img, mask = sprite
            h, w = mask.shape
            tp, tt = self.target_angles(t, when)
            left = int(round((tp + MARGIN_DEG) * self._ppd - w / 2)) - x0
            top = int(round((tt + MARGIN_DEG) * self._ppd - h / 2)) - y0
            l, u, r, d = max(left, 0), max(top, 0), min(left + w, self._w), min(top + h, self._h)
            if l >= r or u >= d:
                continue
            part = (slice(u - top, d - top), slice(l - left, r - left))
            cv2.copyTo(img[part], mask[part], view[u:d, l:r])
        self._count += 1
        return np.clip(view + self._noise[self._count % 4], 0, 255).astype(np.uint8)

    def read(self) -> np.ndarray:
        if self._period:
            self._next = max(self._next + self._period, self._clock() - self._period)
            time.sleep(max(0.0, self._next - self._clock()))
        # Rendering the past is the same as delaying the frame, without needing a buffer.
        return self.render(self._clock() - self._sim["latency_s"])
