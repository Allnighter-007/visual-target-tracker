"""Pixel <-> angle conversion (pinhole camera)."""
from __future__ import annotations

from dataclasses import dataclass
from math import atan, degrees, radians, tan

import yaml

from ..utils.config import Config


@dataclass(frozen=True, slots=True)
class CameraModel:
    """Working in degrees makes the gains independent of resolution and lens."""
    width: int
    height: int
    fx: float
    fy: float

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float, vfov_deg: float) -> "CameraModel":
        return cls(width, height, (width / 2) / tan(radians(hfov_deg) / 2), (height / 2) / tan(radians(vfov_deg) / 2))

    @classmethod
    def from_config(cls, cfg: Config, width: int, height: int) -> "CameraModel":
        """`width`/`height` come from the real frame: webcams may ignore the requested size."""
        if cfg["camera.calibration"]:
            cal = yaml.safe_load(Config.resolve(cfg["camera.calibration"]).read_text())
            return cls(width, height, cal["fx"] * width / cal["width"], cal["fy"] * height / cal["height"])
        return cls.from_fov(width, height, cfg["camera.hfov_deg"], cfg["camera.vfov_deg"])

    # shortcut: pan and tilt are treated as independent. Far from level the true pan error is larger by
    # 1/cos(elevation), so tracking only gets slightly slower there. Use a full 3D ray if tilt exceeds ~50 deg.
    def pixel_to_angle(self, cx: float, cy: float) -> tuple[float, float]:
        """Angle from the frame centre to a pixel: (+right, +down) in degrees."""
        return (degrees(atan((cx - self.width / 2) / self.fx)), degrees(atan((cy - self.height / 2) / self.fy)))

    def angle_to_pixel(self, pan: float, tilt: float) -> tuple[float, float]:
        # Clamp: tan() blows up near 90 degrees for a target far outside the view.
        pan, tilt = (max(-80.0, min(80.0, a)) for a in (pan, tilt))
        return self.width / 2 + self.fx * tan(radians(pan)), self.height / 2 + self.fy * tan(radians(tilt))
