"""Data types passed between the pipeline stages."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class State(str, Enum):
    IDLE = "IDLE"
    SEARCH = "SEARCH"
    ACQUIRING = "ACQUIRING"
    LOCKED = "LOCKED"
    LOST = "LOST"
    REACQUIRE = "REACQUIRE"
    HOMING = "HOMING"
    SAFE = "SAFE"


@dataclass(slots=True)
class Detection:
    """One object seen in one frame. (cx, cy) is the box centre in pixels."""
    cx: float
    cy: float
    w: float
    h: float
    conf: float
    cls: str
    track_id: int | None = None
    distance_m: float | None = None

    @property
    def area(self) -> float:
        return self.w * self.h

    @property
    def xyxy(self) -> tuple[int, int, int, int]:
        return (int(self.cx - self.w / 2), int(self.cy - self.h / 2),
                int(self.cx + self.w / 2), int(self.cy + self.h / 2))


@dataclass(frozen=True, slots=True)
class TargetSpec:
    """What the user asked for. `kind` picks the detector."""
    kind: str                         # yolo | face | hsv | aruco | robot | any | click
    label: str
    classes: tuple[str, ...] = ()     # yolo class names
    colour: str | None = None         # hsv preset; None = every preset
    ball: bool = False                # hsv: require a round shape
    marker_id: int | None = None
    box: tuple[int, int, int, int] | None = None   # click: x, y, w, h


@dataclass(frozen=True, slots=True)
class TargetEstimate:
    """Vision output for one frame. Angles are logical head angles: +pan = right, +tilt = down.

    `bearing` is the direction of the target in the fixed world (head angle + angle in the image),
    so it does not change when only the camera moves.
    """
    t_capture: float
    epoch: int                        # command generation; stale results are ignored
    state: State
    visible: bool = False             # measured in this frame (not predicted)
    cx: float | None = None
    cy: float | None = None
    w: float = 0.0
    h: float = 0.0
    conf: float = 0.0
    track_id: int | None = None
    cls: str = ""
    distance_m: float | None = None
    err_deg: tuple[float, float] | None = None
    bearing: tuple[float, float] | None = None
    rate: tuple[float, float] = (0.0, 0.0)          # deg/s, world frame
