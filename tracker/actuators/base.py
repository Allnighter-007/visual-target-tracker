"""Actuator interface, servo mirroring, and head-pose history."""
from __future__ import annotations

import threading
import time
from abc import ABC, abstractmethod
from bisect import bisect_right
from collections import deque

from ..utils.config import Config

Pose = tuple[float, float]


class PoseHistory:
    """Remembers recent head angles so a delayed frame can be matched with where the head *was*."""

    def __init__(self, seconds: float = 3.0) -> None:
        self._items: deque[tuple[float, float, float]] = deque()
        self._seconds = seconds
        self._lock = threading.Lock()

    def add(self, t: float, pose: Pose) -> None:
        with self._lock:
            self._items.append((t, *pose))
            while self._items[0][0] < t - self._seconds:
                self._items.popleft()

    def at(self, t: float) -> Pose | None:
        with self._lock:
            items = list(self._items)
        if not items:
            return None
        i = bisect_right(items, t, key=lambda item: item[0])
        if i == 0:
            return items[0][1:]
        if i == len(items):
            return items[-1][1:]
        (t0, p0, q0), (t1, p1, q1) = items[i - 1], items[i]
        k = (t - t0) / (t1 - t0)
        return p0 + k * (p1 - p0), q0 + k * (q1 - q0)


class ServoMap:
    """Logical angles (+pan right, +tilt down) <-> servo angles. Inversion mirrors about home.

    The limits in the config are logical angles; `servo_limits` gives what the MCU must enforce.
    """

    def __init__(self, cfg: Config) -> None:
        self._axes = [cfg["control.pan"], cfg["control.tilt"]]

    def convert(self, pose: Pose) -> Pose:
        """Mirroring is its own inverse, so this works in both directions."""
        return tuple(2 * a["home_deg"] - p if a["invert"] else p for a, p in zip(self._axes, pose))

    def servo_limits(self) -> list[tuple[float, float]]:
        """The logical limits as servo angles."""
        out = []
        for a in self._axes:
            lo, hi = a["min_deg"], a["max_deg"]
            out.append((2 * a["home_deg"] - hi, 2 * a["home_deg"] - lo) if a["invert"] else (lo, hi))
        return out


class Actuator(ABC):
    """All angles are logical degrees. The actuator is responsible for its own smoothing and limits."""

    @abstractmethod
    def command(self, pan: float, tilt: float, on_target: bool = False) -> None: ...

    @abstractmethod
    def pose(self) -> Pose:
        """Latest known head position."""

    @abstractmethod
    def pose_at(self, t: float) -> Pose:
        """Head position at a past time.monotonic() value."""

    @abstractmethod
    def estop(self) -> None: ...

    @abstractmethod
    def reset(self) -> None: ...

    def home(self) -> None:
        """Ask the hardware to go home by itself (used at shutdown)."""

    @property
    def ready(self) -> bool:
        """False while commands would have no effect."""
        return True

    @property
    def estopped(self) -> bool:
        """True if the hardware itself reports an emergency stop (for example, the button)."""
        return False

    def status(self) -> str:
        return "ok"

    def close(self) -> None: ...

    def park(self, home: Pose, timeout: float = 2.0) -> None:
        """Go home and wait briefly. Never moves after an emergency stop."""
        if self.estopped or not self.ready:
            return
        self.home()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline and max(abs(a - b) for a, b in zip(self.pose(), home)) > 1.0:
            time.sleep(0.05)
