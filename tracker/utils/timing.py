"""Rate measurement and board temperature."""
from __future__ import annotations

import time
from pathlib import Path


class RateMeter:
    """Smoothed events per second."""

    def __init__(self, alpha: float = 0.1) -> None:
        self._alpha = alpha
        self._last: float | None = None
        self._period: float | None = None

    def tick(self, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        if self._last is not None:
            dt = now - self._last
            self._period = dt if self._period is None else self._period + self._alpha * (dt - self._period)
        self._last = now

    @property
    def hz(self) -> float:
        if not self._period or self._last is None:
            return 0.0
        # A stopped source must read as slow, not as its last good rate.
        return 1.0 / max(self._period, (time.monotonic() - self._last) / 2, 1e-6)


def cpu_temp_c() -> float | None:
    """Pi/Jetson temperature (throttling silently lowers FPS). None where unsupported."""
    try:
        return int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
    except (OSError, ValueError):
        return None
