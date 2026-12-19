"""Python twin of the firmware's motion logic: limits, slew smoothing, watchdog, e-stop.

Used by the mock MCU, the simulator, and the direct-from-Pi PCA9685 driver.
Keep the behaviour in step with firmware/tracker_mcu/tracker_core.h.
"""
from __future__ import annotations

from dataclasses import dataclass, field

ST_MOVING, ST_ESTOP, ST_WATCHDOG, ST_ON_TARGET = 1, 2, 4, 8


@dataclass
class MotionCore:
    limits: list[tuple[float, float]] = field(default_factory=lambda: [(10.0, 170.0), (40.0, 140.0)])
    home: list[float] = field(default_factory=lambda: [90.0, 90.0])
    slew: float = 200.0          # deg/s
    tau: float = 0.025           # smoothing time constant, s
    watchdog_s: float = 0.5
    watchdog_home_s: float = 0.0

    def __post_init__(self) -> None:
        self.pos = list(self.home)
        self.target = list(self.home)
        self.estopped = False
        self.watchdog = False
        self.on_target = False
        self._homing = False
        self._last_cmd: float | None = None
        self._last_step: float | None = None

    def alive(self, now: float) -> None:
        self._last_cmd = now
        self.watchdog = False

    def set_target(self, pan: float, tilt: float, on_target: bool = False) -> None:
        self.on_target = on_target
        self._homing = False
        if not self.estopped:
            self.target = [min(max(v, lo), hi) for v, (lo, hi) in zip((pan, tilt), self.limits)]

    def go_home(self) -> None:
        self.set_target(*self.home)
        self._homing = True      # the host may disconnect right after this, so let the move finish

    def estop(self) -> None:
        self.estopped = True
        self.target = list(self.pos)

    def reset(self) -> None:
        self.estopped = False
        self.target = list(self.pos)     # never jump to a target from before the stop

    def step(self, now: float) -> tuple[float, float]:
        dt = 0.0 if self._last_step is None else min(max(now - self._last_step, 0.0), 0.05)
        self._last_step = now
        if self._last_cmd is not None and not self.estopped:
            silent = now - self._last_cmd
            if silent > self.watchdog_s and not self.watchdog and not self._homing:
                self.watchdog = True
                self.target = list(self.pos)
            if self.watchdog_home_s and silent > self.watchdog_home_s and not self._homing:
                self.go_home()
        for i in range(2):
            gap = self.target[i] - self.pos[i]
            move = gap * min(1.0, dt / self.tau)
            self.pos[i] += max(-self.slew * dt, min(self.slew * dt, move))
            if abs(self.target[i] - self.pos[i]) < 0.02:
                self.pos[i] = self.target[i]
        return self.pos[0], self.pos[1]

    @property
    def status(self) -> int:
        moving = any(abs(t - p) > 0.1 for t, p in zip(self.target, self.pos))
        return (ST_MOVING * moving | ST_ESTOP * self.estopped | ST_WATCHDOG * self.watchdog
                | ST_ON_TARGET * self.on_target)
