"""Simulated pan-tilt head: MCU smoothing plus servo speed limit, lag, deadband and backlash."""
from __future__ import annotations

import threading
import time

from ..utils.config import Config
from .base import Actuator, Pose, PoseHistory
from .motion import MotionCore

STEP_S = 0.005


class SimActuator(Actuator):
    """Advances lazily whenever it is used, so tests can drive it with a fake clock."""

    def __init__(self, cfg: Config, clock=time.monotonic) -> None:
        self._sim, self._clock = cfg["sim"], clock
        axes = [cfg["control.pan"], cfg["control.tilt"]]
        self._core = MotionCore(limits=[(a["min_deg"], a["max_deg"]) for a in axes],
                                home=[a["home_deg"] for a in axes], slew=cfg["serial.mcu_slew_deg_s"])
        self._motor = list(self._core.home)     # servo horn
        self._camera = list(self._core.home)    # camera, after gear backlash
        self._reported, self._true = PoseHistory(), PoseHistory()
        self._lock = threading.RLock()
        self._t = clock()
        self._record()

    def _record(self) -> None:
        self._reported.add(self._t, tuple(self._core.pos))
        self._true.add(self._t, tuple(self._camera))

    def _advance(self) -> None:
        now = self._clock()
        s = self._sim
        while self._t + STEP_S <= now:
            self._t += STEP_S
            wanted = self._core.step(self._t)
            for i in range(2):
                gap = wanted[i] - self._motor[i]
                if abs(gap) > s["servo_deadband_deg"]:
                    top = s["servo_speed_deg_s"] * STEP_S
                    self._motor[i] += max(-top, min(top, gap * STEP_S / s["servo_tau_s"]))
                play = s["backlash_deg"] / 2    # the camera moves only once the gear slack is taken up
                self._camera[i] = min(max(self._camera[i], self._motor[i] - play), self._motor[i] + play)
            self._record()

    def command(self, pan: float, tilt: float, on_target: bool = False) -> None:
        with self._lock:
            self._advance()
            self._core.alive(self._t)
            self._core.set_target(pan, tilt, on_target)

    def pose(self) -> Pose:
        with self._lock:
            self._advance()
            return tuple(self._core.pos)

    def pose_at(self, t: float) -> Pose:
        with self._lock:
            self._advance()
        return self._reported.at(t)

    def true_pose_at(self, t: float) -> Pose:
        """Where the camera really pointed. Only the simulated camera may use this."""
        with self._lock:
            self._advance()
        return self._true.at(t)

    def home(self) -> None:
        with self._lock:
            self._advance()
            self._core.alive(self._t)
            self._core.go_home()

    def estop(self) -> None:
        with self._lock:
            self._advance()
            self._core.estop()

    def reset(self) -> None:
        with self._lock:
            self._advance()
            self._core.reset()

    @property
    def estopped(self) -> bool:
        return self._core.estopped

    def status(self) -> str:
        return "simulated"
