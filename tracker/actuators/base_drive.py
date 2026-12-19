"""Optional wheeled-robot mode: the base turns and drives so the head can stay centred."""
from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from math import exp, radians

from ..control.pid import clamp
from ..types import State, TargetEstimate
from ..utils.config import Config

log = logging.getLogger(__name__)


class BaseActuator(ABC):
    @abstractmethod
    def cmd_vel(self, v: float, w: float) -> None:
        """Forward speed (m/s) and turn rate (rad/s, positive = left)."""


class LoggingBase(BaseActuator):
    """Stand-in until a motor driver exists: shows what would be sent."""

    def cmd_vel(self, v: float, w: float) -> None:
        log.debug("cmd_vel v=%.2f w=%.2f", v, w)


class FollowController:
    def __init__(self, cfg: Config) -> None:
        self._cfg, self._v, self._w = cfg, 0.0, 0.0

    def step(self, dt: float, state: State, est: TargetEstimate | None, pan: float, frame_h: int) -> tuple[float, float]:
        b = self._cfg["base"]
        if state is State.LOCKED and est is not None and est.visible:
            # Turn the body toward where the head looks; the head then comes back to straight ahead.
            self._w = clamp(-b["k_turn"] * radians(pan - self._cfg["control.pan.home_deg"]), -b["max_w"], b["max_w"])
            # Apparent size is the distance cue: smaller than the set-point means too far away.
            self._v = clamp(b["k_drive"] * (b["target_height_frac"] - est.h / frame_h), -b["max_v"], b["max_v"])
        elif state in (State.LOCKED, State.LOST, State.REACQUIRE):
            keep = exp(-dt / b["decay_s"])
            self._v, self._w = self._v * keep, self._w * keep
        else:
            self._v = self._w = 0.0         # stop, home and e-stop act at once
        return self._v, self._w
