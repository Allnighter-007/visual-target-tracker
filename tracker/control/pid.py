"""Velocity-form PD(I) for one axis."""
from __future__ import annotations


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class AxisPid:
    """Returns how far to move the command this tick, not an absolute output.

    A hobby servo already holds its position, so the command itself is the accumulator:
        theta[k+1] = clamp(theta[k] + Kp*e[k] + Kd*(e[k] - e[k-1]))
    Integral action is therefore built in, and Ki stays 0 by default (extra Ki only adds windup).
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._prev: float | None = None
        self._d = 0.0
        self._i = 0.0

    def step(self, error: float, gains: dict, ticks: float, d_alpha: float, i_limit: float,
             feed_forward: float = 0.0, saturated: bool = False) -> float:
        """`ticks` is elapsed time in nominal control periods, so tracking speed does not follow the loop rate."""
        raw_d = 0.0 if self._prev is None else error - self._prev
        self._prev = error
        self._d += d_alpha * (raw_d - self._d)          # filtered: a raw difference amplifies pixel noise
        if abs(error) < gains["deadband_deg"]:
            # Chasing errors smaller than the servo's own deadband/backlash makes it hunt.
            return feed_forward
        if gains["ki"] and not saturated:               # frozen while saturated: anti-windup
            self._i = clamp(self._i + error * ticks, -i_limit, i_limit)
        return (gains["kp"] * error + gains["ki"] * self._i) * ticks + gains["kd"] * self._d + feed_forward
