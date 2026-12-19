"""Turns the target estimate and the current state into pan/tilt commands."""
from __future__ import annotations

from ..types import State, TargetEstimate
from ..utils.config import Config
from .pid import AxisPid, clamp

AXES = ("pan", "tilt")
Pose = tuple[float, float]


class SearchPattern:
    """Pan sweeps between the limits; tilt changes row at each end."""

    def __init__(self, cfg: Config, direction: float) -> None:
        self._cfg, self._dir, self._row = cfg, direction, 0

    def step(self, cmd: list[float], dt: float) -> list[float]:
        step = self._cfg["search.speed_deg_s"] * dt
        pan_cfg, tilt_cfg = self._cfg["control.pan"], self._cfg["control.tilt"]
        rows = self._cfg["search.tilt_rows_deg"]
        pan = cmd[0] + self._dir * step
        if not pan_cfg["min_deg"] < pan < pan_cfg["max_deg"]:
            self._dir = 1.0 if pan <= pan_cfg["min_deg"] else -1.0
            self._row = (self._row + 1) % len(rows)
        row = tilt_cfg["home_deg"] + rows[self._row]
        return [pan, cmd[1] + clamp(row - cmd[1], -step, step)]


class HeadController:
    """Called at a fixed rate. Holds position in every state that is not explicitly moving."""

    HOME_TOLERANCE_DEG = 1.0

    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        self.cmd: list[float] = [cfg[f"control.{a}.home_deg"] for a in AXES]
        self._pids = [AxisPid(), AxisPid()]
        self._state = State.IDLE
        self._epoch = -1
        self._entered = 0.0
        self._search: SearchPattern | None = None
        self._last_t_capture = 0.0
        self._ema: list[float] | None = None
        self._seen_side = 1.0

    def sync(self, pose: Pose) -> None:
        """Adopt the real head position (link down, MCU rebooted) so the command cannot run away from it."""
        self.cmd = list(pose)
        self._reset_filters()

    def jog(self, d_pan: float, d_tilt: float) -> None:
        self._apply([self.cmd[0] + d_pan, self.cmd[1] + d_tilt], None)

    def _reset_filters(self) -> None:
        for pid in self._pids:
            pid.reset()
        self._ema = None

    def _apply(self, wanted: list[float], max_step: float | None) -> None:
        for i, axis in enumerate(AXES):
            limits = self._cfg[f"control.{axis}"]
            if max_step is not None:
                wanted[i] = clamp(wanted[i], self.cmd[i] - max_step, self.cmd[i] + max_step)
            self.cmd[i] = clamp(wanted[i], limits["min_deg"], limits["max_deg"])

    def step(self, now: float, dt: float, state: State, epoch: int, est: TargetEstimate | None,
             pose: Pose) -> tuple[float, float]:
        """`est` from an older command generation (`epoch`) is ignored."""
        if (state, epoch) != (self._state, self._epoch):
            tracking = (State.LOCKED, State.LOST)
            if not (state in tracking and self._state in tracking and epoch == self._epoch):
                self._reset_filters()
            self._state, self._epoch, self._entered, self._search = state, epoch, now, None
        if est is not None and est.epoch != epoch:
            est = None
        max_step = min(self._cfg["control.max_step_deg"], self._cfg["control.slew_deg_s"] * dt)

        if state in (State.LOCKED, State.LOST) and est is not None and est.bearing is not None:
            if now - est.t_capture <= self._cfg["control.stale_s"]:
                self._track(now, dt, est, max_step)
        elif state is State.SEARCH and est is not None:
            # `est` proves the detector is loaded and looking; sweeping blind would skip the target.
            if now - self._entered >= self._cfg["search.delay_s"]:
                if self._search is None:
                    self._search = SearchPattern(self._cfg, self._seen_side)
                self._apply(self._search.step(self.cmd, dt), max_step)
        elif state is State.HOMING:
            self._apply([self._cfg[f"control.{a}.home_deg"] for a in AXES],
                        min(max_step, self._cfg["control.home_speed_deg_s"] * dt))
        return self.cmd[0], self.cmd[1]

    def at_home(self, pose: Pose) -> bool:
        return all(abs(p - self._cfg[f"control.{a}.home_deg"]) < self.HOME_TOLERANCE_DEG for a, p in zip(AXES, pose))

    def _track(self, now: float, dt: float, est: TargetEstimate, max_step: float) -> None:
        c = self._cfg["control"]
        side = est.bearing[0] - self.cmd[0] + est.rate[0]
        self._seen_side = 1.0 if side >= 0 else -1.0
        if c["prediction"]:
            # Aim where the target will be when the servo reacts. Comparing that with the *command*
            # (not with the old image) also removes the camera delay from the loop, which is what
            # makes Kp = 0.25 safe at 120+ ms of latency. See docs/TUNING.md.
            horizon = min(now - est.t_capture + c["actuator_lag_s"], c["max_predict_s"])
            errors = [est.bearing[i] + est.rate[i] * horizon - self.cmd[i] for i in range(2)]
            ff = [c["kff"] * est.rate[i] * dt if abs(est.rate[i]) > c["ff_min_rate_deg_s"] else 0.0 for i in range(2)]
        else:
            # Without prediction, each measured error may be used once only; repeating a stale one overshoots.
            if not est.visible or est.t_capture == self._last_t_capture:
                return
            self._last_t_capture = est.t_capture
            a = c["ema_alpha"]
            self._ema = list(est.err_deg) if self._ema is None else [
                old + a * (new - old) for old, new in zip(self._ema, est.err_deg)]
            errors, ff = self._ema, [0.0, 0.0]
        wanted = []
        for i, axis in enumerate(AXES):
            g = c[axis]
            saturated = not g["min_deg"] < self.cmd[i] < g["max_deg"]
            wanted.append(self.cmd[i] + self._pids[i].step(
                errors[i], g, dt * c["rate_hz"], c["derivative_alpha"], c["integral_limit_deg"], ff[i], saturated))
        self._apply(wanted, max_step)
