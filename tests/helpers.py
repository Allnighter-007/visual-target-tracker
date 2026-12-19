"""Closed-loop simulation on a fake clock: the real vision and control code, but fast and repeatable."""
from __future__ import annotations

from dataclasses import dataclass, field

from tracker.actuators.sim_actuator import SimActuator
from tracker.camera.sim_camera import SimCamera
from tracker.commands.parser import parse
from tracker.control.controller import HeadController
from tracker.control.geometry import CameraModel
from tracker.detectors.base import DetectorBank
from tracker.target_manager import TargetManager
from tracker.types import State
from tracker.utils.config import Config


def sim_config(**overrides) -> Config:
    cfg = Config.load(mode="sim", use_local=False)
    for key, value in overrides.items():
        cfg[key.replace("__", ".")] = value
    return cfg


@dataclass
class SimLoop:
    cfg: Config
    t: float = 100.0
    log: list[dict] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.actuator = SimActuator(self.cfg, clock=lambda: self.t)
        self.camera = SimCamera(self.cfg, self.actuator, clock=lambda: self.t, realtime=False)
        self.cam = CameraModel.from_config(self.cfg, self.cfg["camera.width"], self.cfg["camera.height"])
        self.bank = DetectorBank(self.cfg)
        self.manager = TargetManager(self.cfg)
        self.controller = HeadController(self.cfg)

    def command(self, text: str) -> None:
        self.manager.track(parse(text, self.cfg).spec)

    def run(self, seconds: float) -> list[dict]:
        """Advance; returns this run's rows. `ex`/`ey` are the pixel error in the delivered frame."""
        dt = 1 / self.cfg["control.rate_hz"]
        start = len(self.log)
        for _ in range(round(seconds / dt)):
            self.t += dt
            frame = self.camera.read()
            t_cap = self.t - self.cfg["camera.latency_s"]
            pose = self.actuator.pose_at(t_cap - self.cfg["control.actuator_lag_s"])
            snap = self.manager.snapshot()
            ppd = self.cam.fx * 0.01745
            dets = self.bank.detect(frame, snap.spec, (pose[0] * ppd, pose[1] * ppd), t_cap) if snap.spec else []
            est = self.manager.update(dets, t_cap, pose, self.cam, snap.epoch, frame)
            snap = self.manager.snapshot()
            cmd = self.controller.step(self.t, dt, snap.state, snap.epoch, est, self.actuator.pose())
            self.actuator.command(*cmd)
            self.log.append({"t": self.t, "state": snap.state, "est": est, "cmd": cmd,
                             "ex": est.cx - self.cam.width / 2 if est and est.visible else None,
                             "ey": est.cy - self.cam.height / 2 if est and est.visible else None})
        return self.log[start:]

    def target(self, index: int = 0) -> dict:
        return self.camera.targets[index]


def fraction_within(rows: list[dict], px: float) -> float:
    """Share of all frames where the target was visible and within px of the centre on both axes."""
    good = [r for r in rows if r["ex"] is not None and abs(r["ex"]) <= px and abs(r["ey"]) <= px]
    return len(good) / len(rows)


def locked(rows: list[dict]) -> float:
    return sum(r["state"] is State.LOCKED for r in rows) / len(rows)
