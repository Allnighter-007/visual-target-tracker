"""Pan-tilt head behind a microcontroller."""
from __future__ import annotations

from ..comms.serial_link import SerialLink
from ..utils.config import Config
from .base import Actuator, Pose


class SerialActuator(Actuator):
    def __init__(self, cfg: Config) -> None:
        self.link = SerialLink(cfg)
        self.link.start()

    def command(self, pan: float, tilt: float, on_target: bool = False) -> None:
        self.link.set_target(pan, tilt, on_target)

    def pose(self) -> Pose:
        return self.link.pose

    def pose_at(self, t: float) -> Pose:
        return self.link.history.at(t) or self.link.pose

    def home(self) -> None:
        self.link.home()

    def estop(self) -> None:
        self.link.estop()

    def reset(self) -> None:
        self.link.reset()

    @property
    def ready(self) -> bool:
        return self.link.connected

    @property
    def estopped(self) -> bool:
        return self.link.estopped

    def status(self) -> str:
        if not self.link.connected:
            return "disconnected"
        return f"{self.link.port}, {self.link.mcu_errors} errors"

    def close(self) -> None:
        self.link.close()
