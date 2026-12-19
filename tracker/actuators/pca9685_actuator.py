"""Servos on a PCA9685 wired straight to a Pi/Jetson I2C bus (no microcontroller).

The safety logic that normally runs on the MCU runs here in a thread. A crashed Python process
therefore has no independent watchdog, so the MCU route is preferred.
"""
from __future__ import annotations

import threading
import time

from ..utils.config import Config
from .base import Actuator, Pose, PoseHistory, ServoMap
from .motion import MotionCore

MODE1, PRESCALE, LED0 = 0x00, 0xFE, 0x06
SLEEP, WAKE_AUTOINC, RESTART = 0x10, 0x20, 0xA0
PERIOD_US = 20000           # 50 Hz servo frame
PRESCALE_50HZ = 121         # round(25 MHz / (4096 * 50)) - 1
LOOP_S = 0.01


class Pca9685Actuator(Actuator):
    def __init__(self, cfg: Config, bus=None) -> None:
        if bus is None:
            from smbus2 import SMBus        # only needed on the board
            bus = SMBus(cfg["pca9685.i2c_bus"])
        self._p, self._bus, self._map = cfg["pca9685"], bus, ServoMap(cfg)
        self._core = MotionCore(limits=self._map.servo_limits(),
                                home=[cfg["control.pan.home_deg"], cfg["control.tilt.home_deg"]],
                                slew=cfg["serial.mcu_slew_deg_s"], watchdog_home_s=cfg["serial.watchdog_home_s"])
        self._history, self._lock, self._stop = PoseHistory(), threading.Lock(), threading.Event()
        for reg, value in ((MODE1, SLEEP), (PRESCALE, PRESCALE_50HZ), (MODE1, WAKE_AUTOINC)):
            bus.write_byte_data(self._p["address"], reg, value)     # prescale is writable only while asleep
        time.sleep(0.005)
        bus.write_byte_data(self._p["address"], MODE1, RESTART)
        self._failure = ""
        self._thread = threading.Thread(target=self._run, name="pca9685", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(LOOP_S):
            now = time.monotonic()
            with self._lock:
                pose = self._core.step(now)
            self._history.add(now, self._map.convert(pose))
            try:
                for channel, angle in zip((self._p["pan_channel"], self._p["tilt_channel"]), pose):
                    us = self._p["min_us"] + (self._p["max_us"] - self._p["min_us"]) * angle / 180
                    ticks = round(us * 4096 / PERIOD_US)
                    self._bus.write_i2c_block_data(self._p["address"], LED0 + 4 * channel,
                                                   [0, 0, ticks & 0xFF, ticks >> 8])
                self._failure = ""
            except OSError as exc:
                self._failure = str(exc)

    def command(self, pan: float, tilt: float, on_target: bool = False) -> None:
        with self._lock:
            self._core.alive(time.monotonic())
            self._core.set_target(*self._map.convert((pan, tilt)), on_target)

    def pose(self) -> Pose:
        with self._lock:
            return self._map.convert(tuple(self._core.pos))

    def pose_at(self, t: float) -> Pose:
        return self._history.at(t) or self.pose()

    def home(self) -> None:
        with self._lock:
            self._core.go_home()

    def estop(self) -> None:
        with self._lock:
            self._core.estop()

    def reset(self) -> None:
        with self._lock:
            self._core.reset()

    @property
    def estopped(self) -> bool:
        return self._core.estopped

    @property
    def ready(self) -> bool:
        return not self._failure

    def status(self) -> str:
        return f"I2C error: {self._failure}" if self._failure else "pca9685"

    def close(self) -> None:
        self._stop.set()
        self._thread.join(1.0)
