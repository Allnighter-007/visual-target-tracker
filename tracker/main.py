"""Entry point: builds the parts, runs the threads, and shuts down safely."""
from __future__ import annotations

import argparse
import logging
import secrets
import signal
import sys
import threading
import time

from .actuators.base import Actuator
from .commands.bus import CommandBus
from .commands.parser import Command, any_spec, help_text
from .control.controller import HeadController
from .pipeline import Shared, Vision, capture_loop, control_loop, dashboard_loop
from .target_manager import TargetManager
from .types import State
from .utils.config import Config
from .utils.logger import CsvLogger, setup_logging
from .utils.worker import Worker

log = logging.getLogger("tracker")

LOOPBACK = ("127.0.0.1", "localhost", "::1")
MAX_JOG_DEG = 20.0


def make_actuator(cfg: Config) -> Actuator:
    kind = cfg["actuator"]
    if kind == "sim":
        from .actuators.sim_actuator import SimActuator
        return SimActuator(cfg)
    if kind == "serial":
        from .actuators.serial_actuator import SerialActuator
        return SerialActuator(cfg)
    if kind == "pca9685":
        from .actuators.pca9685_actuator import Pca9685Actuator
        return Pca9685Actuator(cfg)
    raise ValueError(f"unknown actuator '{kind}'")


class App:
    """Owns everything. `execute` carries out parsed commands from any source."""

    def __init__(self, cfg: Config, headless: bool = False) -> None:
        self.cfg = cfg
        self.stop = threading.Event()
        self.exit_code = 0
        log_dir = Config.resolve(cfg["logging.dir"])
        self.shared = Shared(cfg, make_actuator(cfg), TargetManager(cfg), HeadController(cfg), self.stop,
                             CsvLogger(log_dir) if cfg["logging.enabled"] else None)
        self.bus = CommandBus(cfg, self)
        self._servers = []
        s = self.shared
        self._workers = [
            Worker("capture", lambda: capture_loop(s, self._end), self.stop, self._fatal),
            Worker("vision", Vision(s).loop, self.stop, self._fatal),
            Worker("control", lambda: control_loop(s), self.stop, self._fatal),
            Worker("dashboard", lambda: dashboard_loop(s, log_dir), self.stop, self._fatal)]
        token = self._token(cfg["dashboard.host"], cfg["net_api.host"])
        self.url = None
        if cfg["net_api.enabled"]:
            from .comms.net_api import NetApi
            self._servers.append(NetApi(cfg["net_api.host"], cfg["net_api.port"], self.bus,
                                        None if cfg["net_api.host"] in LOOPBACK else token))
        if cfg["dashboard.enabled"] and not headless:
            from .ui.web_dashboard import WebDashboard
            web = WebDashboard(s, self.bus, token)
            self._servers.append(web)
            self.url = web.url

    def _token(self, *hosts: str) -> str | None:
        """Anyone on the Wi-Fi could otherwise watch the camera and move the head."""
        token = self.cfg["dashboard.token"]
        if token != "auto":
            return str(token) if token else None
        return None if all(h in LOOPBACK for h in hosts) else secrets.token_urlsafe(9)

    def _end(self, reason: str) -> None:
        log.info("stopping: %s", reason)
        self.stop.set()

    def _fatal(self, reason: str) -> None:
        log.critical("%s; shutting down", reason)
        self.exit_code = 1
        self.stop.set()

    def start(self) -> None:
        for worker in self._workers:
            worker.start()
        for text in self.cfg["startup_commands"]:
            self.bus.submit(text, "startup")

    def close(self) -> None:
        self.stop.set()
        for worker in self._workers:
            worker.join(3.0)
        for server in self._servers:
            server.close()
        s = self.shared
        if s.manager.snapshot().state is not State.SAFE:
            s.actuator.park((self.cfg["control.pan.home_deg"], self.cfg["control.tilt.home_deg"]))
        s.actuator.close()
        if s.csv is not None:
            s.csv.close()
            log.info("log saved to %s", s.csv.path)

    # ---- commands -------------------------------------------------------------------------------

    def execute(self, command: Command) -> str:
        return getattr(self, f"_do_{command.name}")(command)

    def _do_track(self, c: Command) -> str:
        if c.spec.kind == "click":
            frame = self.shared.frames.get()
            if frame is None:
                raise ValueError("no camera image yet")
            h, w = frame.image.shape[:2]
            x, y, bw, bh = c.spec.box
            if x + bw > w or y + bh > h:
                raise ValueError(f"the box must fit inside the {w}x{h} image")
        self.shared.notice = ""
        self.shared.manager.track(c.spec)
        if c.spec.kind == "robot" and not self.cfg["detector.robot_model"]:
            return ("tracking robot by its ArUco marker (no custom robot model is configured; "
                    "'track click' also works)")
        return f"tracking {c.spec.label}"

    def _do_await_click(self, _: Command) -> str:
        self.shared.manager.stop()
        return "drag a box around the object on the dashboard, or use: select <x> <y> <w> <h>"

    def _do_track_id(self, c: Command) -> str:
        self.shared.manager.lock_id(c.args[0])
        return f"switching to id {c.args[0]}"

    def _do_next(self, _: Command) -> str:
        return f"switching to id {self.shared.manager.next()}"

    def _do_stop(self, _: Command) -> str:
        self.shared.manager.stop()
        return "stopped, holding position"

    def _do_home(self, _: Command) -> str:
        self.shared.manager.home()
        return "going home"

    def _do_scan(self, _: Command) -> str:
        return f"scanning for {self.shared.manager.scan(any_spec()).label}"

    def _do_estop(self, _: Command) -> str:
        self.shared.actuator.estop()        # hardware first
        self.shared.manager.estop()
        return "EMERGENCY STOP. Send 'reset' to continue."

    def _do_reset(self, _: Command) -> str:
        self.shared.actuator.reset()
        self.shared.manager.reset()
        return "reset, idle"

    def _do_jog(self, c: Command) -> str:
        if max(map(abs, c.args)) > MAX_JOG_DEG:
            raise ValueError(f"jog is limited to {MAX_JOG_DEG:.0f} degrees at a time")
        s = self.shared
        state = s.manager.snapshot().state
        if state is State.SAFE:
            raise ValueError("emergency stop is active; send 'reset' first")
        if state is not State.IDLE:
            s.manager.stop()
        with s.control_lock:
            s.controller.jog(*c.args)
            return "pan {:.1f}, tilt {:.1f}".format(*s.controller.cmd)

    def _do_set(self, c: Command) -> str:
        name, keys, value = c.args
        for key in keys:
            self.cfg.set_live(key, value)
        return f"{name} = {value}"

    def _do_set_hsv(self, c: Command) -> str:
        colour, ranges = c.args
        self.cfg["hsv"][colour] = ranges
        return f"hsv {colour} = {ranges}"

    def _do_save(self, _: Command) -> str:
        return f"saved to {self.cfg.save().name} and hsv_presets.yaml"

    def _do_load(self, _: Command) -> str:
        self.cfg.reload_hsv()
        return "HSV presets reloaded"

    def _do_record(self, c: Command) -> str:
        self.shared.recording = c.args[0]
        return "recording on" if c.args[0] else "recording off"

    def _do_status(self, _: Command) -> str:
        t = self.shared.telemetry.get()
        if t is None:
            return "starting"
        seen = ", ".join(f"{d.cls} #{d.track_id}" for d in self.shared.manager.detections) or "nothing"
        return (f"{t['state']} | target: {t['command'] or 'none'} | pan {t['pan_actual']:.1f} tilt {t['tilt_actual']:.1f}"
                f" | in view: {seen} | fps capture {t['fps_capture']:.0f}, detect {t['fps_detect']:.0f}"
                f" | link: {t['link']}" + (f" | {t['notice']}" if t["notice"] else ""))

    def _do_help(self, _: Command) -> str:
        return help_text()

    def _do_quit(self, _: Command) -> str:
        self._end("quit command")
        return "bye"


def repl(app: App) -> None:
    """Terminal commands. Ends quietly when there is no terminal."""
    for line in sys.stdin:
        if line.strip():
            sys.stdout.write(app.bus.submit(line.strip(), "cli")["message"] + "\n")
            sys.stdout.flush()
        if app.stop.is_set():
            return


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="python -m tracker.main", description="Command-driven visual target tracker")
    p.add_argument("--mode", help="sim | laptop | pi5 | jetson (default: from the config file)")
    p.add_argument("--config", help="path to a config file")
    p.add_argument("--port", help="serial port, or 'auto'")
    p.add_argument("--video", help="use a video file instead of the camera")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override any config value")
    p.add_argument("--command", action="append", default=[], help="run a command at startup (repeatable)")
    p.add_argument("--duration", type=float, help="stop after this many seconds")
    p.add_argument("--headless", action="store_true", help="no web dashboard")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    overrides = list(args.set)
    if args.port:
        overrides.append(f"serial.port={args.port}")
    if args.video:
        overrides += ["camera.driver=video", f"camera.source={args.video}", "camera.latency_s=0"]
    try:
        cfg = Config.load(args.config, args.mode, overrides)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        sys.stderr.write(f"config error: {exc.args[-1]}\n")
        return 2
    if args.command:
        cfg["startup_commands"] = args.command
    setup_logging(cfg["logging.level"])
    app = App(cfg, args.headless)
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: app.stop.set())
    app.start()
    log.info("mode %s. Type 'help' for commands.", cfg["mode"])
    if app.url:
        log.info("dashboard: %s", app.url)
    threading.Thread(target=repl, args=(app,), name="cli", daemon=True).start()
    end = time.monotonic() + args.duration if args.duration else None
    while not app.stop.is_set() and (end is None or time.monotonic() < end):
        app.stop.wait(0.2)      # short waits keep Ctrl+C responsive on Windows
    log.info("shutting down")
    app.close()
    return app.exit_code


if __name__ == "__main__":
    sys.exit(main())
