"""The worker loops: capture, vision, control, dashboard. They only share latest-value slots."""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from .actuators.base import Actuator
from .actuators.base_drive import FollowController, LoggingBase
from .camera.base import open_camera
from .control.controller import HeadController
from .control.geometry import CameraModel
from .detectors.base import DetectorBank
from .target_manager import Snapshot, TargetManager
from .trackers.single import SingleTracker
from .types import Detection, State, TargetEstimate
from .ui.overlay import draw_overlay
from .utils.config import Config
from .utils.latest_slot import LatestSlot
from .utils.logger import CsvLogger
from .utils.timing import RateMeter, cpu_temp_c

log = logging.getLogger(__name__)

MAX_DT = 0.1            # after a hiccup, do not try to catch up in one big move
TEMP_EVERY_S = 5.0


@dataclass(frozen=True, slots=True)
class Frame:
    image: np.ndarray
    t_capture: float


@dataclass(frozen=True, slots=True)
class VisionResult:
    frame: Frame
    detections: list[Detection]
    estimate: TargetEstimate
    pose: tuple[float, float]


@dataclass
class Shared:
    """Everything the threads exchange."""
    cfg: Config
    actuator: Actuator
    manager: TargetManager
    controller: HeadController
    stop: threading.Event
    csv: CsvLogger | None = None
    frames: LatestSlot[Frame] = field(default_factory=LatestSlot)
    vision: LatestSlot[VisionResult] = field(default_factory=LatestSlot)
    estimates: LatestSlot[TargetEstimate] = field(default_factory=LatestSlot)
    jpeg: LatestSlot[bytes] = field(default_factory=LatestSlot)
    telemetry: LatestSlot[dict] = field(default_factory=LatestSlot)
    control_lock: threading.Lock = field(default_factory=threading.Lock)
    recording: bool = False
    notice: str = ""
    rates: dict[str, RateMeter] = field(
        default_factory=lambda: {k: RateMeter() for k in ("capture", "detect", "track", "control")})


def capture_loop(s: Shared, on_end: Callable[[str], None]) -> None:
    camera = open_camera(s.cfg, s.actuator)
    try:
        while not s.stop.is_set():
            image = camera.read()
            if image is None:
                on_end("end of video")
                return
            flip = s.cfg["camera.flip"]
            if flip != "none":
                image = cv2.flip(image, {"h": 1, "v": 0, "both": -1}[flip])
            s.frames.put(Frame(image, time.monotonic() - s.cfg["camera.latency_s"]))
            s.rates["capture"].tick()
    finally:
        camera.close()


class Vision:
    """Detect-then-track, followed by the state machine."""

    def __init__(self, s: Shared) -> None:
        self._s = s
        self._bank = DetectorBank(s.cfg)
        self._single: SingleTracker | None = None
        self._single_epoch = -1
        self._count = 0
        self._cam: CameraModel | None = None

    def loop(self) -> None:
        s, seq, fps_at = self._s, 0, time.monotonic()
        while not s.stop.is_set():
            seq, frame = s.frames.wait_newer(seq, s.cfg["camera.stall_s"])
            if frame is None:
                self._no_frame()
                continue
            self.process(frame)
            if time.monotonic() - fps_at > 1.0:
                fps_at = time.monotonic()
                self._bank.set_fps(max(1.0, s.rates["detect"].hz))

    def _no_frame(self) -> None:
        """A frozen camera must count as a lost target, or the head would trust old data."""
        if self._cam is None:
            return
        snap, now = self._s.manager.snapshot(), time.monotonic()
        est = self._s.manager.update([], now, self._s.actuator.pose(), self._cam, snap.epoch)
        if est is not None:
            self._s.estimates.put(est)

    def process(self, frame: Frame) -> None:
        s = self._s
        h, w = frame.image.shape[:2]
        if self._cam is None or (self._cam.width, self._cam.height) != (w, h):
            self._cam = CameraModel.from_config(s.cfg, w, h)
        snap = s.manager.snapshot()
        # The servo reaches a reported angle slightly late, so look that much further back.
        pose = s.actuator.pose_at(frame.t_capture - s.cfg["control.actuator_lag_s"])
        try:
            dets, detected = self._find(frame, snap, pose)
        except Exception as exc:        # for example: model file missing. Keep the app and the camera alive.
            log.exception("detection failed; tracking stopped")
            s.notice = f"detection failed: {exc}"
            s.manager.stop()
            return
        est = s.manager.update(dets, frame.t_capture, pose, self._cam, snap.epoch, frame.image)
        if est is None:
            return
        if detected and est.visible and est.state is State.LOCKED and s.cfg["detector.detect_every_n"] > 1:
            self._start_single(frame.image, (est.cx - est.w / 2, est.cy - est.h / 2, est.w, est.h), snap.epoch)
        s.estimates.put(est)
        s.vision.put(VisionResult(frame, dets, est, pose))

    def _start_single(self, image: np.ndarray, box: tuple, epoch: int) -> bool:
        h, w = image.shape[:2]
        x0, y0 = int(max(0, box[0])), int(max(0, box[1]))
        x1, y1 = int(min(w, box[0] + box[2])), int(min(h, box[1] + box[3]))
        if x1 - x0 < 8 or y1 - y0 < 8:
            self._single = None
            return False
        self._single, self._single_epoch = SingleTracker(self._s.cfg, image, (x0, y0, x1 - x0, y1 - y0)), epoch
        return True

    def _find(self, frame: Frame, snap: Snapshot, pose) -> tuple[list[Detection], bool]:
        """Returns (detections, True if they came from the real detector)."""
        s, spec, image = self._s, snap.spec, frame.image
        if spec is None or snap.state in (State.SAFE, State.HOMING):
            return [], False
        self._count += 1
        if spec.kind == "click":
            if self._single_epoch != snap.epoch:
                if not self._start_single(image, spec.box, snap.epoch):
                    raise ValueError("the selected box is outside the image")
                x, y, w, h = spec.box
                return [Detection(x + w / 2, y + h / 2, w, h, 1.0, spec.label, 1)], False
            found = self._single.update(image, spec.label, 1)
            s.rates["track"].tick()
            return ([found] if found else []), False
        if (snap.state is State.LOCKED and self._single is not None and self._single_epoch == snap.epoch
                and self._count % s.cfg["detector.detect_every_n"]):
            last = s.estimates.get()
            found = self._single.update(image, last.cls if last else spec.label, snap.locked_id)
            s.rates["track"].tick()
            if found is not None and found.conf >= s.cfg["target.drop_conf"]:
                return [found], False
            # The cheap tracker lost it: ask the real detector right now instead of waiting.
        ppd = self._cam.fx * np.pi / 180
        dets = self._bank.detect(image, spec, (pose[0] * ppd, pose[1] * ppd), frame.t_capture)
        s.rates["detect"].tick()
        return dets, True


def control_loop(s: Shared) -> None:
    """Fixed rate. Every safety decision on the host side happens here."""
    follow = FollowController(s.cfg)
    base = LoggingBase()
    period = 1 / s.cfg["control.rate_hz"]
    last = due = time.monotonic()
    temp, temp_at = cpu_temp_c(), last
    while not s.stop.is_set():
        due = max(due + period, time.monotonic() - period)
        s.stop.wait(max(0.0, due - time.monotonic()))
        now = time.monotonic()
        dt, last = min(now - last, MAX_DT), now
        if s.actuator.estopped:
            s.manager.estop()           # the physical button counts too; no effect if already stopped
        snap, est, pose = s.manager.snapshot(), s.estimates.get(), s.actuator.pose()
        if est is not None and est.epoch != snap.epoch:
            est = None
        on_target = (est is not None and snap.state is State.LOCKED and est.visible and all(
            abs(e) < s.cfg[f"control.{a}.deadband_deg"] for e, a in zip(est.err_deg, ("pan", "tilt"))))
        with s.control_lock:
            if snap.state is State.SAFE or not s.actuator.ready:
                s.controller.sync(pose)
                cmd = tuple(s.controller.cmd)
            else:
                cmd = s.controller.step(now, dt, snap.state, snap.epoch, est, pose)
                s.actuator.command(*cmd, on_target)
        if snap.state is State.HOMING and s.controller.at_home(pose):
            s.manager.homed()
        if s.cfg["base.enabled"]:
            base.cmd_vel(*follow.step(dt, snap.state, est, pose[0], s.cfg["camera.height"]))
        s.rates["control"].tick(now)
        if now - temp_at > TEMP_EVERY_S:
            temp, temp_at = cpu_temp_c(), now
        _report(s, now, snap, est, cmd, pose, on_target, temp)


def _report(s: Shared, now, snap: Snapshot, est, cmd, pose, on_target, temp) -> None:
    visible = est is not None and est.visible
    frame = s.frames.get()
    h, w = frame.image.shape[:2] if frame else (s.cfg["camera.height"], s.cfg["camera.width"])
    row = {
        "t": now, "state": snap.state.value, "target_class": est.cls if est else "",
        "track_id": est.track_id if est else None, "cx": est.cx if visible else None, "cy": est.cy if visible else None,
        "e_px_x": est.cx - w / 2 if visible else None, "e_px_y": est.cy - h / 2 if visible else None,
        "e_deg_pan": est.err_deg[0] if visible else None, "e_deg_tilt": est.err_deg[1] if visible else None,
        "pan_cmd": cmd[0], "tilt_cmd": cmd[1], "fps_capture": s.rates["capture"].hz, "fps_detect": s.rates["detect"].hz,
        "latency_ms": (now - est.t_capture) * 1000 if est else None, "conf": est.conf if visible else None,
        "pan_actual": pose[0], "tilt_actual": pose[1], "fps_control": s.rates["control"].hz, "cpu_temp_c": temp,
        "distance_m": est.distance_m if visible else None,
    }
    if s.csv is not None:
        s.csv.write(row)
    s.telemetry.put(row | {
        "fps_track": s.rates["track"].hz, "command": snap.spec.label if snap.spec else "", "on_target": on_target,
        "link": s.actuator.status(), "link_ok": s.actuator.ready, "recording": s.recording, "notice": s.notice})


def dashboard_loop(s: Shared, record_dir) -> None:
    """Draws the overlay for the newest result, for streaming and recording."""
    period = 1 / s.cfg["dashboard.fps"]
    writer, trail, due = None, [], time.monotonic()
    try:
        while not s.stop.is_set():
            due = max(due + period, time.monotonic() - period)
            s.stop.wait(max(0.0, due - time.monotonic()))
            frame, result, telemetry = s.frames.get(), s.vision.get(), s.telemetry.get()
            if frame is None or telemetry is None:
                continue
            # While a detector is loading there are no results; show live video instead of a frozen image.
            if result is not None and frame.t_capture - result.frame.t_capture > 0.5:
                result = None
            image = (result.frame if result else frame).image.copy()
            draw_overlay(image, result, telemetry, s.cfg, trail)
            s.jpeg.put(cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, s.cfg["dashboard.jpeg_quality"]])[1]
                       .tobytes())
            if s.recording and writer is None:
                record_dir.mkdir(parents=True, exist_ok=True)
                path = record_dir / time.strftime("video_%Y%m%d_%H%M%S.mp4")
                writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), s.cfg["dashboard.fps"],
                                         (image.shape[1], image.shape[0]))
                if not writer.isOpened():
                    s.recording, writer = False, None
                    s.notice = f"cannot write {path}"
                    log.error(s.notice)
                    continue
                log.info("recording to %s", path)
            elif not s.recording and writer is not None:
                writer.release()
                writer = None
            if writer is not None:
                writer.write(image)
    finally:
        if writer is not None:
            writer.release()
