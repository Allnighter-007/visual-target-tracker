"""Draws the on-screen information."""
from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

from ..control.geometry import CameraModel
from ..types import State
from ..utils.config import Config

if TYPE_CHECKING:
    from ..pipeline import VisionResult

GREEN, YELLOW, RED, GREY, CYAN, WHITE = (
    (80, 220, 80), (0, 210, 255), (60, 60, 255), (170, 170, 170), (255, 200, 0), (255, 255, 255))
STATE_COLOUR = {State.LOCKED: GREEN, State.ACQUIRING: YELLOW, State.LOST: RED, State.REACQUIRE: RED, State.SAFE: RED}
TRAIL_LENGTH = 40
ARROW_MIN_PX = 6


def _text(img: np.ndarray, text: str, x: int, y: int, colour=WHITE, scale: float = 0.45) -> None:
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, colour, 1, cv2.LINE_AA)


def _fmt(value: float | None, pattern: str) -> str:
    return "-" if value is None else pattern.format(value)


def draw_overlay(img: np.ndarray, result: "VisionResult | None", tel: dict, cfg: Config, trail: list) -> None:
    """`trail` is owned by the caller and holds recent target bearings."""
    h, w = img.shape[:2]
    cam = CameraModel.from_config(cfg, w, h)
    centre = (w // 2, h // 2)
    cv2.drawMarker(img, centre, WHITE, cv2.MARKER_CROSS, 24, 1)
    bx, by = cam.angle_to_pixel(cfg["control.pan.deadband_deg"], cfg["control.tilt.deadband_deg"])
    dx, dy = int(bx - w / 2), int(by - h / 2)
    cv2.rectangle(img, (centre[0] - dx, centre[1] - dy), (centre[0] + dx, centre[1] + dy),
                  GREEN if tel["on_target"] else GREY, 1)
    if result is not None:
        est = result.estimate
        for d in result.detections:
            if d.track_id != est.track_id:
                cv2.rectangle(img, d.xyxy[:2], d.xyxy[2:], GREY, 1)
                _text(img, f"{d.cls} #{d.track_id} {d.conf:.2f}", d.xyxy[0], max(12, d.xyxy[1] - 4), GREY, 0.4)
        if est.bearing is not None:
            trail.append(est.bearing)
            del trail[:-TRAIL_LENGTH]
            # The trail is kept in world angles, so it stays on the real path while the camera pans.
            points = [cam.angle_to_pixel(b[0] - result.pose[0], b[1] - result.pose[1]) for b in trail]
            cv2.polylines(img, [np.array(points, np.int32)], False, CYAN, 1, cv2.LINE_AA)
            ahead = cfg["camera.latency_s"] + cfg["control.actuator_lag_s"]
            predicted = cam.angle_to_pixel(*(est.bearing[i] + est.rate[i] * ahead - result.pose[i] for i in range(2)))
            cv2.circle(img, (int(predicted[0]), int(predicted[1])), 6, CYAN, 2)
        else:
            trail.clear()
        if est.visible:
            colour = STATE_COLOUR.get(est.state, WHITE)
            x0, y0 = int(est.cx - est.w / 2), int(est.cy - est.h / 2)
            cv2.rectangle(img, (x0, y0), (int(est.cx + est.w / 2), int(est.cy + est.h / 2)), colour, 2)
            distance = f" {est.distance_m:.2f} m" if est.distance_m else ""
            _text(img, f"{est.cls} #{est.track_id} {est.conf:.2f}{distance}", x0, max(14, y0 - 6), colour)
            if abs(est.cx - w / 2) + abs(est.cy - h / 2) > ARROW_MIN_PX:
                cv2.arrowedLine(img, centre, (int(est.cx), int(est.cy)), YELLOW, 1, cv2.LINE_AA, tipLength=0.1)
    state = State(tel["state"])
    _text(img, f"{state.value}  {tel['command'] or 'no target'}", 8, 20, STATE_COLOUR.get(state, WHITE), 0.6)
    if tel["on_target"]:
        _text(img, "ON TARGET", w - 130, 20, GREEN, 0.6)
    if tel["recording"]:
        cv2.circle(img, (w - 16, 36), 6, RED, -1)
    lines = [
        f"pan {tel['pan_actual']:.1f}  tilt {tel['tilt_actual']:.1f}  (cmd {tel['pan_cmd']:.1f}, {tel['tilt_cmd']:.1f})",
        f"err {_fmt(tel['e_px_x'], '{:+.0f}')}, {_fmt(tel['e_px_y'], '{:+.0f}')} px   "
        f"{_fmt(tel['e_deg_pan'], '{:+.1f}')}, {_fmt(tel['e_deg_tilt'], '{:+.1f}')} deg",
        f"fps cap {tel['fps_capture']:.0f} det {tel['fps_detect']:.0f} trk {tel['fps_track']:.0f} "
        f"ctl {tel['fps_control']:.0f}   latency {_fmt(tel['latency_ms'], '{:.0f}')} ms"]
    for i, line in enumerate(reversed(lines)):
        _text(img, line, 8, h - 28 - 17 * i)
    _text(img, f"link: {tel['link']}", 8, h - 10, WHITE if tel["link_ok"] else RED)
