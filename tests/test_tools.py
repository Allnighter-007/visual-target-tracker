"""Tools that can be checked without hardware, and the pieces only used on other boards."""
import time

import cv2
import numpy as np
import pytest

from tests.helpers import SimLoop, sim_config
from tests.test_mock_mcu import wait
from tools import plot_run
from tools.calibrate_camera import BOARD, calibrate, find_corners
from tools.gen_aruco import marker
from tools.latency_test import delays
from tools.mock_mcu import MockServer
from tools.servo_sweep import sweep
from tracker.actuators.base_drive import FollowController
from tracker.actuators.pca9685_actuator import Pca9685Actuator
from tracker.actuators.serial_actuator import SerialActuator
from tracker.trackers.single import SingleTracker
from tracker.types import State, TargetEstimate
from tracker.utils.config import Config
from tracker.utils.logger import CsvLogger


def test_latency_maths():
    flashes = [(1.0 + i * 0.5, i % 2 == 0) for i in range(10)]
    def level(t):
        seen = [w for s, w in flashes if s + 0.11 <= t]
        return 200.0 if seen and seen[-1] else 40.0
    samples = [(t, level(t)) for t in np.arange(0.5, 6.5, 1 / 30)]
    assert np.mean(delays(flashes, samples)) == pytest.approx(0.11 + 1 / 60, abs=0.012)
    with pytest.raises(ValueError, match="does not see"):
        delays(flashes, [(t, 50.0) for t, _ in samples])


def test_servo_sweep():
    server = MockServer()
    cfg = sim_config(serial__port=server.url, serial__boot_wait_s=0.3)
    act = SerialActuator(cfg)
    assert wait(lambda: act.ready)
    assert sweep(act, cfg, ask=lambda q: "y" if q.startswith("pan") else "n") == [
        "tilt is reversed: set control.tilt.invert: true"]
    act.close()
    server.close()


def test_calibration_recovers_focal_length():
    square = 60
    flat = np.full((square * (BOARD[1] + 3), square * (BOARD[0] + 3), 3), 255, np.uint8)
    for r in range(BOARD[1] + 1):
        for c in range(BOARD[0] + 1):
            if (r + c) % 2 == 0:
                flat[square * (r + 1):square * (r + 2), square * (c + 1):square * (c + 2)] = 0
    h, w = flat.shape[:2]
    k = np.array([[600.0, 0, 320], [0, 600, 240], [0, 0, 1]])
    views = []
    for i in range(12):
        rot, _ = cv2.Rodrigues(np.array([0.5 * np.sin(i), 0.5 * np.cos(i * 1.7), 0.1 * i]))
        shift = np.array([20 * np.sin(i), 20 * np.cos(i), 1100 + 40 * i])
        corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        world = np.column_stack([corners - [w / 2, h / 2], np.zeros(4)])
        cam = world @ rot.T + shift
        image = (cam @ k.T)[:, :2] / cam[:, 2:]
        shot = cv2.warpPerspective(flat, cv2.getPerspectiveTransform(corners, np.float32(image)), (640, 480),
                                   flags=cv2.INTER_AREA, borderValue=(200, 200, 200))
        if (found := find_corners(shot)) is not None:
            views.append(found)
    assert len(views) >= 8
    result = calibrate(views, (640, 480))
    assert result["fx"] == pytest.approx(600, rel=0.02) and result["error_px"] < 0.5


def test_printed_marker_is_detectable():
    book = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    _, ids, _ = cv2.aruco.ArucoDetector(book).detectMarkers(marker(12, 50))
    assert ids.ravel().tolist() == [12]


def test_plots_and_metrics(tmp_path):
    log = CsvLogger(tmp_path)
    for i in range(300):
        lost = 150 <= i < 180
        log.write({"t": 5 + i / 30, "state": "SEARCH" if i < 30 else "LOST" if lost else "LOCKED",
                   "e_px_x": None if lost or i < 30 else 3.0, "e_px_y": None if lost or i < 30 else 4.0,
                   "e_deg_pan": None if lost or i < 30 else 0.3, "e_deg_tilt": None if lost or i < 30 else 0.4,
                   "pan_cmd": 90.0, "tilt_cmd": 90.0, "pan_actual": 90.0, "tilt_actual": 90.0, "fps_capture": 30.0,
                   "fps_detect": 25.0, "fps_control": 30.0, "latency_ms": 120.0, "conf": 0.9})
    log.close()
    data = plot_run.load(log.path)
    m = plot_run.metrics(data)
    assert m["RMS error (px)"] == pytest.approx(5) and m["time to lock (s)"] == pytest.approx(1)
    assert m["losses"] == 1 and m["mean time to re-acquire (s)"] == pytest.approx(1)
    assert m["target lost after first lock (%)"] == pytest.approx(100 * 30 / 270)
    assert len(plot_run.plot(data, tmp_path)) == 4


def test_pca9685_pulses_and_limits():
    class Bus:
        regs: dict = {}
        def write_byte_data(self, addr, reg, value): self.regs[reg] = value
        def write_i2c_block_data(self, addr, reg, values): self.regs[reg] = values
    bus = Bus()
    act = Pca9685Actuator(sim_config(control__tilt__invert=True), bus)
    for _ in range(30):
        act.command(999, 100)
        time.sleep(0.03)
    ticks = [bus.regs[r][2] | bus.regs[r][3] << 8 for r in (6, 10)]
    # pan stops at 170 deg; tilt 100 is mirrored to 80 deg
    assert ticks == [round((500 + 2000 * a / 180) * 4096 / 20000) for a in (170, 80)]
    assert act.pose() == pytest.approx((170, 100), abs=0.1)
    act.estop()
    assert act.estopped
    act.close()


def test_follow_mode():
    follow = FollowController(sim_config())
    est = TargetEstimate(0, 1, State.LOCKED, visible=True, h=120)
    v, w = follow.step(0.03, State.LOCKED, est, 110, 480)
    assert v > 0 and w < 0                  # far away: forward; head looks right: turn right
    for _ in range(60):
        v2, w2 = follow.step(0.03, State.LOST, None, 110, 480)
    assert abs(v2) < 0.01 and abs(w2) < 0.01
    follow.step(0.03, State.LOCKED, est, 110, 480)
    assert follow.step(0.03, State.SAFE, None, 110, 480) == (0, 0)


@pytest.mark.parametrize("kind", ["vit", "csrt", "kcf"])
def test_single_trackers_follow(kind):
    loop = SimLoop(sim_config(tracker__type=kind))
    if kind == "vit" and not Config.resolve(loop.cfg["tracker.vit_model"]).exists():
        pytest.skip("models not downloaded")
    ball = loop.target()
    ball.update(pan=90, tilt=90, pan_amp=0, tilt_amp=0)
    size = int(5 * loop.cam.fx * 0.01745)
    tracker = SingleTracker(loop.cfg, loop.camera.read(), (320 - size // 2, 240 - size // 2, size, size))
    assert tracker.kind == kind
    for i in range(40):
        ball["pan"] = 90 + i * 0.25
        found = tracker.update(loop.camera.read(), "x", 1)
    assert found.cx == pytest.approx(320 + 9.75 * loop.cam.fx * 0.01745, abs=12)


def test_tracker_falls_back_when_model_is_missing():
    loop = SimLoop(sim_config(tracker__vit_model="models/none.onnx"))
    assert SingleTracker(loop.cfg, loop.camera.read(), (300, 200, 50, 50)).kind == "csrt"


def test_ballooning_box_counts_as_lost():
    """Seen on real drone footage: the box grew to the whole frame with a score of 0.7."""
    loop = SimLoop(sim_config(tracker__type="kcf"))
    frame = loop.camera.read()
    tracker = SingleTracker(loop.cfg, frame, (300, 200, 40, 40))

    class Fake:
        size = 40.0
        def update(self, _):
            self.size *= 1.1
            return True, (300, 200, self.size, self.size)
    tracker._tracker = Fake()
    assert tracker.update(frame, "x", 1) is not None            # ordinary growth is fine
    assert [tracker.update(frame, "x", 1) for _ in range(12)][-1] is None
