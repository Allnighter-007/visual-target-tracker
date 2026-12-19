"""Controller behaviour in the closed-loop simulation (camera delay, servo lag, backlash and noise included)."""
import numpy as np
import pytest

from tests.helpers import SimLoop, fraction_within, locked, sim_config
from tracker.control.controller import HeadController
from tracker.control.pid import AxisPid
from tracker.types import State, TargetEstimate

GAINS = {"kp": 0.25, "kd": 0.0, "ki": 0.0, "deadband_deg": 0.7}


def still_ball(loop, pan, tilt=90):
    loop.target().update(pan=pan, tilt=tilt, pan_amp=0, tilt_amp=0)


@pytest.mark.parametrize("offset", [8, 20, -20])
def test_step_response(offset):
    loop = SimLoop(sim_config())
    still_ball(loop, 90 + offset)
    loop.command("track red ball")
    moved = (np.array([r["cmd"][0] for r in loop.run(5)]) - 90) / offset        # 1.0 = exactly on target
    assert moved.max() < 1.10                                                   # overshoot < 10 %
    assert abs(moved[-1] - 1) * abs(offset) < 1.0                               # ends inside the deadband
    assert np.ptp(moved[-60:]) * abs(offset) < 0.05                             # no oscillation when settled
    outside = np.where(abs(moved - 1) * abs(offset) > 1.0)[0]
    assert outside.max() / 30 < 1.2                                             # settles in about a second


# Guessing the latency too low must be safe, and a moderate over-estimate must not break the lock.
@pytest.mark.parametrize("real,assumed,needed", [(0.12, 0.12, 0.90), (0.16, 0.16, 0.90), (0.12, 0.04, 0.90),
                                                 (0.20, 0.12, 0.90), (0.06, 0.12, 0.90)])
def test_moving_ball_stays_centred(real, assumed, needed):
    loop = SimLoop(sim_config(sim__latency_s=real, camera__latency_s=assumed))
    loop.command("track red ball")
    loop.run(2)
    rows = loop.run(20)
    assert fraction_within(rows, 20) > needed and locked(rows) == 1.0


def test_plain_pd_is_stable_at_low_gain():
    cfg = sim_config(control__prediction=False, control__pan__kp=0.08, control__tilt__kp=0.08)
    loop = SimLoop(cfg)
    still_ball(loop, 105)
    loop.command("track red ball")
    pan = [r["cmd"][0] for r in loop.run(6)]
    assert max(pan) < 106.5 and abs(pan[-1] - 105) < 1 and np.ptp(pan[-60:]) < 0.05


def test_tracking_speed_does_not_depend_on_loop_rate():
    def after_one_second(rate):
        pid, pos = AxisPid(), 0.0
        for _ in range(rate):
            pos += pid.step(20 - pos, GAINS, 30 / rate, 0.4, 5)
        return pos
    assert after_one_second(30) == pytest.approx(after_one_second(60), abs=0.3)


def test_deadband_and_anti_windup():
    pid = AxisPid()
    assert pid.step(0.5, GAINS, 1, 0.4, 5) == 0
    g = GAINS | {"kp": 0.0, "ki": 1.0}
    for _ in range(100):
        move = pid.step(10, g, 1, 0.4, 5)
    assert move == 5                            # clamped
    pid.reset()
    assert pid.step(10, g, 1, 0.4, 5, saturated=True) == 0


def estimate(t, bearing=(150.0, 90.0), epoch=1, **kw):
    return TargetEstimate(t, epoch, State.LOCKED, visible=True, cx=0, cy=0, bearing=bearing, err_deg=(60, 0), **kw)


def test_step_and_angle_limits():
    c = HeadController(sim_config())
    last = c.cmd[0]
    for i in range(300):
        t = 1 + i / 30
        pan, _ = c.step(t, 1 / 30, State.LOCKED, 1, estimate(t, (400.0, 90.0)), (90, 90))
        assert pan - last <= 5.0 + 1e-9         # 150 deg/s at 30 Hz
        last = pan
    assert pan == 170


def test_holds_on_stale_old_or_missing_data():
    c = HeadController(sim_config())
    for est in (None, estimate(1.0), estimate(9.99, epoch=0)):      # none, 9 s old, from an earlier command
        assert c.step(10.0, 1 / 30, State.LOCKED, 1, est, (90, 90)) == (90, 90)
    for state in (State.IDLE, State.ACQUIRING, State.REACQUIRE, State.SAFE):
        assert c.step(10.0, 1 / 30, state, 1, estimate(10.0), (90, 90)) == (90, 90)


def test_search_starts_toward_last_seen_side_and_covers_the_range():
    c = HeadController(sim_config())
    c.step(1.0, 1 / 30, State.LOCKED, 1, estimate(1.0, (60.0, 90.0)), (90, 90))
    seen = []
    for i in range(900):
        t = 2 + i / 30
        seen.append(c.step(t, 1 / 30, State.SEARCH, 1, estimate(t), (90, 90)))
    pans, tilts = zip(*seen)
    assert pans[60] < 90 and min(pans) == 10 and max(pans) == 170 and len({round(t) for t in tilts}) > 10
