"""The real serial thread against the mock microcontroller over a TCP 'serial port'."""
import time

import pytest

from tests.helpers import sim_config
from tools.mock_mcu import MockMcu, MockServer
from tracker.actuators.motion import ST_WATCHDOG
from tracker.actuators.serial_actuator import SerialActuator
from tracker.comms.protocol import encode


def wait(condition, timeout=6.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


@pytest.fixture(params=["ascii", "cobs"])
def rig(request):
    server = MockServer(framing=request.param)
    act = SerialActuator(sim_config(serial__port=server.url, serial__framing=request.param, serial__boot_wait_s=0.3))
    assert wait(lambda: act.ready)
    yield server, act
    act.close()
    server.close()


def drive(act, seconds, pan, tilt, hz=30):
    for _ in range(int(seconds * hz)):
        act.command(pan, tilt)
        time.sleep(1 / hz)


def test_moves_and_reports(rig):
    server, act = rig
    drive(act, 1.2, 120, 70)
    assert act.pose() == pytest.approx((120, 70), abs=0.1)
    assert server.mcu.core.slew == 200 and server.mcu.core.limits == [(10, 170), (40, 140)]


def test_rate_limit_and_minimum_change(rig):
    server, act = rig
    drive(act, 0.5, 100, 90)
    server.mcu.received.clear()
    start = time.monotonic()
    while time.monotonic() - start < 1.0:               # flood with ~1000 tiny changes
        act.command(100 + 0.1 * (time.monotonic() % 0.1), 90)
        time.sleep(0.001)
    sets = [m for m in server.mcu.received if m[0] == "S"]
    assert 3 <= len(sets) <= 8                          # only keep-alives
    server.mcu.received.clear()
    start = time.monotonic()
    while (elapsed := time.monotonic() - start) < 1.0:
        act.command(100 + 20 * elapsed, 90)
        time.sleep(0.001)
    assert len([m for m in server.mcu.received if m[0] == "S"]) <= 45


def test_silent_control_thread_trips_the_watchdog(rig):
    """The keep-alive must not hide a hung controller."""
    server, act = rig
    drive(act, 0.3, 100, 90)
    assert not server.mcu.core.watchdog
    assert wait(lambda: server.mcu.core.status & ST_WATCHDOG, 2.5)


def test_estop_and_reset(rig):
    server, act = rig
    act.command(160, 90)
    time.sleep(0.1)
    act.estop()
    assert wait(lambda: server.mcu.core.estopped, 0.5)
    stopped = server.mcu.core.pos[0]
    drive(act, 0.3, 160, 90)
    assert server.mcu.core.pos[0] == stopped < 160 and act.estopped
    act.reset()
    assert wait(lambda: not server.mcu.core.estopped, 1) and wait(lambda: not act.estopped, 1)
    assert server.mcu.core.pos[0] == pytest.approx(stopped, abs=0.1)


def test_hardware_button_is_noticed(rig):
    server, act = rig
    server.mcu.core.estop()
    assert wait(lambda: act.estopped, 1)


def test_reconnects_and_estop_survives_it(rig):
    server, act = rig
    act.estop()
    assert wait(lambda: server.mcu.core.estopped, 1)
    server.unplug()
    assert wait(lambda: not act.ready, 3)
    assert wait(lambda: act.ready, 6)                   # the mock rebooted, so its own flag was cleared
    assert wait(lambda: server.mcu.core.estopped, 1)


def test_home_after_host_stops_sending(rig):
    server, act = rig
    drive(act, 1.0, 150, 60)
    act.park((90, 90))
    assert server.mcu.core.pos == pytest.approx([90, 90], abs=1.0)


def test_corrupted_frames_are_rejected_and_survived():
    mcu = MockMcu()
    good = encode("S,1,12000,9000,0")
    for i in range(1, len(good) - 2):
        out = mcu.feed(good[:i] + bytes([good[i] ^ 0x05]) + good[i + 1:], i / 100)
        assert b"<X," in out or i in (len(good) - 2,)
    assert mcu.core.target == [90, 90]
    mcu.feed(good, 1.0)
    assert mcu.core.target == [120, 90]


def test_watchdog_timing():
    mcu = MockMcu()
    mcu.core.slew = 10
    mcu.feed(encode("S,1,12000,9000,0"), 0.0)
    position = {}
    for ms in range(0, 2000, 10):
        mcu.feed(b"", ms / 1000)
        position[ms] = mcu.core.pos[0]
        assert mcu.core.watchdog == (ms > 500)
    assert position[1990] == position[520] < 96
