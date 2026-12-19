"""The firmware's C++ core and the Python mock must behave the same. Skipped without a C++ compiler."""
import random
import shutil
import subprocess
from pathlib import Path

import pytest

from tools.mock_mcu import MockMcu
from tracker.actuators.motion import ST_ESTOP, ST_WATCHDOG
from tracker.comms.protocol import FrameDecoder, encode

CXX = shutil.which("c++") or shutil.which("g++")
pytestmark = pytest.mark.skipif(CXX is None, reason="no C++ compiler")


class Firmware:
    def __init__(self, exe: Path, framing: str) -> None:
        self.exe, self.framing, self.lines = exe, framing, []

    def send(self, t_ms: int, *bodies: str, raw: bytes = b"") -> None:
        data = b"".join(encode(b, self.framing) for b in bodies) + raw
        self.lines.append(f"{t_ms} {data.hex() or '-'}")

    def run(self) -> list[list[str]]:
        out = subprocess.run([self.exe], input="\n".join(self.lines) + "\n", capture_output=True, text=True, check=True)
        decoder = FrameDecoder(self.framing)
        frames = decoder.feed(b"".join(bytes.fromhex(line) for line in out.stdout.split()))
        assert decoder.errors == 0
        return frames


@pytest.fixture(params=["ascii", "cobs"], scope="module")
def build(request, tmp_path_factory):
    exe = tmp_path_factory.mktemp("fw") / "harness"
    subprocess.run([CXX, "-std=c++11", "-Wall", "-Wextra", "-fsanitize=address,undefined",
                    f"-DUSE_COBS={int(request.param == 'cobs')}", str(Path(__file__).with_name("firmware_harness.cpp")),
                    "-o", str(exe)], check=True)
    return lambda: Firmware(exe, request.param)


def last_ack(frames):
    _, seq, pan, tilt, status = [f for f in frames if f[0] == "A"][-1]
    return int(seq), int(pan), int(tilt), int(status)


def test_boot_and_move(build):
    fw = build()
    for t in range(0, 1000, 100):
        fw.send(t, f"S,{t},9350,8800,0")
    fw.send(1000)
    frames = fw.run()
    assert frames[0] == ["B", "ready"]
    assert last_ack(frames) == (900, 9350, 8800, 0)


def test_limits_enforced(build):
    fw = build()
    for t in range(0, 2000, 100):
        fw.send(t, "S,1,99999,-5000,0")
    fw.send(2000)
    assert last_ack(fw.run())[1:3] == (17000, 4000)


def test_watchdog_holds(build):
    fw = build()
    fw.send(0, "C,1,SLEW,1000", "S,2,12000,9000,0")     # slow move: 10 deg/s
    fw.send(3000)
    _, pan, _, status = last_ack(fw.run())
    assert status & ST_WATCHDOG
    assert 9400 < pan < 9600            # stopped after ~0.5 s instead of reaching 12000


def test_home_finishes_without_host(build):
    fw = build()
    for t in range(0, 600, 100):
        fw.send(t, "S,1,16000,9000,0")
    fw.send(600, "C,2,SLEW,5000", "H,3")
    fw.send(4000)
    assert last_ack(fw.run())[1] == 9000


def test_estop_and_reset(build):
    fw = build()
    fw.send(0, "C,1,SLEW,1000", "S,2,12000,9000,0")
    fw.send(200, "E,3")
    for t in range(300, 1000, 100):
        fw.send(t, "S,4,12000,9000,0")
    fw.send(1000)
    _, pan, _, status = last_ack(fw.run())
    assert status & ST_ESTOP and 9100 < pan < 9300
    fw.send(1000, "R,5")
    fw.send(1300)
    assert not last_ack(fw.run())[3] & ST_ESTOP


def test_button_blocks_reset(build):
    fw = build()
    fw.lines.append("0 B1")
    fw.send(100, "R,1")
    fw.send(200)
    frames = fw.run()
    assert ["X", "3"] in frames and last_ack(frames)[3] & ST_ESTOP


@pytest.mark.parametrize("bad", ["S,1,9000,9000", "S,1,90x0,9000,0", "Z,1", "C,1,PMIN,99999", "C,1,NOPE,5", "S", "H,1,2",
                                 "S,1,2,3,4,5,6,7,8"])
def test_bad_commands_rejected(build, bad):
    fw = build()
    fw.send(0, bad)
    fw.send(100)
    frames = fw.run()
    assert ["X", "3"] in frames and last_ack(frames)[1:3] == (9000, 9000)


def test_noise_never_moves_the_head(build):
    """Random bytes and bit-flipped frames, under the address sanitizer. The next good frame still works."""
    rng = random.Random(0)
    fw = build()
    good = encode("S,1,16000,13000,0", fw.framing)
    for t in range(0, 3000, 10):
        damaged = bytearray(good)
        damaged[rng.randrange(1, len(damaged) - 4)] ^= 1 << rng.randrange(7)
        fw.send(t, raw=bytes(damaged) + rng.randbytes(rng.randrange(80)))
    fw.send(3000)
    assert last_ack(fw.run())[1:3] == (9000, 9000)
    for t in range(3000, 3500, 100):
        fw.send(t, raw=b"\0" if fw.framing == "cobs" else b"")
        fw.send(t, "S,7,9500,9000,0")
    fw.send(3500)
    assert last_ack(fw.run())[:2] == (7, 9500)


@pytest.mark.parametrize("seed", range(12))
def test_python_mock_matches_firmware(build, seed):
    """The same random session on both must end in the same place with the same status."""
    rng = random.Random(seed)
    fw = build()
    mock = MockMcu(fw.framing)
    script, t = {}, 0
    for i in range(40):
        t += rng.choice([40, 100, 250, 700])
        script[t] = rng.choice([f"S,{i},{rng.randrange(0, 18000)},{rng.randrange(0, 18000)},{rng.randrange(2)}"] * 6
                               + [f"H,{i}", f"E,{i}", f"R,{i}", f"C,{i},SLEW,{rng.randrange(2000, 30000)}"])
        fw.send(t, script[t])
    fw.send(t + 3000)
    out = b""
    for ms in range(10, t + 3001, 10):
        out += mock.feed(encode(script[ms], fw.framing) if ms in script else b"", ms / 1000)
    seq, pan, tilt, status = last_ack(FrameDecoder(fw.framing).feed(out))
    fw_seq, fw_pan, fw_tilt, fw_status = last_ack(fw.run())
    assert (seq, status) == (fw_seq, fw_status)
    # A stop in mid-move may land one 10 ms step apart.
    assert abs(pan - fw_pan) <= 300 and abs(tilt - fw_tilt) <= 300
