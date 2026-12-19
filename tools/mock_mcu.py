"""A fake microcontroller that speaks the real protocol, for testing without hardware.

    python -m tools.mock_mcu                          # then: --set serial.port=socket://127.0.0.1:7777
    python -m tools.mock_mcu --pty                    # macOS/Linux: a virtual serial device
"""
from __future__ import annotations

import argparse
import logging
import os
import select
import socket
import threading
import time

from tracker.actuators.motion import MotionCore
from tracker.comms import protocol

log = logging.getLogger("mock_mcu")

TELEMETRY_S = 0.05


class MockMcu:
    """Mirrors firmware/tracker_mcu: same messages, same limits, same watchdog."""

    def __init__(self, framing: str = "ascii") -> None:
        self.framing = framing
        self.core = MotionCore()
        self.decoder = protocol.FrameDecoder(framing)
        self.seq = 0
        self.received: list[list[str]] = []
        self._errors = 0
        self._next_tx = 0.0

    def encode(self, body: str) -> bytes:
        return protocol.encode(body, self.framing)

    def boot(self) -> bytes:
        self.core = MotionCore()
        self.decoder = protocol.FrameDecoder(self.framing)
        self._errors = 0
        return self.encode("B,ready")

    def feed(self, data: bytes, now: float) -> bytes:
        """Process incoming bytes, advance the motion, and return what the MCU would send."""
        out = b""
        for fields in self.decoder.feed(data):
            self.received.append(fields)
            if not self._execute(fields, now):
                out += self.encode(f"X,{protocol.ERR_COMMAND}")
        if self.decoder.errors != self._errors:
            self._errors = self.decoder.errors
            out += self.encode(f"X,{protocol.ERR_CHECKSUM}")
        pan, tilt = self.core.step(now)
        if now >= self._next_tx:
            self._next_tx = now + TELEMETRY_S
            out += self.encode(protocol.message("A", self.seq, round(pan * 100), round(tilt * 100), self.core.status))
        return out

    def _execute(self, f: list[str], now: float) -> bool:
        core = self.core
        try:
            kind, seq = f[0], int(f[1])
            if kind == "S":
                pan, tilt, flags = map(int, f[2:])
                core.alive(now)
                core.set_target(pan / 100, tilt / 100, bool(flags & protocol.FLAG_ON_TARGET))
            elif kind == "H" and len(f) == 2:
                core.alive(now)
                core.go_home()
            elif kind == "E" and len(f) == 2:
                core.estop()
            elif kind == "R" and len(f) == 2:
                core.reset()
            elif kind == "C":
                if len(f) != 4 or not self._config(f[2], int(f[3])):
                    return False
            else:
                return False
            self.seq = seq
            return True
        except (ValueError, IndexError):
            return False

    def _config(self, key: str, value: int) -> bool:
        core, deg = self.core, value / 100
        (p0, p1), (t0, t1) = core.limits
        if key == "WDH" and value >= 0:
            core.watchdog_home_s = value
        elif key == "SLEW" and 0 < value <= 100000:
            core.slew = deg
        elif not 0 <= deg <= 180:
            return False
        elif key in ("PMIN", "PMAX"):
            core.limits[0] = (deg, p1) if key == "PMIN" else (p0, deg)
        elif key in ("TMIN", "TMAX"):
            core.limits[1] = (deg, t1) if key == "TMIN" else (t0, deg)
        elif key in ("PHOME", "THOME"):
            core.home[key == "THOME"] = deg
        else:
            return False
        return True


class MockServer:
    """Serves a MockMcu on a TCP port (works on Windows too). Connecting 'resets' it, like an Arduino."""

    def __init__(self, port: int = 0, framing: str = "ascii") -> None:
        self.mcu = MockMcu(framing)
        self._listener = socket.create_server(("127.0.0.1", port))
        self._listener.settimeout(0.1)
        self.url = f"socket://127.0.0.1:{self._listener.getsockname()[1]}"
        self._stop, self._kick = threading.Event(), threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def unplug(self) -> None:
        """Drop the current connection, like pulling the cable."""
        self._kick.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._listener.accept()
            except TimeoutError:
                continue
            self._kick.clear()
            with conn:
                try:
                    self._serve(conn)
                except OSError:
                    log.info("host disconnected")

    def _serve(self, conn: socket.socket) -> None:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        conn.sendall(self.mcu.boot())
        while not self._stop.is_set() and not self._kick.is_set():
            data = b""
            if select.select([conn], [], [], 0.005)[0]:
                data = conn.recv(512)
                if not data:
                    return
            out = self.mcu.feed(data, time.monotonic())
            if out:
                conn.sendall(out)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(1.0)
        self._listener.close()


def serve_pty(framing: str) -> None:
    import pty
    import tty

    master, slave = pty.openpty()
    tty.setraw(slave)
    log.info("use: --set serial.port=%s", os.ttyname(slave))
    mcu = MockMcu(framing)
    os.write(master, mcu.boot())
    while True:
        data = os.read(master, 512) if select.select([master], [], [], 0.005)[0] else b""
        out = mcu.feed(data, time.monotonic())
        if out:
            os.write(master, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=7777)
    parser.add_argument("--framing", choices=["ascii", "cobs"], default="ascii")
    parser.add_argument("--pty", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level="INFO", format="%(message)s")
    try:
        if args.pty:
            serve_pty(args.framing)
        server = MockServer(args.port, args.framing)
        log.info("use: --set serial.port=%s", server.url)
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
