"""The serial thread: handshake, rate limiting, keep-alive, e-stop retries, and reconnection."""
from __future__ import annotations

import logging
import threading
import time

import serial
from serial.tools import list_ports

from ..actuators.base import Pose, PoseHistory, ServoMap
from ..actuators.motion import ST_ESTOP
from ..utils.config import Config
from . import protocol

log = logging.getLogger(__name__)

# USB vendor ids: Arduino (2), CH340, FTDI, CP210x, Espressif, Raspberry Pi Pico, Teensy
KNOWN_VIDS = {0x2341, 0x2A03, 0x1A86, 0x0403, 0x10C4, 0x303A, 0x2E8A, 0x16C0}
HANDSHAKE_EXTRA_S = 3.0
RETRY_S = 0.05
RESET_GRACE_S = 0.5
CONFIG_EVERY_S = 2.0
RECONNECT_S = 1.0


class SerialLink:
    def __init__(self, cfg: Config) -> None:
        self._cfg = cfg
        self._map = ServoMap(cfg)
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._wanted: tuple[float, float, bool] | None = None
        self._wanted_at = 0.0
        self._home_request = False
        self._estop_wanted = False
        self._reset_until = 0.0
        self._status = 0
        self._ack_at: float | None = None
        self._pose: Pose = (cfg["control.pan.home_deg"], cfg["control.tilt.home_deg"])
        self.history = PoseHistory()
        self._seq = 0
        self._port_turn = 0
        self.port: str | None = None
        self.mcu_errors = 0
        self.sent = 0
        self._last_problem = ""
        self._thread = threading.Thread(target=self._run, name="serial", daemon=True)

    # ---- used by other threads --------------------------------------------------------------------

    def start(self) -> None:
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(2.0)

    def set_target(self, pan: float, tilt: float, on_target: bool) -> None:
        with self._lock:
            self._wanted, self._wanted_at = (*self._map.convert((pan, tilt)), on_target), time.monotonic()
            self._home_request = False

    def home(self) -> None:
        with self._lock:
            self._wanted, self._home_request = None, True

    def estop(self) -> None:
        with self._lock:
            self._estop_wanted, self._wanted, self._home_request = True, None, False

    def reset(self) -> None:
        with self._lock:
            self._estop_wanted, self._reset_until = False, time.monotonic() + RESET_GRACE_S

    @property
    def connected(self) -> bool:
        return self._ack_at is not None and time.monotonic() - self._ack_at < self._cfg["serial.link_timeout_s"]

    @property
    def estopped(self) -> bool:
        if self._estop_wanted:
            return True
        # Just after a reset, telemetry from before it may still say "stopped".
        return self.connected and bool(self._status & ST_ESTOP) and time.monotonic() > self._reset_until

    @property
    def pose(self) -> Pose:
        return self._pose

    # ---- serial thread ----------------------------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._session()
            except (serial.SerialException, OSError, ValueError) as exc:
                if str(exc) != self._last_problem:      # do not repeat the same line every second
                    log.warning("serial: %s (retrying)", exc)
                    self._last_problem = str(exc)
            except Exception:
                log.exception("serial thread error (retrying)")
            self._ack_at, self.port = None, None
            self._stop.wait(RECONNECT_S)

    def _find_port(self) -> str:
        wanted = self._cfg["serial.port"]
        if wanted != "auto":
            return wanted
        ports = sorted(p.device for p in list_ports.comports() if p.vid in KNOWN_VIDS)
        if not ports:
            raise serial.SerialException("no Arduino/ESP32 found; check the cable or set serial.port")
        self._port_turn += 1        # a different candidate on each attempt
        return ports[self._port_turn % len(ports)]

    def _session(self) -> None:
        port = self._find_port()
        s = self._cfg["serial"]
        with serial.serial_for_url(port, baudrate=s["baud"], timeout=0.005, write_timeout=0.25) as ser:
            decoder = protocol.FrameDecoder(s["framing"])
            self._handshake(ser, decoder, port)
            self.port, self._last_problem = port, ""
            log.info("serial link up on %s", port)
            self._configure(ser)
            last_rx = last_config = time.monotonic()
            last_sent_at = last_urgent = 0.0
            last_sent: tuple[float, float, bool] | None = None
            while not self._stop.is_set():
                for fields in decoder.feed(ser.read(ser.in_waiting or 1)):
                    last_rx = time.monotonic()
                    if fields[0] == "B":        # it rebooted (brown-out?) and is back at its home position
                        log.warning("microcontroller restarted; check the servo power supply")
                        self._ack_at, last_sent, self._status = None, None, 0
                        self._configure(ser)
                    else:
                        self._handle(fields)
                now = time.monotonic()
                if now - last_rx > HANDSHAKE_EXTRA_S:
                    raise serial.SerialException("microcontroller stopped answering")
                with self._lock:
                    wanted, age = self._wanted, now - self._wanted_at
                    home, self._home_request = self._home_request, False
                    estop, resetting = self._estop_wanted, now < self._reset_until
                stopped = bool(self._status & ST_ESTOP)
                if (estop and not stopped) or (resetting and stopped):
                    if now - last_urgent >= RETRY_S:    # repeat until the MCU confirms it
                        self._send(ser, "E" if estop else "R")
                        last_urgent = now
                    continue
                if home:
                    self._send(ser, "H")
                    last_sent = None
                # Only forward fresh commands. If the control thread hangs we go quiet, and the MCU's
                # watchdog stops the head; an unconditional keep-alive would defeat the watchdog.
                if wanted is None or age > s["link_timeout_s"] or estop:
                    continue
                if now - last_config > CONFIG_EVERY_S:  # cheap, and repairs a lost config message
                    self._configure(ser)
                    last_config = now
                moved = last_sent is None or wanted[2] != last_sent[2] or max(
                    abs(wanted[0] - last_sent[0]), abs(wanted[1] - last_sent[1])) >= s["min_delta_deg"]
                since = now - last_sent_at
                if (moved and since >= 1 / s["rate_hz"]) or since >= s["keepalive_s"]:
                    last_sent = wanted if moved else last_sent
                    self._write(ser, protocol.set_angles(self._next_seq(), *last_sent))
                    last_sent_at = now

    def _handshake(self, ser, decoder, port: str) -> None:
        """Opening the port resets an Arduino. Wait for its boot message, or telemetry if it did not reset."""
        start = time.monotonic()
        wait = self._cfg["serial.boot_wait_s"]
        while not self._stop.is_set():
            waited = time.monotonic() - start
            kinds = {f[0] for f in decoder.feed(ser.read(ser.in_waiting or 1))}
            if "B" in kinds or ("A" in kinds and waited > wait / 4):
                return
            if waited > wait + HANDSHAKE_EXTRA_S:
                raise serial.SerialException(f"nothing on {port} speaks the tracker protocol (firmware flashed? "
                                             "Serial Monitor closed? same framing?)")

    def _configure(self, ser) -> None:
        (pan_lo, pan_hi), (tilt_lo, tilt_hi) = self._map.servo_limits()
        c, s = self._cfg["control"], self._cfg["serial"]
        for key, value in (("PMIN", pan_lo * 100), ("PMAX", pan_hi * 100), ("TMIN", tilt_lo * 100),
                           ("TMAX", tilt_hi * 100), ("PHOME", c["pan"]["home_deg"] * 100),
                           ("THOME", c["tilt"]["home_deg"] * 100), ("SLEW", s["mcu_slew_deg_s"] * 100),
                           ("WDH", s["watchdog_home_s"])):
            self._send(ser, "C", key, round(value))

    def _next_seq(self) -> int:
        self._seq = (self._seq + 1) % 10000
        return self._seq

    def _send(self, ser, kind: str, *fields) -> None:
        self._write(ser, protocol.message(kind, self._next_seq(), *fields))

    def _write(self, ser, body: str) -> None:
        ser.write(protocol.encode(body, self._cfg["serial.framing"]))
        self.sent += 1

    def _handle(self, fields: list[str]) -> None:
        try:
            if fields[0] == "A":
                _, _, pan, tilt, status = fields
                pose = self._map.convert((int(pan) / 100, int(tilt) / 100))
                self._status, self._pose, self._ack_at = int(status), pose, time.monotonic()
                self.history.add(self._ack_at, pose)
            elif fields[0] == "X":
                self.mcu_errors += 1
                log.debug("microcontroller reported error %s", fields[1:])
        except ValueError:
            log.warning("unexpected message from microcontroller: %s", fields)
