"""Host <-> microcontroller framing.

Body:   "S,102,9350,8800,0"   (type, sequence number, fields; angles in centidegrees)
ascii:  <BODY*XX>\\n           XX = XOR of the body bytes, two hex digits
cobs:   COBS(BODY + CRC16) 00  same body, stronger check; needs firmware built with USE_COBS

Host -> MCU: S set angles | H home | E e-stop | R reset | C config
MCU -> host: A telemetry | B boot | X error
"""
from __future__ import annotations

MAX_BODY = 48       # the firmware uses a fixed buffer of this size

FLAG_ON_TARGET = 1
ERR_CHECKSUM, ERR_FRAME, ERR_COMMAND = 1, 2, 3


def xor_checksum(body: bytes) -> int:
    value = 0
    for byte in body:
        value ^= byte
    return value


def crc16(data: bytes) -> int:
    """CRC-16/CCITT-FALSE."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021 if crc & 0x8000 else crc << 1) & 0xFFFF
    return crc


def cobs_encode(data: bytes) -> bytes:
    """Remove every zero byte so that zero can mark the end of a frame. Frames here are < 254 bytes."""
    out = bytearray()
    for block in data.split(b"\0"):
        out.append(len(block) + 1)
        out += block
    return bytes(out)


def cobs_decode(data: bytes) -> bytes:
    out, i = bytearray(), 0
    while i < len(data):
        code = data[i]
        block = data[i + 1:i + code]
        if code == 0 or len(block) != code - 1:
            raise ValueError("bad COBS frame")
        out += block
        i += code
        if i < len(data):
            out.append(0)
    return bytes(out)


def encode(body: str, framing: str = "ascii") -> bytes:
    raw = body.encode("ascii")
    if len(raw) > MAX_BODY:
        raise ValueError(f"message too long: {body}")
    if framing == "cobs":
        return cobs_encode(raw + crc16(raw).to_bytes(2, "big")) + b"\0"
    return b"<%s*%02X>\n" % (raw, xor_checksum(raw))


def message(kind: str, *fields: int | str) -> str:
    return ",".join([kind, *map(str, fields)])


def set_angles(seq: int, pan_deg: float, tilt_deg: float, on_target: bool) -> str:
    return message("S", seq, round(pan_deg * 100), round(tilt_deg * 100), FLAG_ON_TARGET * on_target)


class FrameDecoder:
    """Feed it any chunks of bytes; it returns the valid bodies and counts the bad frames."""

    def __init__(self, framing: str = "ascii") -> None:
        if framing not in ("ascii", "cobs"):
            raise ValueError(f"unknown serial.framing '{framing}'")
        self._cobs = framing == "cobs"
        self._buf = bytearray()
        self._active = self._cobs
        self.errors = 0

    def feed(self, data: bytes) -> list[list[str]]:
        out = []
        for byte in data:
            if not self._cobs and byte == ord("<"):
                self.errors += bool(self._buf)      # the previous frame never finished
                self._buf.clear()
                self._active = True
            elif self._active and byte == (0 if self._cobs else ord(">")):
                body = self._check(bytes(self._buf))
                self._buf.clear()
                self._active = self._cobs
                if body is None:
                    self.errors += 1
                elif body:
                    out.append(body.split(","))
            elif self._active:
                self._buf.append(byte)
                if len(self._buf) > MAX_BODY + 4:
                    self._buf.clear()
                    self._active = self._cobs
                    self.errors += 1
        return out

    def _check(self, raw: bytes) -> str | None:
        try:
            if self._cobs:
                if not raw:
                    return ""
                data = cobs_decode(raw)
                return data[:-2].decode("ascii") if crc16(data[:-2]) == int.from_bytes(data[-2:], "big") else None
            body, star, check = raw.rpartition(b"*")
            if not star or len(check) != 2 or int(check, 16) != xor_checksum(body):
                return None
            return body.decode("ascii")
        except ValueError:      # bad hex, bad COBS, or non-ASCII
            return None
