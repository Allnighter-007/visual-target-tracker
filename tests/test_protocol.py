import random

import pytest

from tracker.comms.protocol import (FrameDecoder, cobs_decode, cobs_encode, crc16, encode, set_angles, xor_checksum)


def test_known_values():
    assert crc16(b"123456789") == 0x29B1        # published CRC-16/CCITT-FALSE check value
    assert encode("S,102,9350,8800,0") == b"<S,102,9350,8800,0*%02X>\n" % xor_checksum(b"S,102,9350,8800,0")
    assert set_angles(5, 93.5, 88, True) == "S,5,9350,8800,1"


@pytest.mark.parametrize("data", [b"", b"\0", b"a\0b", b"\0\0", b"abc", b"x\0"])
def test_cobs_round_trip(data):
    coded = cobs_encode(data)
    assert 0 not in coded and cobs_decode(coded) == data


@pytest.mark.parametrize("framing", ["ascii", "cobs"])
def test_round_trip_in_any_chunks(framing):
    bodies = ["S,1,9350,8800,0", "A,2,100,200,9", "B,ready"]
    stream = b"".join(encode(b, framing) for b in bodies)
    for size in (1, 3, len(stream)):
        decoder = FrameDecoder(framing)
        got = [f for i in range(0, len(stream), size) for f in decoder.feed(stream[i:i + size])]
        assert got == [b.split(",") for b in bodies] and decoder.errors == 0


@pytest.mark.parametrize("framing", ["ascii", "cobs"])
def test_every_single_bit_error_is_caught(framing):
    good = encode("S,1,9350,8800,0", framing)
    for i in range(1, len(good) - 2):
        for bit in range(8):
            bad = bytearray(good)
            bad[i] ^= 1 << bit
            # A flip can turn a byte into a delimiter; then the frame is cut, which must fail too.
            # Lower-case hex in the checksum is the only harmless change.
            for body in FrameDecoder(framing).feed(bytes(bad)):
                assert body == ["S", "1", "9350", "8800", "0"]


@pytest.mark.parametrize("framing", ["ascii", "cobs"])
def test_recovers_after_garbage(framing):
    decoder = FrameDecoder(framing)
    decoder.feed(random.Random(1).randbytes(5000))
    assert decoder.errors > 0
    decoder.feed(b"\0" if framing == "cobs" else b"")
    assert decoder.feed(encode("H,1", framing)) == [["H", "1"]]


def test_too_long_is_refused():
    with pytest.raises(ValueError):
        encode("S," + "9" * 60)
