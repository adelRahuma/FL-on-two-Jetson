"""LoRaLink against a simulated modem that follows the same protocol as lora_modem.ino.
Run: python -m pytest -q. No hardware needed."""
import struct

import pytest

from pqfl.loralink import (
    R_CFGOK, R_ERROR, R_PONG, R_RX, R_TXDONE, T_CFG, T_PING, T_TX,
    FrameReader, LoRaError, LoRaLink, encode_frame,
)


class FakeModem:
    """Serial-like object: parses frames written to it and queues replies, like the sketch."""

    def __init__(self, airtime_us=41216):
        self.out = bytearray()
        self.reader = FrameReader()
        self.airtime_us = airtime_us
        self.sent = []
        self.cfg = None

    # serial API used by LoRaLink
    @property
    def in_waiting(self):
        return len(self.out)

    def read(self, n):
        data, self.out = bytes(self.out[:n]), self.out[n:]
        return data

    def write(self, data):
        for ftype, payload in self.reader.feed(data):
            if ftype == T_PING:
                self.out += encode_frame(R_PONG, b"\x01")
            elif ftype == T_CFG:
                self.cfg = struct.unpack(">IBIBbB", payload)
                self.out += encode_frame(R_CFGOK)
            elif ftype == T_TX:
                self.sent.append(payload)
                self.out += encode_frame(R_TXDONE, struct.pack(">I", self.airtime_us))

    def reset_input_buffer(self):
        self.out.clear()

    def close(self):
        pass

    # test helper: pretend the radio received a packet
    def inject_rx(self, data, rssi=-57, snr=9.25):
        self.out += encode_frame(R_RX, struct.pack(">hb", rssi, int(snr * 4)) + data)


def test_open_ping_configure_send_receive():
    m = FakeModem()
    link = LoRaLink(serial_obj=m, duty_cycle=None).open()
    assert link.firmware == 1
    link.configure(sf=9, tx_power_dbm=14)
    assert m.cfg == (868_100_000, 9, 125_000, 5, 14, 1)
    assert link.send(b"hello") == pytest.approx(41.216)
    assert m.sent == [b"hello"]
    m.inject_rx(b"world", rssi=-101, snr=-3.5)
    pkt = link.receive(timeout=0.5)
    assert (pkt.data, pkt.rssi, pkt.snr) == (b"world", -101, -3.5)
    assert link.receive(timeout=0.05) is None


def test_duty_cycle_wait_is_99x_airtime():
    m = FakeModem(airtime_us=10_000)  # 10 ms
    link = LoRaLink(serial_obj=m, duty_cycle=0.01).open()
    link.send(b"x")
    import time
    t0 = time.perf_counter()
    link.send(b"y")                   # must wait ~990 ms
    assert time.perf_counter() - t0 >= 0.95


def test_packet_size_limits():
    link = LoRaLink(serial_obj=FakeModem(), duty_cycle=None).open()
    link.send(bytes(255))
    with pytest.raises(ValueError):
        link.send(bytes(256))
    with pytest.raises(ValueError):
        link.send(b"")


def test_modem_error_reported():
    m = FakeModem()
    link = LoRaLink(serial_obj=m, duty_cycle=None).open()
    m.out += encode_frame(R_ERROR, b"\x06")
    with pytest.raises(LoRaError, match="transmit failed"):
        link.receive(timeout=0.2)


def test_frame_reader_resyncs_after_garbage_and_split_frames():
    r = FrameReader()
    f1, f2 = encode_frame(R_PONG, b"\x01"), encode_frame(R_RX, b"\xff\xc7\x24abc")
    bad = bytearray(encode_frame(R_PONG, b"\x02"))
    bad[-1] ^= 0xFF                                     # wrong checksum: must be skipped
    stream = b"\x00\x13\xAA" + f1 + bytes(bad) + f2
    got = []
    for i in range(0, len(stream), 3):                  # feed in small pieces, like USB does
        got += r.feed(stream[i : i + 3])
    assert got == [(R_PONG, b"\x01"), (R_RX, b"\xff\xc7\x24abc")]
