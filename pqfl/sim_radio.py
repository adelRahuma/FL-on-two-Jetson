"""Simulated LoRa radios for testing without hardware.

Each SimModem behaves like the Arduino modem (arduino/lora_modem/lora_modem.ino) seen from
LoRaLink: same serial frames, same commands. A SimMedium connects the modems:
  * a transmission takes the formula airtime for the configured SF/bandwidth/coding rate
    (real time, unless time_scale < 1 speeds everything up);
  * the packet reaches every other modem on the same frequency and SF, unless
      - that modem is itself transmitting at the time (LoRa radios are half-duplex), or
      - it is randomly lost (loss = probability per packet per receiver);
  * RSSI/SNR are fixed placeholder values.

    medium = SimMedium(loss=0.1, seed=1)
    a, b = medium.modem(), medium.modem()
    link_a = LoRaLink(serial_obj=a, duty_cycle=None).open()

Not modelled: collisions between two transmitters, distance, interference, capture effect.
"""
from __future__ import annotations

import random
import struct
import threading
import time

from .loralink import (
    R_CFGOK, R_PONG, R_RX, R_TXDONE, T_CFG, T_PING, T_TX, FrameReader, encode_frame, lora_airtime_s,
)


class SimMedium:
    def __init__(self, loss: float = 0.0, seed: int | None = None, time_scale: float = 1.0,
                 rssi: int = -60, snr: float = 9.0):
        self.loss = loss
        self.rng = random.Random(seed)
        self.time_scale = time_scale
        self.rssi, self.snr = rssi, snr
        self.modems: list[SimModem] = []
        self.lock = threading.Lock()
        self.delivered = self.lost = 0

    def modem(self) -> "SimModem":
        m = SimModem(self)
        self.modems.append(m)
        return m

    def _transmit(self, sender: "SimModem", pkt: bytes, airtime_s: float):
        """Called when sender's transmission ends: deliver to every eligible receiver."""
        t_end = time.perf_counter()
        t_start = t_end - airtime_s * self.time_scale
        for m in self.modems:
            if m is sender or (m.freq, m.sf, m.bw) != (sender.freq, sender.sf, sender.bw):
                continue
            with self.lock:
                if m.tx_start < t_end and m.tx_until > t_start:
                    self.lost += 1                       # receiver was transmitting: half-duplex
                    continue
                if self.rng.random() < self.loss:
                    self.lost += 1
                    continue
                self.delivered += 1
            m.push(encode_frame(R_RX, struct.pack(">hb", self.rssi, int(self.snr * 4)) + pkt))


class SimModem:
    """Serial-port-like object for LoRaLink (write/read/in_waiting/reset_input_buffer/close)."""

    def __init__(self, medium: SimMedium):
        self.medium = medium
        self.out = bytearray()
        self.lock = threading.Lock()
        self.reader = FrameReader()
        self.freq, self.sf, self.bw, self.cr = 868_100_000, 7, 125_000, 5
        self.tx_start = self.tx_until = 0.0

    # ---- serial API
    @property
    def in_waiting(self):
        with self.lock:
            return len(self.out)

    def read(self, n):
        with self.lock:
            data = bytes(self.out[:n])
            del self.out[:n]
        if not data:
            time.sleep(0.002)                            # behave like a serial read timeout
        return data

    def push(self, data: bytes):
        with self.lock:
            self.out += data

    def reset_input_buffer(self):
        with self.lock:
            self.out.clear()

    def close(self):
        pass

    def write(self, data):
        for ftype, payload in self.reader.feed(bytes(data)):
            if ftype == T_PING:
                self.push(encode_frame(R_PONG, b"\x01"))
            elif ftype == T_CFG:
                freq, sf, bw, cr, _power, _crc = struct.unpack(">IBIBbB", payload)
                self.freq, self.sf, self.bw, self.cr = freq, sf, bw, cr
                self.push(encode_frame(R_CFGOK))
            elif ftype == T_TX:
                self._start_tx(bytes(payload))

    def _start_tx(self, pkt: bytes):
        airtime = lora_airtime_s(len(pkt), self.sf, self.bw, self.cr)
        now = time.perf_counter()
        with self.medium.lock:
            self.tx_start, self.tx_until = now, now + airtime * self.medium.time_scale

        def done():
            self.medium._transmit(self, pkt, airtime)
            self.push(encode_frame(R_TXDONE, struct.pack(">I", int(airtime * 1e6))))

        threading.Timer(airtime * self.medium.time_scale, done).start()
