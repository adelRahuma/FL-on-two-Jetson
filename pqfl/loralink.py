"""Talk to the Arduino LoRa modem (arduino/lora_modem/lora_modem.ino) over USB serial.

Example:
    from pqfl.loralink import LoRaLink
    with LoRaLink("COM5") as link:            # Linux/Jetson: "/dev/ttyACM0"
        link.configure(sf=7)
        airtime_ms = link.send(b"hello")
        pkt = link.receive(timeout=5)          # None if nothing arrived
        if pkt:
            print(pkt.data, pkt.rssi, pkt.snr)

Duty cycle (send() waits automatically). Two policies:
  * "per-packet" (default): after each transmission the radio stays silent for
    (1/duty_cycle - 1) x its airtime, i.e. 99x at 1%. This is how LoRaWAN devices enforce it
    (LoRaMAC "band off-time"), and is the conservative choice.
  * "hourly": total airtime in any rolling 60-minute window may not exceed duty_cycle x 3600 s
    (36 s at 1%). This is how the ETSI EN 300 220 rule is written, and allows short bursts.
Check the rules for your band and country; 1% applies to most of the EU/UK 868 MHz band.
"""
from __future__ import annotations

import math
import struct
import time
from collections import deque
from dataclasses import dataclass

T_CFG, T_TX, T_PING = 0x01, 0x02, 0x03
R_READY, R_TXDONE, R_RX, R_ERROR, R_CFGOK, R_PONG = 0x81, 0x82, 0x83, 0x84, 0x85, 0x86
ERRORS = {1: "radio init failed (check the shield is seated and the pins)", 2: "bad checksum on serial frame",
          3: "bad length", 4: "bad configuration value", 5: "unknown command", 6: "transmit failed"}
MAX_PACKET = 255


class LoRaError(Exception):
    pass


def lora_airtime_s(payload_len: int, sf: int, bw_hz: int = 125_000, cr: int = 5, preamble: int = 8,
                   crc: bool = True, explicit_header: bool = True) -> float:
    """Semtech SX127x time-on-air formula (cr = coding-rate denominator, 5 = 4/5)."""
    t_sym = (2 ** sf) / bw_hz
    de = 1 if (sf >= 11 and bw_hz == 125_000) else 0
    h = 0 if explicit_header else 1
    num = 8 * payload_len - 4 * sf + 28 + (16 if crc else 0) - 20 * h
    n_payload = 8 + max(math.ceil(num / (4 * (sf - 2 * de))) * cr, 0)
    return (preamble + 4.25) * t_sym + n_payload * t_sym


@dataclass
class RxPacket:
    data: bytes
    rssi: int        # dBm
    snr: float       # dB
    t: float         # time.perf_counter() when the frame arrived on USB


def encode_frame(ftype: int, payload: bytes = b"") -> bytes:
    hdr = bytes([ftype]) + struct.pack(">H", len(payload))
    check = 0
    for b in hdr + payload:
        check ^= b
    return b"\xAA\x55" + hdr + payload + bytes([check])


class FrameReader:
    """Incremental parser for modem frames; resynchronises on 0xAA 0x55 after garbage."""

    def __init__(self):
        self.buf = bytearray()

    def feed(self, data: bytes):
        self.buf.extend(data)
        frames = []
        while True:
            i = self.buf.find(b"\xAA\x55")
            if i < 0:
                del self.buf[:-1]  # keep a trailing 0xAA in case the 0x55 is still on its way
                return frames
            del self.buf[:i]
            if len(self.buf) < 5:
                return frames
            ftype = self.buf[2]
            (length,) = struct.unpack_from(">H", self.buf, 3)
            if length > MAX_PACKET + 3:
                del self.buf[:2]      # impossible length: drop the sync bytes and resync
                continue
            total = 5 + length + 1
            if len(self.buf) < total:
                return frames
            payload = bytes(self.buf[5 : 5 + length])
            check = 0
            for b in self.buf[2 : 5 + length]:
                check ^= b
            if check == self.buf[5 + length]:
                frames.append((ftype, payload))
                del self.buf[:total]
            else:
                del self.buf[:2]      # corrupted: resync from the next 0xAA 0x55


class LoRaLink:
    def __init__(self, port: str | None = None, baud: int = 115200, duty_cycle: float | None = 0.01,
                 serial_obj=None, reset_wait: float = 2.5, duty_policy: str = "per-packet"):
        """port: serial port name. serial_obj: an already-open serial-like object (used by tests).

        duty_cycle: fraction of time the radio may transmit (0.01 = 1%), or None to disable the
        wait (only for a shielded lab set-up or a band without duty-cycle rules).
        duty_policy: "per-packet" or "hourly" (see the module docstring).
        """
        if duty_policy not in ("per-packet", "hourly"):
            raise ValueError("duty_policy must be 'per-packet' or 'hourly'")
        self.port = port
        self.baud = baud
        self.duty_cycle = duty_cycle
        self.duty_policy = duty_policy
        self.reset_wait = reset_wait
        self.ser = serial_obj
        self.reader = FrameReader()
        self.rx_queue: list[RxPacket] = []
        self.next_tx_allowed = 0.0
        self.tx_history: deque = deque()     # (end time, airtime s) for the hourly policy
        self.total_airtime_s = 0.0
        self.tx_count = 0
        self.duty_wait_s = 0.0               # total time spent waiting for the duty cycle
        self.sf, self.bw_hz, self.cr = 7, 125_000, 5
        self.firmware = None

    # ------------------------------------------------------------ connection
    def open(self):
        if self.ser is None:
            import serial  # pyserial

            self.ser = serial.Serial(self.port, self.baud, timeout=0.02)
            time.sleep(self.reset_wait)   # opening the port resets the Uno; give it time to boot
        self.ser.reset_input_buffer()
        self.firmware = self.ping()
        return self

    def close(self):
        if self.ser is not None:
            self.ser.close()

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.close()

    # ------------------------------------------------------------ low level
    def _write(self, ftype: int, payload: bytes = b""):
        self.ser.write(encode_frame(ftype, payload))

    def _read_frames(self, timeout: float):
        data = self.ser.read(max(1, self.ser.in_waiting or 1))
        frames = self.reader.feed(data) if data else []
        now = time.perf_counter()
        out = []
        for ftype, payload in frames:
            if ftype == R_RX:
                rssi, snr4 = struct.unpack_from(">hb", payload, 0)
                self.rx_queue.append(RxPacket(payload[3:], rssi, snr4 / 4.0, now))
            else:
                out.append((ftype, payload))
        return out

    def _wait_for(self, wanted: set[int], timeout: float):
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            for ftype, payload in self._read_frames(0.02):
                if ftype == R_ERROR:
                    code = payload[0] if payload else 0
                    raise LoRaError(f"modem error {code}: {ERRORS.get(code, 'unknown')}")
                if ftype in wanted:
                    return ftype, payload
        raise LoRaError(f"no reply from modem within {timeout} s (is the sketch uploaded and the port right?)")

    # ------------------------------------------------------------ commands
    def ping(self, timeout: float = 3.0) -> int:
        self._write(T_PING)
        _, payload = self._wait_for({R_PONG}, timeout)
        return payload[0]

    def configure(self, freq_hz: int = 868_100_000, sf: int = 7, bw_hz: int = 125_000, cr: int = 5,
                  tx_power_dbm: int = 14, crc: bool = True):
        """Both radios must use the same frequency, SF, bandwidth, coding rate and CRC setting."""
        self.sf, self.bw_hz, self.cr = sf, bw_hz, cr
        self.freq_hz, self.tx_power_dbm = freq_hz, tx_power_dbm
        payload = struct.pack(">IBIBbB", freq_hz, sf, bw_hz, cr, tx_power_dbm, 1 if crc else 0)
        self._write(T_CFG, payload)
        self._wait_for({R_CFGOK}, 3.0)

    def airtime_s(self, payload_len: int) -> float:
        """Formula airtime for a packet of this size with the current radio settings."""
        return lora_airtime_s(payload_len, self.sf, self.bw_hz, self.cr)

    def duty_wait_needed(self, payload_len: int = MAX_PACKET) -> float:
        """Seconds to wait before a packet of payload_len bytes may be sent (0 if allowed now)."""
        if not self.duty_cycle:
            return 0.0
        now = time.perf_counter()
        if self.duty_policy == "per-packet":
            return max(0.0, self.next_tx_allowed - now)
        # hourly: rolling 3600 s window, budget duty_cycle x 3600 s of airtime
        window, budget = 3600.0, self.duty_cycle * 3600.0
        while self.tx_history and self.tx_history[0][0] <= now - window:
            self.tx_history.popleft()
        need = self.airtime_s(payload_len)
        used = sum(a for _, a in self.tx_history)
        if used + need <= budget:
            return 0.0
        # wait until enough old transmissions leave the window
        excess = used + need - budget
        for t_end, a in self.tx_history:
            excess -= a
            if excess <= 0:
                return max(0.0, t_end + window - now)
        return window

    def wait_duty_cycle(self, payload_len: int = MAX_PACKET):
        delay = self.duty_wait_needed(payload_len)
        if delay > 0:
            self.duty_wait_s += delay
            time.sleep(delay)

    def send(self, data: bytes, timeout: float = 10.0) -> float:
        """Transmit one packet (1-255 bytes). Blocks for the duty-cycle wait, then for the
        transmission itself. Returns the airtime measured by the modem, in milliseconds."""
        if not 1 <= len(data) <= MAX_PACKET:
            raise ValueError(f"LoRa packet must be 1-{MAX_PACKET} bytes, got {len(data)}")
        if self.duty_cycle:
            self.wait_duty_cycle(len(data))
        self._write(T_TX, bytes(data))
        _, payload = self._wait_for({R_TXDONE}, max(timeout, 2 * self.airtime_s(len(data)) + 2))
        (airtime_us,) = struct.unpack(">I", payload)
        airtime_s = airtime_us / 1e6
        self.total_airtime_s += airtime_s
        self.tx_count += 1
        now = time.perf_counter()
        if self.duty_cycle:
            self.next_tx_allowed = now + airtime_s * (1 / self.duty_cycle - 1)
            self.tx_history.append((now, airtime_s))
        return airtime_us / 1e3

    def receive(self, timeout: float = 5.0) -> RxPacket | None:
        """Return the next received packet, or None if nothing arrives within `timeout` seconds."""
        end = time.perf_counter() + timeout
        while True:
            if self.rx_queue:
                return self.rx_queue.pop(0)
            if time.perf_counter() >= end:
                return None
            for ftype, payload in self._read_frames(0.02):
                if ftype == R_ERROR:
                    code = payload[0] if payload else 0
                    raise LoRaError(f"modem error {code}: {ERRORS.get(code, 'unknown')}")
