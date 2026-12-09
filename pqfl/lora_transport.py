"""Reliable messages over LoRa: fragmentation, selective acknowledgement, retransmission.

A message (e.g. an 881-byte ClientHello) is split into LoRa packets of at most 255 bytes:

    DATA  | 0x10 or 0x11 | msg id (1) | fragment index (1) | fragment count (1) | up to 251 B data
    ACK   | 0x20 | msg id (1) | fragment count (1) | bitmap of fragments received (1 bit each)

0x11 = DATA with the "poll" bit: "this is the last packet of my burst, tell me what you have".

Sender: sends a burst (all fragments the first time), polling on the burst's last packet, then
waits for an ACK. The ACK's bitmap says which fragments arrived; only the missing ones are sent
again, again with a poll on the last. If no ACK arrives in time, the sender re-sends one
fragment with the poll bit as a probe, which makes the receiver report its state.

Receiver: collects fragments; it sends an ACK (its current bitmap) whenever a packet carries the
poll bit, and when the set is complete. If a fragment of a message it already completed arrives
again (its ACK was lost), it re-sends the full ACK.

Implicit acknowledgement: in a request/response exchange, if the peer starts sending its NEXT
message, it must have received ours completely. The sender treats that as an ACK, which saves
waiting when an ACK is lost.

Every transmission goes through LoRaLink.send(), so the duty-cycle rules are always respected.
Byte and airtime counters are kept for the measurements (see `stats`).
"""
from __future__ import annotations

import math
import os
import struct
import time
from collections import deque

from .loralink import MAX_PACKET, LoRaLink

K_DATA, K_ACK = 0x10, 0x20
POLL = 0x01
DATA_HDR = 4
MAX_FRAGMENTS = 255


class TransportError(Exception):
    pass


def _bitmap(received: set[int], count: int) -> bytes:
    b = bytearray(math.ceil(count / 8))
    for i in received:
        b[i // 8] |= 1 << (i % 8)
    return bytes(b)


def _from_bitmap(b: bytes, count: int) -> set[int]:
    return {i for i in range(count) if i // 8 < len(b) and b[i // 8] & (1 << (i % 8))}


class LoRaMessenger:
    def __init__(self, link: LoRaLink, retries: int = 8, ack_timeout: float | None = None,
                 max_payload: int = MAX_PACKET, log=None):
        """retries: how many times a message may be re-tried (resend missing / probe) before failing.
        ack_timeout: seconds to wait for an ACK; default is computed from the radio settings and,
        with the per-packet duty-cycle policy, allows for the peer's own duty-cycle wait."""
        self.link = link
        self.retries = retries
        self.ack_timeout = ack_timeout
        self.chunk = max_payload - DATA_HDR
        self.log = log or (lambda msg: None)
        self.next_id = os.urandom(1)[0]
        self.pending: deque = deque()              # DATA packets received early (implicit ACK)
        self.done: dict[int, int] = {}              # recently completed incoming msg id -> fragment count
        self.done_order: deque = deque(maxlen=8)
        self.reset_stats()

    # ------------------------------------------------------------------ statistics
    def reset_stats(self):
        self.stats = {"data_packets": 0, "data_retransmissions": 0, "probes": 0, "acks_sent": 0,
                      "acks_received": 0, "implicit_acks": 0, "bytes_on_air": 0,
                      "airtime_ms": 0.0, "duty_wait_s": 0.0, "messages_sent": 0, "messages_received": 0}
        self._duty_wait_start = self.link.duty_wait_s

    def snapshot(self) -> dict:
        s = dict(self.stats)
        s["duty_wait_s"] = round(self.link.duty_wait_s - self._duty_wait_start, 3)
        s["airtime_ms"] = round(s["airtime_ms"], 3)
        return s

    def _tx(self, pkt: bytes):
        ms = self.link.send(pkt)
        self.stats["airtime_ms"] += ms
        self.stats["bytes_on_air"] += len(pkt)

    def _send_ack(self, msg_id: int, count: int, received: set[int]):
        self._tx(struct.pack(">BBB", K_ACK, msg_id, count) + _bitmap(received, count))
        self.stats["acks_sent"] += 1

    def default_ack_timeout(self) -> float:
        if self.ack_timeout:
            return self.ack_timeout
        t = self.link.airtime_s(3 + 32) + 2.0       # ACK airtime + serial/processing margin
        if self.link.duty_cycle and self.link.duty_policy == "per-packet":
            # the peer may still be in its own off-time after its last (largest) transmission
            t += self.link.airtime_s(MAX_PACKET) * (1 / self.link.duty_cycle - 1) * 1.05
        return t

    # ------------------------------------------------------------------ sending
    def send_message(self, data: bytes) -> int:
        """Send one message reliably. Returns the number of payload bytes (len(data)).
        Raises TransportError after `retries` unsuccessful attempts."""
        frags = [data[i:i + self.chunk] for i in range(0, max(len(data), 1), self.chunk)]
        count = len(frags)
        if count > MAX_FRAGMENTS:
            raise TransportError(f"message too large: {len(data)} B needs {count} fragments (max {MAX_FRAGMENTS})")
        msg_id = self.next_id
        self.next_id = (self.next_id + 1) % 256
        to_send = list(range(count))
        first = True
        for attempt in range(self.retries + 1):
            for n, i in enumerate(to_send):
                kind = K_DATA | (POLL if n == len(to_send) - 1 else 0)   # poll on the burst's last packet
                self._tx(struct.pack(">BBBB", kind, msg_id, i, count) + frags[i])
                self.stats["data_packets"] += 1
                if not first:
                    self.stats["data_retransmissions"] += 1
            first = False
            result = self._await_ack(msg_id, count, self.default_ack_timeout())
            if result == "implicit":
                self.stats["implicit_acks"] += 1
                break
            if result is None:                       # nothing heard: probe with one polled fragment
                self.log(f"msg {msg_id}: no ACK (attempt {attempt + 1}); probing")
                to_send = [to_send[-1]]
                self.stats["probes"] += 1
                continue
            missing = sorted(set(range(count)) - result)
            if not missing:
                break
            self.log(f"msg {msg_id}: receiver is missing fragments {missing}; resending")
            to_send = missing
        else:
            raise TransportError(f"message {msg_id} ({len(data)} B, {count} fragments) not acknowledged "
                                 f"after {self.retries} retries")
        self.stats["messages_sent"] += 1
        return len(data)

    def _await_ack(self, msg_id: int, count: int, timeout: float):
        deadline = time.perf_counter() + timeout
        while True:
            remaining = deadline - time.perf_counter()
            if remaining <= 0:
                return None
            pkt = self.link.receive(timeout=min(remaining, 0.5))
            if pkt is None or len(pkt.data) < 3:
                continue
            kind, pid = pkt.data[0], pkt.data[1]
            if kind == K_ACK and pid == msg_id:
                self.stats["acks_received"] += 1
                return _from_bitmap(pkt.data[3:], count)
            if kind & ~POLL == K_DATA and len(pkt.data) >= DATA_HDR:
                if pid in self.done:                  # peer re-sent an old message: our ACK was lost
                    if kind & POLL:
                        self._send_ack(pid, self.done[pid], set(range(self.done[pid])))
                    continue
                self.pending.append(pkt)              # peer moved on: it has our message
                return "implicit"
            # anything else (old ACKs, other traffic) is ignored

    # ------------------------------------------------------------------ receiving
    def receive_message(self, timeout: float) -> bytes:
        """Wait up to `timeout` seconds for one complete message and return it."""
        deadline = time.perf_counter() + timeout
        partial: dict[int, dict] = {}
        while True:
            if self.pending:
                pkt = self.pending.popleft()
            else:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise TransportError(f"no complete message within {timeout:.0f} s")
                pkt = self.link.receive(timeout=min(remaining, 0.5))
                if pkt is None:
                    continue
            d = pkt.data
            if len(d) < DATA_HDR or d[0] & ~POLL != K_DATA:
                continue                              # stray ACKs or other traffic
            poll = bool(d[0] & POLL)
            msg_id, idx, count = d[1], d[2], d[3]
            if count == 0 or idx >= count:
                continue
            if msg_id in self.done:                   # duplicate of a finished message: re-ACK if polled
                if poll:
                    self._send_ack(msg_id, self.done[msg_id], set(range(self.done[msg_id])))
                continue
            entry = partial.setdefault(msg_id, {"count": count, "frags": {}})
            entry["frags"][idx] = d[DATA_HDR:]
            have = set(entry["frags"])
            complete = len(have) == count
            if complete or poll:
                self._send_ack(msg_id, count, have)
            if complete:
                if len(self.done_order) == self.done_order.maxlen:
                    self.done.pop(self.done_order[0], None)
                self.done_order.append(msg_id)
                self.done[msg_id] = count
                self.stats["messages_received"] += 1
                return b"".join(entry["frags"][i] for i in range(count))

    def linger(self, seconds: float):
        """Keep answering re-sent fragments of finished messages for a while (so a peer whose
        last ACK was lost can finish), without accepting new messages."""
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            pkt = self.link.receive(timeout=min(0.5, max(0.01, end - time.perf_counter())))
            is_data = pkt is not None and len(pkt.data) >= DATA_HDR and pkt.data[0] & ~POLL == K_DATA
            if is_data and pkt.data[1] in self.done:
                mid = pkt.data[1]
                if pkt.data[0] & POLL:
                    self._send_ack(mid, self.done[mid], set(range(self.done[mid])))
            elif is_data:
                self.pending.append(pkt)              # a new message has started: keep it
                return
