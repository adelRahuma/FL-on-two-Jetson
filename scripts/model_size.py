#!/usr/bin/env python3
"""Exact model-update sizes for both workloads, and what sending one over LoRa would take.

Usage:
    python scripts/model_size.py                 # default sizes
    python scripts/model_size.py --dims 784 5000 # numpy task with other dims

Sizes are computed by serialising real arrays with the same code the system uses (pqfl/wire.py),
so they match `plain_bytes` / `wire_bytes` in the CSVs exactly. PyTorch is NOT needed: the CNN's
tensor shapes are listed below and must be kept in sync with pqfl/task_torch.py.

LoRa figures are ESTIMATES from the Semtech airtime formula (no measurement):
  * LoRaWAN EU868 application payload limit per uplink: 51 B at DR0-2 (SF12-10), 115 B at DR3 (SF9),
    222 B at DR4-5 (SF8-7)  [LoRaWAN Regional Parameters; check the version you deploy]
  * LoRaWAN adds 13 B per uplink (MHDR 1 + FHDR 7 + FPort 1 + MIC 4), no FOpts assumed
  * raw LoRa point-to-point (e.g. SX1276 / Dragino shield, no LoRaWAN): up to 255 B per packet
  * 125 kHz bandwidth, coding rate 4/5, 8-symbol preamble, explicit header, CRC on,
    low-data-rate optimisation on for SF11/SF12
  * 1 % duty cycle (most EU868 sub-bands): after each packet the radio must stay silent 99x its airtime
  * fragmentation header of FRAG_HDR bytes per packet (sequence number etc.) is assumed for every packet
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pqfl.crypto import FRAME_OVERHEAD  # noqa: E402
from pqfl.wire import ndarrays_to_bytes  # noqa: E402

CLASSES = 10
# pqfl/task_torch.py: Conv(1->16,3x3) Conv(16->32,3x3) Linear(32*7*7->128) Linear(128->10)
TORCH_SHAPES = [(16, 1, 3, 3), (16,), (32, 16, 3, 3), (32,), (128, 32 * 7 * 7), (128,), (10, 128), (10,)]

FRAG_HDR = 2  # bytes per packet for a fragment index; an assumption, adjust to your scheme

LORA_SETTINGS = [
    # name, SF, max application payload per packet, per-packet protocol overhead
    ("LoRaWAN DR0 (SF12)", 12, 51, 13),
    ("LoRaWAN DR3 (SF9)", 9, 115, 13),
    ("LoRaWAN DR5 (SF7)", 7, 222, 13),
    ("Raw LoRa SF7", 7, 255, 0),
]


def airtime_s(phy_payload: int, sf: int, bw: float = 125e3, cr: int = 1, preamble: int = 8) -> float:
    """Semtech SX127x time-on-air formula (explicit header, CRC on)."""
    t_sym = (2 ** sf) / bw
    de = 1 if sf >= 11 and bw == 125e3 else 0
    n_payload = 8 + max(math.ceil((8 * phy_payload - 4 * sf + 28 + 16) / (4 * (sf - 2 * de))) * (cr + 4), 0)
    return (preamble + 4.25) * t_sym + n_payload * t_sym


def sizes(arrays):
    raw = sum(a.nbytes for a in arrays)
    plain = len(ndarrays_to_bytes(arrays))
    return sum(a.size for a in arrays), raw, plain, plain + FRAME_OVERHEAD


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:,.0f} {unit}" if unit == "B" else f"{n:,.1f} {unit}"
        n /= 1024


def duration(s: float) -> str:
    if s < 120:
        return f"{s:,.0f} s"
    if s < 7200:
        return f"{s / 60:,.0f} min"
    if s < 172800:
        return f"{s / 3600:,.1f} h"
    return f"{s / 86400:,.1f} days"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dims", type=int, nargs="*", default=[784, 10000, 100000])
    args = ap.parse_args()

    models = [(f"numpy --dim {d}", [np.zeros((d, CLASSES), np.float32), np.zeros(CLASSES, np.float32)]) for d in args.dims]
    models.append(("torch CNN (MNIST)", [np.zeros(s, np.float32) for s in TORCH_SHAPES]))

    print("\n1) Update size per client per round (float32)\n")
    print(f"{'Model':<22}{'Parameters':>12}{'Raw weights':>14}{'Serialised':>14}{'Encrypted':>14}")
    rows = []
    for name, arrays in models:
        n, raw, plain, wire = sizes(arrays)
        rows.append((name, n, raw, wire))
        print(f"{name:<22}{n:>12,}{raw:>14,}{plain:>14,}{wire:>14,}")
    print("\nRaw = parameters x 4 bytes. Serialised adds array headers. Encrypted adds 40 B (CSV wire_bytes).")

    print("\n2) Raw weight size after common compression (before encryption, headers excluded)\n")
    print(f"{'Model':<22}{'float32':>12}{'float16':>12}{'int8':>12}{'int8 + top-1%':>16}")
    for name, n, raw, _ in rows:
        topk = math.ceil(n * 0.01) * (1 + 4)  # int8 value + 4-byte index per kept weight
        print(f"{name:<22}{human(raw):>12}{human(n * 2):>12}{human(n):>12}{human(topk):>16}")
    print("\nint8 + top-1% keeps the largest 1% of weights as int8 values with 4-byte indexes (an estimate).")

    print("\n3) One encrypted float32 update over LoRa (ESTIMATES, see header for assumptions)\n")
    print(f"{'Model':<22}{'Setting':<20}{'Packets':>10}{'Airtime':>12}{'With 1% duty cycle':>22}")
    for name, n, raw, wire in rows:
        for lname, sf, max_app, proto in LORA_SETTINGS:
            data_per_pkt = max_app - FRAG_HDR
            pkts = math.ceil(wire / data_per_pkt)
            full = pkts - 1
            last = wire - full * data_per_pkt + FRAG_HDR
            t = full * airtime_s(max_app + proto, sf) + airtime_s(last + proto, sf)
            print(f"{name:<22}{lname:<20}{pkts:>10,}{duration(t):>12}{duration(t * 100):>22}")
        print()

    print("4) For comparison: the hybrid handshake (measured byte counts, client id 'c0')")
    for lname, sf, max_app, proto in LORA_SETTINGS:
        tot = 0.0
        npk = 0
        for msg in (917, 896):
            data_per_pkt = max_app - FRAG_HDR
            p = math.ceil(msg / data_per_pkt)
            npk += p
            last = msg - (p - 1) * data_per_pkt + FRAG_HDR
            tot += (p - 1) * airtime_s(max_app + proto, sf) + airtime_s(last + proto, sf)
        print(f"   {lname:<20} {npk:>4} packets, airtime {duration(tot)}, with 1% duty cycle {duration(tot * 100)}")


if __name__ == "__main__":
    main()
