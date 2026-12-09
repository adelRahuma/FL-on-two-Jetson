#!/usr/bin/env python3
"""LoRa link test between two Arduino + Dragino modems: airtime, round-trip time, RSSI, SNR, loss.

Run the RESPONDER on one machine first, then the PINGER on the other (or both on one PC with two
USB ports). Both must use the same --sf.

    python scripts/lora_ping.py --port COM5 --role responder
    python scripts/lora_ping.py --port COM6 --role pinger --count 20 --size 32

On Linux/Jetson the port is usually /dev/ttyACM0 (Uno) or /dev/ttyUSB0 (clones).

The pinger sends numbered packets; the responder sends each one straight back. For every packet the
pinger records: airtime measured by the modem, airtime from the Semtech formula, round-trip time,
and the RSSI/SNR of the echo. Results go to results/lora-ping/<run-id>.csv and a summary is printed.

The 1% duty cycle is respected on both sides, so each ping waits about 99x its airtime
(about 4 s for 32 B at SF7, about 2.5 minutes at SF12). Keep --count small at high SF.
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import struct
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model_size import airtime_s  # noqa: E402  (same folder: scripts/)
from pqfl.loralink import LoRaLink  # noqa: E402

MAGIC = b"PQ"


def run_responder(link: LoRaLink):
    print("[responder] waiting for pings (Ctrl+C to stop)")
    while True:
        pkt = link.receive(timeout=1.0)
        if pkt is None:
            continue
        if not pkt.data.startswith(MAGIC):
            print(f"[responder] ignored {len(pkt.data)} B (not a ping) RSSI {pkt.rssi} dBm")
            continue
        (seq,) = struct.unpack_from(">I", pkt.data, 2)
        # If the duty cycle forces a wait here, the pinger's RTT includes it: report it so it is visible.
        wait_ms = max(0.0, (link.next_tx_allowed - time.perf_counter()) * 1e3) if link.duty_cycle else 0.0
        ms = link.send(pkt.data)
        print(f"[responder] ping {seq:>4}: {len(pkt.data)} B  RSSI {pkt.rssi:>4} dBm  SNR {pkt.snr:>6.2f} dB"
              f"  -> echoed, airtime {ms:.1f} ms"
              + (f"  (held {wait_ms:.0f} ms for duty cycle)" if wait_ms >= 1 else ""))


def run_pinger(link: LoRaLink, args):
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    f = open(args.out, "w", newline="")
    w = csv.writer(f)
    w.writerow(["seq", "sf", "size_bytes", "airtime_measured_ms", "airtime_formula_ms", "rtt_ms",
                "echo_ok", "rssi_dbm", "snr_db"])
    formula_ms = airtime_s(args.size, args.sf) * 1e3
    rtts, airs, rssis, snrs, lost = [], [], [], [], 0
    print(f"[pinger] {args.count} pings of {args.size} B at SF{args.sf}; formula airtime {formula_ms:.1f} ms;"
          f" duty-cycle wait about {formula_ms * 99 * 1.05 / 1000:.1f} s between pings")
    for seq in range(args.count):
        payload = MAGIC + struct.pack(">I", seq) + os.urandom(max(0, args.size - 6))
        link.wait_duty_cycle()                     # wait first, so RTT measures only the exchange
        t0 = time.perf_counter()
        air_ms = link.send(payload)
        echo, deadline = None, time.perf_counter() + 2 * air_ms / 1e3 + args.timeout
        while time.perf_counter() < deadline:
            pkt = link.receive(timeout=max(0.01, deadline - time.perf_counter()))
            if pkt and pkt.data[:6] == payload[:6]:
                echo = pkt
                break
        ok = echo is not None and echo.data == payload
        rtt_ms = (echo.t - t0) * 1e3 if echo else ""
        if link.duty_cycle:
            # The responder may transmit again only 99x its airtime after its echo ended. Schedule the
            # next ping from when the echo arrived (+5% and 50 ms margin), so the responder never has
            # to hold an echo back and the RTT measures only the link, not a duty-cycle wait.
            echo_end = echo.t if echo else time.perf_counter()
            responder_ready = echo_end + (formula_ms / 1e3) * (1 / link.duty_cycle - 1) * 1.05 + 0.05
            link.next_tx_allowed = max(link.next_tx_allowed, responder_ready)
        w.writerow([seq, args.sf, args.size, f"{air_ms:.3f}", f"{formula_ms:.3f}",
                    f"{rtt_ms:.3f}" if echo else "", int(ok),
                    echo.rssi if echo else "", f"{echo.snr:.2f}" if echo else ""])
        f.flush()
        airs.append(air_ms)
        if ok:
            rtts.append(rtt_ms)
            rssis.append(echo.rssi)
            snrs.append(echo.snr)
            print(f"[pinger] {seq:>4}: airtime {air_ms:7.1f} ms  RTT {rtt_ms:8.1f} ms"
                  f"  RSSI {echo.rssi:>4} dBm  SNR {echo.snr:6.2f} dB")
        else:
            lost += 1
            print(f"[pinger] {seq:>4}: airtime {air_ms:7.1f} ms  NO ECHO" + (" (corrupted)" if echo else ""))
    f.close()

    print("\n[pinger] summary")
    print(f"  packets      : {args.count} sent, {args.count - lost} echoed, loss {100 * lost / args.count:.1f}%")
    print(f"  airtime      : measured median {statistics.median(airs):.1f} ms vs formula {formula_ms:.1f} ms")
    if rtts:
        print(f"  round trip   : median {statistics.median(rtts):.1f} ms"
              f" (min {min(rtts):.1f}, max {max(rtts):.1f})")
        print(f"  echo RSSI    : median {statistics.median(rssis):.0f} dBm; SNR median {statistics.median(snrs):.2f} dB")
        print(f"  RTT - 2 x airtime = {statistics.median(rtts) - 2 * statistics.median(airs):.1f} ms"
              " (USB, serial and processing overhead on both sides)")
        if max(rtts) - min(rtts) > max(25.0, 0.5 * statistics.median(airs)):
            print("  WARNING      : RTT varies a lot; check the responder output for 'held ... for duty cycle'")
    print(f"  CSV          : {args.out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", required=True, help="serial port of the Arduino, e.g. COM5 or /dev/ttyACM0")
    ap.add_argument("--role", choices=["pinger", "responder"], required=True)
    ap.add_argument("--sf", type=int, default=7, choices=range(7, 13))
    ap.add_argument("--freq", type=int, default=868_100_000, help="Hz; both sides must match")
    ap.add_argument("--power", type=int, default=14, help="TX power in dBm (14 dBm is the usual EU 868 limit)")
    ap.add_argument("--count", type=int, default=20)
    ap.add_argument("--size", type=int, default=32, help="packet size in bytes (6-255)")
    ap.add_argument("--timeout", type=float, default=3.0, help="extra seconds to wait for each echo")
    ap.add_argument("--no-duty-cycle", action="store_true", help="disable the 1%% wait (shielded lab only)")
    ap.add_argument("--run-id", default=time.strftime("%Y%m%d-%H%M%S"))
    args = ap.parse_args()
    if not 6 <= args.size <= 255:
        ap.error("--size must be 6-255")
    args.out = os.path.join("results", "lora-ping", f"{args.run_id}_sf{args.sf}_{args.size}B.csv")

    link = LoRaLink(args.port, duty_cycle=None if args.no_duty_cycle else 0.01)
    with link:
        print(f"[{args.role}] modem firmware v{link.firmware} on {args.port}")
        link.configure(freq_hz=args.freq, sf=args.sf, tx_power_dbm=args.power)
        try:
            run_responder(link) if args.role == "responder" else run_pinger(link, args)
        except KeyboardInterrupt:
            print(f"\n[{args.role}] stopped")


if __name__ == "__main__":
    main()
