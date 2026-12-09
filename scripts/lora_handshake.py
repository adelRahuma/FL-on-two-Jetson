#!/usr/bin/env python3
"""Run the post-quantum handshake over LoRa and measure it (experiment E1).

Hardware: two Arduino LoRa modems. Start the SERVER first, then the CLIENT (same --sf, --mode,
--duty and PSK on both):

    python scripts/lora_handshake.py --role server --port COM9  --mode hybrid --psk-file psk.bin
    python scripts/lora_handshake.py --role client --port COM10 --mode hybrid --psk-file psk.bin --runs 5

No hardware: both sides in one process over simulated radios (same code, formula airtime):

    python scripts/lora_handshake.py --simulate --mode hybrid --runs 3 --duty off
    python scripts/lora_handshake.py --simulate --mode hybrid --runs 3 --loss 0.2 --duty off

Duty cycle (--duty):
    per-packet  silent 99x the airtime after every transmission (LoRaWAN-style; slow, default)
    hourly      at most 36 s of airtime in any 60 minutes (ETSI rule as written; allows bursts)
    off         no waiting (simulation, or a shielded lab set-up only)

Each handshake is: ClientHello (fragmented) -> ServerHello (fragmented) -> client tag -> server tag,
each message acknowledged with a selective ACK (pqfl/lora_transport.py). The client records the
complete handshake time and, for its own radio, packets, retransmissions, airtime, bytes and
time spent waiting for the duty cycle. The server records the same for its radio.

Output: results/lora-handshake/<run-id>_<role>.csv, and a summary printed at the end.
"""
from __future__ import annotations

import argparse
import csv
import os
import statistics
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from pqfl.crypto import Kem  # noqa: E402
from pqfl.keyservice import ServerConfig, client_handshake_over, server_handshake_over  # noqa: E402
from pqfl.lora_transport import LoRaMessenger, TransportError  # noqa: E402
from pqfl.loralink import LoRaLink  # noqa: E402

FIELDS = ["run", "role", "mode", "sf", "duty", "ok", "error", "handshake_ms", "session_id",
          "payload_bytes_sent", "payload_bytes_recv", "data_packets", "data_retransmissions", "probes",
          "acks_sent", "acks_received", "implicit_acks", "bytes_on_air", "airtime_ms", "duty_wait_s"]


def message_timeout(link: LoRaLink, n_bytes: int = 1000) -> float:
    """Generous time to wait for a whole message from the peer, given the duty-cycle policy."""
    frags = -(-n_bytes // 251) + 2
    per = link.airtime_s(255) + 1.0
    if link.duty_cycle and link.duty_policy == "per-packet":
        per += link.airtime_s(255) * (1 / link.duty_cycle - 1) * 1.05
    return 60 + frags * per


def open_link(args, port=None, serial_obj=None) -> LoRaLink:
    duty = None if args.duty == "off" else 0.01
    policy = "hourly" if args.duty == "hourly" else "per-packet"
    link = LoRaLink(port, serial_obj=serial_obj, duty_cycle=duty, duty_policy=policy)
    link.open()
    link.configure(freq_hz=args.freq, sf=args.sf, tx_power_dbm=args.power)
    return link


def run_client(link, args, writer, tag="client"):
    m = LoRaMessenger(link, retries=args.retries, log=lambda s: print(f"[{tag}]   {s}"))
    kem = Kem() if args.mode == "hybrid" else None
    psk = open(args.psk_file, "rb").read() if args.psk_file else None
    tmo = message_timeout(link)
    rows = []
    for run in range(args.runs):
        m.reset_stats()
        row = {"run": run, "role": "client", "mode": args.mode, "sf": args.sf, "duty": args.duty}
        try:
            r = client_handshake_over(m.send_message, lambda: m.receive_message(tmo),
                                      args.client_id, args.mode, "aes128gcm", psk, kem)
            row.update(ok=1, error="", handshake_ms=round(r.handshake_ms, 1), session_id=r.session.session_id.hex(),
                       payload_bytes_sent=r.bytes_sent, payload_bytes_recv=r.bytes_recv)
        except Exception as e:  # noqa: BLE001 - record the failure and continue with the next run
            row.update(ok=0, error=f"{type(e).__name__}: {e}", handshake_ms="", session_id="",
                       payload_bytes_sent="", payload_bytes_recv="")
        row.update(m.snapshot())
        writer.writerow({k: row.get(k, "") for k in FIELDS})
        rows.append(row)
        if row["ok"]:
            print(f"[{tag}] run {run}: handshake OK in {row['handshake_ms'] / 1000:.2f} s | "
                  f"{row['data_packets']} data packets ({row['data_retransmissions']} resent), "
                  f"{row['acks_sent']} ACKs | airtime {row['airtime_ms']:.0f} ms | "
                  f"duty-cycle wait {row['duty_wait_s']:.1f} s | session {row['session_id'][:12]}...")
        else:
            print(f"[{tag}] run {run}: FAILED - {row['error']}")
        # answer a re-sent final message if the server missed our last ACK (not counted in the time)
        m.linger(min(5.0, m.default_ack_timeout()))
    return rows


def run_server(link, args, writer, stop=None, tag="server"):
    m = LoRaMessenger(link, retries=args.retries, log=lambda s: print(f"[{tag}]   {s}"))
    kem = Kem() if args.mode == "hybrid" else None
    psk = open(args.psk_file, "rb").read() if args.psk_file else None
    cfg = ServerConfig(args.mode, "aes128gcm", psk)
    tmo = message_timeout(link)
    run = 0
    print(f"[{tag}] waiting for handshakes ({args.mode}, SF{args.sf}, duty {args.duty}); Ctrl+C to stop")
    while not (stop and stop.is_set()) and (args.runs_server is None or run < args.runs_server):
        m.reset_stats()
        row = {"run": run, "role": "server", "mode": args.mode, "sf": args.sf, "duty": args.duty}
        t0 = None
        try:
            first = m.receive_message(timeout=3600 if not args.simulate else tmo)
            t0 = time.perf_counter()
            pending = [first]

            def recv():
                return pending.pop() if pending else m.receive_message(tmo)

            s = server_handshake_over(m.send_message, recv, cfg, kem)
            row.update(ok=1, error="", handshake_ms=round((time.perf_counter() - t0) * 1e3, 1),
                       session_id=s.session_id.hex())
            print(f"[{tag}] run {run}: handshake OK with '{s.client_id}' | session {s.session_id.hex()[:12]}...")
        except TransportError as e:
            if t0 is None:                    # nothing arrived: keep waiting (or stop if simulating)
                if args.simulate:
                    break
                continue
            row.update(ok=0, error=f"TransportError: {e}")
            print(f"[{tag}] run {run}: FAILED - {e}")
        except Exception as e:  # noqa: BLE001
            row.update(ok=0, error=f"{type(e).__name__}: {e}")
            print(f"[{tag}] run {run}: FAILED - {row['error']}")
        row.update(m.snapshot())
        writer.writerow({k: row.get(k, "") for k in FIELDS})
        run += 1


def summarize(rows, label):
    ok = [r for r in rows if r.get("ok")]
    print(f"\n[{label}] summary: {len(ok)}/{len(rows)} handshakes succeeded")
    if not ok:
        return
    hs = [r["handshake_ms"] / 1000 for r in ok]
    print(f"  handshake time     : median {statistics.median(hs):.2f} s (min {min(hs):.2f}, max {max(hs):.2f})")
    print(f"  client data packets: median {statistics.median(r['data_packets'] for r in ok):.0f}, "
          f"resent {sum(r['data_retransmissions'] for r in ok)} in total")
    print(f"  client airtime     : median {statistics.median(r['airtime_ms'] for r in ok):.0f} ms per handshake")
    print(f"  client duty wait   : median {statistics.median(r['duty_wait_s'] for r in ok):.1f} s per handshake")
    print(f"  payload            : {ok[0]['payload_bytes_sent']} B sent, {ok[0]['payload_bytes_recv']} B received")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--role", choices=["client", "server"])
    ap.add_argument("--port", help="serial port of this side's Arduino (COM9, /dev/ttyACM0, ...)")
    ap.add_argument("--simulate", action="store_true", help="both sides in this process over simulated radios")
    ap.add_argument("--mode", choices=["classical", "hybrid"], default="hybrid")
    ap.add_argument("--psk-file")
    ap.add_argument("--client-id", default="lora-node-1")
    ap.add_argument("--runs", type=int, default=3, help="client: number of handshakes")
    ap.add_argument("--sf", type=int, default=7, choices=range(7, 13))
    ap.add_argument("--freq", type=int, default=868_100_000)
    ap.add_argument("--power", type=int, default=14)
    ap.add_argument("--duty", choices=["per-packet", "hourly", "off"], default="per-packet")
    ap.add_argument("--retries", type=int, default=8)
    ap.add_argument("--loss", type=float, default=0.0, help="simulation only: packet loss probability")
    ap.add_argument("--seed", type=int, default=1, help="simulation only: random seed for losses")
    ap.add_argument("--run-id", default=time.strftime("%Y%m%d-%H%M%S"))
    args = ap.parse_args()
    args.runs_server = None
    if not args.simulate and (not args.role or not args.port):
        ap.error("give --role and --port (hardware), or --simulate")

    out_dir = os.path.join("results", "lora-handshake")
    os.makedirs(out_dir, exist_ok=True)

    if args.simulate:
        from pqfl.sim_radio import SimMedium
        medium = SimMedium(loss=args.loss, seed=args.seed)
        srv_link = open_link(args, serial_obj=medium.modem())
        cli_link = open_link(args, serial_obj=medium.modem())
        args.runs_server = args.runs
        stop = threading.Event()
        with open(os.path.join(out_dir, f"{args.run_id}_server.csv"), "w", newline="") as fs, \
             open(os.path.join(out_dir, f"{args.run_id}_client.csv"), "w", newline="") as fc:
            ws, wc = csv.DictWriter(fs, FIELDS), csv.DictWriter(fc, FIELDS)
            ws.writeheader(); wc.writeheader()
            t = threading.Thread(target=run_server, args=(srv_link, args, ws, stop), daemon=True)
            t.start()
            rows = run_client(cli_link, args, wc)
            stop.set()
            t.join(timeout=10)
        summarize(rows, "client")
        print(f"  simulated medium   : {medium.delivered} packets delivered, {medium.lost} lost")
        print(f"  CSV                : {out_dir}/{args.run_id}_client.csv and _server.csv")
        return

    link = open_link(args, port=args.port)
    path = os.path.join(out_dir, f"{args.run_id}_{args.role}.csv")
    with link, open(path, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        print(f"[{args.role}] modem firmware v{link.firmware} on {args.port}; SF{args.sf}; duty {args.duty}")
        try:
            if args.role == "client":
                rows = run_client(link, args, w)
                summarize(rows, "client")
            else:
                run_server(link, args, w)
        except KeyboardInterrupt:
            print(f"\n[{args.role}] stopped")
    print(f"  CSV                : {path}")


if __name__ == "__main__":
    main()
