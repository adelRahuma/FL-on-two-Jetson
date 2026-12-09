#!/usr/bin/env python3
"""Flower server + PQC key service.

Example (PC as server, two Jetsons as clients, MNIST, five rounds):
    python server.py --task torch --mode hybrid --rounds 5 --min-clients 2 --seed 0 \
        --psk-file psk.bin --run-id mnist-jetson

Robustness rules (one bad or slow client never stops the run):
  * a client whose session cannot be fetched within --props-timeout is skipped for that round
  * a client that does not return within --round-timeout counts as a failure for that round
  * an update that fails decryption (tampered, replayed, wrong round, unknown session) is dropped
    and logged; the other clients' updates are still used
  * if fewer than --min-clients are connected, the round waits at most --wait-timeout, then is cancelled
  * if fewer than --min-results valid updates arrive, aggregation is skipped and the previous
    global model is kept (so no round's model comes from a single client unless you allow it)
Every one of these events is written to rounds_server.csv in the `event` column.

Logs written to results/<run-id>/:
    server.log            readable log of the run (our lines); flower_server.log has Flower's own log
    rounds_summary.csv    per round: clients that took part, training time, evaluation time, loss, accuracy
    run_summary.json      total training time, time per round, final accuracy, versions, model checksum
    final_model.npz       the final global model (load it with scripts/infer.py)
    rounds_server.csv     per round and client: events, crypto timing, bytes
    eval_server.csv       loss and accuracy after every round (round 0 = untrained model)
    handshake_server.csv  server side of every handshake
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import platform
import sys
import time

import flwr as fl
import numpy as np
from cryptography.exceptions import InvalidTag
from flwr.common import Code, FitIns, GetPropertiesIns, ndarrays_to_parameters, parameters_to_ndarrays
from flwr.server.client_manager import SimpleClientManager
from flwr.server.strategy import FedAvg

from pqfl.channel import seal_bytes, unwrap
from pqfl.crypto import AEADS, FRAME_OVERHEAD, MODES, HandshakeError, ReplayError, frame_session_id
from pqfl.keyservice import KeyService, ServerConfig, SessionStore
from pqfl.metrics import CsvLog
from pqfl.runner import run_interruptible
from pqfl.wire import ndarrays_to_bytes

# Errors that mean "this client's update is unusable", not "the server is broken".
UPDATE_ERRORS = (InvalidTag, ReplayError, HandshakeError, KeyError, ValueError, IndexError)

ROUND_FIELDS = ["round", "direction", "client_id", "mode", "event", "detail",
                "session_ms", "crypto_ms", "plain_bytes", "wire_bytes"]

_text_log = None


def log(msg: str):
    """Print a line and append it to server.log (once main() has opened it)."""
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [server] {msg}"
    print(line, flush=True)
    if _text_log is not None:
        _text_log.write(line + "\n")
        _text_log.flush()


class PQFedAvg(FedAvg):
    """FedAvg whose fit instructions and results travel inside AEAD frames."""

    def __init__(self, *, mode: str, store: SessionStore | None, log: CsvLog,
                 props_timeout: float, min_results: int, **kw):
        super().__init__(**kw)
        self.mode = mode
        self.store = store
        self.log = log
        self.props_timeout = props_timeout
        self.min_results = min_results
        # per-round bookkeeping for rounds_summary.csv / run_summary.json
        self.round_info: dict[int, dict] = {}

    def _event(self, rnd, direction, client_id, event, detail="", **extra):
        self.log.write(round=rnd, direction=direction, client_id=client_id, mode=self.mode,
                       event=event, detail=detail, **extra)

    # ------------------------------------------------------------ downlink
    def _session_for(self, proxy, server_round):
        """Ask the client which session to use (it rekeys here if its policy says so)."""
        res = proxy.get_properties(GetPropertiesIns({"server_round": server_round}),
                                   timeout=self.props_timeout, group_id=server_round)
        if res.status.code != Code.OK:
            raise HandshakeError(f"client returned status {res.status.code}: {res.status.message}")
        sid = res.properties.get("session_id")
        if not sid:
            raise HandshakeError("client reported no session id")
        return self.store.get(bytes.fromhex(str(sid)))

    def configure_fit(self, server_round, parameters, client_manager):
        info = self.round_info.setdefault(server_round, {})
        t_wait = time.perf_counter()
        pairs = super().configure_fit(server_round, parameters, client_manager)  # waits for enough clients
        # The round clock starts once clients are selected, so waiting for clients to connect
        # (start-up) is not counted as training time. Session setup and any rekey ARE counted.
        info["start"] = time.perf_counter()
        info["waited_for_clients_s"] = round(info["start"] - t_wait, 3)
        info["start_wall"] = time.strftime("%Y-%m-%d %H:%M:%S")
        pt = ndarrays_to_bytes(parameters_to_ndarrays(parameters))  # serialise once per round
        out = []
        for proxy, ins in pairs:
            cfg = dict(ins.config, server_round=server_round)
            t0 = time.perf_counter()
            session, client_id = None, proxy.cid
            if self.mode != "none":
                try:
                    session = self._session_for(proxy, server_round)
                    client_id = session.client_id
                except Exception as e:  # noqa: BLE001 - any failure here = skip this client this round
                    self._event(server_round, "down", proxy.cid, "skipped_no_session", f"{type(e).__name__}: {e}",
                                session_ms=f"{(time.perf_counter() - t0) * 1e3:.3f}")
                    log(f"round {server_round}: skipping client {proxy.cid}: {type(e).__name__}: {e}")
                    continue
            t1 = time.perf_counter()
            sealed = seal_bytes(pt, session, server_round)
            t2 = time.perf_counter()
            self._event(server_round, "down", client_id, "ok",
                        session_ms=f"{(t1 - t0) * 1e3:.3f}", crypto_ms=f"{(t2 - t1) * 1e3:.3f}",
                        plain_bytes=len(pt), wire_bytes=len(sealed.tensors[0]))
            out.append((proxy, FitIns(sealed, cfg)))
        if not pairs:
            self._event(server_round, "-", "-", "round_skipped",
                        f"fewer than {self.min_fit_clients} clients connected within the wait timeout")
        elif not out:
            self._event(server_round, "-", "-", "round_skipped", "no client had a usable session")
        info["sent_to"] = len(out)
        log(f"round {server_round}: sent the global model to {len(out)} client(s) ({len(pt)} B, mode {self.mode})")
        return out

    # ------------------------------------------------------------ uplink
    def aggregate_fit(self, server_round, results, failures):
        info = self.round_info.setdefault(server_round, {})
        failures = list(failures)
        for f in failures:  # timeouts, disconnects and client-side errors reported by Flower
            detail = f"{type(f).__name__}: {f}" if isinstance(f, BaseException) else f"status: {f[1].status.message}"
            cid = "-" if isinstance(f, BaseException) else f[0].cid
            self._event(server_round, "up", cid, "client_failed", detail)
            log(f"round {server_round}: client failure: {detail}")

        lookup = None if self.mode == "none" else (lambda frame: self.store.get(frame_session_id(frame)))
        good, good_ids = [], []
        for proxy, fit_res in results:
            client_id = fit_res.metrics.get("client_id", proxy.cid)
            wire = len(fit_res.parameters.tensors[0]) if fit_res.parameters.tensors else 0
            t0 = time.perf_counter()
            try:
                arrays = unwrap(fit_res.parameters, lookup, server_round)
            except UPDATE_ERRORS as e:
                detail = f"{type(e).__name__}: {e}"
                self._event(server_round, "up", client_id, "decrypt_failed", detail, wire_bytes=wire)
                log(f"round {server_round}: dropped update from {client_id}: {detail}")
                failures.append(e)
                continue
            t1 = time.perf_counter()
            fit_res.parameters = ndarrays_to_parameters(arrays)
            self._event(server_round, "up", client_id, "ok", crypto_ms=f"{(t1 - t0) * 1e3:.3f}",
                        plain_bytes=wire if self.mode == "none" else wire - FRAME_OVERHEAD, wire_bytes=wire)
            good.append((proxy, fit_res))
            good_ids.append(f"{client_id}({fit_res.num_examples})")

        info["clients_ok"] = good_ids
        info["failures"] = len(failures)
        info["fit_end"] = time.perf_counter()
        if len(good) < self.min_results:
            detail = f"{len(good)} valid update(s) < min_results={self.min_results}; global model unchanged"
            self._event(server_round, "-", "-", "round_skipped", detail)
            log(f"round {server_round}: {detail}")
            info["aggregated"] = False
            return None, {}
        info["aggregated"] = True
        log(f"round {server_round}: received {len(good)} valid update(s) from {', '.join(good_ids)}; aggregating")
        # failures are already handled above; pass [] so FedAvg's accept_failures setting cannot veto the round
        return super().aggregate_fit(server_round, good, [])


class TimedClientManager(SimpleClientManager):
    """Wait at most `wait_timeout` seconds for enough clients (Flower's default is 24 hours).

    If too few clients are connected when the wait ends, Flower cancels that round and moves on.
    """

    def __init__(self, wait_timeout: float):
        super().__init__()
        self.wait_timeout = wait_timeout

    def wait_for(self, num_clients: int, timeout: int = 86400) -> bool:
        return super().wait_for(num_clients, timeout=int(min(timeout, self.wait_timeout)))


def build_task(args):
    if args.task == "torch":
        from pqfl.task_torch import TorchTask

        # the server only evaluates, so it needs the test set but not the training set
        return TorchTask(partition=0, num_partitions=1, data_dir=args.data_dir, seed=args.seed, load_train=False)
    from pqfl.task_numpy import NumpyTask

    return NumpyTask(dim=args.dim)


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    global _text_log
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=MODES, default="hybrid")
    p.add_argument("--aead", choices=AEADS, default="aes128gcm")
    p.add_argument("--task", choices=["numpy", "torch"], default="numpy")
    p.add_argument("--dim", type=int, default=784, help="numpy task: input dimension (sets update size)")
    p.add_argument("--seed", type=int, default=0, help="torch task: fixes the initial model for repeatable runs")
    p.add_argument("--data-dir", default="./data", help="torch task: where MNIST is stored/downloaded")
    p.add_argument("--rounds", type=int, default=10)
    p.add_argument("--min-clients", type=int, default=2, help="clients that must be connected before a round starts")
    p.add_argument("--min-results", type=int, default=None,
                   help="valid updates needed to aggregate a round (default: --min-clients)")
    p.add_argument("--round-timeout", type=float, default=120.0, help="seconds to wait for client updates per round")
    p.add_argument("--props-timeout", type=float, default=30.0, help="seconds to wait for a client's session id")
    p.add_argument("--wait-timeout", type=float, default=300.0,
                   help="seconds to wait for --min-clients to be connected before cancelling a round")
    p.add_argument("--flower-addr", default="0.0.0.0:8080")
    p.add_argument("--key-host", default="0.0.0.0")
    p.add_argument("--key-port", type=int, default=9100)
    p.add_argument("--psk-file", help="pre-shared key file (authenticates the handshake)")
    p.add_argument("--out", default="results", help="directory for CSV logs")
    p.add_argument("--run-id", default=time.strftime("%Y%m%d-%H%M%S"))
    args = p.parse_args()
    min_results = args.min_clients if args.min_results is None else args.min_results

    prefix = f"{args.out}/{args.run_id}"
    os.makedirs(prefix, exist_ok=True)
    _text_log = open(f"{prefix}/server.log", "a", encoding="utf-8")
    fh = logging.FileHandler(f"{prefix}/flower_server.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger("flwr").addHandler(fh)

    psk = open(args.psk_file, "rb").read() if args.psk_file else None
    if args.mode != "none" and psk is None:
        log("WARNING: no PSK -> handshake is unauthenticated (active MITM possible)")

    round_log = CsvLog(f"{prefix}/rounds_server.csv", ROUND_FIELDS)
    eval_log = CsvLog(f"{prefix}/eval_server.csv", ["round", "mode", "loss", "accuracy"])
    summary_log = CsvLog(f"{prefix}/rounds_summary.csv",
                         ["round", "start_time", "fit_duration_s", "eval_duration_s", "round_total_s",
                          "clients_ok", "num_clients_ok", "failures", "aggregated", "waited_for_clients_s",
                          "loss", "accuracy"])

    store, ks = None, None
    if args.mode != "none":
        store = SessionStore()
        hs_log = CsvLog(f"{prefix}/handshake_server.csv", ["side", "client_id", "mode", "session_id", "handshake_ms"])
        ks = KeyService(args.key_host, args.key_port, ServerConfig(args.mode, args.aead, psk), store, hs_log).start()
        log(f"key service ({args.mode}/{args.aead}) on {args.key_host}:{args.key_port}")

    task = build_task(args)
    env = {"hostname": platform.node(), "python": platform.python_version(), "flwr": fl.__version__}
    if hasattr(task, "describe"):
        env.update(task.describe())
    log(f"task={args.task} rounds={args.rounds} min_clients={args.min_clients} seed={args.seed} "
        f"evaluating on {env.get('device', 'cpu')} host={env['hostname']} flwr={env['flwr']}")
    run = {"per_round": [], "first_start": None, "last_fit_end": None}

    def evaluate_fn(server_round, arrays, _config):
        t0 = time.perf_counter()
        loss, acc = task.evaluate(arrays)
        eval_s = time.perf_counter() - t0
        eval_log.write(round=server_round, mode=args.mode, loss=f"{loss:.6f}", accuracy=f"{acc:.6f}")
        if server_round == 0:
            log(f"round 0 (untrained model): loss={loss:.4f} acc={acc:.4f}")
            return loss, {"accuracy": acc}
        info = strategy.round_info.get(server_round, {})
        start, fit_end = info.get("start"), info.get("fit_end", time.perf_counter())
        fit_s = (fit_end - start) if start else float("nan")
        if start and run["first_start"] is None:
            run["first_start"] = start
        run["last_fit_end"] = fit_end
        row = {"round": server_round, "start_time": info.get("start_wall", ""),
               "fit_duration_s": round(fit_s, 3), "eval_duration_s": round(eval_s, 3),
               "round_total_s": round(fit_s + eval_s, 3),
               "clients_ok": ";".join(info.get("clients_ok", [])), "num_clients_ok": len(info.get("clients_ok", [])),
               "failures": info.get("failures", 0), "aggregated": info.get("aggregated", False),
               "waited_for_clients_s": info.get("waited_for_clients_s", 0.0),
               "loss": round(loss, 6), "accuracy": round(acc, 6)}
        summary_log.write(**row)
        run["per_round"].append(row)
        log(f"round {server_round}: loss={loss:.4f} acc={acc:.4f} | round time {fit_s:.2f} s "
            f"(+ {eval_s:.2f} s evaluation) | clients: {row['clients_ok'] or 'none'}")

        if server_round == args.rounds:   # final round: save the model and the summary
            model_path = f"{prefix}/final_model.npz"
            np.savez(model_path, *arrays)
            sha = file_sha256(model_path)
            meta = {"task": args.task, "dim": args.dim, "round": server_round, "seed": args.seed,
                    "shapes": [list(a.shape) for a in arrays], "sha256": sha,
                    "accuracy": acc, "loss": loss}
            with open(f"{prefix}/final_model.json", "w") as f:
                json.dump(meta, f, indent=2)
            total_fit = (run["last_fit_end"] - run["first_start"]) if run["first_start"] else float("nan")
            summary = {
                "run_id": args.run_id, "task": args.task, "mode": args.mode, "aead": args.aead,
                "rounds": args.rounds, "min_clients": args.min_clients, "seed": args.seed,
                "total_training_time_s": round(total_fit, 3),
                "mean_round_time_s": round(float(np.mean([r["fit_duration_s"] for r in run["per_round"]])), 3),
                "final_accuracy": acc, "final_loss": loss,
                "final_model": "final_model.npz", "final_model_sha256": sha,
                "per_round": run["per_round"], "server": env,
                "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
            with open(f"{prefix}/run_summary.json", "w") as f:
                json.dump(summary, f, indent=2)
            log(f"FINAL: accuracy {acc:.4f}, loss {loss:.4f}, total training time {total_fit:.2f} s over "
                f"{len(run['per_round'])} rounds (mean {summary['mean_round_time_s']:.2f} s/round)")
            log(f"final model saved to {model_path} (sha256 {sha[:16]}...)")
        return loss, {"accuracy": acc}

    strategy = PQFedAvg(
        mode=args.mode, store=store, log=round_log,
        props_timeout=args.props_timeout, min_results=min_results,
        fraction_fit=1.0, fraction_evaluate=0.0,  # evaluation is centralised on the server
        min_fit_clients=args.min_clients, min_available_clients=args.min_clients,
        initial_parameters=ndarrays_to_parameters(task.init_weights()),
        evaluate_fn=evaluate_fn,
    )

    def run_flower():
        fl.server.start_server(
            server_address=args.flower_addr,
            config=fl.server.ServerConfig(num_rounds=args.rounds, round_timeout=args.round_timeout),
            strategy=strategy,
            client_manager=TimedClientManager(args.wait_timeout),
        )

    def stop_key_service():
        if ks:
            ks.stop()

    try:
        # Flower runs in a background thread so Ctrl+C works on Windows too (see pqfl/runner.py)
        run_interruptible(run_flower, "server", on_exit=stop_key_service)
    finally:
        stop_key_service()
    log(f"logs in {prefix}/")


if __name__ == "__main__":
    sys.exit(main())
