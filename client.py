#!/usr/bin/env python3
"""Flower client with a hybrid PQC session layer.

Example (on a client Jetson, PC server at 192.168.1.20):
    python3 client.py --task torch --mode hybrid --server 192.168.1.20 --client-id jetson-a \
        --partition 0 --num-partitions 2 --seed 0 --psk-file psk.bin --run-id mnist-jetson

Rekey policy (--rekey-every N):
    N = 1  -> new handshake every round
    N > 1  -> new handshake every N rounds
    N = 0  -> one handshake per process (per session)

Logs written to results/<run-id>/:
    client_<id>.log          readable log: device, GPU, every round
    flower_<id>.log          Flower's own messages (connections, received instructions)
    client_info_<id>.json    device, GPU, library versions, settings
    rounds_<id>.csv          per round: timing, bytes, device, GPU peak memory, training loss/accuracy
    handshake_<id>.csv       per handshake: time and bytes
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import time

import flwr as fl
from flwr.common import (
    Code,
    EvaluateRes,
    FitRes,
    GetParametersRes,
    GetPropertiesRes,
    Parameters,
    Status,
)

from pqfl.channel import unwrap, wrap
from pqfl.crypto import AEADS, MODES, Kem
from pqfl.keyservice import client_handshake
from pqfl.metrics import CsvLog
from pqfl.runner import run_interruptible

OK = Status(code=Code.OK, message="ok")


class PQClient(fl.client.Client):
    def __init__(self, args, task):
        self.args = args
        self.task = task
        self.kem = Kem() if args.mode == "hybrid" else None
        self.psk = open(args.psk_file, "rb").read() if args.psk_file else None
        self.session = None
        self.session_round = None
        self.rekeyed_this_round = False
        self.last_handshake_ms = 0.0
        self.prefix = f"{args.out}/{args.run_id}"
        os.makedirs(self.prefix, exist_ok=True)
        self.text_log = open(f"{self.prefix}/client_{args.client_id}.log", "a", encoding="utf-8")
        self.hs_log = CsvLog(f"{self.prefix}/handshake_{args.client_id}.csv",
                             ["client_id", "mode", "round", "session_id", "handshake_ms", "bytes_sent", "bytes_recv"])
        self.round_log = CsvLog(f"{self.prefix}/rounds_{args.client_id}.csv",
                                ["round", "client_id", "mode", "rekeyed", "handshake_ms", "open_ms", "train_ms",
                                 "seal_ms", "plain_bytes", "wire_bytes", "device", "train_compute_ms",
                                 "train_loss", "train_acc", "gpu_mem_peak_mb", "num_examples"])

    def log(self, msg: str):
        line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} [client {self.args.client_id}] {msg}"
        print(line, flush=True)
        self.text_log.write(line + "\n")
        self.text_log.flush()

    def write_info(self):
        info = {"client_id": self.args.client_id, "task": self.args.task, "mode": self.args.mode,
                "partition": self.args.partition, "num_partitions": self.args.num_partitions,
                "seed": self.args.seed, "epochs": self.args.epochs, "server": self.args.server,
                "run_id": self.args.run_id, "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        if hasattr(self.task, "describe"):
            info.update(self.task.describe())
        info["num_train_examples"] = getattr(self.task, "n_train", None) or len(getattr(self.task, "y", []))
        with open(f"{self.prefix}/client_info_{self.args.client_id}.json", "w") as f:
            json.dump(info, f, indent=2)
        dev = info.get("device", "cpu")
        gpu = f" ({info['gpu_name']})" if info.get("gpu_name") else ""
        self.log(f"task={self.args.task} device={dev}{gpu} torch={info.get('torch_version', '-')} "
                 f"cuda={info.get('cuda_version', '-') or '-'} partition={self.args.partition}/{self.args.num_partitions} "
                 f"train_examples={info['num_train_examples']} seed={self.args.seed} host={info.get('hostname', '-')}")
        if self.args.task == "torch" and dev == "cpu":
            self.log("WARNING: PyTorch does not see a GPU; training will run on the CPU")

    # ---------------------------------------------------------------- session
    def _needs_rekey(self, rnd: int) -> bool:
        if self.session is None:
            return True
        n = self.args.rekey_every
        return n > 0 and rnd != self.session_round and (rnd - 1) % n == 0

    def _ensure_session(self, rnd: int):
        self.rekeyed_this_round = False
        if self.args.mode == "none" or not self._needs_rekey(rnd):
            return
        r = client_handshake(self.args.server, self.args.key_port, self.args.client_id,
                             self.args.mode, self.args.aead, self.psk, self.kem)
        self.session, self.session_round = r.session, rnd
        self.rekeyed_this_round, self.last_handshake_ms = True, r.handshake_ms
        self.hs_log.write(client_id=self.args.client_id, mode=self.args.mode, round=rnd,
                          session_id=r.session.session_id.hex(), handshake_ms=f"{r.handshake_ms:.3f}",
                          bytes_sent=r.bytes_sent, bytes_recv=r.bytes_recv)
        self.log(f"round {rnd}: {self.args.mode} handshake {r.handshake_ms:.1f} ms "
                 f"({r.bytes_sent} B sent, {r.bytes_recv} B received)")

    # ---------------------------------------------------------------- Flower API
    def get_properties(self, ins):
        rnd = int(ins.config.get("server_round", 0))
        self._ensure_session(rnd)
        props = {"client_id": self.args.client_id}
        if self.session is not None:
            props["session_id"] = self.session.session_id.hex()
        return GetPropertiesRes(status=OK, properties=props)

    def get_parameters(self, ins):
        # Only reached if the server has no initial parameters; sent unencrypted by design of this path.
        params, _, _ = wrap(self.task.init_weights(), None, 0)
        return GetParametersRes(status=OK, parameters=params)

    def _lookup(self):
        return None if self.args.mode == "none" else (lambda _frame: self.session)

    def fit(self, ins):
        rnd = int(ins.config["server_round"])
        try:
            t0 = time.perf_counter()
            weights = unwrap(ins.parameters, self._lookup(), rnd)
            t1 = time.perf_counter()
            new_weights, n = self.task.train(weights, epochs=self.args.epochs)
            t2 = time.perf_counter()
            params, plain_b, wire_b = wrap(new_weights, self.session if self.args.mode != "none" else None, rnd)
            t3 = time.perf_counter()
        except ValueError as e:
            # e.g. the server's model does not match this client's --task/--dim: report it clearly
            # instead of crashing; the server logs it as a client failure with this message.
            self.log(f"round {rnd}: ERROR {e}")
            return FitRes(status=Status(code=Code.FIT_NOT_IMPLEMENTED, message=f"{self.args.client_id}: {e}"),
                          parameters=Parameters(tensors=[], tensor_type=""), num_examples=0, metrics={})
        st = getattr(self.task, "last_stats", {}) or {}
        self.round_log.write(
            round=rnd, client_id=self.args.client_id, mode=self.args.mode,
            rekeyed=int(self.rekeyed_this_round),
            handshake_ms=f"{self.last_handshake_ms if self.rekeyed_this_round else 0.0:.3f}",
            open_ms=f"{(t1 - t0) * 1e3:.3f}", train_ms=f"{(t2 - t1) * 1e3:.3f}", seal_ms=f"{(t3 - t2) * 1e3:.3f}",
            plain_bytes=plain_b, wire_bytes=wire_b, device=st.get("device", "cpu"),
            train_compute_ms=f"{st['train_compute_ms']:.3f}" if "train_compute_ms" in st else "",
            train_loss=f"{st['train_loss']:.5f}" if "train_loss" in st else "",
            train_acc=f"{st['train_acc']:.5f}" if "train_acc" in st else "",
            gpu_mem_peak_mb=f"{st['gpu_mem_peak_mb']:.1f}" if "gpu_mem_peak_mb" in st else "",
            num_examples=n,
        )
        extra = ""
        if st:
            extra = (f", loss {st['train_loss']:.4f}, train acc {st['train_acc']:.4f}, device {st['device']}"
                     + (f", GPU peak {st['gpu_mem_peak_mb']:.0f} MB" if st.get("gpu_mem_peak_mb") else ""))
        self.log(f"round {rnd}: trained on {n} examples in {(t2 - t1):.2f} s{extra}; "
                 f"sent {wire_b} B ({self.args.mode})")
        return FitRes(status=OK, parameters=params, num_examples=n, metrics={"client_id": self.args.client_id})

    def evaluate(self, ins):
        rnd = int(ins.config.get("server_round", 0))
        loss, acc = self.task.evaluate(unwrap(ins.parameters, self._lookup(), rnd))
        return EvaluateRes(status=OK, loss=loss, num_examples=len(getattr(self.task, "y_test", [])) or 1,
                           metrics={"accuracy": acc})


def build_task(args):
    if args.task == "torch":
        from pqfl.task_torch import TorchTask

        return TorchTask(partition=args.partition, num_partitions=args.num_partitions, data_dir=args.data_dir,
                         seed=args.seed, lr=args.lr)
    from pqfl.task_numpy import NumpyTask

    return NumpyTask(dim=args.dim, partition=args.partition)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=MODES, default="hybrid")
    p.add_argument("--aead", choices=AEADS, default="aes128gcm")
    p.add_argument("--task", choices=["numpy", "torch"], default="numpy")
    p.add_argument("--dim", type=int, default=784)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.01, help="torch task: learning rate")
    p.add_argument("--seed", type=int, default=0, help="torch task: fixes shuffling for repeatable runs")
    p.add_argument("--data-dir", default="./data", help="torch task: where MNIST is stored/downloaded")
    p.add_argument("--server", default="127.0.0.1", help="server host (Flower + key service)")
    p.add_argument("--flower-port", type=int, default=8080)
    p.add_argument("--key-port", type=int, default=9100)
    p.add_argument("--client-id", required=True)
    p.add_argument("--partition", type=int, default=0)
    p.add_argument("--num-partitions", type=int, default=2)
    p.add_argument("--rekey-every", type=int, default=0)
    p.add_argument("--psk-file")
    p.add_argument("--out", default="results")
    p.add_argument("--run-id", default=time.strftime("%Y%m%d-%H%M%S"))
    args = p.parse_args()

    client = PQClient(args, build_task(args))
    fh = logging.FileHandler(f"{client.prefix}/flower_{args.client_id}.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    logging.getLogger("flwr").addHandler(fh)   # Flower's own messages, for the review
    client.write_info()
    client.log(f"connecting to {args.server}:{args.flower_port} (key service port {args.key_port})")
    # Flower runs in a background thread so Ctrl+C works on Windows too (see pqfl/runner.py)
    run_interruptible(
        lambda: fl.client.start_client(server_address=f"{args.server}:{args.flower_port}", client=client, insecure=True),
        f"client {args.client_id}",
    )
    client.log("finished")


if __name__ == "__main__":
    main()
