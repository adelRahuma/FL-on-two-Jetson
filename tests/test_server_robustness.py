"""Server-side failure handling: bad updates are dropped, good ones still aggregate. Run: python3 -m pytest -q"""
import csv
import os

import numpy as np
import pytest
from flwr.common import Code, FitRes, GetPropertiesRes, Status, parameters_to_ndarrays

from pqfl.channel import wrap
from pqfl.keyservice import KeyService, ServerConfig, SessionStore, client_handshake
from pqfl.crypto import Kem
from pqfl.metrics import CsvLog
from server import ROUND_FIELDS, PQFedAvg
from tests.test_channel import _free_port

OK = Status(code=Code.OK, message="ok")


class FakeProxy:
    def __init__(self, cid, session=None, fail=False):
        self.cid = cid
        self.session = session
        self.fail = fail

    def get_properties(self, ins, timeout, group_id):
        if self.fail:
            raise TimeoutError("client did not answer")
        return GetPropertiesRes(status=OK, properties={"session_id": self.session.session_id.hex()})


@pytest.fixture
def env(tmp_path):
    port = _free_port()
    store = SessionStore()
    ks = KeyService("127.0.0.1", port, ServerConfig("hybrid", "aes128gcm", None), store).start()
    kem = Kem()
    sessions = [client_handshake("127.0.0.1", port, f"c{i}", "hybrid", "aes128gcm", None, kem).session for i in range(2)]
    ks.stop()
    log_path = os.path.join(tmp_path, "rounds_server.csv")

    def make(min_results):
        return PQFedAvg(mode="hybrid", store=store, log=CsvLog(log_path, ROUND_FIELDS),
                        props_timeout=1.0, min_results=min_results,
                        fraction_fit=1.0, fraction_evaluate=0.0, min_fit_clients=2, min_available_clients=2)

    def events():
        with open(log_path) as f:
            return [r["event"] for r in csv.DictReader(f)]

    return sessions, make, events


def _fit_res(session, rnd, value, cid):
    params, _, _ = wrap([np.full(4, value, np.float32)], session, rnd)
    return FitRes(status=OK, parameters=params, num_examples=10, metrics={"client_id": cid})


def test_two_good_updates_are_averaged(env):
    (s0, s1), make, events = env
    params, _ = make(2).aggregate_fit(1, [(FakeProxy("a"), _fit_res(s0, 1, 1.0, "c0")),
                                          (FakeProxy("b"), _fit_res(s1, 1, 3.0, "c1"))], [])
    assert np.allclose(parameters_to_ndarrays(params)[0], 2.0)
    assert events() == ["ok", "ok"]


def test_tampered_update_dropped_and_round_skipped(env):
    (s0, s1), make, events = env
    bad = _fit_res(s1, 1, 3.0, "c1")
    frame = bytearray(bad.parameters.tensors[0]); frame[-1] ^= 1
    bad.parameters.tensors[0] = bytes(frame)
    params, _ = make(2).aggregate_fit(1, [(FakeProxy("a"), _fit_res(s0, 1, 1.0, "c0")), (FakeProxy("b"), bad)], [])
    assert params is None  # previous global model kept
    assert events() == ["ok", "decrypt_failed", "round_skipped"]


def test_tampered_update_dropped_but_round_continues_with_min_results_1(env):
    (s0, s1), make, events = env
    bad = _fit_res(s1, 2, 3.0, "c1")  # sealed for round 2, delivered in round 1 -> AAD mismatch
    params, _ = make(1).aggregate_fit(1, [(FakeProxy("a"), _fit_res(s0, 1, 1.0, "c0")), (FakeProxy("b"), bad)], [])
    assert np.allclose(parameters_to_ndarrays(params)[0], 1.0)
    assert events() == ["ok", "decrypt_failed"]


def test_replayed_update_dropped(env):
    (s0, _), make, events = env
    strat = make(1)
    res = _fit_res(s0, 1, 1.0, "c0")
    frame = res.parameters.tensors[0]
    strat.aggregate_fit(1, [(FakeProxy("a"), res)], [])          # accepted once
    replay = _fit_res(s0, 1, 9.0, "c0")
    replay.parameters.tensors[0] = frame                          # attacker resends the old frame
    params, _ = strat.aggregate_fit(1, [(FakeProxy("a"), replay)], [])
    assert params is None
    assert events() == ["ok", "decrypt_failed", "round_skipped"]


def test_flower_reported_failure_logged(env):
    (s0, _), make, events = env
    params, _ = make(2).aggregate_fit(1, [(FakeProxy("a"), _fit_res(s0, 1, 1.0, "c0"))], [TimeoutError("round timeout")])
    assert params is None
    assert events() == ["client_failed", "ok", "round_skipped"]


def test_unresponsive_client_skipped_in_configure_fit(env):
    (s0, _), make, events = env

    class CM:
        def num_available(self):
            return 2

        def sample(self, num_clients, min_num_clients=None, criterion=None):
            return [FakeProxy("a", session=s0), FakeProxy("b", fail=True)]

    from flwr.common import ndarrays_to_parameters
    out = make(2).configure_fit(1, ndarrays_to_parameters([np.zeros(4, np.float32)]), CM())
    assert [p.cid for p, _ in out] == ["a"]
    assert events() == ["ok", "skipped_no_session"]
