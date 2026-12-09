"""Unit tests for the handshake, key schedule and AEAD framing. Run: python3 -m pytest -q"""
import os
import socket

import numpy as np
import pytest
from cryptography.exceptions import InvalidTag

from pqfl.channel import unwrap, wrap
from pqfl.crypto import ReplayError
from pqfl.keyservice import KeyService, ServerConfig, SessionStore, client_handshake
from pqfl.crypto import Kem


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _pair(mode, aead="aes128gcm", server_psk=None, client_psk=None):
    port = _free_port()
    store = SessionStore()
    ks = KeyService("127.0.0.1", port, ServerConfig(mode, aead, server_psk), store).start()
    try:
        kem = Kem() if mode == "hybrid" else None
        r = client_handshake("127.0.0.1", port, "c1", mode, aead, client_psk, kem)
        return r, store.get(r.session.session_id)
    finally:
        ks.stop()


@pytest.mark.parametrize("mode", ["classical", "hybrid"])
@pytest.mark.parametrize("aead", ["aes128gcm", "chacha20poly1305"])
def test_roundtrip_both_directions(mode, aead):
    r, srv = _pair(mode, aead)
    cli = r.session
    arrays = [np.random.rand(50, 10).astype(np.float32), np.arange(10, dtype=np.float32)]
    up, plain_b, wire_b = wrap(arrays, cli, rnd=3)
    assert wire_b == plain_b + 40  # session id + counter + tag
    got = unwrap(up, lambda f: srv, rnd=3)
    assert all(np.array_equal(a, b) for a, b in zip(arrays, got))
    down, _, _ = wrap(got, srv, rnd=3)
    assert all(np.array_equal(a, b) for a, b in zip(arrays, unwrap(down, lambda f: cli, rnd=3)))


def test_hybrid_handshake_is_bigger_than_classical():
    rc, _ = _pair("classical")
    rh, _ = _pair("hybrid")
    # ML-KEM-512: 800 B public key up, 768 B ciphertext down (FIPS 203)
    assert rh.bytes_sent - rc.bytes_sent == 800
    assert rh.bytes_recv - rc.bytes_recv == 768


def test_tamper_detected():
    r, srv = _pair("hybrid")
    params, _, _ = wrap([np.ones(8, np.float32)], r.session, rnd=1)
    frame = bytearray(params.tensors[0])
    frame[-1] ^= 1
    params.tensors[0] = bytes(frame)
    with pytest.raises(InvalidTag):
        unwrap(params, lambda f: srv, rnd=1)


def test_wrong_round_rejected():
    r, srv = _pair("hybrid")
    params, _, _ = wrap([np.ones(8, np.float32)], r.session, rnd=1)
    with pytest.raises(InvalidTag):
        unwrap(params, lambda f: srv, rnd=2)  # round is bound in the AAD


def test_replay_rejected():
    r, srv = _pair("hybrid")
    params, _, _ = wrap([np.ones(8, np.float32)], r.session, rnd=1)
    unwrap(params, lambda f: srv, rnd=1)
    with pytest.raises(ReplayError):
        unwrap(params, lambda f: srv, rnd=1)


def test_psk_mismatch_fails():
    with pytest.raises(Exception):
        _pair("hybrid", server_psk=os.urandom(32), client_psk=os.urandom(32))


def test_psk_match_works():
    psk = os.urandom(32)
    r, srv = _pair("hybrid", server_psk=psk, client_psk=psk)
    assert r.session.session_id == srv.session_id


def test_plaintext_rejected_when_encryption_required():
    _, srv = _pair("hybrid")
    params, _, _ = wrap([np.ones(4, np.float32)], None, rnd=1)
    with pytest.raises(ValueError):
        unwrap(params, lambda f: srv, rnd=1)


def test_session_stored_before_client_sees_handshake_complete():
    """Regression: the server must store the session BEFORE sending its final confirm tag.

    A deliberately slow store makes the old ordering fail every time (the client finished first and
    looked up a session the server had not saved yet).
    """
    import time as _time

    class SlowStore(SessionStore):
        def add(self, s):
            _time.sleep(0.3)
            super().add(s)

    port = _free_port()
    store = SlowStore()
    ks = KeyService("127.0.0.1", port, ServerConfig("hybrid", "aes128gcm", None), store).start()
    try:
        r = client_handshake("127.0.0.1", port, "c1", "hybrid", "aes128gcm", None, Kem())
        assert store.get(r.session.session_id).session_id == r.session.session_id
    finally:
        ks.stop()
