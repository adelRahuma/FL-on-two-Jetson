"""TCP key service: runs beside the Flower server and performs the PQC handshake.

Flow (4 messages, length-prefixed):
    C -> S  ClientHello  (x25519 pk, ML-KEM-512 pk, nonce)
    S -> C  ServerHello  (session id, x25519 pk, ML-KEM ciphertext, nonce)
    C -> S  client confirm tag  HMAC(k_confirm, "client finished" || transcript)
    S -> C  server confirm tag  HMAC(k_confirm, "server finished" || transcript)

The confirm tags prove both sides derived the same keys (and, with a PSK, that
the peer knows the PSK).
"""
from __future__ import annotations

import hashlib
import hmac
import os
import socket
import socketserver
import struct
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass

from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PublicKey

from .crypto import (
    DIR_C2S,
    DIR_S2C,
    ClientHello,
    HandshakeError,
    Kem,
    ServerHello,
    Session,
    confirm_tag,
    derive_keys,
    new_session_id,
    x25519_keypair,
)

MAX_MSG = 64 * 1024


def send_msg(sock: socket.socket, payload: bytes) -> int:
    data = struct.pack(">I", len(payload)) + payload
    sock.sendall(data)
    return len(data)


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("peer closed connection")
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(sock: socket.socket) -> bytes:
    (n,) = struct.unpack(">I", recv_exact(sock, 4))
    if n > MAX_MSG:
        raise HandshakeError(f"message too large: {n}")
    return recv_exact(sock, n)


# --------------------------------------------------------------- session store
class SessionStore:
    """Thread-safe store of server-side sessions; keeps the last `keep` per client."""

    def __init__(self, keep: int = 2):
        self._lock = threading.Lock()
        self._by_id: dict[bytes, Session] = {}
        self._by_client: dict[str, deque] = defaultdict(lambda: deque(maxlen=keep))

    def add(self, s: Session) -> None:
        with self._lock:
            q = self._by_client[s.client_id]
            if len(q) == q.maxlen:
                self._by_id.pop(q[0], None)
            q.append(s.session_id)
            self._by_id[s.session_id] = s

    def get(self, session_id: bytes) -> Session:
        with self._lock:
            s = self._by_id.get(session_id)
        if s is None:
            raise KeyError(f"unknown session {session_id.hex()}")
        return s


# --------------------------------------------------------------- server side
@dataclass
class ServerConfig:
    mode: str
    aead: str
    psk: bytes | None


def server_handshake(sock: socket.socket, cfg: ServerConfig, kem: Kem | None, on_ready=None) -> Session:
    """Server side of the handshake over a TCP socket (length-prefixed messages)."""
    return server_handshake_over(lambda p: send_msg(sock, p), lambda: recv_msg(sock), cfg, kem, on_ready)


def server_handshake_over(send, recv, cfg: ServerConfig, kem: Kem | None, on_ready=None) -> Session:
    """Server side of the handshake over any message channel.

    send(payload: bytes) delivers one whole message; recv() returns the next whole message.
    The same function runs over TCP (above) and over LoRa (pqfl/lora_transport.py).

    `on_ready(session)` is called after the client's confirm tag checks out and BEFORE the server's
    confirm tag is sent. The client treats the handshake as complete only when it receives that tag,
    so anything done in `on_ready` (e.g. storing the session) is guaranteed to be finished by then.
    """
    ch_raw = recv()
    ch = ClientHello.decode(ch_raw)
    if ch.mode != cfg.mode or ch.aead != cfg.aead:
        raise HandshakeError(f"client wants {ch.mode}/{ch.aead}, server runs {cfg.mode}/{cfg.aead}")

    x_sk, x_pk = x25519_keypair()
    ss_x = x_sk.exchange(X25519PublicKey.from_public_bytes(ch.x_pk))
    if cfg.mode == "hybrid":
        kem_ct, ss_kem = kem.encap(ch.kem_pk)
    else:
        kem_ct, ss_kem = b"", b""

    sid = new_session_id()
    sh = ServerHello(sid, x_pk, kem_ct, os.urandom(32))
    sh_raw = sh.encode()
    transcript = hashlib.sha256(ch_raw + sh_raw).digest()
    keys = derive_keys(ss_x, ss_kem, transcript, cfg.aead, cfg.psk)
    send(sh_raw)

    tag_c = recv()
    if not hmac.compare_digest(tag_c, confirm_tag(keys.k_confirm, b"client finished", transcript)):
        raise HandshakeError("client confirm tag mismatch (wrong PSK or tampered handshake)")

    session = Session(
        session_id=sid, aead=cfg.aead,
        send_key=keys.k_s2c, recv_key=keys.k_c2s,
        send_dir=DIR_S2C, recv_dir=DIR_C2S,
        client_id=ch.client_id,
    )
    if on_ready is not None:
        on_ready(session)  # e.g. store it, so it exists before the client can use it
    send(confirm_tag(keys.k_confirm, b"server finished", transcript))
    return session


class KeyService:
    def __init__(self, host: str, port: int, cfg: ServerConfig, store: SessionStore, log=None):
        self.cfg = cfg
        self.store = store
        self.kem = Kem() if cfg.mode == "hybrid" else None
        self.log = log
        outer = self

        class Handler(socketserver.BaseRequestHandler):
            def handle(self):
                t0 = time.perf_counter()
                try:
                    # store.add runs inside the handshake, before the final confirm tag is sent
                    s = server_handshake(self.request, outer.cfg, outer.kem, on_ready=outer.store.add)
                except Exception as e:  # noqa: BLE001 - log and drop the connection
                    print(f"[keyservice] handshake failed from {self.client_address}: {e}")
                    return
                if outer.log:
                    outer.log.write(
                        side="server", client_id=s.client_id, mode=outer.cfg.mode,
                        session_id=s.session_id.hex(), handshake_ms=(time.perf_counter() - t0) * 1e3,
                    )

        socketserver.ThreadingTCPServer.allow_reuse_address = True
        self._srv = socketserver.ThreadingTCPServer((host, port), Handler)
        self._thread = threading.Thread(target=self._srv.serve_forever, daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._srv.shutdown()
        self._srv.server_close()


# --------------------------------------------------------------- client side
@dataclass
class HandshakeResult:
    session: Session
    handshake_ms: float
    bytes_sent: int
    bytes_recv: int


def client_handshake(host: str, port: int, client_id: str, mode: str, aead: str,
                     psk: bytes | None, kem: Kem | None, timeout: float = 30.0) -> HandshakeResult:
    """Client side of the handshake over TCP. Byte counts include the 4-byte length prefixes."""
    t0 = time.perf_counter()
    with socket.create_connection((host, port), timeout=timeout) as sock:
        r = client_handshake_over(lambda p: send_msg(sock, p), lambda: recv_msg(sock),
                                  client_id, mode, aead, psk, kem, recv_overhead=4)
    r.handshake_ms = (time.perf_counter() - t0) * 1e3   # include connection set-up, as before
    return r


def client_handshake_over(send, recv, client_id: str, mode: str, aead: str, psk: bytes | None,
                          kem: Kem | None, recv_overhead: int = 0) -> HandshakeResult:
    """Client side of the handshake over any message channel (TCP or LoRa).

    send(payload) must return the number of bytes it put on the wire for that message (or the
    payload length); recv() returns the next whole message. recv_overhead is added per received
    message to the byte count (4 for TCP's length prefix).
    """
    t0 = time.perf_counter()
    x_sk, x_pk = x25519_keypair()
    if mode == "hybrid":
        kem_obj, kem_pk = kem.keygen()
    else:
        kem_obj, kem_pk = None, b""

    ch_raw = ClientHello(mode, aead, client_id, x_pk, kem_pk, os.urandom(32)).encode()
    sent = send(ch_raw) or len(ch_raw)
    sh_raw = recv()
    recvd = recv_overhead + len(sh_raw)
    sh = ServerHello.decode(sh_raw)

    ss_x = x_sk.exchange(X25519PublicKey.from_public_bytes(sh.x_pk))
    ss_kem = Kem.decap(kem_obj, sh.kem_ct) if mode == "hybrid" else b""
    transcript = hashlib.sha256(ch_raw + sh_raw).digest()
    keys = derive_keys(ss_x, ss_kem, transcript, aead, psk)

    tag_c = confirm_tag(keys.k_confirm, b"client finished", transcript)
    sent += send(tag_c) or len(tag_c)
    tag_s = recv()
    recvd += recv_overhead + len(tag_s)
    if not hmac.compare_digest(tag_s, confirm_tag(keys.k_confirm, b"server finished", transcript)):
        raise HandshakeError("server confirm tag mismatch")

    session = Session(
        session_id=sh.session_id, aead=aead,
        send_key=keys.k_c2s, recv_key=keys.k_s2c,
        send_dir=DIR_C2S, recv_dir=DIR_S2C,
        client_id=client_id,
    )
    return HandshakeResult(session, (time.perf_counter() - t0) * 1e3, sent, recvd)
