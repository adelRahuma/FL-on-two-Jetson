"""Hybrid (ML-KEM-512 + X25519) key establishment, HKDF key schedule and AEAD sessions.

Modes
-----
none      : no key exchange, no encryption (plaintext baseline)
classical : X25519 only (classical baseline)
hybrid    : ML-KEM-512 + X25519 (post-quantum hybrid)

Key schedule (both sides)
-------------------------
    transcript = SHA-256(ClientHello || ServerHello)
    ikm        = ss_x25519 || ss_mlkem          (ss_mlkem empty in classical mode)
    prk        = HKDF-Extract(salt = PSK or 32 zero bytes, ikm)
    k_c2s      = HKDF-Expand(prk, "pqfl v1 c2s" || transcript, key_len)
    k_s2c      = HKDF-Expand(prk, "pqfl v1 s2c" || transcript, key_len)
    k_confirm  = HKDF-Expand(prk, "pqfl v1 confirm" || transcript, 32)

Binding the transcript into every derived key follows the concatenate-then-KDF
style of hybrid combiner discussed by Bindel et al. (PQCrypto 2019). Mixing a
pre-shared key (PSK) into the extract step gives the handshake authentication;
WITHOUT a PSK the handshake is unauthenticated and open to an active
man-in-the-middle. State this assumption in the paper.
"""
from __future__ import annotations

import hashlib
import hmac
import os
import struct
from dataclasses import dataclass, field

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM, ChaCha20Poly1305
from cryptography.hazmat.primitives.kdf.hkdf import HKDFExpand

MODES = ("none", "classical", "hybrid")
AEADS = ("aes128gcm", "chacha20poly1305")
PROTO_VERSION = 1
KEM_CANDIDATES = ("ML-KEM-512", "Kyber512")  # liboqs renamed Kyber512 -> ML-KEM-512

DIR_C2S = b"C2S\x00"
DIR_S2C = b"S2C\x00"


class HandshakeError(Exception):
    pass


class ReplayError(Exception):
    pass


# --------------------------------------------------------------------------- KEM
def _load_kem_name() -> str:
    import oqs  # imported lazily so 'none'/'classical' modes run without liboqs

    enabled = set(oqs.get_enabled_kem_mechanisms())
    for name in KEM_CANDIDATES:
        if name in enabled:
            return name
    raise RuntimeError(f"liboqs has none of {KEM_CANDIDATES} enabled")


class Kem:
    """Thin wrapper around liboqs-python so the rest of the code does not depend on its API."""

    def __init__(self) -> None:
        import oqs

        self._oqs = oqs
        self.name = _load_kem_name()

    def keygen(self):
        kem = self._oqs.KeyEncapsulation(self.name)
        pk = kem.generate_keypair()
        return kem, pk  # kem object holds the secret key

    def encap(self, pk: bytes):
        with self._oqs.KeyEncapsulation(self.name) as kem:
            ct, ss = kem.encap_secret(pk)
        return ct, ss

    @staticmethod
    def decap(kem_obj, ct: bytes) -> bytes:
        try:
            return kem_obj.decap_secret(ct)
        finally:
            kem_obj.free()


# ---------------------------------------------------------------- key schedule
def _hkdf_expand(prk: bytes, info: bytes, length: int) -> bytes:
    return HKDFExpand(algorithm=hashes.SHA256(), length=length, info=info).derive(prk)


def _hkdf_extract(salt: bytes, ikm: bytes) -> bytes:
    return hmac.new(salt, ikm, hashlib.sha256).digest()


def key_len_for(aead: str) -> int:
    return 16 if aead == "aes128gcm" else 32


@dataclass
class DerivedKeys:
    k_c2s: bytes
    k_s2c: bytes
    k_confirm: bytes
    transcript: bytes


def derive_keys(ss_x: bytes, ss_kem: bytes, transcript: bytes, aead: str, psk: bytes | None) -> DerivedKeys:
    salt = psk if psk else b"\x00" * 32
    prk = _hkdf_extract(salt, ss_x + ss_kem)
    kl = key_len_for(aead)
    return DerivedKeys(
        k_c2s=_hkdf_expand(prk, b"pqfl v1 c2s" + transcript, kl),
        k_s2c=_hkdf_expand(prk, b"pqfl v1 s2c" + transcript, kl),
        k_confirm=_hkdf_expand(prk, b"pqfl v1 confirm" + transcript, 32),
        transcript=transcript,
    )


def confirm_tag(k_confirm: bytes, label: bytes, transcript: bytes) -> bytes:
    return hmac.new(k_confirm, label + transcript, hashlib.sha256).digest()


# ---------------------------------------------------------------- wire formats
def _pack_bytes(b: bytes) -> bytes:
    return struct.pack(">H", len(b)) + b


def _unpack_bytes(buf: bytes, off: int) -> tuple[bytes, int]:
    (n,) = struct.unpack_from(">H", buf, off)
    off += 2
    if off + n > len(buf):
        raise HandshakeError("truncated field")
    return buf[off : off + n], off + n


def x25519_keypair():
    sk = X25519PrivateKey.generate()
    pk = sk.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    return sk, pk


@dataclass
class ClientHello:
    mode: str
    aead: str
    client_id: str
    x_pk: bytes
    kem_pk: bytes
    nonce: bytes

    def encode(self) -> bytes:
        return (
            struct.pack(">BBB", PROTO_VERSION, MODES.index(self.mode), AEADS.index(self.aead))
            + _pack_bytes(self.client_id.encode())
            + _pack_bytes(self.x_pk)
            + _pack_bytes(self.kem_pk)
            + _pack_bytes(self.nonce)
        )

    @classmethod
    def decode(cls, buf: bytes) -> "ClientHello":
        if len(buf) < 3:
            raise HandshakeError("short ClientHello")
        ver, m, a = struct.unpack_from(">BBB", buf, 0)
        if ver != PROTO_VERSION or m >= len(MODES) or a >= len(AEADS):
            raise HandshakeError("bad version/mode/aead")
        off = 3
        cid, off = _unpack_bytes(buf, off)
        x_pk, off = _unpack_bytes(buf, off)
        kem_pk, off = _unpack_bytes(buf, off)
        nonce, off = _unpack_bytes(buf, off)
        return cls(MODES[m], AEADS[a], cid.decode(), x_pk, kem_pk, nonce)


@dataclass
class ServerHello:
    session_id: bytes
    x_pk: bytes
    kem_ct: bytes
    nonce: bytes

    def encode(self) -> bytes:
        return (
            _pack_bytes(self.session_id)
            + _pack_bytes(self.x_pk)
            + _pack_bytes(self.kem_ct)
            + _pack_bytes(self.nonce)
        )

    @classmethod
    def decode(cls, buf: bytes) -> "ServerHello":
        off = 0
        sid, off = _unpack_bytes(buf, off)
        x_pk, off = _unpack_bytes(buf, off)
        ct, off = _unpack_bytes(buf, off)
        nonce, off = _unpack_bytes(buf, off)
        return cls(sid, x_pk, ct, nonce)


# ---------------------------------------------------------------- AEAD session
@dataclass
class Session:
    """One direction-separated AEAD session.

    Frame layout:  session_id(16) || counter(8, big-endian) || AEAD ciphertext+tag
    Nonce (12 B):  direction(4) || counter(8)
    AAD:           session_id || direction || round(8)
    """

    session_id: bytes
    aead: str
    send_key: bytes
    recv_key: bytes
    send_dir: bytes
    recv_dir: bytes
    client_id: str = ""
    _send_ctr: int = 0
    _recv_hi: int = -1
    _send_cipher: object = field(default=None, repr=False)
    _recv_cipher: object = field(default=None, repr=False)

    def __post_init__(self):
        cls = AESGCM if self.aead == "aes128gcm" else ChaCha20Poly1305
        self._send_cipher = cls(self.send_key)
        self._recv_cipher = cls(self.recv_key)

    def seal(self, plaintext: bytes, rnd: int) -> bytes:
        ctr = self._send_ctr
        self._send_ctr += 1
        if self._send_ctr >= 2**64:
            raise RuntimeError("nonce counter exhausted; rekey")
        nonce = self.send_dir + struct.pack(">Q", ctr)
        aad = self.session_id + self.send_dir + struct.pack(">Q", rnd)
        return self.session_id + struct.pack(">Q", ctr) + self._send_cipher.encrypt(nonce, plaintext, aad)

    def open(self, frame: bytes, rnd: int) -> bytes:
        if frame[:16] != self.session_id:
            raise HandshakeError("frame belongs to another session")
        (ctr,) = struct.unpack_from(">Q", frame, 16)
        if ctr <= self._recv_hi:
            raise ReplayError(f"counter {ctr} already seen (highest {self._recv_hi})")
        nonce = self.recv_dir + struct.pack(">Q", ctr)
        aad = self.session_id + self.recv_dir + struct.pack(">Q", rnd)
        pt = self._recv_cipher.decrypt(nonce, frame[24:], aad)  # raises InvalidTag on tamper
        self._recv_hi = ctr
        return pt


def frame_session_id(frame: bytes) -> bytes:
    return frame[:16]


FRAME_OVERHEAD = 16 + 8 + 16  # session id + counter + AEAD tag


def new_session_id() -> bytes:
    return os.urandom(16)
