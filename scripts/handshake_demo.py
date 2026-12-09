#!/usr/bin/env python3
"""Step-by-step walkthrough of the pqfl handshake, printed in the terminal.

It runs the CLIENT and the SERVER side in one process and prints every value they create and every
message they exchange, using the same functions as the real system (pqfl/crypto.py). In a real run
the same steps happen in pqfl/keyservice.py, with the messages travelling over TCP port 9100.

Usage (from the project folder, with the virtual environment active):
    python scripts/handshake_demo.py                      # hybrid, no PSK
    python scripts/handshake_demo.py --psk-file psk.bin   # authenticated with your PSK
    python scripts/handshake_demo.py --step               # pause after each step (press Enter)
    python scripts/handshake_demo.py --mode classical     # X25519 only, to compare sizes
    python scripts/handshake_demo.py --wrong-psk          # see a PSK mismatch being caught

FOR LEARNING ONLY: this prints secret keys. The real system never prints or logs them.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cryptography.exceptions import InvalidTag  # noqa: E402
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PublicKey  # noqa: E402

from pqfl.crypto import (  # noqa: E402
    DIR_C2S, DIR_S2C, ClientHello, Kem, ReplayError, ServerHello, Session,
    confirm_tag, derive_keys, new_session_id, x25519_keypair,
)
from pqfl.wire import bytes_to_ndarrays, ndarrays_to_bytes  # noqa: E402

STEP_PAUSE = False
WIDTH = 78


# ------------------------------------------------------------------ printing helpers
def hx(b: bytes, show: int = 12) -> str:
    """Short hex view: first and last bytes, plus the length."""
    if len(b) == 0:
        return "(empty)"
    if len(b) <= show * 2:
        return f"{b.hex()}  ({len(b)} B)"
    return f"{b[:show].hex()}...{b[-6:].hex()}  ({len(b)} B)"


def hexdump(b: bytes, start: int = 0, indent: str = "      ") -> None:
    """Print bytes as a classic hex dump: offset, then 32 bytes per line."""
    for off in range(0, len(b), 32):
        chunk = b[off : off + 32]
        groups = " ".join(chunk[i : i + 4].hex() for i in range(0, len(chunk), 4))
        print(f"{indent}{start + off:04d}  {groups}")


def show_kem_public_key(pk: bytes) -> None:
    """ML-KEM-512 encapsulation key (FIPS 203): t-hat (k=2 polynomials x 256 coefficients x 12 bits
    = 768 B) followed by the 32-byte public seed rho."""
    print("\n   Full ML-KEM-512 public key (800 B) = t-hat (768 B) + rho (32 B)")
    print("   t-hat: the public vector, 2 polynomials x 256 coefficients x 12 bits each = 768 B")
    hexdump(pk[:768])
    print("   rho: 32-byte seed from which both sides regenerate the public matrix A")
    hexdump(pk[768:], start=768)


def show_kem_ciphertext(ct: bytes) -> None:
    """ML-KEM-512 ciphertext (FIPS 203): u (2 polynomials x 256 coefficients compressed to 10 bits
    = 640 B) followed by v (1 polynomial x 256 coefficients compressed to 4 bits = 128 B)."""
    print("\n   Full ML-KEM-512 ciphertext (768 B) = u (640 B) + v (128 B)")
    print("   u: 2 polynomials x 256 coefficients, each compressed to 10 bits = 640 B")
    hexdump(ct[:640])
    print("   v: 1 polynomial x 256 coefficients, each compressed to 4 bits = 128 B")
    print("      (v carries the hidden 32-byte secret, masked so only the secret key can recover it)")
    hexdump(ct[640:], start=640)
    print("   On the wire it is preceded by a 2-byte length field (0x0300 = 768) -> 770 B in ServerHello")


def step(n, title: str) -> None:
    if STEP_PAUSE and n != 0:
        input("\n   [press Enter for the next step] ")
    print("\n" + "=" * WIDTH)
    print(f" STEP {n}: {title}")
    print("=" * WIDTH)


def client(msg: str) -> None:
    print(f"   CLIENT | {msg}")


def server(msg: str) -> None:
    print(f"   SERVER | {msg}")


def note(msg: str) -> None:
    print(f"          > {msg}")


def wire(direction: str, label: str, payload: bytes) -> None:
    arrow = "CLIENT  ------->  SERVER" if direction == "c2s" else "CLIENT  <-------  SERVER"
    print(f"\n   {arrow}   {label}: {len(payload)} B payload + 4 B length prefix = {len(payload) + 4} B on the wire\n")


def check(label: str, ok: bool) -> None:
    print(f"   CHECK  | {label}: {'OK (identical)' if ok else 'MISMATCH'}")


def timed(fn, *args):
    t0 = time.perf_counter()
    out = fn(*args)
    return out, (time.perf_counter() - t0) * 1e3


# ------------------------------------------------------------------ the walkthrough
def main():
    global STEP_PAUSE
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["classical", "hybrid"], default="hybrid")
    ap.add_argument("--aead", choices=["aes128gcm", "chacha20poly1305"], default="aes128gcm")
    ap.add_argument("--psk-file", help="use this pre-shared key on both sides")
    ap.add_argument("--wrong-psk", action="store_true", help="give the client a different PSK to show the failure")
    ap.add_argument("--client-id", default="c0")
    ap.add_argument("--step", action="store_true", help="pause after each step")
    ap.add_argument("--full", action="store_true",
                    help="print the complete ML-KEM public key and ciphertext as hex dumps")
    args = ap.parse_args()
    STEP_PAUSE = args.step

    server_psk = open(args.psk_file, "rb").read() if args.psk_file else None
    client_psk = server_psk
    if args.wrong_psk:
        server_psk = server_psk or os.urandom(32)
        client_psk = os.urandom(32)

    sent = recv = 0  # bytes on the wire, counted from the client's point of view

    # ---------------------------------------------------------------- 0
    step(0, "Settings")
    print(f"   mode   : {args.mode}  ({'ML-KEM-512 + X25519' if args.mode == 'hybrid' else 'X25519 only'})")
    print(f"   cipher : {args.aead}")
    if server_psk is None:
        print("   PSK    : none  -> the handshake is NOT authenticated (fine for learning)")
    else:
        print(f"   PSK    : server fingerprint {hashlib.sha256(server_psk).hexdigest()[:16]}")
        print(f"            client fingerprint {hashlib.sha256(client_psk).hexdigest()[:16]}"
              + ("   <-- different on purpose (--wrong-psk)" if args.wrong_psk else ""))
        note("a fingerprint is a hash of the key, so you can compare keys without showing them")
    kem = Kem() if args.mode == "hybrid" else None
    if kem:
        print(f"   liboqs : {kem.name}")

    # ---------------------------------------------------------------- 1
    step(1, "Client creates fresh (ephemeral) key pairs")
    (x_sk_c, x_pk_c), ms = timed(x25519_keypair)
    client(f"X25519 public key : {hx(x_pk_c)}    [{ms:.2f} ms]")
    client("X25519 private key: kept secret, never sent")
    if kem:
        (kem_obj, kem_pk), ms = timed(kem.keygen)
        sk_len = kem_obj.details.get("length_secret_key", "?")
        client(f"ML-KEM public key : {hx(kem_pk)}    [{ms:.2f} ms]")
        client(f"ML-KEM secret key : {sk_len} B, kept inside liboqs, never sent")
    else:
        kem_obj, kem_pk = None, b""
    note("new keys every handshake = forward secrecy: no long-term key on the device can")
    note("decrypt old sessions later")
    note("timings here include one-off start-up on first use; see the CSVs for real figures")

    # ---------------------------------------------------------------- 2
    step(2, "Client builds and sends ClientHello")
    c_nonce = os.urandom(32)
    ch = ClientHello(args.mode, args.aead, args.client_id, x_pk_c, kem_pk, c_nonce)
    ch_raw = ch.encode()
    print("   field                  bytes   (each field: 2 B length + value)")
    print(f"   version/mode/cipher       3")
    print(f"   client id '{ch.client_id}'{'':<{10 - len(ch.client_id)}}{2 + len(ch.client_id):>4}")
    print(f"   X25519 public key      {2 + len(x_pk_c):>4}")
    print(f"   ML-KEM public key      {2 + len(kem_pk):>4}" + ("   <-- the post-quantum part" if kem_pk else "   (empty in classical mode)"))
    print(f"   random nonce           {2 + len(c_nonce):>4}")
    print(f"   {'total':<22}{len(ch_raw):>4}")
    if args.full and kem_pk:
        show_kem_public_key(kem_pk)
    elif kem_pk:
        note("run with --full to see the whole 800-byte public key")
    wire("c2s", "ClientHello", ch_raw)
    sent += 4 + len(ch_raw)

    # ---------------------------------------------------------------- 3
    step(3, "Server reads ClientHello and creates the two shared secrets")
    ch_s = ClientHello.decode(ch_raw)
    server(f"decoded: mode={ch_s.mode}, cipher={ch_s.aead}, client id='{ch_s.client_id}'")
    server("checks the mode matches its own (stops a downgrade to classical-only)")
    (x_sk_s, x_pk_s), _ = timed(x25519_keypair)
    ss_x_s, ms = timed(x_sk_s.exchange, X25519PublicKey.from_public_bytes(ch_s.x_pk))
    server(f"own X25519 public key       : {hx(x_pk_s)}")
    server(f"X25519 shared secret ss_x   : {hx(ss_x_s)}    [{ms:.2f} ms]")
    note("= server private key combined with client public key")
    if kem:
        (kem_ct, ss_kem_s), ms = timed(kem.encap, ch_s.kem_pk)
        server(f"ML-KEM encapsulate          : {ms:.2f} ms")
        server(f"   ciphertext (to send)     : {hx(kem_ct)}")
        server(f"   ML-KEM shared secret     : {hx(ss_kem_s)}")
        note("encapsulation = pick a random secret and lock it with the client's public key;")
        note("only the client's secret key can unlock the ciphertext")
    else:
        kem_ct, ss_kem_s = b"", b""

    # ---------------------------------------------------------------- 4
    step(4, "Server builds and sends ServerHello")
    sid = new_session_id()
    sh = ServerHello(sid, x_pk_s, kem_ct, os.urandom(32))
    sh_raw = sh.encode()
    print("   field                  bytes")
    print(f"   session id             {2 + len(sid):>4}   = {sid.hex()}")
    print(f"   X25519 public key      {2 + len(x_pk_s):>4}")
    print(f"   ML-KEM ciphertext      {2 + len(kem_ct):>4}" + ("   <-- the post-quantum part" if kem_ct else "   (empty in classical mode)"))
    print(f"   random nonce           {2 + 32:>4}")
    print(f"   {'total':<22}{len(sh_raw):>4}")
    note("the session id will label every encrypted frame, so the server knows which keys to use")
    if args.full and kem_ct:
        show_kem_ciphertext(kem_ct)
        i = sh_raw.find(kem_ct)
        print(f"   (check: the ciphertext sits at bytes {i}-{i + len(kem_ct) - 1} of the ServerHello,"
              f" length field {sh_raw[i - 2:i].hex()} just before it)")
    elif kem_ct:
        note("run with --full to see the whole 768-byte ciphertext")
    wire("s2c", "ServerHello", sh_raw)
    recv += 4 + len(sh_raw)

    # ---------------------------------------------------------------- 5
    step(5, "Client creates the SAME two shared secrets")
    sh_c = ServerHello.decode(sh_raw)
    ss_x_c, ms = timed(x_sk_c.exchange, X25519PublicKey.from_public_bytes(sh_c.x_pk))
    client(f"X25519 shared secret ss_x   : {hx(ss_x_c)}    [{ms:.2f} ms]")
    note("= client private key combined with server public key")
    if kem:
        ss_kem_c, ms = timed(Kem.decap, kem_obj, sh_c.kem_ct)
        client(f"ML-KEM decapsulate          : {hx(ss_kem_c)}    [{ms:.2f} ms]")
        note("the secret key unlocks the ciphertext; liboqs then wipes the secret key")
    else:
        ss_kem_c = b""
    print()
    check("ss_x  client == server", ss_x_c == ss_x_s)
    if kem:
        check("ss_kem client == server", ss_kem_c == ss_kem_s)
    note("no secret ever crossed the network: each side computed it independently")

    # ---------------------------------------------------------------- 6
    step(6, "Both sides hash the two messages (the transcript)")
    t_c = hashlib.sha256(ch_raw + sh_raw).digest()
    t_s = hashlib.sha256(ch_raw + sh_raw).digest()
    client(f"transcript = SHA-256(ClientHello || ServerHello) = {hx(t_c, 8)}")
    server(f"transcript = SHA-256(ClientHello || ServerHello) = {hx(t_s, 8)}")
    check("transcript", t_c == t_s)
    note("if an attacker changed even one bit of either message, the two hashes would differ")

    # ---------------------------------------------------------------- 7
    step(7, "Both sides derive the session keys with HKDF-SHA-256")
    print("   prk  = HKDF-Extract(salt = PSK or 32 zero bytes, ss_x || ss_kem)")
    print("   keys = HKDF-Expand(prk, label || transcript)")
    note("both secrets go into one hash: an attacker must break X25519 AND ML-KEM")
    keys_c = derive_keys(ss_x_c, ss_kem_c, t_c, args.aead, client_psk)
    keys_s = derive_keys(ss_x_s, ss_kem_s, t_s, args.aead, server_psk)
    print()
    client(f"k_c2s     (client -> server) : {hx(keys_c.k_c2s)}")
    client(f"k_s2c     (server -> client) : {hx(keys_c.k_s2c)}")
    client(f"k_confirm (confirmation)     : {hx(keys_c.k_confirm, 8)}")
    server(f"k_c2s     (client -> server) : {hx(keys_s.k_c2s)}")
    server(f"k_s2c     (server -> client) : {hx(keys_s.k_s2c)}")
    server(f"k_confirm (confirmation)     : {hx(keys_s.k_confirm, 8)}")
    same = keys_c.k_c2s == keys_s.k_c2s and keys_c.k_s2c == keys_s.k_s2c and keys_c.k_confirm == keys_s.k_confirm
    check("all three keys", same)
    if not same:
        note("the keys differ because the two sides used DIFFERENT PSKs (step 0)")
        note("neither side can tell yet - step 8 is what catches it")

    # ---------------------------------------------------------------- 8
    step(8, "Key confirmation: each side proves it has the same keys")
    tag_c = confirm_tag(keys_c.k_confirm, b"client finished", t_c)
    client(f"tag = HMAC(k_confirm, 'client finished' || transcript) = {hx(tag_c, 8)}")
    wire("c2s", "client confirm tag", tag_c)
    sent += 4 + len(tag_c)
    expected = confirm_tag(keys_s.k_confirm, b"client finished", t_s)
    ok = hmac.compare_digest(tag_c, expected)
    server(f"recomputes the tag itself and compares (constant-time): {'MATCH' if ok else 'NO MATCH'}")
    if not ok:
        server("REJECTS the handshake: wrong PSK or tampered messages. No session is stored.")
        print("\n   Result: handshake FAILED, exactly as it should with mismatched PSKs.\n")
        return
    server("stores the session in SessionStore BEFORE replying (so it exists before the client uses it)")
    tag_s = confirm_tag(keys_s.k_confirm, b"server finished", t_s)
    server(f"tag = HMAC(k_confirm, 'server finished' || transcript) = {hx(tag_s, 8)}")
    wire("s2c", "server confirm tag", tag_s)
    recv += 4 + len(tag_s)
    ok = hmac.compare_digest(tag_s, confirm_tag(keys_c.k_confirm, b"server finished", t_c))
    client(f"recomputes and compares: {'MATCH -> handshake complete' if ok else 'NO MATCH'}")
    note("different labels ('client finished' / 'server finished') stop one tag being echoed back")

    # ---------------------------------------------------------------- 9
    step(9, "Handshake totals (compare with handshake_<client>.csv)")
    print(f"   client sent     : {sent} B")
    print(f"   client received : {recv} B")
    if kem:
        print(f"   post-quantum part: {len(kem_pk)} B public key up + {len(kem_ct)} B ciphertext down")
    note("4 messages, 2 round trips; only steps 1, 3 and 5 are expensive public-key maths")

    # ---------------------------------------------------------------- 10
    step(10, "Using the session: encrypt one small model update")
    c_sess = Session(sid, args.aead, keys_c.k_c2s, keys_c.k_s2c, DIR_C2S, DIR_S2C, args.client_id)
    s_sess = Session(sid, args.aead, keys_s.k_s2c, keys_s.k_c2s, DIR_S2C, DIR_C2S, args.client_id)
    update = [np.array([[0.12, -0.53], [0.98, 0.07]], np.float32), np.array([0.01, -0.02], np.float32)]
    pt = ndarrays_to_bytes(update)
    rnd = 1
    frame = c_sess.seal(pt, rnd)
    client(f"model update: {pt.__len__()} B of weights (serialised)")
    client(f"encrypted frame: {len(frame)} B = plaintext + 40 B")
    print(f"      session id  : {frame[:16].hex()}   (16 B, says which keys to use)")
    print(f"      counter     : {frame[16:24].hex()}   (8 B, never repeats; blocks replays)")
    print(f"      ciphertext  : {hx(frame[24:-16], 8)}")
    print(f"      tag         : {frame[-16:].hex()}   (16 B, detects any change)")
    note(f"also authenticated (not sent): direction C2S and round number {rnd}")
    got = bytes_to_ndarrays(s_sess.open(frame, rnd))
    shown = [np.round(a.astype(np.float64), 3).tolist() for a in got]
    server(f"decrypted and verified: weights {shown[0]}, bias {shown[1]}")
    check("weights after decryption", all(np.array_equal(a, b) for a, b in zip(update, got)))

    # ---------------------------------------------------------------- 11
    step(11, "Attacks the session rejects")
    tampered = bytearray(c_sess.seal(pt, rnd))
    tampered[30] ^= 0x01
    try:
        s_sess.open(bytes(tampered), rnd)
        server("tampered frame ACCEPTED (this should never happen)")
    except InvalidTag:
        server("1 bit flipped in the ciphertext   -> REJECTED (tag check failed)")
    try:
        s_sess.open(frame, rnd)
        server("replayed frame ACCEPTED (this should never happen)")
    except ReplayError:
        server("the same frame sent again         -> REJECTED (counter already seen)")
    later = c_sess.seal(pt, rnd)
    try:
        s_sess.open(later, rnd + 1)
        server("frame used in the wrong round ACCEPTED (this should never happen)")
    except InvalidTag:
        server("valid frame presented in round 2  -> REJECTED (round is authenticated)")
    print("\n   Done. The real system does steps 1-8 in pqfl/keyservice.py over TCP,")
    print("   and steps 10-11 for every model update in every round.\n")


if __name__ == "__main__":
    main()
