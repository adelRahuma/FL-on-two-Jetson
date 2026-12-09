"""LoRa transport and handshake over simulated radios (no hardware). Run: python -m pytest -q"""
import os
import threading
import time

import pytest

from pqfl.crypto import Kem
from pqfl.keyservice import ServerConfig, client_handshake_over, server_handshake_over
from pqfl.lora_transport import LoRaMessenger, TransportError
from pqfl.loralink import LoRaLink, lora_airtime_s
from pqfl.sim_radio import SimMedium

FAST = 0.05   # simulated airtime runs 20x faster than real time (reported airtime stays real)


def _pair(loss=0.0, seed=1, sf=7):
    medium = SimMedium(loss=loss, seed=seed, time_scale=FAST)
    links = []
    for _ in range(2):
        link = LoRaLink(serial_obj=medium.modem(), duty_cycle=None).open()
        link.configure(sf=sf)
        links.append(link)
    a, b = (LoRaMessenger(l, retries=12, ack_timeout=1.0) for l in links)
    return medium, a, b


def _run_in_thread(fn):
    box = {}

    def target():
        try:
            box["result"] = fn()
        except Exception as e:  # noqa: BLE001
            box["error"] = e

    t = threading.Thread(target=target, daemon=True)
    t.start()
    return t, box


@pytest.mark.parametrize("size", [1, 251, 252, 881, 3000])
def test_message_roundtrip_clean_link(size):
    _, a, b = _pair()
    data = os.urandom(size)
    t, box = _run_in_thread(lambda: b.receive_message(timeout=30))
    a.send_message(data)
    t.join(30)
    assert box.get("result") == data
    expected_frags = -(-size // 251)
    assert a.snapshot()["data_packets"] == expected_frags
    assert a.snapshot()["data_retransmissions"] == 0


def test_message_survives_30_percent_loss():
    medium, a, b = _pair(loss=0.3, seed=7)
    data = os.urandom(2000)                       # 8 fragments
    t, box = _run_in_thread(lambda: b.receive_message(timeout=60))
    a.send_message(data)
    t.join(60)
    b.linger(1.5)
    assert box.get("result") == data
    s = a.snapshot()
    assert medium.lost > 0 and (s["data_retransmissions"] > 0 or s["probes"] > 0)


def test_sender_gives_up_when_nobody_listens():
    medium = SimMedium(time_scale=FAST)
    link = LoRaLink(serial_obj=medium.modem(), duty_cycle=None).open()
    m = LoRaMessenger(link, retries=2, ack_timeout=0.3)
    with pytest.raises(TransportError):
        m.send_message(b"hello")


@pytest.mark.parametrize("mode,loss", [("hybrid", 0.0), ("classical", 0.0), ("hybrid", 0.2)])
def test_handshake_over_simulated_lora(mode, loss):
    _, cm, sm = _pair(loss=loss, seed=3)
    psk = os.urandom(32)
    kem = Kem() if mode == "hybrid" else None
    cfg = ServerConfig(mode, "aes128gcm", psk)
    t, box = _run_in_thread(lambda: server_handshake_over(
        sm.send_message, lambda: sm.receive_message(timeout=60), cfg, Kem() if mode == "hybrid" else None))
    r = client_handshake_over(cm.send_message, lambda: cm.receive_message(timeout=60),
                              "node-1", mode, "aes128gcm", psk, kem)
    cm.linger(2.0)            # answer a re-sent final message if the server missed our last ACK
    t.join(60)
    assert "error" not in box, box.get("error")
    srv = box["result"]
    assert srv.session_id == r.session.session_id
    assert (srv.send_key, srv.recv_key) == (r.session.recv_key, r.session.send_key)
    # payload bytes (no TCP length prefixes): ClientHello + client tag up, ServerHello + server tag down
    # ClientHello = 3 + (2 + id) + (2 + 32) + (2 + kem pk) + (2 + 32); ServerHello = 18 + 34 + (2 + ct) + 34
    up_extra, down_extra = (800, 768) if mode == "hybrid" else (0, 0)
    assert r.bytes_sent == 3 + (2 + len("node-1")) + 34 + (2 + up_extra) + 34 + 32
    assert r.bytes_recv == 18 + 34 + (2 + down_extra) + 34 + 32


def test_hourly_policy_allows_bursts_then_waits():
    link = LoRaLink(serial_obj=SimMedium().modem(), duty_cycle=0.01, duty_policy="hourly").open()
    link.configure(sf=12)
    now = time.perf_counter()
    big = lora_airtime_s(255, 12)                  # 9.02 s each
    link.tx_history.extend([(now - 100, big), (now - 50, big)])                    # 18 s used
    assert link.duty_wait_needed(255) == 0.0       # 18 + 9 = 27 s <= 36 s budget: send now
    link.tx_history.extend([(now - 10, big), (now - 5, big)])                      # 36.08 s used
    wait = link.duty_wait_needed(255)
    # needs 45.1 s in the window; dropping the two oldest (at -100 and -50) frees enough,
    # so the wait ends when the one at -50 leaves the 1-hour window: 3600 - 50 = 3550 s
    assert 3549 < wait < 3551


def test_per_packet_policy_waits_99x():
    link = LoRaLink(serial_obj=SimMedium().modem(), duty_cycle=0.01).open()
    link.next_tx_allowed = time.perf_counter() + 5
    assert 4.9 < link.duty_wait_needed() <= 5.0
