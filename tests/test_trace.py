"""The recorder must not change the protocol, and its counts must add up."""
import numpy as np
import pytest

from demo import trace
from part2_priority import codec
from part3_protocol import channel, protocol
from shared import config
from shared.load_data import to_codes
from shared.make_practice_image import build

CODES = to_codes(*build()[:2])
CASES = [(m, s) for m in protocol.METHODS for s in (None, 0.0, 8.0, 16.0)]


@pytest.mark.parametrize("method,snr", CASES)
def test_recording_changes_nothing(method, snr):
    plain = protocol.send(CODES, method, 10923, snr, np.random.default_rng(5))
    recorded, _ = trace.send_recorded(CODES, method, 10923, snr, 5)
    assert np.array_equal(plain.image, recorded.image)
    assert np.array_equal(plain.level_map, recorded.level_map)
    assert plain.packets == recorded.packets and plain.symbols == recorded.symbols


@pytest.mark.parametrize("method,snr", CASES)
def test_counts_add_up(method, snr):
    r, t = trace.send_recorded(CODES, method, 10923, snr, 5)
    b, rows = t["bits"], t["packets"]
    assert len(rows) == b["packets"] == sum(p[2] for p in r.packets)
    assert sum(not p["arrived"] for p in rows) == sum(p[3] for p in r.packets)
    assert b["useful_total"] + b["unused_payload"] + b["header"] == b["ldpc_in"]
    assert b["ldpc_out"] == 2 * b["ldpc_in"] and b["unused_payload"] >= 0
    symbols = sum(channel.symbols_per_packet(p["mode"]) for p in rows)
    assert symbols == b["symbols"] == r.symbols <= b["budget"]


def test_recorded_layers_rebuild_the_same_image():
    r, t = trace.send_recorded(CODES, "priority", 10923, 4.0, 2)
    assert np.array_equal(codec.decode(t["layers"], t["received"])[0], r.image)


def test_loss_chance_matches_the_stored_table():
    _, t = trace.send_recorded(CODES, "priority_16qam", 10923, 8.0, 2)
    for p in t["packets"]:
        power = 10 ** (p["fading_db"][0] / 10)
        again = channel.loss_given_power(p["mode"], 8.0, np.array([power]))[0]
        assert p["loss_chance"] == pytest.approx(again, abs=0.02)


def test_everything_is_put_back():
    before = channel.packets_arrive, codec.decode, protocol.map_bits
    trace.send_recorded(CODES, "priority", 10923, 8.0, 1)
    assert before == (channel.packets_arrive, codec.decode, protocol.map_bits)
    assert config.RICIAN_K == 0.1
