"""Run with: python -m pytest -q"""
import numpy as np
import pytest

from part3_protocol import channel
from part2_priority import codec
from shared import config
from part4_compare import jpeg_baseline
from part3_protocol import protocol
from shared.load_data import to_codes
from shared.make_practice_image import build
from part2_priority.priority import importance

VV, VH, LABEL = build()
CODES = to_codes(VV, VH)
BUDGET = 10923


def test_full_detail_rebuilds_the_image():
    layers = codec.encode(CODES)
    image, levels = codec.decode(layers, np.ones((codec.LEVELS, 16, 16), bool))
    assert np.abs(image - CODES).mean() < 8 and (levels == 5).all()


def test_more_levels_give_less_error():
    layers = codec.encode(CODES)
    errors = []
    for n in range(1, codec.LEVELS + 1):
        got = np.zeros((codec.LEVELS, 16, 16), bool)
        got[:n] = True
        errors.append(((codec.decode(layers, got)[0] - CODES) ** 2).mean())
    assert errors == sorted(errors, reverse=True)


def test_huffman_tables_are_valid_codes():
    for level in codec.code_tables()[1:]:
        assert np.allclose((2.0 ** -level).sum(-1), 1)


@pytest.mark.parametrize("method", protocol.METHODS)
@pytest.mark.parametrize("snr", [None, 0, 10])
def test_no_method_exceeds_the_budget(method, snr):
    r = protocol.send(CODES, method, BUDGET, snr, np.random.default_rng(1))
    assert r.symbols <= BUDGET
    assert r.symbols == sum(n * channel.symbols_per_packet(m)
                            for _, m, n, _ in r.packets)
    assert (r.level_map <= r.sent_map).all()


def test_perfect_link_loses_nothing():
    r = protocol.send(CODES, "priority", BUDGET)
    assert sum(p[3] for p in r.packets) == 0
    assert (r.level_map == r.sent_map).all()


def test_same_seed_gives_same_result():
    a, b = (protocol.send(CODES, "priority", BUDGET, 8, np.random.default_rng(3))
            for _ in range(2))
    assert np.array_equal(a.image, b.image)


def test_shoreline_patches_outrank_plain_land():
    damage, _ = importance(CODES, codec.encode(CODES))
    water = codec.block_mean((LABEL == 1).astype(float), 32)
    mixed = (water > 0.2) & (water < 0.8)
    assert damage[0][mixed].mean() > 3 * damage[0][water == 0].mean()


def test_sturdier_modes_lose_less_and_cost_more():
    loss = [channel.average_loss(m, 8.0, 0.1) for m in channel.MODES]
    cost = [channel.symbols_per_packet(m) for m in channel.MODES]
    assert loss == sorted(loss, reverse=True) and cost == sorted(cost)


def test_fading_has_average_power_one():
    power = channel.fading_power(200000, np.random.default_rng(0), 0.1)
    assert power.mean() == pytest.approx(1, abs=0.02)


def test_protection_is_stronger_on_a_weak_link():
    def sturdy_share(snr):
        r = protocol.send(CODES, "priority", 43691, snr, np.random.default_rng(0))
        n = {m: sum(p[2] for p in r.packets if p[1] == m) for m in channel.MODES}
        return 1 - n["16-QAM"] / sum(n.values())
    assert sturdy_share(6) > sturdy_share(20)


def test_jpeg_fits_its_budget():
    bits = jpeg_baseline.payload_bits(BUDGET)
    assert jpeg_baseline.compress(CODES, bits)[1] <= bits


def test_too_small_budget_is_refused():
    with pytest.raises(ValueError):
        protocol.send(CODES, "priority", 500)
