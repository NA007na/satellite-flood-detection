"""Checks that run without the dataset."""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from model import LiteUNet, Normalizer, count_params  # noqa: E402
from semantic import decode_tile, encode_tile  # noqa: E402


def sample_prob():
    """A round lake with a ragged edge."""
    rows, cols = np.mgrid[:128, :128]
    noise = np.random.default_rng(0).normal(0, 4, (128, 128))
    return (np.hypot(rows - 60, cols - 70) + noise < 35).astype(np.float32) * 0.9


def test_trained_model_loads_and_predicts():
    checkpoint = torch.load(ROOT / "outputs/models/liteunet_lag7.pt", map_location="cpu", weights_only=True)
    model = LiteUNet()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    normalise = Normalizer(ROOT / "outputs/cache/norm.json")
    x = torch.from_numpy(normalise(np.zeros((2, 2, 128, 128))))
    with torch.no_grad():
        logits = model(x)
    assert count_params(model) == 482_593
    assert logits.shape == (2, 1, 128, 128)
    assert torch.isfinite(logits).all()


def test_all_layers_rebuild_the_exact_mask():
    prob = sample_prob()
    tile = encode_tile(prob)
    mask, _, level = decode_tile(tile["L0"], tile["L1"], tile["L2"])
    assert level == "L2"
    assert np.array_equal(mask, prob >= 0.5)


def test_coarse_layers_are_small_and_close():
    prob = sample_prob()
    tile = encode_tile(prob)
    assert (len(tile["L0"]), len(tile["L1"])) == (8, 32)
    mask, info, _ = decode_tile(tile["L0"], tile["L1"])
    truth = prob >= 0.5
    assert (mask & truth).sum() / (mask | truth).sum() > 0.8
    assert abs(info["flood_frac"] - truth.mean()) < 0.01


def test_split_has_no_shared_events():
    split = json.loads((ROOT / "configs/split_v2.json").read_text())
    train, val, test = (set(split[k]) for k in ("train", "val", "test"))
    assert not (train & val or train & test or val & test)
