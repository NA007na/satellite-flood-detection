"""Part 4: every method, same images, same radio budget, same ground model.

    python -m part4_compare.experiment            full run on the test images (slow)
    python -m part4_compare.experiment --quick    a few images, to see that it works

Writes results/*.csv. Settings were chosen on the validation images only.
"""
import argparse
import csv

import numpy as np

from part3_protocol import channel
from part2_priority import codec
from shared import config
from part1_find_water import ground
from part4_compare import jpeg_baseline
from part3_protocol import protocol
from part1_find_water.detect_water import detect_water
from shared.load_data import codes_to_db
from shared.metrics import count_pixels
from part2_priority.priority import importance

# The base paper sends 1 symbol per 96 source values. An image here has
# 512 x 512 x 2 = 524,288 values, so the same ratio gives 5461 symbols.
BUDGETS = (3641, 5461, 10923, 21845, 43691)       # 1/144 1/96 1/48 1/24 1/12
SNRS = (0, 4, 8, 12, 16)
NOISY_BUDGET = 10923
SEEDS = 2
KEYS = ("hit", "false_alarm", "miss", "correct_land")
PERFECT = ("priority", "texture", "equal", "random", "jpeg")
NOISY = ("priority", "priority_16qam", "texture", "equal",
         "equal_16qam", "random",
         "jpeg")


def send_and_score(codes, label, method, budget, snr, rng, k=None):
    if method == "jpeg":
        image = jpeg_baseline.send(codes, budget, snr, rng, k)[0]
        levels = np.full((config.GRID, config.GRID), codec.LEVELS - 1)
    else:
        r = protocol.send(codes, method, budget, snr, rng, k)
        image, levels = r.image, r.level_map
    return count_pixels(ground.water_map(image, levels), label)


def sweep(scenes, settings, path, seeds):
    """Run every (method, budget, snr, k) on every scene."""
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["split", "image", "method", "budget", "snr", "k", "seed", *KEYS])
        for method, budget, snr, k in settings:
            fixed = snr is None and method != "random"     # no luck involved
            for i, (split, name, codes, label) in enumerate(scenes):
                for seed in range(1 if fixed else seeds):
                    # same seed for every method: a fair draw
                    rng = np.random.default_rng((seed, i, int(snr or 0)))
                    c = send_and_score(codes, label, method, budget, snr, rng, k)
                    out.writerow([split, name, method, budget, snr, k, seed,
                                  *(c[key] for key in KEYS)])
            f.flush()
            print(method, budget, snr, k, flush=True)


def check_priority(scenes, path):
    """Do the patches we rank highest really hold the water and shoreline?"""
    n = config.GRID ** 2
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["split", "image", "top_percent", "shoreline_found",
                      "water_found", *(f"onboard_{k}" for k in KEYS)])
        for split, name, codes, label in scenes:
            if not (label == 1).any():
                continue
            damage, guess = importance(codes, codec.encode(codes))
            rank = np.argsort(-damage[0].ravel())
            water = label == 1
            edge = np.zeros_like(water)
            for axis in (0, 1):
                a, b = np.moveaxis(label, axis, 0)[:-1], np.moveaxis(label, axis, 0)[1:]
                flip = (a != b) & (a >= 0) & (b >= 0)
                np.moveaxis(edge, axis, 0)[:-1] |= flip
            per = [codec.block_mean(m.astype(float), config.PATCH).ravel()
                   for m in (edge, water)]
            c = count_pixels(guess, label)
            for top in (10, 25, 50):
                best = rank[:round(n * top / 100)]
                found = [p[best].sum() / p.sum() if p.sum() else "" for p in per]
                out.writerow([split, name, top, *found, *(c[k] for k in KEYS)])


def load_scenes(split, limit=None):
    from shared.load_data import find_pairs, load_pair, to_codes
    scenes = []
    for name, radar, lab in find_pairs(config.REAL_DIR / split)[:limit]:
        vv, vh, label = load_pair(radar, lab)
        label = np.where(np.isfinite(vv) & np.isfinite(vh), label, -1)
        scenes.append((split, name, to_codes(vv, vh), label))
    return scenes


def perfect_settings():
    return [(m, b, None, None) for b in BUDGETS for m in PERFECT]


def noisy_settings():
    fade = config.RICIAN_K
    return [(m, NOISY_BUDGET, s, fade) for s in SNRS for m in NOISY]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    quick = parser.parse_args().quick
    limit = 5 if quick else None
    scenes = load_scenes("test", limit) + load_scenes("bolivia", limit)
    if not scenes:
        raise SystemExit("No images found. Run python download_data.py first.")
    tag = "quick_" if quick else ""
    config.RESULTS_DIR.mkdir(exist_ok=True)
    check_priority(scenes, config.RESULTS_DIR / f"{tag}priority_check.csv")
    sweep(scenes, perfect_settings(), config.RESULTS_DIR / f"{tag}perfect_link.csv",
          1 if quick else SEEDS)
    sweep(scenes, noisy_settings(), config.RESULTS_DIR / f"{tag}noisy_link.csv",
          1 if quick else SEEDS)
