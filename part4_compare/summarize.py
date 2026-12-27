"""Turn results/*.csv into tables with 95% ranges. Run after experiment.py.

IoU is pooled: all pixels of all images together. The range comes from
redrawing the set of images 2000 times (bootstrap), because the images,
not the pixels, are the independent samples.
"""
import csv
import json
from collections import defaultdict

import numpy as np

from shared import config


def read(name):
    table = defaultdict(lambda: defaultdict(list))
    with open(config.RESULTS_DIR / name) as f:
        for r in csv.DictReader(f):
            key = r["split"], r["method"], int(r["budget"]), r["snr"]
            table[key][r["image"]].append(
                [int(r[k]) for k in ("hit", "false_alarm", "miss", "correct_land")])
    # average over repeats: one row of counts per image
    return {k: (sorted(v), np.array([np.mean(v[i], 0) for i in sorted(v)]))
            for k, v in table.items()}


def pooled(counts):
    c = counts.sum(-2)
    return c[..., 0] / c[..., :3].sum(-1)


def ranges(data, key, against=None, draws=2000):
    """IoU with its range, and the gain over another method on the same draws."""
    _, counts = data[key]
    pick = np.random.default_rng(0).integers(0, len(counts), (draws, len(counts)))
    spread = pooled(counts[pick])
    c = counts.sum(0)
    out = {"iou": float(pooled(counts)), "range": np.percentile(spread, [2.5, 97.5]).tolist(),
           "accuracy": float((c[0] + c[3]) / c.sum())}
    if against:
        other = data[against][1]
        gain = spread - pooled(other[pick])
        out["gain"] = float(pooled(counts) - pooled(other))
        out["gain_range"] = np.percentile(gain, [2.5, 97.5]).tolist()
    return out


def main():
    summary = []
    for name in ("perfect_link.csv", "noisy_link.csv"):
        data = read(name)
        for key in data:
            split, method, budget, snr = key
            rival = "equal" if name.startswith("perfect") else "equal_16qam"
            row = ranges(data, key, (split, rival, budget, snr))
            summary.append({"link": name.split("_")[0], "split": split, "method": method,
                            "budget": budget, "snr": snr, **row})
    (config.RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=1))
    for r in summary:
        print(f"{r['link']:8}{r['split']:8}{r['method']:16}{r['budget']:>6}{r['snr']:>6}"
              f"  IoU {r['iou']:.3f} [{r['range'][0]:.3f}, {r['range'][1]:.3f}]"
              f"  gain {r['gain']:+.3f} [{r['gain_range'][0]:+.3f}, {r['gain_range'][1]:+.3f}]"
              f"  accuracy {r['accuracy']:.3f}")


if __name__ == "__main__":
    main()
