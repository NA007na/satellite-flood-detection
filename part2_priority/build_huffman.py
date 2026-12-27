"""Count the detail numbers on the TRAINING images and build code tables.

Already done: the result is model/huffman.json. Kept to show how.
"""
import heapq
import json

import numpy as np

from part2_priority import codec
from shared import config


def code_lengths(counts):
    """Standard Huffman: rare numbers get long codes."""
    heap = [(float(c) + 1e-3, i, (i,)) for i, c in enumerate(counts)]
    heapq.heapify(heap)
    length, tie = np.zeros(len(counts), int), len(counts)
    while len(heap) > 1:
        a, b = heapq.heappop(heap), heapq.heappop(heap)
        length[list(a[2] + b[2])] += 1
        heapq.heappush(heap, (a[0] + b[0], tie, a[2] + b[2]))
        tie += 1
    return length


def build(images):
    g, n = config.GRID, 2 ** config.DETAIL_BITS
    hist = [[] for _ in config.SIZES]
    for codes in images:
        layers = codec.encode(codes)
        for level in range(1, codec.LEVELS):
            s = config.SIZES[level - 1]
            x = layers[level].astype(int) + n // 2
            x = x.reshape(6, g, s, g, s).transpose(1, 3, 0, 2, 4).reshape(g * g, -1)
            hist[level].append(np.stack([(x == v).sum(1) for v in range(n)], 1))
    tables = [np.zeros((4, n), int).tolist()]
    for level in range(1, codec.LEVELS):
        h = np.concatenate(hist[level]).astype(float)
        spread = (h * np.abs(np.arange(n) - n // 2)).sum(1)
        group = np.digitize(spread, np.quantile(spread, [.25, .5, .75]))
        for _ in range(12):            # regroup patches by their best table
            t = np.stack([code_lengths(h[group == k].sum(0)) for k in range(4)])
            group = (h @ t.T).argmin(1)
        if level == 1:                 # tiny level: one table for everybody
            t[:] = code_lengths(h.sum(0))
        tables.append(t.tolist())
    return tables


if __name__ == "__main__":
    from shared.load_data import find_pairs, load_pair, to_codes
    pairs = find_pairs(config.REAL_DIR / "train")
    images = (to_codes(*load_pair(r, l)[:2]) for _, r, l in pairs)
    (config.MODEL_DIR / "huffman.json").write_text(json.dumps(build(images)))
