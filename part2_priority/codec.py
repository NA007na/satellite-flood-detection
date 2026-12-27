"""Send any patch at any sharpness, from one grey square up to full detail.

Level 0 holds only the patch's average brightness. Each further level adds
only the DETAIL needed to double the sharpness, so nothing is sent twice.
"""
import functools
import json

import numpy as np

from shared import config

LEVELS = len(config.SIZES)


@functools.lru_cache
def code_tables():
    """Huffman code lengths, shape (LEVELS, 4 tables, 16 possible numbers).

    Common numbers (near zero) get short codes. They were counted on the
    training images. Each patch level uses whichever of 4 tables is shortest.
    """
    return np.array(json.loads((config.MODEL_DIR / "huffman.json").read_text()))


def unit_bits(layers):
    """Bits needed for every level of every patch: array (LEVELS, GRID, GRID)."""
    g, s0 = config.GRID, config.SIZES[0]
    bits = np.full((LEVELS, g, g), 2 * s0 ** 2 * config.BASE_BITS)
    tables, offset = code_tables(), 2 ** (config.DETAIL_BITS - 1)
    for level in range(1, LEVELS):
        s = config.SIZES[level - 1]
        numbers = layers[level].astype(int) + offset
        blocks = numbers.reshape(6, g, s, g, s).transpose(1, 3, 0, 2, 4)
        lengths = tables[level][:, blocks.reshape(g, g, -1)].sum(-1)
        # 2 bits name the table; tiny levels always use table 0 instead
        bits[level] = lengths[0] if s == 1 else lengths.min(0) + 2
    return bits


def block_mean(x, k):
    h, w = x.shape[-2:]
    return x.reshape(*x.shape[:-2], h // k, k, w // k, k).mean((-3, -1))


def enlarge(x, k):
    return np.repeat(np.repeat(x, k, axis=-2), k, axis=-1)


def encode(codes):
    """Return [base, detail1, ... detail5] as rounded numbers."""
    means = [block_mean(codes.astype("float32"), config.PATCH // s)
             for s in config.SIZES]
    step = 2 ** (8 - config.BASE_BITS)
    base = np.rint(means[0] / step) * step
    layers, current = [base], base
    low, high = -2 ** (config.DETAIL_BITS - 1), 2 ** (config.DETAIL_BITS - 1) - 1
    for target in means[1:]:
        # Split what is still missing into 3 directions (Haar transform).
        d = target - enlarge(current, 2)
        a, b = d[..., 0::2, 0::2], d[..., 0::2, 1::2]
        c, e = d[..., 1::2, 0::2], d[..., 1::2, 1::2]
        detail = np.stack([(a + b - c - e), (a - b + c - e), (a - b - c + e)]) / 4
        detail = np.clip(np.rint(detail / config.DETAIL_STEP), low, high)
        layers.append(detail)
        current = add_detail(current, detail)
    return layers


def add_detail(coarse, detail):
    """Double the sharpness of an image using its detail numbers."""
    x, y, z = detail * config.DETAIL_STEP
    out = enlarge(coarse, 2)
    out[..., 0::2, 0::2] += x + y + z
    out[..., 0::2, 1::2] += x - y - z
    out[..., 1::2, 0::2] += -x + y - z
    out[..., 1::2, 1::2] += -x - y + z
    return out


def decode(layers, received):
    """Rebuild the image from whatever arrived.

    received: bool array (LEVELS, GRID, GRID), True where that level of that
    patch arrived. Returns (image, sharpness level of every patch).
    """
    base = layers[0].copy()
    got = received[0]
    if not got.all():
        base = _fill_lost(base, got)
    # Detail is only usable if every blurrier level of that patch arrived too.
    usable = np.cumprod(received, axis=0)
    image = base
    for level in range(1, LEVELS):
        keep = enlarge(usable[level], config.SIZES[level - 1])
        image = add_detail(image, layers[level] * keep)
    level_map = usable.sum(0) - 1
    return np.clip(image, 0, 255), np.maximum(level_map, 0)


def _fill_lost(base, got):
    """A patch that lost even its base copies its nearest neighbour."""
    from scipy.ndimage import distance_transform_edt
    if not got.any():
        return np.full_like(base, 160.0)
    rows, cols = distance_transform_edt(~got, return_distances=False,
                                        return_indices=True)
    s = config.SIZES[0]
    blocks = base.reshape(2, config.GRID, s, config.GRID, s)
    filled = blocks.transpose(0, 1, 3, 2, 4)[:, rows, cols]
    return filled.transpose(0, 1, 3, 2, 4).reshape(base.shape)
