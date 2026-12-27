"""Part 2: decide which patch, and which level of it, matters most.

For every patch we ask: "If I sent this patch more sharply, how many pixels
would change from land to water, or back?" Those pixels are what the ground
cares about. A patch of plain dry land changes nothing, so it stays blurry.
A patch with a shoreline changes a lot, so it is sent sharply.
"""
import numpy as np

from part2_priority import codec
from shared import config
from part1_find_water.detect_water import detect_water
from shared.load_data import codes_to_db


def _per_patch(x):
    return codec.block_mean(x.astype("float32"), config.PATCH) * config.PATCH ** 2


def importance(codes, layers, kind="flood"):
    """Return 'damage' (LEVELS, GRID, GRID): harm done if a patch stops there.

    kind = "flood"   : wrong water/land decisions, plus a little texture
           "texture" : ordinary image error only, knows nothing about floods
    """
    full = codes.astype("float32")
    water, threshold = detect_water(codes_to_db(codes[0]))
    damage = []
    image = layers[0]
    for level in range(codec.LEVELS):
        if level:
            image = codec.add_detail(image, layers[level])
        shown = codec.enlarge(image, config.PATCH // config.SIZES[level])
        error = _per_patch(((shown - full) ** 2).sum(0))
        if level == codec.LEVELS - 1:
            wrong = np.zeros_like(error)       # full detail: nothing is lost
        else:
            wrong = _per_patch((codes_to_db(shown[0]) < threshold) != water)
        damage.append(error if kind == "texture"
                      else wrong + config.TEXTURE_WEIGHT * error)
    return np.array(damage), water


def base_value(codes, layers, kind="flood"):
    """Harm done if a patch lost even its base and copied its neighbour."""
    full = codes.astype("float32")
    water, threshold = detect_water(codes_to_db(codes[0]))
    borrowed = codec.enlarge(np.roll(layers[0], 1, axis=-1), config.PATCH)
    error = _per_patch(((borrowed - full) ** 2).sum(0))
    wrong = _per_patch((codes_to_db(borrowed[0]) < threshold) != water)
    return float((error if kind == "texture"
                  else wrong + config.TEXTURE_WEIGHT * error).sum())


def unit_values(damage):
    """How much each (level, patch) reduces the damage on average."""
    d = np.minimum.accumulate(damage.reshape(codec.LEVELS, -1), axis=0)
    return np.concatenate([np.zeros((1, d.shape[1])), d[:-1] - d[1:]])


def sending_order(damage, unit_bits):
    """List (patch, level) units, best value per bit first.

    Returns arrays: patch index, level, value of each unit.
    """
    n = damage.shape[1] * damage.shape[2]
    bits = unit_bits.reshape(codec.LEVELS, n)
    d = np.minimum.accumulate(damage.reshape(codec.LEVELS, n), axis=0)
    value = np.zeros((codec.LEVELS, n))
    rate = np.zeros((codec.LEVELS, n))
    for p in range(n):
        level = 0
        while level < codec.LEVELS - 1:
            # Look ahead: sometimes two levels together are worth it.
            ahead = np.arange(level + 1, codec.LEVELS)
            cost = np.cumsum(bits[ahead, p])
            slope = (d[level, p] - d[ahead, p]) / cost
            stop = ahead[int(np.argmax(slope))]
            for k in range(level + 1, stop + 1):
                rate[k, p] = slope.max()
                value[k, p] = slope.max() * bits[k, p]
            level = stop
    levels, patches = np.meshgrid(np.arange(1, codec.LEVELS), np.arange(n),
                                  indexing="ij")
    levels, patches = levels.ravel(), patches.ravel()
    r = rate[levels, patches]
    order = np.lexsort((levels, -r))
    return patches[order], levels[order], value[levels, patches][order]
