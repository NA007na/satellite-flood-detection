"""The quick water detector that would run on the satellite.

Idea: calm water reflects the radar beam away from the satellite, so it
looks DARK. We smooth the image, find a brightness cut-off automatically,
and call everything darker than the cut-off water. No AI is involved.
"""
import numpy as np
from scipy.ndimage import uniform_filter

from shared import config


def smooth_db(image_db, size=config.SMOOTH_SIZE):
    """Average each pixel with its neighbours, ignoring missing pixels.

    Decibels are logarithms, so we convert to real power, average, and
    convert back.
    """
    valid = np.isfinite(image_db)
    power = np.where(valid, 10 ** (np.where(valid, image_db, 0.0) / 10), 0.0)
    total = uniform_filter(power.astype("float64"), size)
    weight = uniform_filter(valid.astype("float64"), size)
    result = np.full(image_db.shape, np.nan)
    result[valid] = 10 * np.log10(np.maximum(total[valid] / weight[valid], 1e-10))
    return result


def otsu_threshold(values, bins=256):
    """Find the cut-off that best separates values into two groups (Otsu)."""
    counts, edges = np.histogram(values, bins=bins)
    centres = (edges[:-1] + edges[1:]) / 2
    n_dark = np.cumsum(counts)
    n_bright = n_dark[-1] - n_dark
    sum_dark = np.cumsum(counts * centres)
    ok = (n_dark > 0) & (n_bright > 0)
    if not ok.any():               # every value is identical
        return float(centres[0])
    separation = np.zeros(bins)
    mean_dark = sum_dark[ok] / n_dark[ok]
    mean_bright = (sum_dark[-1] - sum_dark[ok]) / n_bright[ok]
    separation[ok] = n_dark[ok] * n_bright[ok] * (mean_dark - mean_bright) ** 2
    return float(edges[np.argmax(separation) + 1])


def detect_water(vv):
    """Return (water_map, threshold_db). water_map is True where water is likely."""
    smoothed = smooth_db(vv)
    valid = np.isfinite(smoothed)
    if not valid.any():
        raise ValueError("This image has no usable pixels")
    # Otsu always splits an image in two, even if it contains no water.
    # Keeping the cut-off in a sensible range limits that mistake.
    threshold = float(np.clip(otsu_threshold(smoothed[valid]),
                              config.THRESHOLD_MIN_DB, config.THRESHOLD_MAX_DB))
    return valid & (np.nan_to_num(smoothed, nan=np.inf) < threshold), threshold
