"""Read radar images and their true water maps from disk."""
import numpy as np
import rasterio

from shared import config


def find_pairs(folder):
    """Return [(name, radar_path, label_path), ...] for every complete pair."""
    pairs = []
    for radar in sorted((folder / "S1Hand").glob("*_S1Hand.tif")):
        name = radar.name.removesuffix("_S1Hand.tif")
        label = folder / "LabelHand" / f"{name}_LabelHand.tif"
        if label.exists():
            pairs.append((name, radar, label))
        else:
            print(f"Skipping {name}: its label file is missing")
    return pairs


def read_label(label_path):
    with rasterio.open(label_path) as f:
        return f.read(1).astype("int16")


def load_pair(radar_path, label_path):
    """Return (vv, vh, label).

    vv, vh : radar brightness in decibels (dB). Missing pixels are NaN.
    label  : 1 = water, 0 = not water, -1 = nobody labelled this pixel.
    """
    with rasterio.open(radar_path) as f:
        vv, vh = f.read(1).astype("float32"), f.read(2).astype("float32")
    label = read_label(label_path)
    if vv.shape != label.shape:
        raise ValueError(f"Image {vv.shape} and label {label.shape} sizes differ")
    vv[~np.isfinite(vv)] = np.nan
    vh[~np.isfinite(vh)] = np.nan
    return vv, vh, label


def to_codes(vv, vh):
    """Turn dB values into 8-bit numbers (0-255), shape (2, H, W).

    Missing pixels get the image's middle value, so they look like
    neither water nor anything special.
    """
    out = np.zeros((2, *vv.shape), "uint8")
    for i, band in enumerate((vv, vh)):
        ok = np.isfinite(band) & (band != 0)
        middle = np.median(band[ok]) if ok.any() else -12.0
        filled = np.where(ok, band, middle)
        scaled = (filled - config.DB_LOW[i]) / config.DB_RANGE * 255
        out[i] = np.rint(np.clip(scaled, 0, 255))
    return out


def codes_to_db(codes, band=0):
    return codes.astype("float32") / 255 * config.DB_RANGE + config.DB_LOW[band]
