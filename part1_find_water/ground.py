"""The ground station: turns whatever image arrived into a water map.

Uses a small U-Net (model/ground_unet.onnx) trained from zero on the 252
Sen1Floods11 training images, at mixed sharpness, so it can read images that
are sharp in some patches and blurry in others. Every method in the
comparison uses this same model.
"""
import functools

import numpy as np

from part2_priority import codec
from shared import config


@functools.lru_cache
def _session():
    import onnxruntime as ort
    options = ort.SessionOptions()
    options.log_severity_level = 3
    return ort.InferenceSession(str(config.MODEL_DIR / "ground_unet.onnx"),
                                options, providers=["CPUExecutionProvider"])


def water_map(image, level_map):
    """Return True where the ground sees water."""
    sharpness = codec.enlarge(level_map, config.PATCH)[None] / (codec.LEVELS - 1) - 0.5
    x = np.concatenate([(image - 128) / 50, sharpness]).astype("float32")[None]
    return _session().run(None, {"image": x})[0][0, 0] > 0
