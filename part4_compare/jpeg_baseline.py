"""Ordinary compression: the whole image as JPEG 2000 within the bit budget."""
import io

import numpy as np

from shared import config


def compress(codes, bits):
    """Return (decoded image, bits really used). Both bands share the budget."""
    from PIL import Image
    # Stack the two radar bands into one tall grey picture.
    tall = np.concatenate([codes[0], codes[1]])
    ratio = tall.size * 8 / bits
    for _ in range(12):                       # shrink until it truly fits
        f = io.BytesIO()
        Image.fromarray(tall).save(f, "JPEG2000", quality_mode="rates",
                                   quality_layers=[ratio], irreversible=True,
                                   no_jp2=True)
        if f.tell() * 8 <= bits:
            break
        ratio *= 1.04
    out = np.asarray(Image.open(io.BytesIO(f.getvalue()))).astype("float32")
    return np.stack(np.split(out, 2)), f.tell() * 8


def payload_bits(budget):
    """Useful bits that fit in the budget with 16-QAM packets."""
    from part3_protocol import channel
    return budget // channel.symbols_per_packet("16-QAM") * config.PAYLOAD_BITS


def best_mode(budget, snr_db, k):
    """The modulation that should get the most of the file through.

    Judged on the logarithm of the part that arrives, because the first bits
    of a picture matter far more than the last. This gives JPEG 2000 the same
    chance to adapt to the link as our protocol has.
    """
    from part3_protocol import channel
    def score(mode):
        n = budget // channel.symbols_per_packet(mode)
        win = 1 - channel.average_loss(mode, float(snr_db), k)
        arrive = win ** np.arange(n + 1) * np.r_[np.full(n, 1 - win), 1.0]
        return (arrive * np.log1p(np.arange(n + 1))).sum()
    return max(channel.MODES, key=score)


def send(codes, budget, snr_db=None, rng=None, k=None):
    """Send the JPEG 2000 file in order. Returns (image, symbols used,
    modulation, arrived?).

    JPEG 2000 can be cut short: everything before the first lost packet is
    still usable, as a blurrier picture. We give it that benefit.
    """
    from part3_protocol import channel
    k = config.RICIAN_K if k is None else k
    mode = "16-QAM" if snr_db is None else best_mode(budget, snr_db, k)
    cost = channel.symbols_per_packet(mode)
    packets = budget // cost
    if snr_db is None:
        ok = np.ones(packets, bool)
        usable = packets
    else:
        ok = channel.packets_arrive(mode, packets, snr_db, rng, k)
        usable = packets if ok.all() else int(np.argmin(ok))
    if usable * config.PAYLOAD_BITS < 2500:        # not enough for any picture
        return np.full(codes.shape, 160.0, "float32"), packets * cost, mode, ok
    image, _ = compress(codes, usable * config.PAYLOAD_BITS)
    return image, packets * cost, mode, ok
