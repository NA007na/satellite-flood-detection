"""Semantic encoder / decoder for flood masks (per 128x128 tile).

Layered, progressively decodable representation:
  L0  'alert'  : 8 bytes  -> flood fraction, flood bbox, mean confidence, #8x8-blocks with flood
  L1  'coarse' : 32 bytes -> 16x16 block-majority mask (each bit = 8x8 px = 80 m x 80 m)
  L2  'detail' : zlib( mixed-block bitmap (32 B) + 8 B full-res bits per mixed block )
                 -> with L1 gives a LOSSLESS copy of the on-board model mask

Decoder uses the best layers received: L0+L1+L2 exact; L0+L1 block mask;
L0 only -> no spatial mask (counts as no-flood pixels) but the alert/statistics survive.
"""
import struct
import zlib

import numpy as np

T = 128
B = 8            # block size
G = T // B       # 16 blocks per side

L0_FMT = '<BBBBBBH'  # flood% (0-200 = 0.5% steps), bbox r0,c0,r1,c1 (2-px units), mean conf, n_flood_blocks
L0_SIZE = struct.calcsize(L0_FMT)


def _blocks(mask):
    return mask.reshape(G, B, G, B).transpose(0, 2, 1, 3)  # (16,16,8,8)


def encode_tile(prob, thr=0.5):
    """prob: (128,128) float in [0,1] from the model. Returns dict of layer bytes + stats."""
    mask = prob >= thr
    frac = float(mask.mean())
    if mask.any():
        rr, cc = np.where(mask)
        bbox = (rr.min() // 2, cc.min() // 2, rr.max() // 2, cc.max() // 2)
        conf = float(prob[mask].mean())
    else:
        bbox, conf = (0, 0, 0, 0), 0.0
    blk = _blocks(mask)
    bsum = blk.sum((2, 3))
    coarse = bsum >= (B * B) / 2
    mixed = (bsum > 0) & (bsum < B * B)
    l0 = struct.pack(L0_FMT, int(round(frac * 200)), *[int(v) for v in bbox], int(round(conf * 255)),
                     int((bsum > 0).sum()))
    l1 = np.packbits(coarse.ravel()).tobytes()
    if mixed.any():
        detail = np.packbits(blk[mixed].reshape(-1, B * B), axis=1).tobytes()  # 8 B per mixed block
        l2 = zlib.compress(np.packbits(mixed.ravel()).tobytes() + detail, 9)
    else:
        l2 = b''
    return dict(L0=l0, L1=l1, L2=l2, frac=frac, n_mixed=int(mixed.sum()), mask=mask)


def decode_tile(l0=None, l1=None, l2=None):
    """Returns (mask (128,128) bool, info dict, level used)."""
    info = None
    if l0 is not None:
        f, r0, c0, r1, c1, conf, nb = struct.unpack(L0_FMT, l0)
        info = dict(flood_frac=f / 200, bbox=(r0 * 2, c0 * 2, r1 * 2 + 1, c1 * 2 + 1), conf=conf / 255, n_blocks=nb)
    if l1 is None:
        return np.zeros((T, T), bool), info, 'L0' if l0 is not None else 'none'
    coarse = np.unpackbits(np.frombuffer(l1, np.uint8))[:G * G].reshape(G, G).astype(bool)
    mask = np.repeat(np.repeat(coarse, B, 0), B, 1)
    if l2 is None:
        return mask, info, 'L1'
    if l2:
        raw = zlib.decompress(l2)
        mixed = np.unpackbits(np.frombuffer(raw[:32], np.uint8)).reshape(G, G).astype(bool)
        det = np.unpackbits(np.frombuffer(raw[32:], np.uint8)).reshape(-1, B, B).astype(bool)
        blk = _blocks(mask).copy()
        blk[mixed] = det
        mask = blk.transpose(0, 2, 1, 3).reshape(T, T)
    return mask, info, 'L2'
