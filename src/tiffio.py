"""Minimal read-only GeoTIFF reader (numpy only).

Supports the layouts found in STURM-Flood (uncompressed strips) and
Sen1Floods11 (deflate tiles). Returns (bands, H, W) arrays and the raw tag dict.
Geo info: tag 33922 (tiepoint: x0 = t[3], y0 = t[4]), tag 33550 (pixel scale).
"""
import struct
import zlib

import numpy as np

_TYPES = {1: ('B', 1), 2: ('s', 1), 3: ('H', 2), 4: ('I', 4), 5: ('II', 8), 6: ('b', 1),
          7: ('B', 1), 8: ('h', 2), 9: ('i', 4), 10: ('ii', 8), 11: ('f', 4), 12: ('d', 8), 16: ('Q', 8)}


def _tags(data):
    bo = '<' if data[:2] == b'II' else '>'
    if struct.unpack(bo + 'H', data[2:4])[0] != 42:
        raise ValueError('BigTIFF / unknown TIFF variant')
    off = struct.unpack(bo + 'I', data[4:8])[0]
    n = struct.unpack(bo + 'H', data[off:off + 2])[0]
    tags = {}
    for i in range(n):
        e = data[off + 2 + 12 * i: off + 14 + 12 * i]
        tag, typ, cnt = struct.unpack(bo + 'HHI', e[:8])
        fmt, sz = _TYPES.get(typ, ('B', 1))
        total = sz * cnt
        raw = e[8:8 + total] if total <= 4 else data[struct.unpack(bo + 'I', e[8:12])[0]:][:total]
        if typ == 2:
            tags[tag] = raw.rstrip(b'\0').decode('latin1')
        elif typ in (5, 10):
            tags[tag] = struct.unpack(bo + fmt[0] * (2 * cnt), raw)
        else:
            tags[tag] = struct.unpack(bo + fmt * cnt, raw)
    return bo, tags


def read_tiff(path):
    with open(path, 'rb') as f:
        data = f.read()
    bo, t = _tags(data)
    W, H = t[256][0], t[257][0]
    bps = t[258][0]
    spp = t.get(277, (1,))[0]
    comp = t.get(259, (1,))[0]
    sf = t.get(339, (1,))[0]
    planar = t.get(284, (1,))[0]
    pred = t.get(317, (1,))[0]
    dt = np.dtype(f"{bo}{ {1: 'u', 2: 'i', 3: 'f'}[sf] }{bps // 8}".replace(' ', ''))

    def dec(b):
        if comp == 1:
            return b
        if comp in (8, 32946):
            return zlib.decompress(b)
        raise ValueError(f'unsupported compression {comp}')

    if 322 in t:  # tiled
        tw, th = t[322][0], t[323][0]
        offs, cnts = t[324], t[325]
        nx, ny = -(-W // tw), -(-H // th)
        planes, bands = (spp, 1) if planar == 2 else (1, spp)
        out = np.zeros((spp, ny * th, nx * tw), dt)
        k = 0
        for p in range(planes):
            for y in range(ny):
                for x in range(nx):
                    a = np.frombuffer(dec(data[offs[k]:offs[k] + cnts[k]]), dt).reshape(th, tw, bands)
                    if pred == 2:
                        a = np.cumsum(a, axis=1, dtype=dt)
                    sl = (slice(y * th, (y + 1) * th), slice(x * tw, (x + 1) * tw))
                    if planar == 2:
                        out[p][sl] = a[..., 0]
                    else:
                        out[:, sl[0], sl[1]] = a.transpose(2, 0, 1)
                    k += 1
        return out[:, :H, :W], t
    offs, cnts = t[273], t[279]
    if planar == 2:
        per = len(offs) // spp
        out = []
        for p in range(spp):
            b = b''.join(dec(data[offs[p * per + i]:offs[p * per + i] + cnts[p * per + i]]) for i in range(per))
            out.append(np.frombuffer(b, dt)[:H * W].reshape(H, W))
        return np.stack(out), t
    b = b''.join(dec(data[o:o + c]) for o, c in zip(offs, cnts))
    a = np.frombuffer(b, dt)[:H * W * spp].reshape(H, W, spp)
    return a.transpose(2, 0, 1), t
