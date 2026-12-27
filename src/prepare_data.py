"""Stage 1: read STURM-Flood Sentinel-1 tiles once and cache them as .npy per split.

Dataset files are only read, never modified. Outputs (outputs/cache):
  {split}_x.npy   float16 (N, 2, 128, 128)  raw rescaled SAR values (no dB conversion)
  {split}_y.npy   uint8   (N, 128, 128)     original STURM codes 0-5
  {split}_meta.csv  tile_id, event, aoi, country, event_type, epsg, x0, y0
  norm.json       per-band clip bounds (train 0.5/99.5 pct) + mean/std after clipping
"""
import csv
import json
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
from config import CACHE, SPLIT_FILE, STURM_META, STURM_S1  # noqa: E402
from tiffio import read_tiff  # noqa: E402


def main():
    split = json.loads(SPLIT_FILE.read_text())
    ev2split = {e: k for k in ('train', 'val', 'test') for e in split[k]}
    rows = list(csv.DictReader(open(STURM_META, encoding='utf-8')))
    by = {'train': [], 'val': [], 'test': []}
    for r in rows:
        by[ev2split[r['ems_code']]].append(r)
    t0 = time.time()
    for k, rs in by.items():
        n = len(rs)
        X = np.zeros((n, 2, 128, 128), np.float16)
        Y = np.zeros((n, 128, 128), np.uint8)
        meta = []
        for i, r in enumerate(rs):
            x, tags = read_tiff(STURM_S1 / 'S1' / r['tile_id'])
            y, _ = read_tiff(STURM_S1 / 'Floodmaps' / r['tile_id'])
            X[i] = x
            Y[i] = y[0]
            tp = tags[33922]
            meta.append(dict(tile_id=r['tile_id'], event=r['ems_code'], aoi=r['aoi_code'], country=r['country'],
                             event_type=r['event_type'], epsg=r['epsg_code'], x0=tp[3], y0=tp[4],
                             sentinel_date=r['sentinel_date']))
        np.save(CACHE / f'{k}_x.npy', X)
        np.save(CACHE / f'{k}_y.npy', Y)
        with open(CACHE / f'{k}_meta.csv', 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, fieldnames=list(meta[0]))
            w.writeheader()
            w.writerows(meta)
        print(f'{k}: {n} tiles, water share {(Y > 0).mean():.3f}, {time.time() - t0:.0f}s', flush=True)

    X = np.load(CACHE / 'train_x.npy', mmap_mode='r')
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(X), size=min(4000, len(X)), replace=False))
    s = X[idx].astype(np.float32)
    norm = {'lo': [], 'hi': [], 'mean': [], 'std': []}
    for b in range(2):
        v = s[:, b].ravel()
        lo, hi = np.percentile(v, [0.5, 99.5])
        c = np.clip(v, lo, hi)
        norm['lo'].append(float(lo))
        norm['hi'].append(float(hi))
        norm['mean'].append(float(c.mean()))
        norm['std'].append(float(c.std()))
    (CACHE / 'norm.json').write_text(json.dumps(norm, indent=2))
    print('norm', norm)


if __name__ == '__main__':
    main()
