"""Does label/SAR disagreement (GT water on SAR-bright pixels) track the image-to-floodmap time gap?
TRAIN + VAL only. Writes outputs/results/diagnosis_lag.json
"""
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import CACHE, RESULTS, STURM_META  # noqa: E402


def lag_days(r):
    a = dt.datetime.fromisoformat(r['floodmap_date'][:19])
    b = dt.datetime.fromisoformat(r['sentinel_date'][:19])
    return (a - b).total_seconds() / 86400


def spearman(a, b):
    ra, rb = pd.Series(a).rank(), pd.Series(b).rank()
    return float(np.corrcoef(ra, rb)[0, 1])


def main():
    lag = {r['tile_id']: lag_days(r) for r in csv.DictReader(open(STURM_META, encoding='utf-8'))}
    thr = json.loads((RESULTS / 'eval.json').read_text())['threshold_baseline']['threshold']
    out = {'threshold': thr}
    for split in ('train', 'val'):
        x1 = np.load(CACHE / f'{split}_x.npy', mmap_mode='r')[:, 1].astype(np.float32)
        gt = np.load(CACHE / f'{split}_y.npy') > 0
        meta = pd.read_csv(CACHE / f'{split}_meta.csv')
        meta['lag'] = meta.tile_id.map(lag)
        meta['abs_lag'] = meta.lag.abs()
        water = gt.sum((1, 2))
        bright = (gt & (x1 >= thr)).sum((1, 2))
        meta['water_px'], meta['bright_water_px'] = water, bright
        # tile-level: bright-water share by lag bin
        bins = [0, 1, 3, 7, 30]
        meta['lag_bin'] = pd.cut(meta.abs_lag, bins, right=False)
        tb = meta.groupby('lag_bin', observed=True).agg(tiles=('tile_id', 'size'), water_px=('water_px', 'sum'),
                                                        bright_px=('bright_water_px', 'sum'))
        tb['bright_share'] = tb.bright_px / tb.water_px
        # event-level correlation
        ev = meta.groupby('event').agg(tiles=('tile_id', 'size'), lag=('abs_lag', 'median'),
                                       water_px=('water_px', 'sum'), bright_px=('bright_water_px', 'sum'))
        ev['bright_share'] = ev.bright_px / ev.water_px
        big = ev[ev.water_px > 0]
        keep = meta.abs_lag <= 3
        out[split] = dict(
            by_lag_bin={str(k): dict(tiles=int(v.tiles), bright_share=float(v.bright_share)) for k, v in tb.iterrows()},
            event_spearman_lag_vs_bright_share=spearman(big.lag, big.bright_share),
            events=big.sort_values('tiles', ascending=False).round(3).reset_index().to_dict('records'),
            tiles_abs_lag_le_3=int(keep.sum()), tiles_total=int(len(meta)),
            bright_share_if_lag_le_3=float(bright[keep.values].sum() / water[keep.values].sum()),
            water_share_if_lag_le_3=float(water[keep.values].sum() / (keep.sum() * 128 * 128)))
        print(f'== {split}')
        print(tb.round(3).to_string())
        print(f"   event-level Spearman(|lag|, bright share) = {out[split]['event_spearman_lag_vs_bright_share']:.3f}"
              f" over {len(big)} events")
        print(f"   |lag|<=3 d: {keep.sum()}/{len(meta)} tiles, bright share {out[split]['bright_share_if_lag_le_3']:.3f},"
              f" water share {out[split]['water_share_if_lag_le_3']:.3f}")
        print(big.sort_values('tiles', ascending=False).head(10).round(3).to_string())
    (RESULTS / 'diagnosis_lag.json').write_text(json.dumps(out, indent=2, default=str))


if __name__ == '__main__':
    main()
