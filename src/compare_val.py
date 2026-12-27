"""Compare all checkpoints + threshold baseline on VALIDATION only (no test data touched).

Decision rule (fixed before looking at results): pick the checkpoint with the highest val IoU on the full
val split at probability 0.5. Also reported: val subset with |lag| < 7 d (cleaner labels), and the effect of a
val-tuned probability threshold (kept separate). Writes outputs/results/val_comparison.json
"""
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import CACHE, MODELS, RESULTS, STURM_META  # noqa: E402
from evaluate import predict  # noqa: E402
from metrics import confusion, scores  # noqa: E402
from model import LiteUNet, Normalizer  # noqa: E402


def main():
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    norm = Normalizer(CACHE / 'norm.json')
    x = np.load(CACHE / 'val_x.npy')
    gt = np.load(CACHE / 'val_y.npy') > 0
    meta = pd.read_csv(CACHE / 'val_meta.csv')
    lag = {r['tile_id']: abs((dt.datetime.fromisoformat(r['floodmap_date'][:19]) -
                              dt.datetime.fromisoformat(r['sentinel_date'][:19])).total_seconds()) / 86400
           for r in csv.DictReader(open(STURM_META, encoding='utf-8'))}
    clean = meta.tile_id.map(lag).values < 7
    thr = json.loads((RESULTS / 'eval.json').read_text())['threshold_baseline']['threshold']
    xn = norm(x)
    rows = {}
    base = x[:, 1].astype(np.float32) < thr
    rows['threshold_band1'] = dict(val_iou=scores(*confusion(base, gt))['iou'],
                                   val_iou_clean=scores(*confusion(base[clean], gt[clean]))['iou'])
    for p in sorted(MODELS.glob('*.pt')):
        m = LiteUNet().to(dev)
        ck = torch.load(p, map_location=dev)
        m.load_state_dict(ck['state_dict'])
        prob = predict(m, xn, dev)
        pred = prob >= 128
        s = scores(*confusion(pred, gt))
        sweep = {int(t): scores(*confusion(prob >= t, gt))['iou'] for t in range(38, 230, 13)}
        bt = max(sweep, key=sweep.get)
        per_ev = {e: scores(*confusion(pred[g.index.values], gt[g.index.values]))['iou'] for e, g in meta.groupby('event')}
        rows[p.stem] = dict(best_epoch=ck['epoch'], val_iou=s['iou'], val_f1=s['f1'], precision=s['precision'],
                            recall=s['recall'], val_iou_clean=scores(*confusion(pred[clean], gt[clean]))['iou'],
                            tuned_prob_threshold=bt / 255, val_iou_at_tuned=sweep[bt],
                            per_event_iou=per_ev, macro_event_iou=float(np.mean(list(per_ev.values()))))
    sel = max((k for k in rows if k != 'threshold_band1'), key=lambda k: rows[k]['val_iou'])
    out = dict(rule='highest full-val IoU at p=0.5', selected=sel, clean_val_tiles=int(clean.sum()),
               val_tiles=int(len(clean)), results=rows)
    (RESULTS / 'val_comparison.json').write_text(json.dumps(out, indent=2))
    df = pd.DataFrame({k: {kk: v for kk, v in r.items() if kk != 'per_event_iou'} for k, r in rows.items()}).T
    print(df.to_string(float_format=lambda v: f'{v:.4f}'))
    print(pd.DataFrame({k: r['per_event_iou'] for k, r in rows.items() if 'per_event_iou' in r}).round(3).to_string())
    print('selected by rule:', sel, f'(clean val tiles {clean.sum()}/{len(clean)})')


if __name__ == '__main__':
    main()
