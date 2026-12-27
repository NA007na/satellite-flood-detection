"""Stage 2b: evaluate LiteUNet + threshold baseline on the held-out TEST events.

Writes outputs/cache/test_prob.npy (uint8, prob*255), outputs/results/eval.json,
outputs/results/per_event.csv
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import CACHE, MODELS, RESULTS  # noqa: E402
from metrics import confusion, scores  # noqa: E402
from model import LiteUNet, Normalizer, count_params  # noqa: E402


@torch.no_grad()
def predict(model, x, dev, bs=256):
    model.eval()
    out = np.zeros((len(x), 128, 128), np.uint8)
    for i in range(0, len(x), bs):
        xb = torch.from_numpy(x[i:i + bs]).to(dev)
        with torch.autocast('cuda', enabled=dev.type == 'cuda'):
            p = torch.sigmoid(model(xb)[:, 0].float())
        out[i:i + bs] = (p * 255).round().byte().cpu().numpy()
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--name', default='auto', help="checkpoint name, or 'auto' = highest VAL IoU")
    a = ap.parse_args()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    norm = Normalizer(CACHE / 'norm.json')
    cands = {p.stem: torch.load(p, map_location=dev) for p in MODELS.glob('*.pt')}
    name = max(cands, key=lambda k: cands[k]['val']['iou']) if a.name == 'auto' else a.name
    ck = cands[name]
    model = LiteUNet().to(dev)
    model.load_state_dict(ck['state_dict'])
    res = {'model': {'name': name, 'params': count_params(model), 'best_epoch': ck['epoch'], 'val_at_best': ck['val'],
                     'candidates_val_iou': {k: v['val']['iou'] for k, v in cands.items()},
                     'selection': 'highest validation IoU (test never used for selection)'}}

    # --- threshold baseline: band1 (darker band) < t, t tuned on VAL
    xv = np.load(CACHE / 'val_x.npy', mmap_mode='r')
    yv = np.load(CACHE / 'val_y.npy', mmap_mode='r') > 0
    sub = slice(0, None, 3)
    b1v, gv = xv[sub, 1].astype(np.float32), yv[sub]
    best = max(((t, scores(*confusion(b1v < t, gv))['iou']) for t in np.linspace(-0.1, 0.4, 51)), key=lambda z: z[1])
    thr = float(best[0])
    res['threshold_baseline'] = {'band': 1, 'threshold': thr, 'val_iou': best[1]}

    xt = np.load(CACHE / 'test_x.npy')
    yt_code = np.load(CACHE / 'test_y.npy')
    yt = yt_code > 0
    meta = pd.read_csv(CACHE / 'test_meta.csv')
    t0 = time.time()
    prob = predict(model, norm(xt), dev)
    dt = time.time() - t0
    np.save(CACHE / 'test_prob.npy', prob)
    pred = prob >= 128
    base = xt[:, 1].astype(np.float32) < thr

    res['test'] = {'tiles': int(len(xt)), 'events': int(meta.event.nunique()),
                   'model': scores(*confusion(pred, yt)), 'threshold': scores(*confusion(base, yt)),
                   'inference_seconds': dt, 'ms_per_tile': 1000 * dt / len(xt)}
    rows = []
    for ev, g in meta.groupby('event'):
        idx = g.index.values
        m = scores(*confusion(pred[idx], yt[idx]))
        b = scores(*confusion(base[idx], yt[idx]))
        rows.append(dict(event=ev, country=g.country.iloc[0], event_type=g.event_type.iloc[0], tiles=len(idx),
                         water_share=float(yt[idx].mean()), model_iou=m['iou'], model_f1=m['f1'],
                         model_precision=m['precision'], model_recall=m['recall'],
                         thr_iou=b['iou'], thr_f1=b['f1']))
    pe = pd.DataFrame(rows).sort_values('tiles', ascending=False)
    pe.to_csv(RESULTS / 'per_event.csv', index=False)
    res['test']['macro_event_iou_model'] = float(pe.model_iou.mean())
    res['test']['macro_event_iou_threshold'] = float(pe.thr_iou.mean())
    res['test']['recall_by_sturm_code'] = {int(c): float(pred[yt_code == c].mean()) for c in range(1, 6)
                                           if (yt_code == c).any()}
    res['test']['false_positive_rate_code0'] = float(pred[yt_code == 0].mean())
    (RESULTS / 'eval.json').write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    print(pe.to_string(index=False, float_format=lambda v: f'{v:.3f}'))


if __name__ == '__main__':
    main()
