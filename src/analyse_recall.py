"""Recall analysis for liteunet_lag7 on TRAIN (lag<7 subset it was trained on) and VAL only.
No test data is read. Writes outputs/results/recall_analysis/recall_analysis.json (new folder).
"""
import csv
import datetime as dt
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from config import CACHE, MODELS, RESULTS, STURM_META  # noqa: E402
from evaluate import predict  # noqa: E402
from metrics import confusion, scores  # noqa: E402
from model import LiteUNet, Normalizer  # noqa: E402

OUT = RESULTS / 'recall_analysis'
THR_DARK = 0.23   # val-tuned band1 threshold (dark = SAR-water-like)


def lags():
    return {r['tile_id']: abs((dt.datetime.fromisoformat(r['floodmap_date'][:19]) -
                               dt.datetime.fromisoformat(r['sentinel_date'][:19])).total_seconds()) / 86400
            for r in csv.DictReader(open(STURM_META, encoding='utf-8'))}


def dist_to_land(gt, dev, max_d=40):
    """Chebyshev distance (px) from each water pixel to nearest non-water pixel inside the tile.
    Tile border treated as water (unknown), so fully-flooded tiles get large distances."""
    out = np.zeros(gt.shape, np.uint8)
    for i in range(0, len(gt), 512):
        w = torch.from_numpy(gt[i:i + 512]).to(dev).float()[:, None]
        d = torch.zeros_like(w)
        cur = w
        for k in range(1, max_d + 1):
            d += cur
            cur = -F.max_pool2d(F.pad(-cur, (1, 1, 1, 1), value=-1.0), 3, 1)   # erosion, border = water
            if cur.sum() == 0:
                break
        out[i:i + 512] = d[:, 0].clamp(max=255).byte().cpu().numpy()
    return out


def analyse(name, x, code, meta, prob, dev):
    gt = code > 0
    pred = prob >= 128
    dark = x[:, 1].astype(np.float32) < THR_DARK
    wf = gt.mean((1, 2))
    R = {'tiles': int(len(gt)), 'water_share': float(gt.mean()), 'overall': scores(*confusion(pred, gt)),
         'threshold_overall': scores(*confusion(dark, gt))}
    # 1. by tile water fraction: where is GT water, and where is it missed?
    bins = [0, .05, .2, .5, .8, .95, 1.01]
    rows = []
    tot_water, tot_miss = gt.sum(), (gt & ~pred).sum()
    for lo, hi in zip(bins[:-1], bins[1:]):
        t = (wf >= lo) & (wf < hi)
        g, p, d = gt[t], pred[t], dark[t]
        rows.append(dict(bin=f'{lo:.2f}-{min(hi, 1):.2f}', tiles=int(t.sum()), share_of_water=float(g.sum() / tot_water),
                         share_of_missed=float((g & ~p).sum() / tot_miss), model_recall=float(p[g].mean()) if g.any() else None,
                         model_precision=float(g[p].mean()) if p.any() else None,
                         thr_recall=float(d[g].mean()) if g.any() else None,
                         dark_share_of_water=float(d[g].mean()) if g.any() else None))
    R['by_tile_water_fraction'] = rows
    # 2. missed water pixels: dark (SAR says water) vs bright; confidence of misses
    miss = gt & ~pred
    R['missed'] = dict(n=int(miss.sum()), dark_share=float(dark[miss].mean()),
                       prob_lt_0p1=float((prob[miss] < 26).mean()), prob_0p1_0p3=float(((prob[miss] >= 26) & (prob[miss] < 77)).mean()),
                       prob_0p3_0p5=float(((prob[miss] >= 77) & (prob[miss] < 128)).mean()))
    R['recall_dark_water'] = float(pred[gt & dark].mean())
    R['recall_bright_water'] = float(pred[gt & ~dark].mean())
    R['fp_rate_bright_land'] = float(pred[~gt & ~dark].mean())
    # 3. recall vs distance to land (edge vs interior of water bodies)
    dist = dist_to_land(gt, dev)
    dbins = [(1, 2), (3, 8), (9, 20), (21, 40), (41, 255)]
    R['recall_by_distance_to_land_px'] = [
        dict(dist=f'{a}-{b}', water_px=int(((dist >= a) & (dist <= b)).sum()),
             model_recall=float(pred[(dist >= a) & (dist <= b)].mean()) if ((dist >= a) & (dist <= b)).any() else None,
             model_recall_dark=float(pred[(dist >= a) & (dist <= b) & dark].mean()) if ((dist >= a) & (dist <= b) & dark).any() else None,
             thr_recall=float(dark[(dist >= a) & (dist <= b)].mean()) if ((dist >= a) & (dist <= b)).any() else None)
        for a, b in dbins]
    # 4. decision threshold: P/R/IoU curve
    R['threshold_curve'] = []
    for t in (0.2, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6):
        s = scores(*confusion(prob >= round(t * 255), gt))
        R['threshold_curve'].append(dict(p=t, iou=s['iou'], precision=s['precision'], recall=s['recall']))
    # 5. per-tile: fully-water tiles where model predicts much less water than GT
    hi = wf >= 0.8
    R['high_water_tiles'] = dict(tiles=int(hi.sum()), mean_gt_frac=float(wf[hi].mean()) if hi.any() else None,
                                 mean_pred_frac=float(pred[hi].mean((1, 2)).mean()) if hi.any() else None,
                                 tiles_pred_lt_half_of_gt=int((pred[hi].mean((1, 2)) < 0.5 * wf[hi]).sum()))
    # 6. per event
    ev = []
    for e, g in meta.groupby('event'):
        i = g.index.values
        ev.append(dict(event=e, tiles=len(i), water=float(gt[i].mean()), recall=float(pred[i][gt[i]].mean()) if gt[i].any() else None,
                       precision=float(gt[i][pred[i]].mean()) if pred[i].any() else None,
                       iou=scores(*confusion(pred[i], gt[i]))['iou'], thr_iou=scores(*confusion(dark[i], gt[i]))['iou'],
                       dark_share_of_water=float(dark[i][gt[i]].mean()) if gt[i].any() else None))
    R['per_event'] = sorted(ev, key=lambda r: -r['water'] * r['tiles'])
    return R


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    norm = Normalizer(CACHE / 'norm.json')
    m = LiteUNet().to(dev)
    m.load_state_dict(torch.load(MODELS / 'liteunet_lag7.pt', map_location=dev)['state_dict'])
    lag = lags()
    res = {}
    for split in ('train', 'val'):
        x = np.load(CACHE / f'{split}_x.npy')
        code = np.load(CACHE / f'{split}_y.npy')
        meta = pd.read_csv(CACHE / f'{split}_meta.csv')
        a = meta.tile_id.map(lag).values
        if split == 'train':     # the data the model was actually trained on
            keep = a < 7
            # composition: what the lag filter removed
            wf_all = (code > 0).mean((1, 2))
            res['train_composition'] = dict(
                all_tiles=int(len(a)), kept=int(keep.sum()),
                high_water_tiles_all=int((wf_all >= 0.8).sum()), high_water_tiles_kept=int((wf_all[keep] >= 0.8).sum()),
                water_share_all=float(wf_all.mean()), water_share_kept=float(wf_all[keep].mean()),
                kept_high_water_by_event=pd.Series(meta.event[keep & (wf_all >= 0.8)]).value_counts().to_dict())
            x, code, meta = x[keep], code[keep], meta[keep].reset_index(drop=True)
        prob = predict(m, norm(x), dev)
        res[split] = analyse(split, x, code, meta, prob, dev)
        if split == 'val':
            c = a < 7
            res['val_clean_lt7'] = analyse('val_clean', x[c], code[c], meta[c].reset_index(drop=True), prob[c], dev)
    (OUT / 'recall_analysis.json').write_text(json.dumps(res, indent=2, default=float))
    pd.set_option('display.width', 220)
    print('TRAIN COMPOSITION', json.dumps(res['train_composition']))
    for k in ('train', 'val', 'val_clean_lt7'):
        r = res[k]
        print(f"\n===== {k}: tiles {r['tiles']} water {r['water_share']:.3f} | model IoU {r['overall']['iou']:.3f} "
              f"P {r['overall']['precision']:.3f} R {r['overall']['recall']:.3f} | thr IoU {r['threshold_overall']['iou']:.3f} "
              f"P {r['threshold_overall']['precision']:.3f} R {r['threshold_overall']['recall']:.3f}")
        print(pd.DataFrame(r['by_tile_water_fraction']).round(3).to_string(index=False))
        print('missed:', {kk: round(v, 3) for kk, v in r['missed'].items()}, '| recall dark', round(r['recall_dark_water'], 3),
              'bright', round(r['recall_bright_water'], 3), '| FP bright land', round(r['fp_rate_bright_land'], 3))
        print(pd.DataFrame(r['recall_by_distance_to_land_px']).round(3).to_string(index=False))
        print(pd.DataFrame(r['threshold_curve']).round(3).to_string(index=False))
        print('high-water tiles:', r['high_water_tiles'])
        print(pd.DataFrame(r['per_event']).head(8).round(3).to_string(index=False))


if __name__ == '__main__':
    main()
