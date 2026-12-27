"""One-time TEST evaluation of liteunet_lag7 vs original LiteUNet vs threshold baseline.

Nothing here is tuned on test: the threshold (0.23) and both checkpoints were fixed on train/val.
Output folder outputs/results/test_eval_lag7/ (refuses to overwrite). Existing results are not modified.
"""
import csv
import datetime as dt
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import CACHE, MODELS, RESULTS, SPLIT_FILE, STURM_META, STURM_S1  # noqa: E402
from metrics import confusion, scores  # noqa: E402
from model import LiteUNet, Normalizer, count_params  # noqa: E402
from tiffio import read_tiff  # noqa: E402

OUT = RESULTS / 'test_eval_lag7'
BACKUP = RESULTS.parent / 'backup_20261215_pre_lag7_test'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@torch.no_grad()
def predict_timed(model, x, dev, bs=256, reps=3):
    model.eval()
    xt = torch.from_numpy(x)
    times, prob = [], None
    for r in range(reps + 1):                        # rep 0 = warm-up, not timed
        out = np.zeros((len(x), 128, 128), np.uint8)
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(0, len(x), bs):
            xb = xt[i:i + bs].to(dev)
            with torch.autocast('cuda', enabled=dev.type == 'cuda'):
                p = torch.sigmoid(model(xb)[:, 0].float())
            out[i:i + bs] = (p * 255).round().byte().cpu().numpy()
        if dev.type == 'cuda':
            torch.cuda.synchronize()
        if r > 0:
            times.append(time.perf_counter() - t0)
        prob = out
    return prob, float(np.median(times))


def main():
    if OUT.exists():
        sys.exit(f'{OUT} already exists - refusing to overwrite (one-time evaluation).')
    checks = {}
    # ---------- 1. verify test set + configuration unchanged
    split = json.loads(SPLIT_FILE.read_text())
    meta = pd.read_csv(CACHE / 'test_meta.csv')
    checks['split_file_sha256_matches_backup'] = sha(SPLIT_FILE) == sha(BACKUP / 'configs' / 'split_v2.json')
    checks['norm_json_sha256_matches_backup'] = sha(CACHE / 'norm.json') == sha(BACKUP / 'cache' / 'norm.json')
    checks['test_events_match_split'] = sorted(meta.event.unique()) == sorted(split['test'])
    checks['test_tiles'] = int(len(meta))
    x = np.load(CACHE / 'test_x.npy')
    code = np.load(CACHE / 'test_y.npy')
    mism_x = mism_y = 0
    for i, t in enumerate(meta.tile_id):                       # re-read every test tile from the original dataset
        xi, _ = read_tiff(STURM_S1 / 'S1' / t)
        yi, _ = read_tiff(STURM_S1 / 'Floodmaps' / t)
        mism_x += not np.array_equal(xi.astype(np.float16), x[i])
        mism_y += not np.array_equal(yi[0], code[i])
    checks['cached_test_images_equal_source_tiffs'] = mism_x == 0
    checks['cached_test_masks_equal_source_tiffs'] = mism_y == 0
    old = json.loads((BACKUP / 'results' / 'eval.json').read_text())
    thr = old['threshold_baseline']['threshold']
    checks['threshold_from_val'] = thr
    gt = code > 0

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    norm = Normalizer(CACHE / 'norm.json')
    xn = norm(x)
    preds, info = {}, {}
    for name in ('liteunet', 'liteunet_lag7'):
        ck = torch.load(MODELS / f'{name}.pt', map_location=dev)
        m = LiteUNet().to(dev)
        m.load_state_dict(ck['state_dict'])
        prob, secs = predict_timed(m, xn, dev)
        preds[name] = prob >= 128
        info[name] = dict(params=count_params(m), best_epoch=ck['epoch'], val_iou=ck['val']['iou'],
                          inference_s_3400_tiles=secs, ms_per_tile=1000 * secs / len(x),
                          checkpoint_sha256=sha(MODELS / f'{name}.pt'))
        np.save(OUT / f'test_prob_{name}.npy', prob) if OUT.exists() else None
        if name == 'liteunet':
            stored = np.load(BACKUP / 'cache' / 'test_prob.npy')
            checks['original_model_probs_identical_to_stored'] = bool(np.array_equal(prob, stored))
            checks['original_model_probs_max_abs_diff'] = int(np.abs(prob.astype(int) - stored).max())
            s = scores(*confusion(preds[name], gt))
            checks['original_model_reproduces_stored_test_iou'] = abs(s['iou'] - old['test']['model']['iou']) < 1e-6
        info[name]['probs'] = prob
    preds['threshold'] = x[:, 1].astype(np.float32) < thr
    t0 = time.perf_counter()
    _ = x[:, 1].astype(np.float32) < thr
    info['threshold'] = dict(params=0, ms_per_tile=1000 * (time.perf_counter() - t0) / len(x), threshold=thr)
    checks['threshold_reproduces_stored_test_iou'] = abs(
        scores(*confusion(preds['threshold'], gt))['iou'] - old['test']['threshold']['iou']) < 1e-6
    checks['gpu'] = torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu'
    print(json.dumps(checks, indent=2))
    must = [k for k, v in checks.items() if isinstance(v, bool) and not v]
    if must:
        sys.exit(f'verification FAILED: {must} - not evaluating')

    OUT.mkdir(parents=True)
    for name in ('liteunet', 'liteunet_lag7'):
        np.save(OUT / f'test_prob_{name}.npy', info[name].pop('probs'))

    # ---------- 2. metrics on identical tiles
    lagd = {r['tile_id']: abs((dt.datetime.fromisoformat(r['floodmap_date'][:19]) -
                               dt.datetime.fromisoformat(r['sentinel_date'][:19])).total_seconds()) / 86400
            for r in csv.DictReader(open(STURM_META, encoding='utf-8'))}
    meta['abs_lag_days'] = meta.tile_id.map(lagd)
    methods = ['threshold', 'liteunet', 'liteunet_lag7']
    res = {'checks': checks, 'models': info, 'overall': {}, 'macro_event_iou': {}, 'lag_groups': {}}
    for mth in methods:
        res['overall'][mth] = scores(*confusion(preds[mth], gt))
    ev_rows = []
    for e, g in meta.groupby('event'):
        i = g.index.values
        row = dict(event=e, country=g.country.iloc[0], tiles=len(i), water_share=float(gt[i].mean()),
                   median_abs_lag_days=float(g.abs_lag_days.median()))
        for mth in methods:
            s = scores(*confusion(preds[mth][i], gt[i]))
            row[f'{mth}_iou'] = s['iou']
        ev_rows.append(row)
    pe = pd.DataFrame(ev_rows).sort_values('tiles', ascending=False)
    for mth in methods:
        res['macro_event_iou'][mth] = float(pe[f'{mth}_iou'].mean())
    groups = {'gap_lt_7d': meta.abs_lag_days.values < 7, 'gap_ge_7d': meta.abs_lag_days.values >= 7}
    lg_rows = []
    for gname, msk in groups.items():
        res['lag_groups'][gname] = dict(tiles=int(msk.sum()),
                                        events=sorted(meta.event[msk].unique().tolist()),
                                        water_share=float(gt[msk].mean()) if msk.any() else None)
        for mth in methods:
            s = scores(*confusion(preds[mth][msk], gt[msk])) if msk.any() else None
            res['lag_groups'][gname][mth] = s
            if s:
                lg_rows.append(dict(group=gname, tiles=int(msk.sum()), method=mth, **s))
    pe.to_csv(OUT / 'per_event.csv', index=False)
    pd.DataFrame(lg_rows).to_csv(OUT / 'lag_groups.csv', index=False)
    (OUT / 'test_eval.json').write_text(json.dumps(res, indent=2))

    print('\n== overall (3400 identical test tiles)')
    print(pd.DataFrame(res['overall']).T[['iou', 'precision', 'recall', 'f1', 'accuracy']].round(4).to_string())
    print('\n== macro-average event IoU', {k: round(v, 4) for k, v in res['macro_event_iou'].items()})
    print('\n== per event')
    print(pe.round(3).to_string(index=False))
    print('\n== label-gap groups')
    print(pd.DataFrame(lg_rows)[['group', 'tiles', 'method', 'iou', 'precision', 'recall', 'f1']].round(4).to_string(index=False))
    for g, v in res['lag_groups'].items():
        print(f"  {g}: {v['tiles']} tiles, events {v['events']}")
    print('\n== models', {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in v.items()
                             if kk != 'checkpoint_sha256'} for k, v in info.items()})


if __name__ == '__main__':
    main()
