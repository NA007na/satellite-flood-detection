"""Diagnose why LiteUNet underperforms the band1 threshold. Uses TRAIN and VAL only.

Writes outputs/results/diagnosis.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent))
from config import CACHE, MODELS, RESULTS  # noqa: E402
from evaluate import predict  # noqa: E402
from metrics import confusion, scores  # noqa: E402
from model import LiteUNet, Normalizer  # noqa: E402


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else 'liteunet'
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    norm = Normalizer(CACHE / 'norm.json')
    m = LiteUNet().to(dev)
    m.load_state_dict(torch.load(MODELS / f'{name}.pt', map_location=dev)['state_dict'])
    thr = json.loads((RESULTS / 'eval.json').read_text())['threshold_baseline']['threshold']
    out = {'model': name, 'threshold': thr}
    for split in ('train', 'val'):
        x = np.load(CACHE / f'{split}_x.npy')
        code = np.load(CACHE / f'{split}_y.npy')
        gt = code > 0
        meta = pd.read_csv(CACHE / f'{split}_meta.csv')
        pred = predict(m, norm(x), dev) >= 128
        b1 = x[:, 1].astype(np.float32)
        base = b1 < thr
        S = {'model': scores(*confusion(pred, gt)), 'threshold': scores(*confusion(base, gt))}
        # 1) label/SAR agreement per event (threshold IoU vs GT) + model IoU per event
        ev = []
        for e, g in meta.groupby('event'):
            i = g.index.values
            ev.append(dict(event=e, tiles=len(i), water=float(gt[i].mean()),
                           thr_iou=scores(*confusion(base[i], gt[i]))['iou'],
                           model_iou=scores(*confusion(pred[i], gt[i]))['iou'],
                           bright_water_share=float((gt[i] & ~base[i]).sum() / max(1, gt[i].sum())),
                           model_water_rate=float(pred[i].mean())))
        S['per_event'] = sorted(ev, key=lambda r: -r['tiles'])
        # 2) recall split by brightness: dark water (thr detects) vs bright water
        dark, bright = gt & base, gt & ~base
        S['model_recall_on_dark_water'] = float(pred[dark].mean())
        S['model_recall_on_bright_water'] = float(pred[bright].mean())
        S['share_of_gt_water_that_is_bright'] = float(bright.sum() / gt.sum())
        S['model_fp_rate_on_dark_land'] = float(pred[~gt & base].mean())
        # 3) recall vs tile water fraction
        wf = gt.mean((1, 2))
        bins = [0, .05, .2, .5, .8, .95, 1.01]
        S['recall_by_tile_water_fraction'] = {
            f'{lo:.2f}-{hi:.2f}': dict(tiles=int(((wf >= lo) & (wf < hi)).sum()),
                                       model=float(pred[(wf >= lo) & (wf < hi)][gt[(wf >= lo) & (wf < hi)]].mean())
                                       if gt[(wf >= lo) & (wf < hi)].any() else None,
                                       thr=float(base[(wf >= lo) & (wf < hi)][gt[(wf >= lo) & (wf < hi)]].mean())
                                       if gt[(wf >= lo) & (wf < hi)].any() else None)
            for lo, hi in zip(bins[:-1], bins[1:])}
        # 4) recall per STURM code
        S['recall_by_code'] = {int(c): dict(model=float(pred[code == c].mean()), thr=float(base[code == c].mean()))
                               for c in range(1, 6) if (code == c).any()}
        out[split] = S
        print(f"== {split}: model IoU {S['model']['iou']:.3f}  threshold IoU {S['threshold']['iou']:.3f}")
        print(f"   bright share of GT water {S['share_of_gt_water_that_is_bright']:.3f}; model recall dark "
              f"{S['model_recall_on_dark_water']:.3f}, bright {S['model_recall_on_bright_water']:.3f}; "
              f"model FP on dark land {S['model_fp_rate_on_dark_land']:.3f}")
        print('   recall by tile water fraction:', {k: (v['tiles'], round(v['model'] or 0, 3), round(v['thr'] or 0, 3))
                                                    for k, v in S['recall_by_tile_water_fraction'].items()})
        print('   recall by code:', {k: (round(v['model'], 3), round(v['thr'], 3)) for k, v in S['recall_by_code'].items()})
        df = pd.DataFrame(S['per_event'])
        print(df.head(14).to_string(index=False, float_format=lambda v: f'{v:.3f}'))
    (RESULTS / f'diagnosis_{name}.json').write_text(json.dumps(out, indent=2))


if __name__ == '__main__':
    main()
