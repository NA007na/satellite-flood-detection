"""Task 1: freeze the detector (liteunet_lag7). Reads existing evidence only; writes
outputs/results/final/FROZEN_DETECTOR.json. No training, no test evaluation."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import CACHE, MODELS, RESULTS  # noqa: E402

FINAL = RESULTS / 'final'
NAME = 'liteunet_lag7'


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    FINAL.mkdir(parents=True, exist_ok=True)
    out = FINAL / 'FROZEN_DETECTOR.json'
    if out.exists():
        sys.exit(f'{out} exists - detector already frozen')
    ckpt = MODELS / f'{NAME}.pt'
    probs = RESULTS / 'test_eval_lag7' / f'test_prob_{NAME}.npy'
    te = json.loads((RESULTS / 'test_eval_lag7' / 'test_eval.json').read_text())
    vc = json.loads((RESULTS / 'val_comparison.json').read_text())
    p = np.load(probs, mmap_mode='r')
    n_meta = sum(1 for _ in open(CACHE / 'test_meta.csv', encoding='utf-8')) - 1
    assert p.shape == (n_meta, 128, 128) and p.dtype == np.uint8, (p.shape, p.dtype)
    assert te['models'][NAME]['checkpoint_sha256'] == sha(ckpt), 'checkpoint changed since test evaluation'
    rec = dict(
        detector=NAME, checkpoint=str(ckpt.relative_to(RESULTS.parent.parent)), checkpoint_sha256=sha(ckpt),
        params=te['models'][NAME]['params'], decision_threshold_prob=0.5,
        normalisation='outputs/cache/norm.json (train 0.5/99.5 pct clip + z-score; no dB)',
        training='split v2 train, tiles with |floodmap-SAR gap| < 7 d (11,968 tiles), 25 epochs, seed 42, best val epoch '
                 f"{te['models'][NAME]['best_epoch']}",
        selection=dict(rule=vc['rule'], selected=vc['selected'],
                       val_iou={k: v['val_iou'] for k, v in vc['results'].items()}),
        test_one_time_evaluation=dict(source='outputs/results/test_eval_lag7/test_eval.json',
                                      overall=te['overall'], macro_event_iou=te['macro_event_iou'],
                                      ms_per_tile=te['models'][NAME]['ms_per_tile']),
        test_probabilities=dict(file=str(probs.relative_to(RESULTS.parent.parent)), sha256=sha(probs),
                                shape=list(p.shape), note='produced during the one-time test evaluation; reused, '
                                                          'never recomputed'),
    )
    out.write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: rec[k] for k in ('detector', 'checkpoint_sha256', 'decision_threshold_prob')}, indent=2))
    print('test IoU', round(te['overall'][NAME]['iou'], 4), '| val IoU', round(vc['results'][NAME]['val_iou'], 4))


if __name__ == '__main__':
    main()
