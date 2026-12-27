"""Stage 2: train LiteUNet on STURM-Flood S1 (split v2), select on val IoU.

Usage: python src/train.py [--epochs 20] [--batch 64]
Writes outputs/models/liteunet.pt and outputs/results/train_log.csv
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
from config import CACHE, MODELS, RESULTS, SEED  # noqa: E402
from metrics import scores  # noqa: E402
from model import LiteUNet, Normalizer, count_params  # noqa: E402


def load(split, norm, max_lag=None):
    x = np.load(CACHE / f'{split}_x.npy')
    y = np.load(CACHE / f'{split}_y.npy')
    if max_lag is not None:  # drop tiles whose flood map is >= max_lag days away from the SAR acquisition
        import csv
        import datetime as dt
        from config import STURM_META
        lag = {r['tile_id']: abs((dt.datetime.fromisoformat(r['floodmap_date'][:19]) -
                                  dt.datetime.fromisoformat(r['sentinel_date'][:19])).total_seconds()) / 86400
               for r in csv.DictReader(open(STURM_META, encoding='utf-8'))}
        tiles = [l.split(',')[0] for l in open(CACHE / f'{split}_meta.csv', encoding='utf-8').read().splitlines()[1:]]
        keep = np.array([lag[t] < max_lag for t in tiles])
        print(f'{split}: keeping {keep.sum()}/{len(keep)} tiles with |lag| < {max_lag} d', flush=True)
        x, y = x[keep], y[keep]
    return torch.from_numpy(norm(x)), torch.from_numpy((y > 0).astype(np.float32))


def augment(x, y, jitter=0.0):
    if jitter > 0:  # per-sample, per-band brightness/contrast jitter (normalised units)
        n = x.shape[0]
        x = x * (1 + jitter * 0.5 * torch.randn(n, x.shape[1], 1, 1, device=x.device)) + jitter * torch.randn(n, x.shape[1], 1, 1, device=x.device)
    if torch.rand(1) < 0.5:
        x, y = x.flip(-1), y.flip(-1)
    if torch.rand(1) < 0.5:
        x, y = x.flip(-2), y.flip(-2)
    k = int(torch.randint(0, 4, (1,)))
    return torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))


def dice_loss(logits, y):
    p = torch.sigmoid(logits)
    num = 2 * (p * y).sum((1, 2, 3)) + 1
    den = (p + y).sum((1, 2, 3)) + 1
    return 1 - (num / den).mean()


@torch.no_grad()
def evaluate(model, x, y, dev, bs=256):
    model.eval()
    tp = fp = fn = tn = 0
    for i in range(0, len(x), bs):
        xb = x[i:i + bs].to(dev, non_blocking=True)
        with torch.autocast('cuda', enabled=dev.type == 'cuda'):
            p = (model(xb)[:, 0] > 0).cpu()
        g = y[i:i + bs].bool()
        tp += int((p & g).sum()); fp += int((p & ~g).sum()); fn += int((~p & g).sum()); tn += int((~p & ~g).sum())
    return scores(tp, fp, fn, tn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=20)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=2e-3)
    ap.add_argument('--jitter', type=float, default=0.0)
    ap.add_argument('--name', default='liteunet')
    ap.add_argument('--max-lag', type=float, default=None, help='train only on tiles with |floodmap-SAR gap| < N days')
    a = ap.parse_args()
    torch.manual_seed(SEED); np.random.seed(SEED)
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    norm = Normalizer(CACHE / 'norm.json')
    xtr, ytr = load('train', norm, a.max_lag)
    xva, yva = load('val', norm)
    model = LiteUNet().to(dev)
    print(f'device {dev}, params {count_params(model):,}, train {len(xtr)}, val {len(xva)}', flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(xtr) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    scaler = torch.amp.GradScaler(enabled=dev.type == 'cuda')
    best, log = -1, []
    for ep in range(a.epochs):
        model.train()
        t0 = time.time()
        perm = torch.randperm(len(xtr))
        tot = 0.0
        for i in range(len(xtr) // a.batch):
            idx = perm[i * a.batch:(i + 1) * a.batch]
            xb, yb = augment(xtr[idx].to(dev, non_blocking=True), ytr[idx].to(dev, non_blocking=True)[:, None], a.jitter)
            with torch.autocast('cuda', enabled=dev.type == 'cuda'):
                lg = model(xb)
                loss = F.binary_cross_entropy_with_logits(lg.float(), yb) + dice_loss(lg.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        v = evaluate(model, xva, yva, dev)
        row = dict(epoch=ep + 1, train_loss=tot / (len(xtr) // a.batch), val_iou=v['iou'], val_f1=v['f1'],
                   val_precision=v['precision'], val_recall=v['recall'], seconds=time.time() - t0)
        log.append(row)
        flag = ''
        if v['iou'] > best:
            best = v['iou']
            torch.save({'state_dict': model.state_dict(), 'epoch': ep + 1, 'val': v}, MODELS / f'{a.name}.pt')
            flag = ' *'
        print(f"ep {ep + 1:2d} loss {row['train_loss']:.4f} val IoU {v['iou']:.4f} F1 {v['f1']:.4f} "
              f"P {v['precision']:.3f} R {v['recall']:.3f} {row['seconds']:.0f}s{flag}", flush=True)
    with open(RESULTS / f'train_log_{a.name}.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(log[0])); w.writeheader(); w.writerows(log)
    print('best val IoU', round(best, 4))


if __name__ == '__main__':
    main()
