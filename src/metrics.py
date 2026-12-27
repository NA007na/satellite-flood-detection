"""Binary segmentation metrics (water/flood = positive class)."""
import numpy as np


def confusion(pred, gt, valid=None):
    pred = pred.astype(bool)
    gt = gt.astype(bool)
    if valid is None:
        valid = np.ones_like(gt, bool)
    tp = int((pred & gt & valid).sum())
    fp = int((pred & ~gt & valid).sum())
    fn = int((~pred & gt & valid).sum())
    tn = int((~pred & ~gt & valid).sum())
    return tp, fp, fn, tn


def scores(tp, fp, fn, tn):
    eps = 1e-9
    p = tp / (tp + fp + eps)
    r = tp / (tp + fn + eps)
    return dict(iou=tp / (tp + fp + fn + eps), f1=2 * p * r / (p + r + eps), precision=p, recall=r,
                accuracy=(tp + tn) / (tp + fp + fn + tn + eps))
