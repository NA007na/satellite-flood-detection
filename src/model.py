"""Lightweight U-Net for 2-band SAR water/flood segmentation (~0.48 M params)."""
import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class LiteUNet(nn.Module):
    def __init__(self, in_ch=2, base=16):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.e1, self.e2, self.e3 = _block(in_ch, c[0]), _block(c[0], c[1]), _block(c[1], c[2])
        self.bott = _block(c[2], c[3])
        self.u3, self.d3 = nn.ConvTranspose2d(c[3], c[2], 2, 2), _block(c[3], c[2])
        self.u2, self.d2 = nn.ConvTranspose2d(c[2], c[1], 2, 2), _block(c[2], c[1])
        self.u1, self.d1 = nn.ConvTranspose2d(c[1], c[0], 2, 2), _block(c[1], c[0])
        self.head = nn.Conv2d(c[0], 1, 1)

    def forward(self, x):
        e1 = self.e1(x)
        e2 = self.e2(F.max_pool2d(e1, 2))
        e3 = self.e3(F.max_pool2d(e2, 2))
        b = self.bott(F.max_pool2d(e3, 2))
        d3 = self.d3(torch.cat([self.u3(b), e3], 1))
        d2 = self.d2(torch.cat([self.u2(d3), e2], 1))
        d1 = self.d1(torch.cat([self.u1(d2), e1], 1))
        return self.head(d1)  # logits (N,1,H,W)


class Normalizer:
    """Clip each band to train percentiles, then z-score with train stats. No dB conversion."""

    def __init__(self, path):
        n = json.loads(open(path).read())
        self.lo = np.array(n['lo'], np.float32)[:, None, None]
        self.hi = np.array(n['hi'], np.float32)[:, None, None]
        self.mean = np.array(n['mean'], np.float32)[:, None, None]
        self.std = np.array(n['std'], np.float32)[:, None, None]

    def __call__(self, x):  # x (..., 2, H, W)
        x = np.clip(x.astype(np.float32), self.lo, self.hi)
        return (x - self.mean) / self.std


def count_params(m):
    return sum(p.numel() for p in m.parameters())
