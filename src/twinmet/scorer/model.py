"""Two-branch 3D CNN candidate scorer: core branch + context branch -> concatenated embedding -> logit."""
from __future__ import annotations

import torch
from torch import nn


class ResBlock(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv3d(cin, cout, 3, stride, 1, bias=False)
        self.n1 = nn.InstanceNorm3d(cout, affine=True)
        self.c2 = nn.Conv3d(cout, cout, 3, 1, 1, bias=False)
        self.n2 = nn.InstanceNorm3d(cout, affine=True)
        self.act = nn.LeakyReLU(0.01, inplace=True)
        self.skip = (nn.Sequential(nn.Conv3d(cin, cout, 1, stride, bias=False), nn.InstanceNorm3d(cout, affine=True))
                     if (stride != 1 or cin != cout) else nn.Identity())

    def forward(self, x):
        h = self.act(self.n1(self.c1(x)))
        h = self.n2(self.c2(h))
        return self.act(h + self.skip(x))


class Encoder(nn.Module):
    def __init__(self, cin=2, w=24, depth=3):
        super().__init__()
        layers = [nn.Conv3d(cin, w, 3, 1, 1, bias=False), nn.InstanceNorm3d(w, affine=True), nn.LeakyReLU(0.01, True)]
        c = w
        for _ in range(depth):
            layers += [ResBlock(c, c * 2, 2), ResBlock(c * 2, c * 2, 1)]
            c *= 2
        self.net = nn.Sequential(*layers)
        self.out_dim = c

    def forward(self, x):
        return self.net(x).mean(dim=(2, 3, 4))


class TwoBranchScorer(nn.Module):
    def __init__(self, cin=2, width=24, dropout=0.2):
        super().__init__()
        self.core = Encoder(cin, width)
        self.ctx = Encoder(cin, width)
        d = self.core.out_dim + self.ctx.out_dim
        self.head = nn.Sequential(nn.Linear(d, 128), nn.LeakyReLU(0.01, True), nn.Dropout(dropout), nn.Linear(128, 1))

    def forward(self, core, ctx):
        return self.head(torch.cat([self.core(core), self.ctx(ctx)], 1)).squeeze(1)
