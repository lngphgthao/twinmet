"""Train / apply the candidate scorer for the 2x2 design (proposal §5).

Loss = BCE(shared candidate pool) + lambda * mean softplus(s_neg - s_pos) over (positive, partner) pairs.

* The BCE pool (all fit positives + a fixed random sample of negatives per scan) is IDENTICAL
  for all four cells; it depends only on the project seed.
* Cells differ only in (a) field of view: core vs core+context and (b) the partner negative used
  in the pair loss: hard negative by detector score vs appearance-matched negative.
* With lambda = 0 the cells collapse to "FOV only", which is the pilot sanity check.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .data import CandidateCrops
from .model import TwoBranchScorer

CELLS = {  # name -> (fov, partner)
    "A": ("core", "hardneg"),
    "B": ("core", "matched"),
    "C": ("context", "hardneg"),
    "D": ("context", "matched"),
}


def bce_pool(cands_fit: pd.DataFrame, neg_per_scan: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pos = cands_fit[cands_fit.label == "pos"]
    negs = []
    for _, g in cands_fit[cands_fit.label == "neg"].groupby("scan_id"):
        k = min(neg_per_scan, len(g))
        negs.append(g.iloc[rng.choice(len(g), k, replace=False)])
    pool = pd.concat([pos] + negs)
    pool = pool.assign(y=(pool.label == "pos").astype(float))
    return pool.sort_index()


class PairDataset(Dataset):
    def __init__(self, cands: pd.DataFrame, pairs: pd.DataFrame, partner: str, cache_dir, cfg, fov, augment, seed):
        p = pairs.dropna(subset=[f"{partner}_idx"])
        self.pos = CandidateCrops(cands.loc[p.pos_idx.astype(int)], cache_dir, cfg, fov, augment, seed)
        self.neg = CandidateCrops(cands.loc[p[f"{partner}_idx"].astype(int)], cache_dir, cfg, fov, augment, seed + 1)

    def __len__(self):
        return len(self.pos)

    def __getitem__(self, i):
        a, b = self.pos[i], self.neg[i]
        return a[0], a[1], b[0], b[1]


def _cycle(loader):
    while True:
        yield from loader


@torch.no_grad()
def predict(model, table: pd.DataFrame, cache_dir, cfg, fov: str, device, batch_size=128, num_workers=2) -> np.ndarray:
    ds = CandidateCrops(table, cache_dir, cfg, fov=fov, augment="none")
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    model.eval()
    out = np.zeros(len(ds), np.float32)
    for core, ctx, _, idx in dl:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logit = model(core.to(device, non_blocking=True), ctx.to(device, non_blocking=True))
        out[idx.numpy()] = torch.sigmoid(logit.float()).cpu().numpy()
    return out


def train_cell(cell: str, cands_fit: pd.DataFrame, pairs: pd.DataFrame, cfg, cache_dir, out_dir,
               val_eval=None, pair_lambda: float | None = None, seed: int | None = None,
               device: str | None = None, deadline: float | None = None) -> dict | None:
    """val_eval: callable(scores: np.ndarray) -> dict with key 'sens_small_1fp' (model selection).
    deadline: unix time; training stops between epochs once it is crossed and returns None
    (checkpoint_latest.pt is kept, the next call resumes)."""
    s = cfg["scorer"]
    fov, partner = CELLS[cell]
    lam = s["pair_lambda"] if pair_lambda is None else pair_lambda
    seed = cfg["project"]["seed"] if seed is None else seed
    torch.manual_seed(seed); np.random.seed(seed)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    pool = bce_pool(cands_fit, s["neg_per_scan"], cfg["project"]["seed"])   # shared across cells
    pos_frac = pool.y.mean()
    w = np.where(pool.y == 1, 0.25 / max(pos_frac, 1e-6), 0.75 / max(1 - pos_frac, 1e-6))
    n_bce = s["batch_size"] // 2
    steps = max(50, math.ceil(len(pool) / s["batch_size"]))
    pool_dl = DataLoader(CandidateCrops(pool, cache_dir, cfg, fov, s["augment"], seed), batch_size=n_bce,
                         sampler=WeightedRandomSampler(w, steps * n_bce, replacement=True, generator=torch.Generator().manual_seed(seed)),
                         num_workers=s["num_workers"], drop_last=True, persistent_workers=s["num_workers"] > 0)
    pair_ds = PairDataset(cands_fit, pairs, partner, cache_dir, cfg, fov, s["augment"], seed)
    pair_dl = DataLoader(pair_ds, batch_size=max(1, n_bce // 2), shuffle=True, num_workers=s["num_workers"],
                         drop_last=len(pair_ds) > n_bce // 2, persistent_workers=s["num_workers"] > 0,
                         generator=torch.Generator().manual_seed(seed))
    pair_it = _cycle(pair_dl)

    model = TwoBranchScorer(2, s["width"], s["dropout"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=s["lr"], weight_decay=s["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, s["lr"], total_steps=s["epochs"] * steps, pct_start=0.1)
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda" and s["amp"])
    start_ep, best, log = 0, -1.0, []
    ckpt_latest = out_dir / "checkpoint_latest.pt"
    if ckpt_latest.exists():  # resume after a Kaggle/Colab disconnect
        st = torch.load(ckpt_latest, map_location=dev, weights_only=False)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start_ep, best, log = st["epoch"] + 1, st["best"], st["log"]
        print(f"[{cell}] resumed at epoch {start_ep}")

    for ep in range(start_ep, s["epochs"]):
        if deadline is not None and time.time() > deadline:
            print(f"[{cell}] time budget reached before epoch {ep}; resume next session")
            return None
        model.train()
        t0, tot_bce, tot_pair = time.time(), 0.0, 0.0
        for step, (core, ctx, y, _) in enumerate(pool_dl):
            pc, px, nc, nx = next(pair_it)
            core, ctx, y = core.to(dev), ctx.to(dev), y.to(dev)
            pc, px, nc, nx = pc.to(dev), px.to(dev), nc.to(dev), nx.to(dev)
            with torch.autocast(dev.type, enabled=dev.type == "cuda" and s["amp"]):
                lg = model(torch.cat([core, pc, nc]), torch.cat([ctx, px, nx])).float()
            b, k = len(core), len(pc)
            l_bce = F.binary_cross_entropy_with_logits(lg[:b], y)
            l_pair = F.softplus(lg[b + k:] - lg[b:b + k]).mean()
            loss = l_bce + lam * l_pair
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update(); sched.step()
            tot_bce += l_bce.item(); tot_pair += l_pair.item()
        rec = {"epoch": ep, "bce": tot_bce / (step + 1), "pair": tot_pair / (step + 1), "sec": time.time() - t0}
        if val_eval is not None and ((ep + 1) % max(1, s.get("val_every", 2)) == 0 or ep == s["epochs"] - 1):
            rec.update(val_eval(predict(model, val_eval.table, cache_dir, cfg, fov, dev, num_workers=s["num_workers"])))
            if rec["sens_small_1fp"] > best:
                best = rec["sens_small_1fp"]
                torch.save({"model": model.state_dict(), "epoch": ep, "cell": cell, "lambda": lam, "seed": seed},
                           out_dir / "best.pt")
        log.append(rec)
        print(f"[{cell}] " + " ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)
        tmp = ckpt_latest.with_suffix(".tmp")   # atomic: a killed session never leaves a broken checkpoint
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": ep, "best": best, "log": log}, tmp)
        tmp.replace(ckpt_latest)
    if not (out_dir / "best.pt").exists():
        torch.save({"model": model.state_dict(), "epoch": s["epochs"] - 1, "cell": cell, "lambda": lam, "seed": seed},
                   out_dir / "best.pt")
    pd.DataFrame(log).to_csv(out_dir / "log.csv", index=False)
    info = {"cell": cell, "fov": fov, "partner": partner, "lambda": lam, "seed": seed, "best_val": best,
            "n_pool": len(pool), "n_pairs": len(pair_ds)}
    json.dump(info, open(out_dir / "info.json", "w"), indent=2)
    return info


def load_model(ckpt_path, cfg, device=None):
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    s = cfg["scorer"]
    m = TwoBranchScorer(2, s["width"], s["dropout"]).to(dev)
    st = torch.load(ckpt_path, map_location=dev, weights_only=False)
    m.load_state_dict(st["model"])
    return m, dev
