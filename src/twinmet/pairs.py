"""Negative partners for each positive candidate (proposal §4.3, steps 1-2).

* matched  : same-scan negative nearest in standardized (log10 volume, contrast C_r) space,
             within a caliper; matching statistics are frozen from the fit set.
* hardneg  : same-scan negative with the highest detector score (classic hard-negative mining),
             restricted to the SAME positives that obtained a matched partner -> both strategies
             use identical positives and identical numbers of pairs.
Balance is reported as standardized mean differences (SMD) of volume / contrast / detector score.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _space(df: pd.DataFrame, contrast_col: str) -> np.ndarray:
    return np.c_[np.log10(df["volume_mm3"].clip(lower=1e-3)), df[contrast_col]]


def fit_standardizer(cands: pd.DataFrame, contrast_col: str) -> dict:
    X = _space(cands[cands.label.isin(["pos", "neg"])].dropna(subset=[contrast_col]), contrast_col)
    return {"mean": X.mean(0).tolist(), "std": (X.std(0) + 1e-6).tolist(), "contrast_col": contrast_col}


def mine_pairs(cands: pd.DataFrame, std: dict, caliper_sd: float = 0.5, match_score: bool = False,
               allow_reuse: bool = False) -> pd.DataFrame:
    """Return one row per positive with columns pos_idx, matched_idx, hardneg_idx, dist (NaN if unmatched).
    Indices refer to `cands.index`. Ambiguous candidates are never used as negatives."""
    cc = std["contrast_col"]
    mu, sd = np.asarray(std["mean"]), np.asarray(std["std"])
    rows = []
    for sid, g in cands.groupby("scan_id"):
        pos = g[g.label == "pos"]
        neg = g[(g.label == "neg") & g[cc].notna()]
        if len(pos) == 0 or len(neg) == 0:
            for i in pos.index:
                rows.append({"scan_id": sid, "pos_idx": i, "matched_idx": np.nan, "hardneg_idx": np.nan, "dist": np.nan})
            continue
        Zp = (_space(pos, cc) - mu) / sd
        Zn = (_space(neg, cc) - mu) / sd
        if match_score:
            Zp = np.c_[Zp, pos.max_prob.values / 0.25]
            Zn = np.c_[Zn, neg.max_prob.values / 0.25]
        D = np.sqrt(((Zp[:, None, :] - Zn[None, :, :]) ** 2).sum(-1))
        D[~np.isfinite(D)] = np.inf
        used = np.zeros(len(neg), bool)
        # greedy matching, closest pairs first (positives with NaN contrast stay unmatched)
        order = np.argsort(D.min(1))
        match = {}
        for pi in order:
            d = np.where(used & (not allow_reuse), np.inf, D[pi])
            j = int(np.argmin(d))
            if d[j] <= caliper_sd:
                match[pi] = (j, float(d[j]))
                used[j] = not allow_reuse
        # hard negatives: highest detector score, assigned to matched positives in score order
        hn_order = list(np.argsort(-neg.max_prob.values))
        hused = np.zeros(len(neg), bool)
        for pi in range(len(pos)):
            r = {"scan_id": sid, "pos_idx": pos.index[pi], "matched_idx": np.nan, "hardneg_idx": np.nan, "dist": np.nan}
            if pi in match:
                j, dist = match[pi]
                r.update(matched_idx=neg.index[j], dist=dist)
                free = [k for k in hn_order if not hused[k]] or hn_order
                k = free[0]
                hused[k] = True
                r["hardneg_idx"] = neg.index[k]
            rows.append(r)
    return pd.DataFrame(rows)


def smd(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    return float((a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2 + 1e-12))


def balance_report(cands: pd.DataFrame, pairs: pd.DataFrame, contrast_col: str) -> pd.DataFrame:
    p = pairs.dropna(subset=["matched_idx"])
    pos = cands.loc[p.pos_idx]
    out = []
    for strat in ("matched", "hardneg"):
        neg = cands.loc[p[f"{strat}_idx"].astype(int)]
        out.append({"strategy": strat, "n_pairs": len(p),
                    "smd_log_volume": smd(np.log10(pos.volume_mm3), np.log10(neg.volume_mm3)),
                    "smd_contrast": smd(pos[contrast_col], neg[contrast_col]),
                    "smd_detector_score": smd(pos.max_prob, neg.max_prob)})
    total = len(pairs)
    rep = pd.DataFrame(out)
    rep["match_rate"] = len(p) / max(total, 1)
    rep["patients_with_pairs"] = cands.loc[p.pos_idx, "patient_id"].nunique()
    return rep
