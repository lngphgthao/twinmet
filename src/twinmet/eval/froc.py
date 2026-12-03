"""FROC, sensitivity at a fixed FP/scan, lesion Dice and patient-level paired bootstrap (§6).

Reading rule (locked in the proposal): sensitivity at k FP/scan = highest sensitivity among
thresholds whose FP/scan <= k; no interpolation / extrapolation. FP = unmatched predictions of
any size; sensitivity denominator = all reference lesions in the size group (missed candidates
included).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .matching import ScanEval, match


@dataclass
class FrocTable:
    thresholds: np.ndarray        # (T,) descending
    tp: dict                      # group -> (S, T) int
    n_gt: dict                    # group -> (S,) int
    fp: np.ndarray                # (S, T) int
    scan_ids: list
    patient_ids: list

    def curve(self, group: str = "small", w: np.ndarray | None = None):
        w = np.ones(len(self.scan_ids)) if w is None else w
        sens = (w @ self.tp[group]) / max(w @ self.n_gt[group], 1e-9)
        fps = (w @ self.fp) / max(w.sum(), 1e-9)
        return fps, sens

    def sens_at(self, fp_target: float, group: str = "small", w: np.ndarray | None = None):
        fps, sens = self.curve(group, w)
        ok = fps <= fp_target + 1e-12
        if not ok.any():
            return 0.0, 0.0, np.inf
        i = np.flatnonzero(ok)[np.argmax(sens[ok])]
        return float(sens[i]), float(fps[i]), float(self.thresholds[i])


def size_groups(vol: np.ndarray, small_mm3: float) -> dict:
    return {"all": np.ones_like(vol, bool), "small": vol < small_mm3, "large": vol >= small_mm3}


def threshold_grid(scans: list[ScanEval], max_points: int = 1500) -> np.ndarray:
    s = np.unique(np.concatenate([se.pred_score for se in scans] + [np.array([np.inf])]))
    if len(s) > max_points:
        s = np.unique(np.quantile(s[np.isfinite(s)], np.linspace(0, 1, max_points)))
        s = np.append(s, np.inf)
    return np.sort(s)[::-1]  # descending; first = +inf -> zero predictions


def build_froc(scans: list[ScanEval], small_mm3: float = 100.0, criterion: str = "iou0.10",
               thresholds: np.ndarray | None = None) -> FrocTable:
    T = threshold_grid(scans) if thresholds is None else np.sort(np.asarray(thresholds))[::-1]
    S = len(scans)
    groups = ("all", "small", "large")
    tp = {g: np.zeros((S, len(T)), np.int32) for g in groups}
    n_gt = {g: np.zeros(S, np.int32) for g in groups}
    fp = np.zeros((S, len(T)), np.int32)
    for i, se in enumerate(scans):
        grp = size_groups(se.gt_volume_mm3, small_mm3)
        for g in groups:
            n_gt[g][i] = grp[g].sum()
        u = np.unique(se.pred_score)[::-1]
        if len(u) == 0:
            continue
        res = []
        for t in u:  # only thresholds where this scan's prediction set changes
            keep = se.pred_score >= t
            m = match(se, keep, criterion)
            hit = m >= 0
            res.append(([int((hit & grp[g]).sum()) for g in groups], int(keep.sum() - hit.sum())))
        # global threshold t -> smallest scan score u_j >= t (u is descending)
        j = np.searchsorted(-u, -T, side="right") - 1   # index of last u_j >= t
        valid = j >= 0
        for k, g in enumerate(groups):
            vals = np.array([r[0][k] for r in res])
            tp[g][i, valid] = vals[j[valid]]
        fpv = np.array([r[1] for r in res])
        fp[i, valid] = fpv[j[valid]]
    return FrocTable(T, tp, n_gt, fp, [s.scan_id for s in scans], [s.patient_id for s in scans])


def summary(ft: FrocTable, fp_points=(0.5, 1.0, 2.0), groups=("small", "all")) -> pd.DataFrame:
    rows = []
    for g in groups:
        for k in fp_points:
            s, f, t = ft.sens_at(k, g)
            rows.append({"group": g, "fp_target": k, "sensitivity": s, "fp_achieved": f, "threshold": t,
                         "tp": None, "n_gt": int(ft.n_gt[g].sum())})
            i = np.flatnonzero(ft.thresholds == t)
            if len(i):
                rows[-1]["tp"] = int(ft.tp[g][:, i[0]].sum())
    return pd.DataFrame(rows)


def lesion_table(scans: list[ScanEval], threshold: float, small_mm3: float = 100.0,
                 criterion: str = "iou0.10") -> pd.DataFrame:
    """Per reference lesion at an operating threshold: detected, Dice (0 if missed)."""
    rows = []
    for se in scans:
        m = match(se, se.pred_score >= threshold, criterion)
        for g in range(se.n_gt):
            j = m[g]
            rows.append({"scan_id": se.scan_id, "patient_id": se.patient_id, "gt": g + 1,
                         "volume_mm3": se.gt_volume_mm3[g], "max_extent_mm": se.gt_extent_mm[g],
                         "small": se.gt_volume_mm3[g] < small_mm3, "detected": j >= 0,
                         "dice": float(se.dice[g, j]) if j >= 0 else 0.0,
                         "score": float(se.pred_score[j]) if j >= 0 else np.nan})
    return pd.DataFrame(rows)


def operating_point(scans: list[ScanEval], threshold: float, criterion: str = "iou0.10") -> dict:
    """Sensitivity / FP-per-scan / precision at a threshold locked on validation."""
    tp = fp = n = 0
    for se in scans:
        keep = se.pred_score >= threshold
        m = match(se, keep, criterion)
        tp += int((m >= 0).sum()); n += se.n_gt; fp += int(keep.sum() - (m >= 0).sum())
    return {"threshold": threshold, "sensitivity": tp / max(n, 1), "fp_per_scan": fp / max(len(scans), 1),
            "precision": tp / max(tp + fp, 1), "tp": tp, "n_gt": n, "fp": fp}


def _patient_weights(patient_ids: list, rng: np.random.Generator, n_boot: int) -> np.ndarray:
    """(n_boot, S) scan weights from resampling patients with replacement (all their scans/lesions)."""
    pids = np.asarray(patient_ids)
    uniq, inv = np.unique(pids, return_inverse=True)
    counts = rng.multinomial(len(uniq), np.full(len(uniq), 1 / len(uniq)), size=n_boot)  # (B, U)
    return counts[:, inv].astype(float)


def bootstrap_sens(ft: FrocTable, fp_target=1.0, group="small", n_boot=2000, seed=0) -> dict:
    W = _patient_weights(ft.patient_ids, np.random.default_rng(seed), n_boot)
    vals = np.array([ft.sens_at(fp_target, group, w)[0] for w in W])
    point = ft.sens_at(fp_target, group)[0]
    return {"point": point, "ci_low": float(np.quantile(vals, .025)), "ci_high": float(np.quantile(vals, .975))}


def bootstrap_diff(ft_a: FrocTable, ft_b: FrocTable, fp_target=1.0, group="small", n_boot=2000,
                   seed=0) -> dict:
    """Paired patient bootstrap of sens_a - sens_b (both tables must cover the same scans)."""
    if ft_a.scan_ids != ft_b.scan_ids:
        raise ValueError("FROC tables must be built on the same scans in the same order")
    W = _patient_weights(ft_a.patient_ids, np.random.default_rng(seed), n_boot)
    d = np.array([ft_a.sens_at(fp_target, group, w)[0] - ft_b.sens_at(fp_target, group, w)[0] for w in W])
    point = ft_a.sens_at(fp_target, group)[0] - ft_b.sens_at(fp_target, group)[0]
    return {"diff": point, "ci_low": float(np.quantile(d, .025)), "ci_high": float(np.quantile(d, .975)),
            "p_le_0": float((d <= 0).mean())}
