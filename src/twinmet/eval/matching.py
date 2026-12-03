"""Lesion-level matching between reference and predicted components (proposal §6).

Each prediction matches at most one reference lesion. At a given score threshold we maximise
first the number of pairs satisfying the criterion (IoU >= 0.10 by default), then the summed IoU
(Hungarian assignment). Alternative criteria for small-lesion robustness: IoU >= 0.25 and
"prediction peak inside the reference mask".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .. import lesions
from ..candidates import overlap_table


@dataclass
class ScanEval:
    scan_id: str
    patient_id: str
    gt_volume_mm3: np.ndarray          # (G,)
    gt_extent_mm: np.ndarray           # (G,)
    pred_score: np.ndarray             # (P,)
    pred_volume_mm3: np.ndarray        # (P,)
    iou: np.ndarray                    # (G, P)
    dice: np.ndarray                   # (G, P)
    peak_in: np.ndarray                # (G, P) bool: prediction peak inside reference lesion g
    meta: dict = field(default_factory=dict)

    @property
    def n_gt(self) -> int:
        return len(self.gt_volume_mm3)


def prepare_scan(scan_id: str, patient_id: str, gt_mask: np.ndarray, pred_lab: np.ndarray,
                 pred_scores: np.ndarray, pred_peaks: np.ndarray, spacing, connectivity: int = 26,
                 meta: dict | None = None) -> ScanEval:
    """pred_lab: int map with ids 1..P; pred_scores[i] / pred_peaks[i] (z,y,x) belong to id i+1."""
    gt_lab, ng = lesions.components(gt_mask, connectivity)
    gstats = lesions.component_stats(gt_lab, ng, spacing)
    P = int(len(pred_scores))
    if pred_lab.max() > P:
        raise ValueError("pred_lab has ids without a score")
    inter, gsz, psz = overlap_table(gt_lab, pred_lab) if ng and P else (
        np.zeros((ng, P), np.int64), np.bincount(gt_lab.ravel(), minlength=ng + 1)[1:],
        np.bincount(pred_lab.ravel(), minlength=P + 1)[1:])
    psz = np.pad(psz, (0, max(0, P - len(psz))))[:P]
    union = gsz[:, None] + psz[None, :] - inter
    iou = inter / np.maximum(union, 1)
    dice = 2 * inter / np.maximum(gsz[:, None] + psz[None, :], 1)
    peak_in = np.zeros((ng, P), bool)
    if P and ng:
        pk = np.asarray(pred_peaks, dtype=int).reshape(-1, 3)
        g_at_peak = gt_lab[pk[:, 0], pk[:, 1], pk[:, 2]]
        for j, g in enumerate(g_at_peak):
            if g:
                peak_in[g - 1, j] = True
    return ScanEval(scan_id, patient_id,
                    np.array([s["volume_mm3"] for s in gstats]), np.array([s["max_extent_mm"] for s in gstats]),
                    np.asarray(pred_scores, float), psz * float(np.prod(spacing)), iou, dice, peak_in, meta or {})


def criterion_ok(se: ScanEval, criterion: str) -> np.ndarray:
    if criterion.startswith("iou"):
        return se.iou >= float(criterion[3:])
    if criterion == "center_in_mask":
        return se.peak_in
    raise ValueError(criterion)


def match(se: ScanEval, keep: np.ndarray, criterion: str = "iou0.10") -> np.ndarray:
    """Return gt_to_pred (G,) with matched prediction index or -1, using predictions where keep."""
    G = se.n_gt
    out = -np.ones(G, dtype=int)
    cols = np.flatnonzero(keep)
    if G == 0 or len(cols) == 0:
        return out
    ok = criterion_ok(se, criterion)[:, cols]
    if not ok.any():
        return out
    W = np.where(ok, 1000.0 + se.iou[:, cols], 0.0)
    r, c = linear_sum_assignment(-W)
    good = ok[r, c]
    out[r[good]] = cols[c[good]]
    return out
