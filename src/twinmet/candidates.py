"""Stage-1 candidates from a detector probability map (proposal §4.1).

prob >= low threshold -> 26-connected components -> split components with several well-separated
probability peaks (watershed) -> one candidate per region with its peak, mask and statistics.
Candidates are then labelled positive / negative / ambiguous against the reference mask.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from . import lesions


def _ellipsoid_footprint(radius_mm: float, spacing) -> np.ndarray:
    r = [max(1, int(round(radius_mm / s))) for s in spacing]
    zz, yy, xx = np.ogrid[-r[0]:r[0] + 1, -r[1]:r[1] + 1, -r[2]:r[2] + 1]
    return ((zz * spacing[0]) ** 2 + (yy * spacing[1]) ** 2 + (xx * spacing[2]) ** 2) <= radius_mm ** 2


def extract(prob: np.ndarray, spacing, *, threshold: float = 0.05, min_voxels: int = 2,
            peak_min_distance_mm: float = 4.0, peak_min_prob: float = 0.10,
            connectivity: int = 26) -> tuple[np.ndarray, pd.DataFrame]:
    """Return (candidate label map int32, table). Table columns: cand, peak_z/y/x, max_prob,
    mean_prob, n_voxels, volume_mm3, max_extent_mm, comp (parent component)."""
    from skimage.segmentation import watershed

    comp_lab, n = lesions.components(prob >= threshold, connectivity)
    out = np.zeros(prob.shape, dtype=np.int32)
    fp = _ellipsoid_footprint(peak_min_distance_mm / 2, spacing)
    vox = float(np.prod(spacing))
    rows, next_id = [], 1
    for ci, sl in enumerate(ndi.find_objects(comp_lab), start=1):
        if sl is None:
            continue
        # pad crop so the peak filter sees neighbours
        pad = [max(1, f // 2) for f in fp.shape]
        sl = tuple(slice(max(0, s.start - p), min(dim, s.stop + p)) for s, p, dim in zip(sl, pad, prob.shape))
        m = comp_lab[sl] == ci
        if m.sum() < min_voxels:
            continue
        p = np.where(m, prob[sl], 0.0)
        peaks = (p == ndi.maximum_filter(p, footprint=fp)) & m & (p >= peak_min_prob)
        pk_lab, npk = ndi.label(peaks, structure=lesions.structure(26))  # plateaus -> one marker
        if npk <= 1:
            regions = m.astype(np.int32)
        else:
            regions = watershed(-p, markers=pk_lab, mask=m)
        for r in range(1, int(regions.max()) + 1):
            rm = regions == r
            nv = int(rm.sum())
            if nv < min_voxels:
                continue
            pr = np.where(rm, p, -1)
            pk = np.unravel_index(int(np.argmax(pr)), pr.shape)
            idx = np.argwhere(rm)
            ext = ((idx.max(0) - idx.min(0) + 1) * np.asarray(spacing)).max()
            out[sl][rm] = next_id
            rows.append({"cand": next_id, "comp": ci,
                         "peak_z": pk[0] + sl[0].start, "peak_y": pk[1] + sl[1].start, "peak_x": pk[2] + sl[2].start,
                         "max_prob": float(p[pk]), "mean_prob": float(p[rm].mean()),
                         "n_voxels": nv, "volume_mm3": nv * vox, "max_extent_mm": float(ext)})
            next_id += 1
    cols = ["cand", "comp", "peak_z", "peak_y", "peak_x", "max_prob", "mean_prob", "n_voxels",
            "volume_mm3", "max_extent_mm"]
    return out, pd.DataFrame(rows, columns=cols)


def overlap_table(gt_lab: np.ndarray, pred_lab: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Intersection matrix I[g-1, p-1] and component sizes, via one bincount over the volume."""
    ng, npred = int(gt_lab.max()), int(pred_lab.max())
    gsz = np.bincount(gt_lab.ravel(), minlength=ng + 1)[1:]
    psz = np.bincount(pred_lab.ravel(), minlength=npred + 1)[1:]
    both = (gt_lab > 0) & (pred_lab > 0)
    inter = np.zeros((ng, npred), dtype=np.int64)
    if both.any():
        pairs = (gt_lab[both].astype(np.int64) - 1) * npred + (pred_lab[both].astype(np.int64) - 1)
        inter = np.bincount(pairs, minlength=ng * npred).reshape(ng, npred)
    return inter, gsz, psz


def label_candidates(cand_lab: np.ndarray, cands: pd.DataFrame, gt_mask: np.ndarray, spacing, *,
                     pos_iou: float = 0.10, ambiguous_dilate_mm: float = 2.0,
                     connectivity: int = 26) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Add columns label in {pos, neg, ambiguous}, gt (matched lesion id), gt_volume_mm3, iou.
    Also return a per-lesion table with candidate-stage recall (covered = any positive candidate)."""
    gt_lab, ng = lesions.components(gt_mask, connectivity)
    gstats = {s["label"]: s for s in lesions.component_stats(gt_lab, ng, spacing)}
    cands = cands.copy()
    if len(cands) and ng:
        inter, gsz, psz = overlap_table(gt_lab, cand_lab)
        union = gsz[:, None] + psz[None, :] - inter
        iou = inter / np.maximum(union, 1)
        cidx = cands.cand.values - 1
        best_g = iou[:, cidx].argmax(0)
        best_iou = iou[best_g, cidx]
        peak_g = gt_lab[cands.peak_z, cands.peak_y, cands.peak_x]
        is_pos = (best_iou >= pos_iou) | (peak_g > 0)
        g = np.where(peak_g > 0, peak_g, best_g + 1)
        r = [max(1, int(np.ceil(ambiguous_dilate_mm / s))) for s in spacing]
        dil = ndi.binary_dilation(gt_mask, structure=np.ones([2 * k + 1 for k in r], bool))
        touched = np.bincount(cand_lab[dil], minlength=int(cand_lab.max()) + 1) > 0
        touches = touched[cands.cand.values]
        cands["iou"] = best_iou
        cands["gt"] = np.where(is_pos, g, 0)
        cands["label"] = np.where(is_pos, "pos", np.where(touches, "ambiguous", "neg"))
        cands["gt_volume_mm3"] = [gstats[k]["volume_mm3"] if k else np.nan for k in cands["gt"]]
    else:
        cands["iou"], cands["gt"], cands["label"], cands["gt_volume_mm3"] = 0.0, 0, "neg", np.nan
    covered = set(cands.loc[cands.label == "pos", "gt"].astype(int))
    les = pd.DataFrame([{"gt": k, "volume_mm3": s["volume_mm3"], "max_extent_mm": s["max_extent_mm"],
                         "covered": k in covered} for k, s in gstats.items()])
    return cands, les
