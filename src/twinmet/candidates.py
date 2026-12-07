"""Stage-1 candidates from a detector probability map (proposal §4.1).

prob >= low threshold -> 26-connected components -> split a component only where it holds several
h-maxima (peaks that rise at least `peak_h` above the saddle between them and lie at least
`peak_min_distance_mm` apart; watershed) -> one candidate per region with its peak, mask and statistics.

Why h-maxima and not "voxel == local maximum": nnU-Net probabilities saturate at exactly 1.0 inside
most lesions, and the saturated core of a large lesion is often several disconnected patches. A
plain local-maximum test turns every patch into a peak, so one lesion became dozens of candidates
(each extra piece is a false positive for the lesion-level evaluator). An h-maximum is a peak with
a dynamic >= h, so patches separated only by a shallow dip (1.0 -> 0.98 -> 1.0) form one marker.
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


def _markers(p: np.ndarray, m: np.ndarray, spacing, h: float, min_prob: float,
             min_distance_mm: float) -> tuple[np.ndarray, int]:
    """Labelled peak markers inside mask m: h-maxima of p with peak >= min_prob; of two markers
    closer than min_distance_mm only the higher one is kept."""
    from skimage.morphology import local_maxima, reconstruction

    q = np.where(m, p, 0.0).astype(np.float64)
    # h-dome reconstruction: every peak is cut to (its height - h) and lower peaks with a dynamic < h
    # vanish; each remaining regional maximum is ONE connected plateau, even if the top of the peak
    # in q was several disconnected saturated patches.
    rec = reconstruction(np.maximum(q - h, 0.0), q, method="dilation")
    lm = local_maxima(rec, connectivity=3, allow_borders=True)
    lab, n = ndi.label(lm & m & (rec > 0), structure=lesions.structure(26))
    if n <= 1:
        return lab, n
    top = np.asarray(ndi.maximum(p, lab, index=np.arange(1, n + 1)))
    pos = np.asarray(ndi.maximum_position(p, lab, index=np.arange(1, n + 1)), dtype=float) * np.asarray(spacing)
    keep: list[int] = []
    for i in np.argsort(-top, kind="stable"):
        if top[i] < min_prob:
            continue
        if all(np.linalg.norm(pos[i] - pos[j]) >= min_distance_mm for j in keep):
            keep.append(int(i))
    remap = np.zeros(n + 1, np.int32)
    for k, i in enumerate(keep, start=1):
        remap[i + 1] = k
    return remap[lab], len(keep)


def extract(prob: np.ndarray, spacing, *, threshold: float = 0.05, min_voxels: int = 2,
            peak_min_distance_mm: float = 4.0, peak_min_prob: float = 0.10, peak_h: float = 0.2,
            connectivity: int = 26) -> tuple[np.ndarray, pd.DataFrame]:
    """Return (candidate label map int32, table). Table columns: cand, peak_z/y/x, max_prob,
    mean_prob, n_voxels, volume_mm3, max_extent_mm, comp (parent component).
    peak_h=None restores the old plain local-maximum peaks (kept only for comparison)."""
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
        if peak_h is None:
            peaks = (p == ndi.maximum_filter(p, footprint=fp)) & m & (p >= peak_min_prob)
            pk_lab, npk = ndi.label(peaks, structure=lesions.structure(26))  # plateaus -> one marker
        else:
            pk_lab, npk = _markers(p, m, spacing, peak_h, peak_min_prob, peak_min_distance_mm)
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


def extract_kwargs(ccfg: dict, threshold: float | None = None) -> dict:
    """extract() keyword arguments from cfg['candidates'] (threshold given explicitly when 'auto')."""
    t = ccfg["prob_threshold"] if threshold is None else threshold
    return dict(threshold=float(t), min_voxels=ccfg["min_voxels"], peak_min_distance_mm=ccfg["peak_min_distance_mm"],
                peak_min_prob=ccfg["peak_min_prob"], peak_h=ccfg.get("peak_h", 0.2))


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
