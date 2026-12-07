"""Per-scan cache built from a detector probability map.

For every scan we store (inside the brain bounding box, so ~5-8 MB per scan):
    cache/<scan>/img.npy     float16 z-scored T1-post (brain-masked)
    cache/<scan>/cand.npy    uint16 candidate label map
    cache/<scan>/meta.json   spacing, bbox, original shape
and return a candidate table (labels + hand-crafted features) and the evaluation geometry
(ScanEval) so that every scoring method can be evaluated on the same candidate masks.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import candidates as C
from . import features, io
from .eval.matching import prepare_scan


def brain_bbox(mask: np.ndarray, margin: int = 8) -> tuple[slice, ...]:
    idx = np.argwhere(mask)
    lo = np.maximum(idx.min(0) - margin, 0)
    hi = np.minimum(idx.max(0) + margin + 1, mask.shape)
    return tuple(slice(int(a), int(b)) for a, b in zip(lo, hi))


def process_scan(row, prob: np.ndarray, cache_dir: str | Path, cfg, lesion_labels) -> tuple[pd.DataFrame, pd.DataFrame, object]:
    """row needs scan_id, patient_id, t1post, seg (may be None for unlabeled data)."""
    ccfg, kcfg = cfg["candidates"], cfg["contrast"]
    img = io.read(row.t1post)
    gt = None
    if isinstance(row.seg, str) and row.seg:
        gt = io.binarize_labels(io.read(row.seg, dtype=np.int16).array, lesion_labels)
    if prob.shape != img.array.shape:
        raise ValueError(f"{row.scan_id}: prob {prob.shape} != image {img.array.shape}")
    brain = io.brain_mask(img.array)
    norm = io.zscore_in_mask(img.array, brain)
    sp = img.spacing

    cand_lab, cands = C.extract(prob * brain, sp, **C.extract_kwargs(ccfg))
    if gt is not None:
        cands, les = C.label_candidates(cand_lab, cands, gt, sp, pos_iou=ccfg["pos_iou"],
                                        ambiguous_dilate_mm=ccfg["ambiguous_dilate_mm"])
    else:
        cands["label"], cands["gt"], cands["iou"], cands["gt_volume_mm3"] = "unknown", 0, np.nan, np.nan
        les = pd.DataFrame(columns=["gt", "volume_mm3", "max_extent_mm", "covered"])
    feats = features.candidate_features(norm, brain, cand_lab, cands, sp, radii=kcfg["radii_mm"],
                                        mad_floor=kcfg["mad_floor"], min_ring_voxels=kcfg["min_ring_voxels"])
    if len(cands):
        cands = cands.merge(feats, on="cand", how="left")
    cands.insert(0, "scan_id", row.scan_id)
    cands.insert(1, "patient_id", row.patient_id)
    les.insert(0, "scan_id", row.scan_id)

    geom = prepare_scan(row.scan_id, row.patient_id, gt if gt is not None else np.zeros_like(brain),
                        cand_lab, cands["max_prob"].values if len(cands) else np.zeros(0),
                        cands[["peak_z", "peak_y", "peak_x"]].values if len(cands) else np.zeros((0, 3)), sp)

    bb = brain_bbox(brain)
    d = Path(cache_dir) / str(row.scan_id)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "img.npy", norm[bb].astype(np.float16))
    np.save(d / "cand.npy", cand_lab[bb].astype(np.uint16))
    with open(d / "meta.json", "w") as f:
        json.dump({"spacing": list(sp), "bbox": [[s.start, s.stop] for s in bb],
                   "shape": list(norm.shape), "scan_id": str(row.scan_id)}, f)
    return cands, les, geom


def load_cached(cache_dir: str | Path, scan_id: str, mmap: bool = True):
    d = Path(cache_dir) / str(scan_id)
    mode = "r" if mmap else None
    with open(d / "meta.json") as f:
        meta = json.load(f)
    return np.load(d / "img.npy", mmap_mode=mode), np.load(d / "cand.npy", mmap_mode=mode), meta


def sweep_scan(row, prob: np.ndarray, cfg, lesion_labels, thresholds) -> pd.DataFrame:
    """Candidate-stage numbers of one labelled scan at several proposal thresholds (no cache written):
    candidates, unmatched candidates (no lesion with IoU >= pos_iou, counted one-to-one) and lesions hit."""
    ccfg = cfg["candidates"]
    img = io.read(row.t1post)
    gt = io.binarize_labels(io.read(row.seg, dtype=np.int16).array, lesion_labels)
    if prob.shape != img.array.shape:
        raise ValueError(f"{row.scan_id}: prob {prob.shape} != image {img.array.shape}")
    brain = io.brain_mask(img.array)
    sp = img.spacing
    rows = []
    for t in thresholds:
        lab, cands = C.extract(prob * brain, sp, **C.extract_kwargs(ccfg, threshold=t))
        cands, les = C.label_candidates(lab, cands, gt, sp, pos_iou=ccfg["pos_iou"],
                                        ambiguous_dilate_mm=ccfg["ambiguous_dilate_mm"])
        hit = set(cands.loc[cands.iou >= ccfg["pos_iou"], "gt"].astype(int)) if len(cands) else set()
        hit_mask = les["gt"].isin(hit) if len(les) else pd.Series(dtype=bool)
        small = les.volume_mm3 < cfg["data"]["small_lesion_mm3"] if len(les) else pd.Series(dtype=bool)
        rows.append({"scan_id": row.scan_id, "threshold": float(t), "n_cands": len(cands),
                     "n_unmatched": len(cands) - len(hit), "n_all": len(les), "hit_all": int(hit_mask.sum()),
                     "n_small": int(small.sum()), "hit_small": int((hit_mask & small).sum())})
    return pd.DataFrame(rows)
