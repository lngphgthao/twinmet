"""Hand-crafted per-candidate features.

* Robust core-vs-ring contrast (proposal §4.2):
      C_r(x) = [mean(I in ball r) - median(I in ring r..2r)] / [1.4826 * MAD(I in ring) + eps]
  computed on the brain-masked, z-scored T1-post. Also reports ring brain-coverage and ring
  heterogeneity so unreliable contrasts (ring touching CSF / outside brain) can be flagged.
* Shape / intensity features for the Girish-style cheap filter baseline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import lesions


class _Offsets:
    _cache: dict = {}

    @classmethod
    def get(cls, r_mm: float, spacing) -> tuple[np.ndarray, np.ndarray]:
        key = (round(r_mm, 3), tuple(round(s, 4) for s in spacing))
        if key not in cls._cache:
            outer = lesions.sphere_offsets(2 * r_mm, spacing)
            d = np.sqrt(((outer * np.asarray(spacing)) ** 2).sum(1))
            cls._cache[key] = (outer[d <= r_mm], outer[d > r_mm])
        return cls._cache[key]


def _gather(vol: np.ndarray, center, offs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = offs + np.asarray(center, int)
    inside = np.all((idx >= 0) & (idx < vol.shape), axis=1)
    idx = idx[inside]
    return vol[idx[:, 0], idx[:, 1], idx[:, 2]], inside


def contrast_at(img: np.ndarray, brain: np.ndarray, center, r_mm: float, spacing,
                mad_floor: float = 0.05, min_ring_voxels: int = 20, eps: float = 1e-6) -> dict:
    core_off, ring_off = _Offsets.get(r_mm, spacing)
    core, _ = _gather(img, center, core_off)
    ring_all, _ = _gather(img, center, ring_off)
    ring_brain, _ = _gather(brain, center, ring_off)
    ring = ring_all[ring_brain.astype(bool)]
    frac_brain = float(ring_brain.mean()) if len(ring_brain) else 0.0
    if len(ring) < min_ring_voxels or len(core) == 0:
        return {f"C{r_mm:g}": np.nan, f"ring_brain{r_mm:g}": frac_brain, f"ring_iqr{r_mm:g}": np.nan}
    med = np.median(ring)
    mad = np.median(np.abs(ring - med))
    c = (core.mean() - med) / (max(1.4826 * mad, mad_floor) + eps)
    q75, q25 = np.percentile(ring, [75, 25])
    return {f"C{r_mm:g}": float(c), f"ring_brain{r_mm:g}": frac_brain, f"ring_iqr{r_mm:g}": float(q75 - q25)}


def shape_features(cand_lab: np.ndarray, cand_id: int, bbox_slices, spacing) -> dict:
    """PCA elongation / flatness of the candidate mask (tubular vessels -> elongated)."""
    sub = cand_lab[bbox_slices] == cand_id
    idx = np.argwhere(sub) * np.asarray(spacing)
    if len(idx) < 4:
        return {"elongation": 1.0, "flatness": 1.0, "sphericity_proxy": 1.0}
    ev = np.sort(np.linalg.eigvalsh(np.cov(idx.T)))[::-1] + 1e-6
    return {"elongation": float(np.sqrt(ev[0] / ev[1])), "flatness": float(np.sqrt(ev[1] / ev[2])),
            "sphericity_proxy": float(np.sqrt(ev[2] / ev[0]))}


def candidate_features(img: np.ndarray, brain: np.ndarray, cand_lab: np.ndarray, cands: pd.DataFrame,
                       spacing, radii=(1.5, 3.0, 5.0), mad_floor=0.05, min_ring_voxels=20) -> pd.DataFrame:
    from scipy import ndimage as ndi

    objs = ndi.find_objects(cand_lab)
    rows = []
    for r in cands.itertuples():
        c = (r.peak_z, r.peak_y, r.peak_x)
        f = {"cand": r.cand}
        for rad in radii:
            f.update(contrast_at(img, brain, c, rad, spacing, mad_floor, min_ring_voxels))
        sl = objs[r.cand - 1]
        vals = img[sl][cand_lab[sl] == r.cand]
        f.update(int_mean=float(vals.mean()), int_max=float(vals.max()), int_std=float(vals.std()),
                 peak_intensity=float(img[c]))
        f.update(shape_features(cand_lab, r.cand, sl, spacing))
        # distance to brain surface (mm): vessels / dura often sit at the surface
        rows.append(f)
    feats = pd.DataFrame(rows)
    if len(cands):
        dist = ndi.distance_transform_edt(brain, sampling=spacing)
        feats["depth_mm"] = dist[cands.peak_z.values, cands.peak_y.values, cands.peak_x.values]
    return feats
