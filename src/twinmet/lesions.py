"""Connected-component utilities shared by inventory, candidate extraction and evaluation."""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def structure(connectivity: int = 26) -> np.ndarray:
    return ndi.generate_binary_structure(3, {6: 1, 18: 2, 26: 3}[connectivity])


def components(mask: np.ndarray, connectivity: int = 26) -> tuple[np.ndarray, int]:
    lab, n = ndi.label(mask.astype(bool), structure=structure(connectivity))
    return lab.astype(np.int32), int(n)


def component_stats(lab: np.ndarray, n: int, spacing) -> list[dict]:
    """Volume (mm^3), centroid (z,y,x voxel), bbox and longest axis (mm) per component."""
    if n == 0:
        return []
    vox = float(np.prod(spacing))
    objs = ndi.find_objects(lab)
    out = []
    for i, sl in enumerate(objs, start=1):
        if sl is None:
            continue
        sub = lab[sl] == i
        idx = np.argwhere(sub) + np.array([s.start for s in sl])
        nvox = len(idx)
        extent_mm = (idx.max(0) - idx.min(0) + 1) * np.asarray(spacing)
        out.append({
            "label": i,
            "n_voxels": int(nvox),
            "volume_mm3": nvox * vox,
            "centroid": idx.mean(0).tolist(),
            "bbox": [[s.start, s.stop] for s in sl],
            "max_extent_mm": float(extent_mm.max()),
            "n_slices_z": int(sl[0].stop - sl[0].start),
        })
    return out


def sphere_offsets(radius_mm: float, spacing) -> np.ndarray:
    """Integer (dz,dy,dx) offsets inside an ellipsoid of physical radius `radius_mm`."""
    r = [max(1, int(np.ceil(radius_mm / s))) for s in spacing]
    zz, yy, xx = np.mgrid[-r[0]:r[0] + 1, -r[1]:r[1] + 1, -r[2]:r[2] + 1]
    d2 = (zz * spacing[0]) ** 2 + (yy * spacing[1]) ** 2 + (xx * spacing[2]) ** 2
    keep = d2 <= radius_mm ** 2
    return np.stack([zz[keep], yy[keep], xx[keep]], 1)


def ball_mask_at(shape, center_zyx, radius_mm: float, spacing, inner_mm: float = 0.0) -> np.ndarray:
    """Boolean mask of a (shell) ball around a voxel center, clipped to the volume."""
    c = np.round(np.asarray(center_zyx)).astype(int)
    r = [max(1, int(np.ceil(radius_mm / s))) for s in spacing]
    lo = np.maximum(c - r, 0)
    hi = np.minimum(c + np.array(r) + 1, shape)
    zz, yy, xx = np.ogrid[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]]
    d2 = ((zz - c[0]) * spacing[0]) ** 2 + ((yy - c[1]) * spacing[1]) ** 2 + ((xx - c[2]) * spacing[2]) ** 2
    m = np.zeros(shape, dtype=bool)
    sub = d2 <= radius_mm ** 2
    if inner_mm > 0:
        sub &= d2 > inner_mm ** 2
    m[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = sub
    return m
