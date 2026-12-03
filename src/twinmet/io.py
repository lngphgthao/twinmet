"""Volume I/O. Arrays are always (z, y, x) as returned by SimpleITK; spacing is (sz, sy, sx) in mm.

nnU-Net v2 (SimpleITKIO) uses the same axis order, so probability maps it writes line up with
arrays loaded here.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class Volume:
    array: np.ndarray            # (z, y, x)
    spacing: tuple[float, float, float]   # (sz, sy, sx) mm
    origin: tuple[float, float, float]    # SimpleITK (x, y, z)
    direction: tuple[float, ...]          # SimpleITK 9-tuple

    @property
    def voxel_mm3(self) -> float:
        return float(np.prod(self.spacing))

    def index_to_physical(self, zyx: np.ndarray) -> np.ndarray:
        """(N,3) voxel indices (z,y,x) -> (N,3) physical LPS coordinates (x,y,z) in mm."""
        zyx = np.atleast_2d(np.asarray(zyx, dtype=float))
        xyz = zyx[:, ::-1] * np.asarray(self.spacing[::-1])
        D = np.asarray(self.direction).reshape(3, 3)
        return (D @ xyz.T).T + np.asarray(self.origin)


def read(path: str | Path, dtype=np.float32) -> Volume:
    import SimpleITK as sitk

    img = sitk.ReadImage(str(path))
    arr = sitk.GetArrayFromImage(img).astype(dtype, copy=False)
    return Volume(arr, tuple(img.GetSpacing()[::-1]), tuple(img.GetOrigin()), tuple(img.GetDirection()))


def write(array: np.ndarray, ref: Volume, path: str | Path) -> None:
    import SimpleITK as sitk

    img = sitk.GetImageFromArray(array)
    img.SetSpacing(ref.spacing[::-1])
    img.SetOrigin(ref.origin)
    img.SetDirection(ref.direction)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(img, str(path), useCompression=True)


def binarize_labels(seg: np.ndarray, lesion_labels) -> np.ndarray:
    if lesion_labels == "nonzero" or lesion_labels is None:
        return seg > 0
    return np.isin(seg, list(lesion_labels))


def brain_mask(image: np.ndarray, seg: np.ndarray | None = None) -> np.ndarray:
    """Brain mask for skull-stripped data (background exactly 0). Falls back to an Otsu-style
    threshold + largest component when the background is not zero (e.g. non-stripped data;
    for those run HD-BET first, see README)."""
    from scipy import ndimage as ndi

    m = image != 0
    if m.mean() > 0.95:  # background not zeroed
        thr = np.percentile(image, 60)
        m = image > thr
        lab, n = ndi.label(m)
        if n > 0:
            sizes = ndi.sum(m, lab, range(1, n + 1))
            m = lab == (1 + int(np.argmax(sizes)))
        m = ndi.binary_fill_holes(ndi.binary_closing(m, iterations=3))
    if seg is not None:
        m |= seg > 0
    return m


def zscore_in_mask(image: np.ndarray, mask: np.ndarray, clip: float = 5.0) -> np.ndarray:
    vals = image[mask]
    mu, sd = float(vals.mean()), float(vals.std() + 1e-6)
    out = (image - mu) / sd
    out[~mask] = 0.0
    return np.clip(out, -clip, clip).astype(np.float32)
