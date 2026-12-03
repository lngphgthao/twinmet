"""Synthetic T1-post-like volumes for smoke tests and for demoing the pipeline without real data.

Bright small spheres = "metastases", bright tubes = "vessels" (same brightness/size in cross-section),
inside an ellipsoidal "brain" with zero background. Also writes fake detector probability maps in the
locations nnU-Net would use, so every stage after nnU-Net can be exercised on CPU in minutes.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage as ndi


def make_case(rng, shape=(48, 64, 64), n_mets=3, n_vessels=3):
    zz, yy, xx = np.mgrid[:shape[0], :shape[1], :shape[2]]
    c = np.array(shape) / 2
    brain = ((zz - c[0]) / (c[0] - 3)) ** 2 + ((yy - c[1]) / (c[1] - 3)) ** 2 + ((xx - c[2]) / (c[2] - 3)) ** 2 <= 1
    img = np.where(brain, 1.0 + 0.15 * ndi.gaussian_filter(rng.normal(size=shape), 3), 0.0)
    seg = np.zeros(shape, np.uint8)
    inside = np.argwhere(ndi.binary_erosion(brain, iterations=8))
    for _ in range(n_mets):
        p = inside[rng.integers(len(inside))]
        r = rng.uniform(1.2, 4.0)
        m = (zz - p[0]) ** 2 + (yy - p[1]) ** 2 + (xx - p[2]) ** 2 <= r ** 2
        seg[m] = 1
        img[m] = rng.uniform(1.6, 2.2)
    for _ in range(n_vessels):
        p = inside[rng.integers(len(inside))].astype(float)
        d = rng.normal(size=3); d /= np.linalg.norm(d)
        t = np.arange(-12, 13)
        for s in t:
            q = np.round(p + s * d).astype(int)
            if np.all((q >= 1) & (q < np.array(shape) - 1)) and brain[tuple(q)]:
                img[q[0] - 1:q[0] + 1, q[1] - 1:q[1] + 1, q[2] - 1:q[2] + 1] = 1.9
    img = np.where(brain, img + 0.05 * rng.normal(size=shape), 0).astype(np.float32)
    # fake detector: fires on lesions AND vessels (bright), weaker on small lesions
    bright = ndi.gaussian_filter((img > 1.5).astype(float), 0.8)
    prob = np.clip(bright * rng.uniform(0.6, 1.0) + 0.02 * rng.random(shape), 0, 1).astype(np.float32)
    return img, seg, prob


def write_dataset(root, n_patients=12, scans_per_patient=(1, 2), seed=0, spacing=(1.0, 1.0, 1.0)):
    """Writes UCSF-like folders <root>/<pid>_<tp>/<pid>_<tp>_T1post.nii.gz + _seg.nii.gz.
    Returns {scan_id: prob array} so callers can place fake detector outputs."""
    import SimpleITK as sitk

    rng = np.random.default_rng(seed)
    root = Path(root)
    probs = {}
    for p in range(n_patients):
        for t in range(rng.integers(scans_per_patient[0], scans_per_patient[1] + 1)):
            sid = f"{100100 + p}_{'ABC'[t]}"
            img, seg, prob = make_case(rng)
            d = root / sid
            d.mkdir(parents=True, exist_ok=True)
            for arr, name in ((img, "T1post"), (seg, "seg")):
                im = sitk.GetImageFromArray(arr)
                im.SetSpacing(spacing[::-1])
                sitk.WriteImage(im, str(d / f"{sid}_{name}.nii.gz"), useCompression=True)
            probs[sid] = prob
    return probs


def save_prob(prob: np.ndarray, path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, probabilities=np.stack([1 - prob, prob]).astype(np.float16))
