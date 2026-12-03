"""Two concentric crops around each candidate peak (proposal §4.3 step 4).

core    : `core_mm` cube resampled to core_voxels^3   (fine detail, default 16 mm @ 0.5 mm)
context : `context_mm` cube resampled to context_voxels^3 (3D course of structures, 48 mm @ 1.5 mm)

Channels: z-scored image and the candidate's own detector mask (other candidates are not shown).
`fov="core"` (cells A/B) zeroes the context crop outside the central core cube, so the network has
identical capacity and resolution but no information beyond the core.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy import ndimage as ndi
from torch.utils.data import Dataset

from ..cache import load_cached


def _rotation(rng: np.random.Generator, max_deg: float) -> np.ndarray:
    a = np.deg2rad(rng.uniform(-max_deg, max_deg, 3))
    cx, cy, cz = np.cos(a); sx, sy, sz = np.sin(a)
    Rz = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def sample_crop(img, cand, cand_id: int, center_vox, spacing, size_mm: float, n_vox: int,
                R: np.ndarray | None = None, flip: np.ndarray | None = None, scale: float = 1.0):
    """Resample a physical cube of side size_mm (axes z,y,x in mm) around center_vox."""
    spacing = np.asarray(spacing, float)
    half = size_mm / 2 * scale
    g = (np.arange(n_vox) + 0.5) / n_vox * 2 * half - half
    pts = np.stack(np.meshgrid(g, g, g, indexing="ij"), 0).reshape(3, -1)  # mm offsets
    if flip is not None:
        pts = pts * flip[:, None]
    if R is not None:
        pts = R @ pts
    coords = pts / spacing[:, None] + np.asarray(center_vox, float)[:, None]
    lo = np.maximum(np.floor(coords.min(1)).astype(int) - 1, 0)
    hi = np.minimum(np.ceil(coords.max(1)).astype(int) + 2, img.shape)
    if np.any(hi <= lo):
        z = np.zeros((n_vox,) * 3, np.float32)
        return z, z.copy()
    sl = tuple(slice(a, b) for a, b in zip(lo, hi))
    sub_i = np.asarray(img[sl], np.float32)
    sub_m = (np.asarray(cand[sl]) == cand_id).astype(np.float32)
    local = coords - lo[:, None]
    im = ndi.map_coordinates(sub_i, local, order=1, mode="constant", cval=0.0)
    mk = ndi.map_coordinates(sub_m, local, order=1, mode="constant", cval=0.0)
    return im.reshape((n_vox,) * 3), mk.reshape((n_vox,) * 3)


class CandidateCrops(Dataset):
    """Items are rows of a candidate table (needs scan_id, cand, peak_z/y/x, and `y` for training)."""

    def __init__(self, table, cache_dir, cfg, fov: str = "context", augment: str = "none",
                 seed: int = 0):
        self.t = table.reset_index(drop=True)
        self.cache_dir = cache_dir
        s = cfg["scorer"]
        self.core_mm, self.ctx_mm = s["core_mm"], s["context_mm"]
        self.core_n, self.ctx_n = s["core_voxels"], s["context_voxels"]
        self.fov, self.augment = fov, augment
        self.seed = seed
        self._vols = {}
        g = (np.arange(self.ctx_n) + 0.5) / self.ctx_n * self.ctx_mm - self.ctx_mm / 2
        inside = np.abs(g) <= self.core_mm / 2
        self.core_box = inside[:, None, None] & inside[None, :, None] & inside[None, None, :]

    def __len__(self):
        return len(self.t)

    def _vol(self, scan_id):
        if scan_id not in self._vols:
            if len(self._vols) > 64:
                self._vols.clear()
            self._vols[scan_id] = load_cached(self.cache_dir, scan_id)
        return self._vols[scan_id]

    def __getitem__(self, i):
        r = self.t.iloc[i]
        img, cand, meta = self._vol(r.scan_id)
        bb0 = np.array([b[0] for b in meta["bbox"]])
        c = np.array([r.peak_z, r.peak_y, r.peak_x], float) - bb0
        sp = meta["spacing"]
        R = flip = None
        scale = 1.0
        # reproducible given torch's global/worker seed, different every call
        rng = np.random.default_rng([self.seed, i, int(torch.randint(0, 2**31 - 1, (1,)).item())])
        if self.augment != "none":
            R = _rotation(rng, 15)
            flip = rng.choice([-1.0, 1.0], 3)
            scale = rng.uniform(0.9, 1.1)
            c = c + rng.uniform(-1, 1, 3) / np.asarray(sp)          # +-1 mm centre jitter
        ci, cm = sample_crop(img, cand, int(r.cand), c, sp, self.core_mm, self.core_n, R, flip, scale)
        xi, xm = sample_crop(img, cand, int(r.cand), c, sp, self.ctx_mm, self.ctx_n, R, flip, scale)
        if self.augment == "geometric_intensity":
            gamma = rng.uniform(-0.15, 0.15)
            ci, xi = ci * (1 + gamma) + rng.normal(0, 0.05, ci.shape), xi * (1 + gamma) + rng.normal(0, 0.05, xi.shape)
        if self.fov == "core":
            xi = np.where(self.core_box, xi, 0.0)
            xm = np.where(self.core_box, xm, 0.0)
        core = torch.from_numpy(np.stack([ci, cm]).astype(np.float32))
        ctx = torch.from_numpy(np.stack([xi, xm]).astype(np.float32))
        y = torch.tensor(float(r.get("y", -1)), dtype=torch.float32)
        return core, ctx, y, i
