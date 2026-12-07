"""Inference for one T1-post volume + Gradio demo (research illustration, not for diagnosis).

    upload NIfTI -> nnU-Net ensemble probabilities -> candidates -> two-branch scorer (cell D)
    -> table (position mm, volume, detector score, scorer score) + 3-plane views + mask download
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import io
from .cache import process_scan


class Analyzer:
    def __init__(self, cfg, nnunet_model_dir: str | Path, scorer_ckpt: str | Path | None, folds=(0, 1),
                 checkpoint="checkpoint_final.pth", device=None):
        import torch
        from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor

        self.cfg = cfg
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.pred = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True,
                                    device=self.dev, verbose=False, allow_tqdm=False)
        self.pred.initialize_from_trained_model_folder(str(nnunet_model_dir), use_folds=tuple(folds),
                                                       checkpoint_name=checkpoint)
        self.scorer = None
        if scorer_ckpt:
            from .scorer.train import load_model
            self.scorer, _ = load_model(scorer_ckpt, cfg, str(self.dev))

    def probabilities(self, path: str) -> np.ndarray:
        from nnunetv2.imageio.simpleitk_reader_writer import SimpleITKIO

        data, props = SimpleITKIO().read_images([path])
        _, prob = self.pred.predict_single_npy_array(data, props, None, None, True)
        return prob[1].astype(np.float32)

    def analyze(self, path: str, threshold: float | None = None) -> tuple[pd.DataFrame, np.ndarray, io.Volume, np.ndarray]:
        from .scorer.train import predict

        vol = io.read(path)
        prob = self.probabilities(path)
        tmp = Path(tempfile.mkdtemp(prefix="twinmet_"))
        row = SimpleNamespace(scan_id="upload", patient_id="upload", t1post=path, seg=None)
        from .pipeline import candidate_threshold
        t = candidate_threshold(self.cfg)                # 'auto' -> the value locked on validation
        cfg = dict(self.cfg, candidates=dict(self.cfg["candidates"], prob_threshold=0.05 if t is None else t))
        cands, _, _ = process_scan(row, prob, tmp, cfg, "nonzero")
        if self.scorer is not None and len(cands):
            cands["score"] = predict(self.scorer, cands, tmp, self.cfg, "context", self.dev, num_workers=0)
        else:
            cands["score"] = cands.get("max_prob", pd.Series(dtype=float))
        from .cache import load_cached
        _, cand_crop, meta = load_cached(tmp, "upload", mmap=False)
        lab = np.zeros(vol.array.shape, np.uint16)
        lab[tuple(slice(a, b) for a, b in meta["bbox"])] = cand_crop
        if len(cands):
            xyz = vol.index_to_physical(cands[["peak_z", "peak_y", "peak_x"]].values)
            cands["x_mm"], cands["y_mm"], cands["z_mm"] = xyz[:, 0].round(1), xyz[:, 1].round(1), xyz[:, 2].round(1)
        cands = cands.sort_values("score", ascending=False).reset_index(drop=True)
        if threshold is not None:
            cands = cands[cands.score >= threshold]
        mask = np.isin(lab, cands.cand.values).astype(np.uint8)
        return cands, lab, vol, mask


def three_plane(vol: np.ndarray, lab: np.ndarray, cand_id: int, center, spacing, half_mm: float = 24.0):
    """RGB figure: axial / coronal / sagittal crops around a candidate with its contour."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c = [int(v) for v in center]
    h = [max(4, int(half_mm / s)) for s in spacing]
    sl = [slice(max(0, c[i] - h[i]), c[i] + h[i]) for i in range(3)]
    views = [(vol[c[0], sl[1], sl[2]], lab[c[0], sl[1], sl[2]] == cand_id, spacing[1] / spacing[2], "axial"),
             (vol[sl[0], c[1], sl[2]], lab[sl[0], c[1], sl[2]] == cand_id, spacing[0] / spacing[2], "coronal"),
             (vol[sl[0], sl[1], c[2]], lab[sl[0], sl[1], c[2]] == cand_id, spacing[0] / spacing[1], "sagittal")]
    fig, ax = plt.subplots(1, 3, figsize=(9, 3.2))
    lo, hi = np.percentile(vol[vol != 0], [1, 99.5]) if (vol != 0).any() else (0, 1)
    for a, (im, m, aspect, name) in zip(ax, views):
        a.imshow(im, cmap="gray", vmin=lo, vmax=hi, aspect=aspect, origin="lower")
        if m.any():
            a.contour(m, levels=[0.5], colors="yellow", linewidths=1.0)
        a.set_title(name); a.axis("off")
    ax[0].plot([2, 2 + 10 / spacing[2]], [2, 2], "w-", lw=2)  # 10 mm scale bar
    fig.tight_layout()
    fig.canvas.draw()
    img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return img


def build_app(analyzer: Analyzer, top_k: int = 8, default_threshold: float = 0.5):
    import gradio as gr

    def run(file, thr):
        path = file if isinstance(file, str) else file.name
        cands, lab, vol, mask = analyzer.analyze(path, thr)
        gallery = [(three_plane(vol.array, lab, int(r.cand), (r.peak_z, r.peak_y, r.peak_x), vol.spacing),
                    f"#{i + 1} score={r.score:.2f} vol={r.volume_mm3:.0f} mm3")
                   for i, r in enumerate(cands.head(top_k).itertuples())]
        out = Path(tempfile.mkdtemp()) / "predicted_mask.nii.gz"
        io.write(mask, vol, out)
        cols = ["score", "max_prob", "volume_mm3", "max_extent_mm", "x_mm", "y_mm", "z_mm"]
        return cands[[c for c in cols if c in cands]].round(3), gallery, str(out)

    with gr.Blocks(title="Small brain metastasis detection (research demo)") as app:
        gr.Markdown("**Research demo - not for clinical use.** Upload a single T1-weighted post-contrast "
                    "volume (.nii.gz). Output: candidate lesions with scores, 3-plane views and a mask.")
        with gr.Row():
            f = gr.File(label="T1-post NIfTI", file_types=[".nii", ".gz"])
            thr = gr.Slider(0, 1, value=default_threshold, step=0.01, label="score threshold (locked on validation)")
        btn = gr.Button("Analyze")
        table = gr.Dataframe(label="Candidates")
        gal = gr.Gallery(label="Top candidates", columns=2, height="auto")
        dl = gr.File(label="Predicted mask")
        btn.click(run, [f, thr], [table, gal, dl])
    return app
