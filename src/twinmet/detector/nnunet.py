"""nnU-Net v2 glue: dataset export, custom patient-level folds, commands, trainer install.

Design (proposal §4.1, reduced for a 1-month free-GPU budget):
  * nnU-Net trains ONLY on the `fit` split, with K=2 custom folds grouped by patient.
  * Fold-k validation predictions (`--npz`) are the out-of-fold (OOF) candidates used to train
    the candidate scorer -> the scorer never sees candidates from a detector that trained on them.
  * val / test / BEAMSTER are predicted by the ensemble of the K fold models.
"""
from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from .. import io


def case_name(scan_id: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in str(scan_id))


def install_trainer() -> Path:
    """Copy nnUNetTrainer_Short.py into the installed nnunetv2 package (idempotent)."""
    import nnunetv2

    dst_dir = Path(nnunetv2.__file__).parent / "training" / "nnUNetTrainer" / "variants" / "twinmet"
    dst_dir.mkdir(parents=True, exist_ok=True)
    (dst_dir / "__init__.py").touch()
    dst = dst_dir / "nnUNetTrainer_Short.py"
    shutil.copy(Path(__file__).parent / "nnUNetTrainer_Short.py", dst)
    return dst


def _link_or_copy(src: str, dst: Path) -> None:
    if dst.exists() or dst.is_symlink():
        return
    if str(dst).endswith(".gz") and not str(src).endswith(".gz"):   # plain .nii (e.g. Kaggle un-gzipped it)
        with open(src, "rb") as fi, gzip.open(dst, "wb", compresslevel=1) as fo:
            shutil.copyfileobj(fi, fo)
        return
    try:
        os.symlink(os.path.abspath(src), dst)
    except OSError:
        shutil.copy(src, dst)


def export_dataset(split_df: pd.DataFrame, raw_dir: str | Path, dataset_name: str,
                   lesion_labels, test_splits=("val", "test")) -> Path:
    """Write nnUNet_raw/<dataset_name> with fit cases in imagesTr/labelsTr and the other splits
    in imagesTs_<split>/ (images only). Labels are binarised (metastasis = 1)."""
    root = Path(raw_dir) / dataset_name
    for d in ("imagesTr", "labelsTr"):
        (root / d).mkdir(parents=True, exist_ok=True)
    fit = split_df[split_df.split == "fit"]
    for r in fit.itertuples():
        c = case_name(r.scan_id)
        _link_or_copy(r.t1post, root / "imagesTr" / f"{c}_0000.nii.gz")
        lab_path = root / "labelsTr" / f"{c}.nii.gz"
        if not lab_path.exists():
            seg = io.read(r.seg, dtype=np.int16)
            io.write(io.binarize_labels(seg.array, lesion_labels).astype(np.uint8), seg, lab_path)
    for s in test_splits:
        sub = split_df[split_df.split == s]
        d = root / f"imagesTs_{s}"
        d.mkdir(exist_ok=True)
        for r in sub.itertuples():
            _link_or_copy(r.t1post, d / f"{case_name(r.scan_id)}_0000.nii.gz")
    dataset_json = {
        "channel_names": {"0": "T1post"},          # not "CT" -> per-case z-score normalisation
        "labels": {"background": 0, "metastasis": 1},
        "numTraining": int(len(fit)),
        "file_ending": ".nii.gz",
        "name": dataset_name,
        "description": "UCSF-BMSR T1-post only, binary metastasis label (twinmet/CS406)",
    }
    with open(root / "dataset.json", "w") as f:
        json.dump(dataset_json, f, indent=2)
    return root


def export_images(df: pd.DataFrame, out_dir: str | Path) -> Path:
    """Images-only folder for prediction (e.g. BEAMSTER)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in df.itertuples():
        _link_or_copy(r.t1post, out_dir / f"{case_name(r.scan_id)}_0000.nii.gz")
    return out_dir


def write_splits(split_df: pd.DataFrame, preprocessed_dir: str | Path, dataset_name: str) -> Path:
    """Custom splits_final.json: fold k validates on fit-patients with fold == k."""
    fit = split_df[split_df.split == "fit"]
    folds = []
    for k in sorted(fit.fold.unique()):
        folds.append({"train": [case_name(s) for s in fit.loc[fit.fold != k, "scan_id"]],
                      "val": [case_name(s) for s in fit.loc[fit.fold == k, "scan_id"]]})
    p = Path(preprocessed_dir) / dataset_name / "splits_final.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        json.dump(folds, f, indent=2)
    return p


# ---------------------------------------------------------------- commands
def cmd_plan_preprocess(dataset_id: int, configuration="3d_fullres", num_proc: int = 4) -> list[str]:
    return ["nnUNetv2_plan_and_preprocess", "-d", str(dataset_id), "-c", configuration,
            "--verify_dataset_integrity", "-np", str(num_proc)]


def cmd_train(dataset_id: int, fold: int, configuration="3d_fullres", trainer="nnUNetTrainer_Short",
              resume: bool = False) -> list[str]:
    c = ["nnUNetv2_train", str(dataset_id), configuration, str(fold), "-tr", trainer, "--npz"]
    return c + (["--c"] if resume else [])


def cmd_predict(dataset_id: int, in_dir, out_dir, folds=(0, 1), configuration="3d_fullres",
                trainer="nnUNetTrainer_Short", checkpoint="checkpoint_final.pth", tta: bool = False,
                num_parts: int = 1, part_id: int = 0, npp: int | None = None, nps: int | None = None) -> list[str]:
    """num_parts/part_id split the input folder between GPUs (run once per GPU with its own
    CUDA_VISIBLE_DEVICES); npp/nps = CPU processes for preprocessing / export (nnU-Net default 3)."""
    c = ["nnUNetv2_predict", "-i", str(in_dir), "-o", str(out_dir), "-d", str(dataset_id),
         "-c", configuration, "-tr", trainer, "-f", *map(str, folds), "-chk", checkpoint,
         "--save_probabilities", "--continue_prediction"]
    if num_parts > 1:
        c += ["-num_parts", str(num_parts), "-part_id", str(part_id)]
    if npp is not None:
        c += ["-npp", str(npp)]
    if nps is not None:
        c += ["-nps", str(nps)]
    return c + ([] if tta else ["--disable_tta"])


def current_epoch(log_dir) -> int:
    """Approximate number of epochs done (highest 'Epoch N' line + 1, off by at most one if a
    session was killed mid-epoch); robust to epochs that were logged twice after a resume."""
    import re
    last = -1
    for f in sorted(Path(log_dir).glob("training_log_*.txt")):
        for m in re.findall(r"Epoch (\d+)\s*$", f.read_text(errors="ignore"), flags=re.M):
            last = max(last, int(m))
    return last + 1


def oof_done(results_dir, dataset_name, fold, n_val_cases: int, **kw) -> bool:
    """Fold finished training AND wrote its out-of-fold probability maps."""
    d = fold_dir(results_dir, dataset_name, fold, **kw)
    return (d / "checkpoint_final.pth").exists() and len(list((d / "validation").glob("*.npz"))) >= n_val_cases


def epoch_seconds(log_dir) -> list[float]:
    """Epoch durations parsed from nnU-Net training logs ('Epoch time: 123.4 s')."""
    import re
    out = []
    for f in sorted(Path(log_dir).glob("training_log_*.txt")):
        out += [float(m) for m in re.findall(r"Epoch time: ([\d.]+) s", f.read_text(errors="ignore"))]
    return out


def run(cmd: list[str], env_extra: dict | None = None) -> None:
    env = dict(os.environ, **(env_extra or {}))
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, env=env)


def fold_dir(results_dir, dataset_name, fold, trainer="nnUNetTrainer_Short", plans="nnUNetPlans",
             configuration="3d_fullres") -> Path:
    return Path(results_dir) / dataset_name / f"{trainer}__{plans}__{configuration}" / f"fold_{fold}"


def has_checkpoint(results_dir, dataset_name, fold, **kw) -> str | None:
    d = fold_dir(results_dir, dataset_name, fold, **kw)
    for name in ("checkpoint_final.pth", "checkpoint_latest.pth"):
        if (d / name).exists():
            return name
    return None


def load_probability(npz_path: str | Path, channel: int = 1) -> np.ndarray:
    """nnU-Net --save_probabilities writes (C, z, y, x) in the original image geometry."""
    with np.load(npz_path) as z:
        return z["probabilities"][channel].astype(np.float32)
