"""Session helpers for Kaggle / Colab (background training lives in twinmet.experiment).

Kaggle: /kaggle/working is only kept when the notebook is run with "Save Version -> Save & Run All".
To continue in a new session, attach the previous version's output as an input dataset and call
`restore_work_dir(cfg)`, which copies any `twinmet_work` folder found under /kaggle/input into
the writable work dir (newer files are not overwritten).
Colab: work_dir lives on Google Drive, so nothing has to be restored.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path


def restore_work_dir(cfg, input_root: str = "/kaggle/input", skip=("nnUNet_raw", "nnUNet_preprocessed")) -> list[str]:
    dst = Path(cfg["paths"]["work_dir"])
    restored = []
    root = Path(input_root)
    if not root.exists():
        return restored
    for src in root.glob("*/**/twinmet_work"):
        if not src.is_dir():
            continue
        for f in src.rglob("*"):
            rel = f.relative_to(src)
            if f.is_dir() or (rel.parts and rel.parts[0] in skip):
                continue
            t = dst / rel
            if not t.exists() or t.stat().st_mtime < f.stat().st_mtime:
                t.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, t)
        restored.append(str(src))
    print("restored from:", restored or "nothing")
    return restored


def gpu_info() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        return "no GPU"
