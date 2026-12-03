"""Detect the runtime (Kaggle / Colab / local) and pick default paths."""
from __future__ import annotations

import os
from pathlib import Path


def runtime() -> str:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle/input").exists():
        return "kaggle"
    try:
        import google.colab  # noqa: F401
        return "colab"
    except ImportError:
        return "local"


def _find_dataset_dir(base: Path, keywords: tuple[str, ...]) -> Path | None:
    """Return the first sub-folder of `base` whose name contains any keyword (case-insensitive)."""
    if not base.exists():
        return None
    for p in sorted(base.iterdir()):
        if p.is_dir() and any(k in p.name.lower() for k in keywords):
            return p
    return None


def resolve_paths(paths: dict) -> dict:
    rt = runtime()
    out = dict(paths)
    if out.get("work_dir", "auto") == "auto":
        out["work_dir"] = {
            "kaggle": "/kaggle/working/twinmet_work",
            "colab": "/content/drive/MyDrive/twinmet_work",
            "local": str(Path.cwd() / "twinmet_work"),
        }[rt]
    input_base = {"kaggle": Path("/kaggle/input"), "colab": Path("/content/drive/MyDrive"),
                  "local": Path.cwd() / "data"}[rt]
    if out.get("ucsf_root", "auto") == "auto":
        d = _find_dataset_dir(input_base, ("ucsf", "bmsr"))
        out["ucsf_root"] = str(d) if d else None
    if out.get("beamster_root", "auto") == "auto":
        d = _find_dataset_dir(input_base, ("beamster",))
        out["beamster_root"] = str(d) if d else None
    if out.get("scratch_dir", "auto") == "auto":
        # Large, non-persistent disk for nnU-Net raw/preprocessed data (Kaggle /kaggle/working is
        # capped at ~20 GB and Colab Drive free tier at 15 GB).
        out["scratch_dir"] = {"kaggle": "/tmp/twinmet_scratch",
                              "colab": "/content/twinmet_scratch",
                              "local": out["work_dir"]}[rt]
    out["runtime"] = rt
    Path(out["work_dir"]).mkdir(parents=True, exist_ok=True)
    Path(out["scratch_dir"]).mkdir(parents=True, exist_ok=True)
    return out


def set_nnunet_env(scratch_dir: str | Path, work_dir: str | Path) -> dict[str, str]:
    """nnU-Net v2 reads these three environment variables. Raw/preprocessed data live on scratch;
    trained models (nnUNet_results) live in the persisted work dir so they survive the session."""
    envs = {
        "nnUNet_raw": str(Path(scratch_dir) / "nnUNet_raw"),
        "nnUNet_preprocessed": str(Path(scratch_dir) / "nnUNet_preprocessed"),
        "nnUNet_results": str(Path(work_dir) / "nnUNet_results"),
    }
    for k, v in envs.items():
        Path(v).mkdir(parents=True, exist_ok=True)
        os.environ[k] = v
    return envs
