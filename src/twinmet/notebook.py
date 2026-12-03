"""Helpers for running stages across several Kaggle / Colab sessions.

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
import sys
import time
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


def launch(args: list[str], log: str | Path, env_extra: dict | None = None) -> subprocess.Popen:
    """Start `python -m twinmet.cli ...` in the background, logging to a file."""
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, **(env_extra or {}))
    f = open(log, "a")
    # own process group so that stopping also stops the nnUNetv2_train grandchild
    return subprocess.Popen([sys.executable, "-m", "twinmet.cli", *args], stdout=f, stderr=subprocess.STDOUT,
                            env=env, start_new_session=True)


def _stop(p: subprocess.Popen) -> None:
    import signal
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except (AttributeError, ProcessLookupError, PermissionError):
        p.terminate()


def wait(procs: list[subprocess.Popen], logs: list[str | Path], every: int = 300, max_hours: float = 11.3) -> None:
    """Block (printing log tails) until all processes end or the time budget is reached.
    Kaggle kills a session at 12 h; stopping at ~11.3 h leaves time for the output to be saved."""
    t0 = time.time()
    while any(p.poll() is None for p in procs):
        if time.time() - t0 > max_hours * 3600:
            print("time budget reached -> stopping (resume next session with the same cell)")
            for p in procs:
                _stop(p)
            break
        time.sleep(every)
        for lg in logs:
            lines = Path(lg).read_text(errors="ignore").splitlines()[-3:]
            print(f"--- {Path(lg).name}:", *lines, sep="\n")
    print("exit codes:", [p.poll() for p in procs])


def gpu_info() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        return "no GPU"
