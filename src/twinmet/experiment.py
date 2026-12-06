"""One-call experiment runner for the single notebook (and `twinmet run`).

    status(cfg)          -> table of every step: done / what is left
    profile_detector(cfg)-> seconds per nnU-Net epoch on this machine -> GPU-hour estimate
    run(cfg)             -> executes the steps that are not done yet, in order, until the session
                            budget (experiment.session_hours) is used up; re-running the same notebook
                            in the next session continues where it stopped.

Steps (experiment ids refer to the README experiment table):
    inventory   manifests of UCSF (+ BEAMSTER)
    split       locked patient-level split
    detector    nnU-Net folds 0/1 (+ their out-of-fold probability maps)             E0
    candidates  OOF-fit candidates; predict + cache val / test (/ beamster)
    pairs       appearance-matched and hard-negative partners, balance report
    pilot       cell D at each pilot lambda -> lambda chosen on validation           E3
    cells       cells A, B, C, D at the chosen lambda                                 E2
    seeds       optional extra seeds of the cells in scorer.extra_seed_cells          E5
    score       every method scores every candidate of val / test (/ beamster)
    evaluate    FROC, CIs, paired differences, 2x2 interaction, pair accuracy         E1-E6
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import pipeline as pl
from .detector import nnunet as nn

STEPS = ("inventory", "split", "detector", "candidates", "pairs", "pilot", "cells", "seeds", "score", "evaluate")


# ------------------------------------------------------------------ helpers
def _w(cfg, *p) -> Path:
    return Path(cfg["paths"]["work_dir"]).joinpath(*p)


def _sources(cfg) -> list[str]:
    s = list(cfg["experiment"]["sources"])
    if cfg["paths"].get("beamster_root") and "beamster" not in s:
        s.append("beamster")
    return s


def _n_gpus() -> int:
    try:
        import torch
        return torch.cuda.device_count()
    except ImportError:
        return 0


def _mtime(p: Path) -> float:
    return p.stat().st_mtime if p.exists() else -1.0


def _runs_done(cfg, cells, lambdas, seeds) -> list[bool]:
    return [(_w(cfg, "runs", "scorer", pl.run_name(c, l, s), "info.json")).exists()
            for s in seeds for l in lambdas for c in cells]


def chosen_lambda(cfg) -> float | None:
    p = _w(cfg, "runs", "scorer", "chosen_lambda.json")
    return json.load(open(p))["lambda"] if p.exists() else None


def _choose_lambda(cfg) -> float:
    """Pick the pilot lambda with the best validation sensitivity (<100 mm3 @1 FP/scan) and lock it."""
    p = _w(cfg, "runs", "scorer", "chosen_lambda.json")
    if p.exists():
        return json.load(open(p))["lambda"]
    seed = cfg["scorer"]["seeds"][0]
    rows = []
    for lam in cfg["scorer"]["pilot_lambdas"]:
        info = json.load(open(_w(cfg, "runs", "scorer", pl.run_name("D", lam, seed), "info.json")))
        rows.append((info["best_val"], lam))
    best_val, lam = max(rows, key=lambda r: r[0])   # ties -> first in pilot order
    json.dump({"lambda": lam, "pilot": [{"lambda": l, "val_sens_small_1fp": v} for v, l in rows],
               "chosen_on": "validation"}, open(p, "w"), indent=2)
    print(f"chosen lambda = {lam} (val sens small @1FP = {best_val:.3f}); locked in {p}")
    return lam


def _score_stale(cfg, src) -> bool:
    newest = max([_mtime(p) for p in _w(cfg, "runs", "scorer").glob("*/best.pt")] + [-1.0])
    return _mtime(_w(cfg, "scores", f"{src}.csv")) < max(newest, 0.0)


def _eval_stale(cfg, src) -> bool:
    """True when the summary is missing or older than the scores it was computed from."""
    summ = _w(cfg, "results", src, "summary.csv")
    ref = max(_mtime(_w(cfg, "scores", f"{src}.csv")), _mtime(_w(cfg, "scores", "val.csv")))
    return not summ.exists() or _mtime(summ) < ref


# ------------------------------------------------------------------ status
def status(cfg) -> pd.DataFrame:
    rows = []

    def add(step, done, detail=""):
        rows.append({"step": step, "done": bool(done), "detail": detail})

    add("inventory", _w(cfg, "manifests", "ucsf_scans.csv").exists()
        and (not cfg["paths"].get("beamster_root") or _w(cfg, "manifests", "beamster_scans.csv").exists()))
    add("split", _w(cfg, "manifests", "split.csv").exists())
    if _w(cfg, "manifests", "split.csv").exists():
        fs = [pl.fold_status(cfg, k) for k in range(cfg["split"]["oof_folds"])]
        add("detector", all(f["state"] == "done" for f in fs),
            "; ".join(f"fold{f['fold']}: {f['state']} ({f['epochs_logged']}/{cfg['detector']['epochs']} ep)" for f in fs))
    else:
        add("detector", False)
    srcs = ["oof"] + _sources(cfg)
    have = [s for s in srcs if _w(cfg, "candidates", f"{s}.csv").exists()]
    add("candidates", len(have) == len(srcs), f"done: {have}")
    add("pairs", _w(cfg, "pairs", "pairs_oof.csv").exists())
    s0 = cfg["scorer"]["seeds"]
    pd_ = _runs_done(cfg, ["D"], cfg["scorer"]["pilot_lambdas"], s0)
    add("pilot", all(pd_), f"{sum(pd_)}/{len(pd_)} runs; lambda={chosen_lambda(cfg)}")
    lam = chosen_lambda(cfg)
    cd = _runs_done(cfg, ["A", "B", "C", "D"], [lam], s0) if lam is not None else [False] * 4
    add("cells", all(cd), f"{sum(cd)}/4 runs")
    sd = (_runs_done(cfg, cfg["scorer"]["extra_seed_cells"], [lam], cfg["scorer"]["extra_seeds"])
          if lam is not None else [False])
    add("seeds", all(sd), f"{sum(sd)}/{len(sd)} runs (optional)")
    add("score", not any(_score_stale(cfg, s) for s in _sources(cfg))
        and all(_w(cfg, "scores", f"{s}.csv").exists() for s in _sources(cfg)))
    add("evaluate", all(not _eval_stale(cfg, s) for s in _sources(cfg)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ background processes
def _launch(cmd: list[str], log: Path, env_extra: dict) -> subprocess.Popen:
    log.parent.mkdir(parents=True, exist_ok=True)
    f = open(log, "a")
    print("$", " ".join(cmd), f"> {log}", flush=True)
    return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, **env_extra),
                            start_new_session=True)


def _stop(p: subprocess.Popen) -> None:
    try:
        os.killpg(p.pid, signal.SIGTERM)
    except (AttributeError, ProcessLookupError, PermissionError):
        p.terminate()


def _wait(procs, logs, deadline: float, every: int = 600) -> None:
    """Print log tails until all processes end. Hard stop at the deadline (the trainer normally
    exits by itself one epoch after TWINMET_DEADLINE, so this is only a safety net)."""
    while any(p.poll() is None for p in procs):
        if time.time() > deadline:
            print("session budget reached -> stopping background training")
            for p in procs:
                _stop(p)
            break
        time.sleep(min(every, max(5, deadline - time.time())))
        for lg in logs:
            tail = Path(lg).read_text(errors="ignore").splitlines()[-2:]
            print(f"--- {Path(lg).name}:", *tail, sep="\n", flush=True)
    codes = [p.poll() for p in procs]
    print("exit codes:", codes)
    if any(c not in (0, None, -signal.SIGTERM) for c in codes):
        raise RuntimeError(f"a training process failed, see logs {logs}")


def _run_folds(cfg, folds: list[int], deadline: float, extra_env: dict | None = None,
               log_tag: str = "nnunet") -> None:
    """Train folds on all GPUs in parallel (one fold per GPU), in waves if folds > GPUs."""
    n = max(1, _n_gpus())
    cpus = os.cpu_count() or 4
    for i in range(0, len(folds), n):
        wave = folds[i:i + n]
        procs, logs = [], []
        for g, k in enumerate(wave):
            c = pl.detector_command(cfg, k, gpu=g)
            if c is None:
                continue
            cmd, env = c
            env.update({"nnUNet_n_proc_DA": str(max(1, cpus // len(wave) - 1)),
                        "TWINMET_DEADLINE": str(deadline - 3600)})  # leave ~1 h for the OOF validation
            env.update(extra_env or {})
            log = _w(cfg, "logs", f"{log_tag}_fold{k}.log")
            procs.append(_launch(cmd, log, env)); logs.append(log)
        if procs:
            _wait(procs, logs, deadline)
        if time.time() > deadline - 1800:
            return


# ------------------------------------------------------------------ profiling
def profile_detector(cfg, epochs: int = 3) -> pd.DataFrame:
    """Train every fold for `epochs` epochs (in parallel on all GPUs, as in the real run) into a
    throw-away results folder and report seconds per epoch -> estimated hours for the full run."""
    run(cfg, steps=["inventory", "split"])          # nnU-Net export needs manifests/split.csv
    pl.nnunet_prepare(cfg, num_proc=os.cpu_count() or 4)
    prof = Path(cfg["paths"]["scratch_dir"]) / "profile_results"
    folds = list(range(cfg["split"]["oof_folds"]))
    procs, logs = [], []
    n = max(1, _n_gpus())
    d = cfg["detector"]
    for k in folds[:n]:
        env = dict(pl._trainer_env(cfg), CUDA_VISIBLE_DEVICES=str(k))   # same settings as the real run
        cmd = nn.cmd_train(d["dataset_id"], k, d["configuration"], d["trainer"])
        env.update({"nnUNet_results": str(prof), "TWINMET_EXIT_AFTER": str(epochs),
                    "nnUNet_n_proc_DA": str(max(1, (os.cpu_count() or 4) // min(n, len(folds)) - 1))})
        log = _w(cfg, "logs", f"profile_fold{k}.log")
        procs.append(_launch(cmd, log, env)); logs.append(log)
    _wait(procs, logs, time.time() + 3 * 3600, every=120)
    rows = []
    for k in folds[:n]:
        sec = nn.epoch_seconds(nn.fold_dir(prof, d["dataset_name"], k, d["trainer"], configuration=d["configuration"]))
        steady = float(np.median(sec[1:])) if len(sec) > 1 else (sec[0] if sec else float("nan"))
        rows.append({"fold": k, "epochs_measured": len(sec), "sec_per_epoch": steady,
                     "hours_for_full_run": steady * d["epochs"] / 3600,
                     "parallel_folds": min(n, len(folds))})
    out = pd.DataFrame(rows)
    out.to_csv(_w(cfg, "logs", "profile_detector.csv"), index=False)
    print(out.round(2).to_string(index=False))
    print("Note: each fold also needs ~0.5-1 h for its out-of-fold validation (no TTA).")
    return out


# ------------------------------------------------------------------ run
def run(cfg, steps=None, hours: float | None = None, extra_seeds: bool = False, workers: int = 3) -> pd.DataFrame:
    t0 = time.time()
    hours = hours or cfg["experiment"]["session_hours"]
    deadline = t0 + hours * 3600
    steps = list(steps or STEPS)
    if not extra_seeds and "seeds" in steps:
        steps.remove("seeds")
    left = lambda: (deadline - time.time()) / 3600  # noqa: E731

    def need(h: float, what: str) -> bool:
        if left() < h:
            print(f"stop before '{what}': {left():.2f} h left, needs ~{h} h. Re-run the notebook next session.")
            return False
        return True

    for step in steps:
        st = status(cfg).set_index("step")
        if st.loc[step, "done"]:
            print(f"[done] {step}  {st.loc[step, 'detail']}")
            continue
        print(f"\n===== {step}  ({left():.2f} h left) =====", flush=True)
        if step == "inventory":
            if not _w(cfg, "manifests", "ucsf_scans.csv").exists():
                pl.run_inventory(cfg, "ucsf", workers + 1)
            if cfg["paths"].get("beamster_root") and not _w(cfg, "manifests", "beamster_scans.csv").exists():
                pl.run_inventory(cfg, "beamster", workers + 1)
        elif step == "split":
            pl.run_split(cfg)
        elif step == "detector":
            if not need(1.5, step):
                break
            pl.nnunet_prepare(cfg, num_proc=os.cpu_count() or 4)
            todo = [k for k in range(cfg["split"]["oof_folds"]) if pl.fold_status(cfg, k)["state"] != "done"]
            _run_folds(cfg, todo, deadline)
        elif step == "candidates":
            for src in ["oof"] + _sources(cfg):
                if _w(cfg, "candidates", f"{src}.csv").exists():
                    continue
                if not need(0.3 if src == "oof" else 1.0, f"candidates {src}"):
                    break
                if src != "oof":
                    pl.nnunet_predict(cfg, src)
                pl.build_cache(cfg, src, workers, delete_npz=src != "oof")
        elif step == "pairs":
            pl.mine_pairs(cfg, "oof")
        elif step == "pilot":
            if not need(0.5, step):
                break
            pl.train_scorers(cfg, ["D"], cfg["scorer"]["pilot_lambdas"], cfg["scorer"]["seeds"], deadline=deadline - 600)
            if all(_runs_done(cfg, ["D"], cfg["scorer"]["pilot_lambdas"], cfg["scorer"]["seeds"])):
                _choose_lambda(cfg)
        elif step == "cells":
            if not need(0.5, step):
                break
            pl.train_scorers(cfg, ["A", "B", "C", "D"], [chosen_lambda(cfg)], cfg["scorer"]["seeds"],
                             deadline=deadline - 600)
        elif step == "seeds":
            if not need(0.5, step):
                break
            pl.train_scorers(cfg, cfg["scorer"]["extra_seed_cells"], [chosen_lambda(cfg)],
                             cfg["scorer"]["extra_seeds"], deadline=deadline - 600)
        elif step == "score":
            if not need(0.3, step):
                break
            for src in _sources(cfg):
                if _score_stale(cfg, src) or not _w(cfg, "scores", f"{src}.csv").exists():
                    pl.score_split(cfg, src)
        elif step == "evaluate":
            for src in _sources(cfg):          # val first: it locks the operating thresholds
                if _eval_stale(cfg, src):
                    pl.evaluate(cfg, src)
                    if src != "val":
                        pl.pair_accuracy(cfg, src)
        if not status(cfg).set_index("step").loc[step, "done"]:
            print(f"'{step}' not finished in this session -> later steps wait for the next session")
            break
    final = status(cfg)
    print(final.to_string(index=False))
    print(f"session used {(time.time() - t0) / 3600:.2f} h")
    return final
