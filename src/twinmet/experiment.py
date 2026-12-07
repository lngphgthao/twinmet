"""One-call experiment runner for the single notebook (and `twinmet run`).

    status(cfg)          -> table of every step: done / what is left
    profile_detector(cfg)-> seconds per nnU-Net epoch for several n_proc_DA settings (+ solo fold)
                            -> GPU-hour estimate, CPU-bound check, suggested detector.n_proc_da
    gpu_report(cfg)      -> mean GPU / CPU utilisation per step (from logs/gpu_util.csv, written by run)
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


# ------------------------------------------------------------------ resource monitor
class GpuMonitor:
    """Background thread that appends one row per GPU every `every` s to logs/gpu_util.csv:
    time, tag (current step), gpu, util_pct, mem_mib, cpu_pct (whole machine).
    Used to check whether both T4s are busy and whether the CPUs are the bottleneck."""

    COLS = ["time", "tag", "gpu", "util_pct", "mem_mib", "cpu_pct"]

    def __init__(self, path: Path, every: int = 30, tag: str = ""):
        import threading
        self.path, self.every, self.tag = Path(path), every, tag
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self.rows: list[dict] = []

    @staticmethod
    def _cpu_pct() -> float:
        try:
            import psutil
            return float(psutil.cpu_percent(interval=None))
        except ImportError:
            return 100.0 * os.getloadavg()[0] / (os.cpu_count() or 1)

    def sample(self) -> list[dict]:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,utilization.gpu,memory.used",
                                  "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
        except (FileNotFoundError, subprocess.TimeoutExpired):
            return []
        now, cpu = time.time(), self._cpu_pct()
        rows = []
        for line in out.strip().splitlines():
            try:
                g, u, m = (float(x) for x in line.split(","))
            except ValueError:
                continue
            rows.append({"time": now, "tag": self.tag, "gpu": int(g), "util_pct": u, "mem_mib": m, "cpu_pct": cpu})
        return rows

    def _loop(self):
        self._cpu_pct()                      # first psutil call only primes the counter
        while not self._stop.wait(self.every):
            rows = self.sample()
            if not rows:
                continue
            self.rows += rows
            new = not self.path.exists()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(rows, columns=self.COLS).to_csv(self.path, mode="a", header=new, index=False)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join(timeout=5)

    def mean_util(self, t0: float = 0.0, t1: float = float("inf")) -> dict[int, float]:
        r = pd.DataFrame(self.rows, columns=self.COLS)
        r = r[(r.time >= t0) & (r.time <= t1)]
        return r.groupby("gpu").util_pct.mean().to_dict() if len(r) else {}


def gpu_report(cfg) -> pd.DataFrame:
    """Mean GPU / CPU utilisation per step and GPU over all logged sessions (logs/gpu_util.csv)."""
    p = _w(cfg, "logs", "gpu_util.csv")
    if not p.exists():
        print("no logs/gpu_util.csv yet")
        return pd.DataFrame()
    r = pd.read_csv(p)
    out = (r.groupby(["tag", "gpu"])
           .agg(samples=("util_pct", "size"), util_pct=("util_pct", "mean"),
                busy_frac=("util_pct", lambda u: (u >= 50).mean()),
                max_mem_gib=("mem_mib", lambda m: m.max() / 1024), cpu_pct=("cpu_pct", "mean"))
           .reset_index())
    out["hours"] = out.samples * 30 / 3600           # monitor samples every 30 s
    return out.drop(columns="samples").round(3)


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
    stale = pl.candidates_stale(cfg)
    have = [] if stale else [s for s in srcs if _w(cfg, "candidates", f"{s}.csv").exists()]
    add("candidates", len(have) == len(srcs),
        "STALE (settings changed) -> rebuilt by run()" if stale else
        f"done: {have}; prob_threshold={pl.candidate_threshold(cfg)}")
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


def _n_proc_da(cfg, parallel: int) -> int:
    """nnU-Net data-augmentation workers per training process: detector.n_proc_da if set
    (choose it from `profile_detector`), else the CPUs shared out between parallel folds."""
    v = cfg["detector"].get("n_proc_da")
    return int(v) if v else max(1, (os.cpu_count() or 4) // parallel - 1)


def _sec_per_epoch(cfg, fold: int) -> float | None:
    """Recent seconds per epoch of this fold, else the profiled value, else None."""
    d = cfg["detector"]
    fd = nn.fold_dir(_w(cfg, "nnUNet_results"), d["dataset_name"], fold, d["trainer"],
                     configuration=d["configuration"])
    sec = nn.epoch_seconds(fd) if fd.exists() else []
    if len(sec) >= 3:
        return float(np.median(sec[-10:]))
    p = _w(cfg, "logs", "profile_detector.csv")
    if p.exists():
        prof = pd.read_csv(p)
        if "n_proc_da" in prof:
            par = prof[prof.parallel_folds > 1] if (prof.parallel_folds > 1).any() else prof
            same = par[par.n_proc_da == _n_proc_da(cfg, int(par.parallel_folds.max()))]
            prof = same if len(same) else par
        return float(prof.sec_per_epoch.median())
    return None


def _train_deadline(cfg, fold: int, deadline: float, val_hours: float = 1.0, margin_min: float = 15) -> float:
    """When the trainer should save + exit. The hour for the out-of-fold validation is reserved
    only if the fold can finish training in this session; otherwise train until shortly before
    the end (the next session resumes; a finished-but-unvalidated fold resumes as 'needs_val')."""
    d = cfg["detector"]
    fd = nn.fold_dir(_w(cfg, "nnUNet_results"), d["dataset_name"], fold, d["trainer"],
                     configuration=d["configuration"])
    done = nn.current_epoch(fd) if fd.exists() else 0
    sec = _sec_per_epoch(cfg, fold)
    if sec is None:                                   # unknown speed: old, conservative rule
        return deadline - val_hours * 3600
    finish = time.time() + max(0, d["epochs"] - done) * sec + 300   # +5 min start-up / compile
    will_finish = finish + val_hours * 3600 < deadline
    print(f"fold {fold}: {done}/{d['epochs']} epochs, ~{sec:.0f} s/epoch -> "
          f"{'finishes this session (1 h kept for OOF validation)' if will_finish else 'continues next session'}")
    return deadline - (val_hours * 3600 if will_finish else margin_min * 60)


def _run_folds(cfg, folds: list[int], deadline: float, extra_env: dict | None = None,
               log_tag: str = "nnunet") -> None:
    """Train folds on all GPUs in parallel (one fold per GPU), in waves if folds > GPUs."""
    n = max(1, _n_gpus())
    for i in range(0, len(folds), n):
        wave = folds[i:i + n]
        procs, logs = [], []
        for g, k in enumerate(wave):
            c = pl.detector_command(cfg, k, gpu=g)
            if c is None:
                continue
            cmd, env = c
            env.update({"nnUNet_n_proc_DA": str(_n_proc_da(cfg, len(wave))),
                        "TWINMET_DEADLINE": str(_train_deadline(cfg, k, deadline))})
            env.update(extra_env or {})
            log = _w(cfg, "logs", f"{log_tag}_fold{k}.log")
            procs.append(_launch(cmd, log, env)); logs.append(log)
        if procs:
            _wait(procs, logs, deadline)
        if time.time() > deadline - 1800:
            return


# ------------------------------------------------------------------ profiling
def profile_detector(cfg, epochs: int = 3, n_proc_da=(1, 2, 3), solo: bool = True) -> pd.DataFrame:
    """Measure nnU-Net speed on this machine before the real run (throw-away results folders).

    * For every value in `n_proc_da`: all folds in parallel, one per GPU (as in the real run),
      with that many data-augmentation workers per fold.
    * solo=True: additionally fold 0 alone on GPU 0 with all CPUs. If the parallel runs are much
      slower per epoch than the solo run, the 4 CPUs (not the GPUs) are the bottleneck.

    Reports seconds/epoch, mean GPU utilisation and hours for `detector.epochs`, writes
    logs/profile_detector.csv and suggests `detector.n_proc_da`."""
    import shutil

    run(cfg, steps=["inventory", "split"])          # nnU-Net export needs manifests/split.csv
    pl.nnunet_prepare(cfg, num_proc=os.cpu_count() or 4)
    d = cfg["detector"]
    folds = list(range(cfg["split"]["oof_folds"]))
    n = max(1, _n_gpus())
    cpus = os.cpu_count() or 4
    settings = [(folds[:n], int(k)) for k in n_proc_da]
    if solo and n > 1:
        settings.append((folds[:1], max(1, cpus - 1)))
    rows = []
    with GpuMonitor(_w(cfg, "logs", "gpu_util.csv"), tag="profile") as mon:
        for run_folds, npda in settings:
            tag = f"{len(run_folds)}fold_da{npda}"
            mon.tag = f"profile_{tag}"
            prof = Path(cfg["paths"]["scratch_dir"]) / f"profile_results_{tag}"
            shutil.rmtree(prof, ignore_errors=True)
            procs, logs = [], []
            t0 = time.time()
            for g, k in enumerate(run_folds):
                env = dict(pl._trainer_env(cfg), CUDA_VISIBLE_DEVICES=str(g))   # same settings as the real run
                env.update({"nnUNet_results": str(prof), "TWINMET_EXIT_AFTER": str(epochs),
                            "nnUNet_n_proc_DA": str(npda)})
                log = _w(cfg, "logs", f"profile_{tag}_fold{k}.log")
                cmd = nn.cmd_train(d["dataset_id"], k, d["configuration"], d["trainer"])
                procs.append(_launch(cmd, log, env)); logs.append(log)
            _wait(procs, logs, time.time() + 2 * 3600, every=120)
            util = mon.mean_util(t0 + 120, time.time())     # skip start-up / first-batch compile
            for g, k in enumerate(run_folds):
                sec = nn.epoch_seconds(nn.fold_dir(prof, d["dataset_name"], k, d["trainer"],
                                                   configuration=d["configuration"]))
                steady = float(np.median(sec[1:])) if len(sec) > 1 else (sec[0] if sec else float("nan"))
                rows.append({"setting": tag, "parallel_folds": len(run_folds), "n_proc_da": npda, "fold": k,
                             "gpu": g, "epochs_measured": len(sec), "sec_per_epoch": steady,
                             "gpu_util_pct": util.get(g, float("nan")),
                             "hours_for_full_run": steady * d["epochs"] / 3600})
            shutil.rmtree(prof, ignore_errors=True)
    out = pd.DataFrame(rows)
    out.to_csv(_w(cfg, "logs", "profile_detector.csv"), index=False)
    print(out.round(2).to_string(index=False))
    par = out[out.parallel_folds == out.parallel_folds.max()]
    if len(par) and par.sec_per_epoch.notna().any():
        by = par.groupby("n_proc_da").sec_per_epoch.max()        # a wave lasts as long as its slowest fold
        best = int(by.idxmin())
        print(f"\nfastest parallel setting: n_proc_da={best} ({by[best]:.0f} s/epoch, "
              f"{by[best] * d['epochs'] / 3600:.1f} h for {d['epochs']} epochs + ~0.5-1 h OOF validation per fold)."
              f"\n-> set detector.n_proc_da={best} (configs/default.yaml or load_config(..., ['detector.n_proc_da={best}']))")
        s = out[out.parallel_folds == 1]
        if len(s) and s.sec_per_epoch.notna().any():
            ratio = by[best] / float(s.sec_per_epoch.iloc[0])
            print(f"parallel / solo time per epoch = {ratio:.2f} "
                  + ("-> CPU-bound: two GPUs give clearly less than 2x" if ratio > 1.3 else "-> both GPUs scale well"))
    print("Note: each fold also needs ~0.5-1 h for its out-of-fold validation (no TTA).")
    return out


# ------------------------------------------------------------------ run
def _candidates(cfg, workers: int, need, deadline: float) -> None:
    """Candidates for oof + val/test(/beamster), overlapping GPU and CPU work:
    nnU-Net prediction of the next source runs on all GPUs in the background while the CPUs build
    the candidate cache of the previous one (oof first: its probability maps already exist).
    With candidates.prob_threshold = auto the validation maps are predicted first and the threshold
    is chosen on them (pl.choose_threshold) before any cache is built."""
    if pl.candidates_stale(cfg):
        pl.reset_candidates(cfg)          # old candidates / cache / pairs / runs were built with other settings
    elif not _w(cfg, "candidates", "params.json").exists():
        pl.stamp_candidates(cfg)
    if _w(cfg, "manifests", "split.csv").exists() and \
            all(pl.fold_status(cfg, k)["state"] == "done" for k in range(cfg["split"]["oof_folds"])):
        import shutil                     # training data are not needed any more: free the scratch disk
        pre = Path(cfg["paths"]["scratch_dir"]) / "nnUNet_preprocessed"
        if pre.exists():
            print(f"removing {pre} (detector finished)", flush=True)
            shutil.rmtree(pre, ignore_errors=True)
    todo = [s for s in ["oof"] + _sources(cfg) if not _w(cfg, "candidates", f"{s}.csv").exists()]
    queue = [s for s in todo if s != "oof"]
    ready: list[str] = []                 # sources whose probability maps exist and wait for caching

    def launch():
        while queue:
            src = queue.pop(0)
            if not need(1.0, f"candidates {src}"):
                queue.clear()
                return None
            return src, pl.nnunet_predict(cfg, src, wait=False)
        return None

    if pl.candidate_threshold(cfg) is None:   # 'auto' and not chosen yet: needs the val maps first
        if "val" in queue:
            queue.remove("val")
        if not need(1.0, "candidates val (threshold)"):
            return
        bg = pl.nnunet_predict(cfg, "val", wait=False)
        if not bg.wait(deadline - 600):
            print("prediction of val stopped at the session budget -> continues next session")
            return
        pl.choose_threshold(cfg, workers)
        if "val" in todo:
            ready.append("val")
    job = launch()
    if "oof" in todo and need(0.3, "candidates oof"):
        pl.build_cache(cfg, "oof", workers)
    for src in ready:
        pl.build_cache(cfg, src, workers, delete_npz=True)
    while job is not None:
        src, bg = job
        if not bg.wait(deadline - 600):
            print(f"prediction of {src} stopped at the session budget -> continues next session")
            return
        job = launch()                       # next source on the GPUs ...
        pl.build_cache(cfg, src, workers, delete_npz=True)   # ... while this one is cached on CPU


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

    mon = GpuMonitor(_w(cfg, "logs", "gpu_util.csv"), tag="run")
    with mon:
        for step in steps:
            st = status(cfg).set_index("step")
            if st.loc[step, "done"]:
                print(f"[done] {step}  {st.loc[step, 'detail']}")
                continue
            print(f"\n===== {step}  ({left():.2f} h left) =====", flush=True)
            pl.disk_report(cfg)
            mon.tag = step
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
                _candidates(cfg, workers, need, deadline)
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
