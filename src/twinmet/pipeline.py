"""End-to-end stages. Every stage reads/writes under cfg.paths.work_dir so a notebook session can
stop after any stage and the next session continues from the saved files.

Stages (see README for the run order on Kaggle / Colab):
    inventory -> split -> nnunet_prepare -> nnunet_train(fold k) -> nnunet_predict(split)
    -> build_cache(oof | val | test | beamster) -> mine_pairs -> train_scorers
    -> score(split) -> evaluate
"""
from __future__ import annotations

import dataclasses
import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import baselines, env, pairs as P
from .cache import process_scan
from .config import REPO_ROOT, Config, work_path
from .data import inventory as inv
from .data import split as sp
from .detector import nnunet as nn
from .eval import froc


# ------------------------------------------------------------------ helpers
def _w(cfg, *p) -> Path:
    return work_path(cfg, *p)


def _scratch(cfg, *p) -> Path:
    q = Path(cfg["paths"]["scratch_dir"]).joinpath(*p)
    q.parent.mkdir(parents=True, exist_ok=True)
    return q


def load_split(cfg) -> pd.DataFrame:
    return pd.read_csv(_w(cfg, "manifests", "split.csv"))


def _nn_env(cfg) -> dict:
    return env.set_nnunet_env(cfg["paths"]["scratch_dir"], cfg["paths"]["work_dir"])


# ------------------------------------------------------------------ 1. inventory + split
def run_inventory(cfg, which: str = "ucsf", workers: int = 4) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = cfg["data"][which]
    root = cfg["paths"][f"{which}_root"]
    if not root:
        raise FileNotFoundError(f"paths.{which}_root is not set (attach the dataset or pass --set paths.{which}_root=...)")
    scans, les = inv.build_inventory(root, d["t1post"], d["seg"], d["lesion_labels"],
                                     patient_sep=d.get("patient_id_sep", "_"),
                                     test_hint=d.get("official_test_hint"), workers=workers,
                                     patient_regex=d.get("patient_id_regex"))
    xlsx = d.get("metadata_xlsx")
    hits = sorted(Path(root).rglob(xlsx)) if xlsx else []   # upload may add a nesting level
    if xlsx and not hits:
        print(f"WARNING metadata table {xlsx} not found under {root}")
    if hits:
        meta = inv.ucsf_metadata(hits[0])
        scans = scans.merge(meta, on="scan_id", how="left")
        if "n_mets_table" in scans:
            diff = (scans.n_lesions - scans.n_mets_table).abs()
            print(f"lesion count vs subject table: equal in {(diff == 0).mean():.1%} scans, "
                  f"|diff|>2 in {int((diff > 2).sum())} (26-connected components vs. annotated metastases)")
    if which == "beamster":  # keep the A/B cohort if it is encoded in the path
        scans["cohort"] = scans.t1post.str.extract(r"Dataset_(A|B)", expand=False).fillna("?")
    scans.to_csv(_w(cfg, "manifests", f"{which}_scans.csv"), index=False)
    les.to_csv(_w(cfg, "manifests", f"{which}_lesions.csv"), index=False)
    print(inv.summarize(scans, les, cfg["data"]["small_lesion_mm3"]))
    return scans, les


def run_split(cfg) -> pd.DataFrame:
    scans = pd.read_csv(_w(cfg, "manifests", "ucsf_scans.csv"))
    les = pd.read_csv(_w(cfg, "manifests", "ucsf_lesions.csv"))
    scans = scans[scans.seg.notna() | scans.official_test]
    s = cfg["split"]
    locked = REPO_ROOT / s["locked_file"] if s.get("locked_file") else None
    if locked is not None and locked.exists():  # split committed to the repo -> identical on every machine
        ids = pd.read_csv(locked, dtype={"scan_id": str, "patient_id": str})
        df = scans.astype({"scan_id": str}).merge(ids[["scan_id", "split", "fold"]], on="scan_id", how="left")
        if df.split.isna().any():
            raise RuntimeError(f"{int(df.split.isna().sum())} scans are not in {locked}")
        sp._check_no_leak(df)
        print(f"using locked split {locked}")
    else:
        df = sp.make_split(scans, les, small_mm3=cfg["data"]["small_lesion_mm3"], test_frac=s["test_frac"],
                           val_frac=s["val_frac"], oof_folds=s["oof_folds"], stratify_on=s["stratify_on"],
                           seed=cfg["project"]["seed"])
    out = _w(cfg, "manifests", "split.csv")
    if out.exists():
        old = pd.read_csv(out)
        if not old[["scan_id", "split", "fold"]].equals(df[["scan_id", "split", "fold"]]):
            raise RuntimeError(f"{out} exists and differs - the split is locked. Delete it deliberately to re-split.")
    df.to_csv(out, index=False)
    rep = sp.split_report(df, les, cfg["data"]["small_lesion_mm3"])
    rep.to_csv(_w(cfg, "manifests", "split_report.csv"))
    print(rep)
    return df


# ------------------------------------------------------------------ 2. nnU-Net detector
def nnunet_prepare(cfg, num_proc: int = 4) -> None:
    envs = _nn_env(cfg)
    d = cfg["detector"]
    df = load_split(cfg)
    nn.export_dataset(df, envs["nnUNet_raw"], d["dataset_name"], cfg["data"]["ucsf"]["lesion_labels"])
    nn.install_trainer()
    if not (Path(envs["nnUNet_preprocessed"]) / d["dataset_name"] / "nnUNetPlans.json").exists():
        nn.run(nn.cmd_plan_preprocess(d["dataset_id"], d["configuration"], num_proc))
    nn.write_splits(df, envs["nnUNet_preprocessed"], d["dataset_name"])


def _trainer_env(cfg) -> dict:
    d = cfg["detector"]
    return {"TWINMET_EPOCHS": str(d["epochs"]), "TWINMET_ITERS": str(d["iters_per_epoch"]),
            "TWINMET_SAVE_EVERY": str(d["save_every"]), "TWINMET_TTA": "1" if d.get("tta") else "0"}


def fold_status(cfg, fold: int) -> dict:
    """{'state': 'new' | 'training' | 'needs_val' | 'done', 'epochs': int} for one detector fold."""
    d = cfg["detector"]
    res = str(Path(cfg["paths"]["work_dir"]) / "nnUNet_results")
    kw = dict(trainer=d["trainer"], configuration=d["configuration"])
    split = load_split(cfg)
    n_val = int(((split.split == "fit") & (split.fold == fold)).sum())
    fd = nn.fold_dir(res, d["dataset_name"], fold, **kw)
    epochs = len(nn.epoch_seconds(fd)) if fd.exists() else 0
    ck = nn.has_checkpoint(res, d["dataset_name"], fold, **kw)
    if ck is None:
        state = "new"
    elif ck == "checkpoint_latest.pth":
        state = "training"
    else:
        state = "done" if nn.oof_done(res, d["dataset_name"], fold, n_val, **kw) else "needs_val"
    return {"fold": fold, "state": state, "epochs_logged": epochs, "n_oof_cases": n_val}


def detector_command(cfg, fold: int, gpu: int | None = None) -> tuple[list[str], dict] | None:
    """nnUNetv2_train command + environment that continues this fold, or None if it is done."""
    _nn_env(cfg)
    nn.install_trainer()
    d = cfg["detector"]
    st = fold_status(cfg, fold)["state"]
    if st == "done":
        return None
    env_extra = _trainer_env(cfg)
    if gpu is not None:
        env_extra["CUDA_VISIBLE_DEVICES"] = str(gpu)
    cmd = nn.cmd_train(d["dataset_id"], fold, d["configuration"], d["trainer"], resume=st == "training")
    if st == "needs_val":   # training finished but the session ended during the OOF validation
        cmd = nn.cmd_train(d["dataset_id"], fold, d["configuration"], d["trainer"]) + ["--val"]
    return cmd, env_extra


def nnunet_train(cfg, fold: int, gpu: int | None = None) -> None:
    c = detector_command(cfg, fold, gpu)
    if c is None:
        print(f"fold {fold} already finished")
        return
    nn.run(*c)


def _n_gpus() -> int:
    try:
        import torch
        return torch.cuda.device_count()
    except ImportError:
        return 0


class BackgroundJob:
    """A group of background processes (e.g. one nnUNetv2_predict per GPU)."""

    def __init__(self, procs: list, logs: list[Path], expected: list[Path] | None = None):
        self.procs, self.logs, self.expected = procs, logs, expected or []

    def wait(self, deadline: float | None = None, every: int = 30) -> bool:
        """Block until every process ends. Returns True when all succeeded and every expected
        output exists; False when stopped at the deadline (the next session continues)."""
        import signal
        import time
        while any(p.poll() is None for p in self.procs):
            if deadline is not None and time.time() > deadline:
                print("session budget reached -> stopping", [lg.name for lg in self.logs])
                for p in self.procs:
                    try:
                        os.killpg(p.pid, signal.SIGTERM)
                    except (AttributeError, ProcessLookupError, PermissionError):
                        p.terminate()
                for p in self.procs:
                    p.wait()
                return False
            time.sleep(every if deadline is None else max(1, min(every, deadline - time.time())))
        bad = [lg for p, lg in zip(self.procs, self.logs) if p.returncode != 0]
        if bad:
            tail = "\n".join(Path(bad[0]).read_text(errors="ignore").splitlines()[-30:])
            raise RuntimeError(f"background job failed, see {bad}\n{tail}")
        missing = [p for p in self.expected if not Path(p).exists()]
        if missing:
            raise RuntimeError(f"{len(missing)} expected outputs missing, e.g. {missing[:3]}")
        return True


def _popen(cmd: list[str], log: Path, env_extra: dict):
    import subprocess
    log.parent.mkdir(parents=True, exist_ok=True)
    print("$", " ".join(cmd), f"> {log}", flush=True)
    return subprocess.Popen(cmd, stdout=open(log, "a"), stderr=subprocess.STDOUT,
                            env=dict(os.environ, **env_extra), start_new_session=True)


def nnunet_predict(cfg, which: str, checkpoint: str = "checkpoint_final.pth", wait: bool = True,
                   n_gpus: int | None = None):
    """which in {val, test, beamster}. Ensemble of all OOF fold models.

    The input folder is split across all visible GPUs (nnU-Net -num_parts/-part_id, one process
    per GPU). wait=False returns a BackgroundJob so the caller can do CPU work meanwhile
    (call .wait() before reading the probability maps); wait=True returns the output folder."""
    envs = _nn_env(cfg)
    d = cfg["detector"]
    raw = Path(envs["nnUNet_raw"]) / d["dataset_name"]
    if which == "beamster":
        in_dir = nn.export_images(beamster_frame(cfg), raw / "imagesTs_beamster")
    else:
        in_dir = raw / f"imagesTs_{which}"
        if not in_dir.exists():
            nn.export_dataset(load_split(cfg), envs["nnUNet_raw"], d["dataset_name"], cfg["data"]["ucsf"]["lesion_labels"])
    out = _scratch(cfg, "pred", which)
    nn.install_trainer()
    n = max(1, _n_gpus() if n_gpus is None else n_gpus)
    cpus = os.cpu_count() or 4
    # each part: npp preprocessing + nps export workers (+ its main process) share the CPUs
    npp = d.get("predict_npp") or 1
    nps = d.get("predict_nps") or max(1, cpus // n - npp)
    expected = [out / f"{p.name[:-len('_0000.nii.gz')]}.npz" for p in sorted(in_dir.glob("*_0000.nii.gz"))]
    procs, logs = [], []
    for g in range(n):
        cmd = nn.cmd_predict(d["dataset_id"], in_dir, out, folds=range(cfg["split"]["oof_folds"]),
                             configuration=d["configuration"], trainer=d["trainer"], checkpoint=checkpoint,
                             tta=d.get("tta", False), num_parts=n, part_id=g, npp=npp, nps=nps)
        env = {"CUDA_VISIBLE_DEVICES": str(g)} if _n_gpus() > 0 else {}
        log = _w(cfg, "logs", f"predict_{which}_part{g}.log")
        procs.append(_popen(cmd, log, env)); logs.append(log)
    job = BackgroundJob(procs, logs, expected)
    if not wait:
        return job
    job.wait()
    return out


# ------------------------------------------------------------------ 3. candidates + cache
def _prob_sources(cfg, source: str) -> tuple[pd.DataFrame, dict, object]:
    d = cfg["detector"]
    if source == "beamster":
        df = beamster_frame(cfg)
        labels = cfg["data"]["beamster"]["lesion_labels"]
        pdir = _scratch(cfg, "pred", "beamster")
        return df, {r.scan_id: pdir / f"{nn.case_name(r.scan_id)}.npz" for r in df.itertuples()}, labels
    df = load_split(cfg)
    labels = cfg["data"]["ucsf"]["lesion_labels"]
    if source == "oof":
        df = df[df.split == "fit"]
        res = cfg["paths"]["work_dir"] + "/nnUNet_results"
        paths = {r.scan_id: nn.fold_dir(res, d["dataset_name"], int(r.fold), d["trainer"],
                                        configuration=d["configuration"]) / "validation" / f"{nn.case_name(r.scan_id)}.npz"
                 for r in df.itertuples()}
    else:
        df = df[df.split == source]
        pdir = _scratch(cfg, "pred", source)
        paths = {r.scan_id: pdir / f"{nn.case_name(r.scan_id)}.npz" for r in df.itertuples()}
    return df, paths, labels


def _process_one(args):
    row, npz, cache_dir, cfg, labels = args
    prob = nn.load_probability(npz)
    return process_scan(row, prob, cache_dir, cfg, labels)


def build_cache(cfg, source: str, workers: int = 3, delete_npz: bool = False) -> pd.DataFrame:
    df, paths, labels = _prob_sources(cfg, source)
    missing = [s for s, p in paths.items() if not Path(p).exists()]
    if missing:
        print(f"WARNING {len(missing)} probability maps missing, e.g. {missing[:3]}")
    from types import SimpleNamespace  # itertuples() namedtuples are not picklable across processes
    rows = [SimpleNamespace(**r._asdict()) for r in df.itertuples() if Path(paths[r.scan_id]).exists()]
    cache_dir = _w(cfg, "cache", "x").parent
    t = candidate_threshold(cfg)
    if t is None:
        raise RuntimeError("candidates.prob_threshold is 'auto' but no threshold was chosen yet: "
                           "run choose_threshold(cfg) on the validation probability maps first")
    ccfg = dict(cfg["candidates"], prob_threshold=t)
    if not _w(cfg, "candidates", "params.json").exists():
        stamp_candidates(cfg)
    jobs = [(r, paths[r.scan_id], cache_dir, dict(cfg, candidates=ccfg), labels) for r in rows]
    all_c, all_l, geoms = [], [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, (c, l, g) in enumerate(ex.map(_process_one, jobs)):
            all_c.append(c); all_l.append(l); geoms.append(g)
            if delete_npz:
                os.remove(paths[rows[k].scan_id])
            if (k + 1) % 20 == 0:
                print(f"{source}: {k + 1}/{len(jobs)} scans", flush=True)
    cands = pd.concat(all_c, ignore_index=True)
    les = pd.concat(all_l, ignore_index=True)
    cands["source"] = source
    cands.to_csv(_w(cfg, "candidates", f"{source}.csv"), index=False)
    les.to_csv(_w(cfg, "candidates", f"{source}_lesions.csv"), index=False)
    with open(_w(cfg, "candidates", f"{source}_geometry.pkl"), "wb") as f:
        pickle.dump(geoms, f)
    small = les.volume_mm3 < cfg["data"]["small_lesion_mm3"]
    print(f"{source}: {len(cands)} candidates on {len(geoms)} scans ({len(cands) / max(len(geoms), 1):.1f}/scan); "
          f"candidate recall all={les.covered.mean():.3f} small={les.loc[small, 'covered'].mean():.3f}")
    print(cands.label.value_counts().to_dict(), f"(prob_threshold={t:g})")
    return cands


# ------------------------------------------------------------------ 3b. candidate settings, threshold, BEAMSTER
CANDIDATE_VERSION = 2   # 2: h-maxima peaks (saturated cores are no longer split), BEAMSTER cropped + resampled
DERIVED_DIRS = ("candidates", "cache", "pairs", "runs", "scores", "results")   # all built from the candidates


def candidate_params(cfg) -> dict:
    """Everything the candidate tables depend on; a change invalidates candidates and every later step."""
    return {"version": CANDIDATE_VERSION, "candidates": dict(cfg["candidates"]),
            "beamster_resample_mm": cfg["data"]["beamster"].get("resample_mm"),
            "small_lesion_mm3": cfg["data"]["small_lesion_mm3"]}


def candidates_stale(cfg) -> bool:
    p = _w(cfg, "candidates", "params.json")
    have = [d for d in DERIVED_DIRS if Path(cfg["paths"]["work_dir"], d).exists() and any(Path(cfg["paths"]["work_dir"], d).iterdir())]
    if not have:
        return False
    if not p.exists():
        return True
    return json.loads(json.dumps(candidate_params(cfg))) != json.load(open(p))


def reset_candidates(cfg) -> None:
    """Delete candidates and everything derived from them (cache, pairs, scorer runs, scores, results)
    and stamp the current candidate settings. Detector checkpoints and OOF probability maps stay."""
    import shutil
    root = Path(cfg["paths"]["work_dir"])
    for d in DERIVED_DIRS:
        if (root / d).exists():
            print(f"removing stale {root / d}", flush=True)
            shutil.rmtree(root / d, ignore_errors=True)
    stamp_candidates(cfg)


def stamp_candidates(cfg) -> None:
    with open(_w(cfg, "candidates", "params.json"), "w") as f:
        json.dump(candidate_params(cfg), f, indent=2)


def candidate_threshold(cfg) -> float | None:
    """candidates.prob_threshold as a number; for 'auto' the value chosen on validation (None if not yet)."""
    t = cfg["candidates"]["prob_threshold"]
    if str(t).lower() != "auto":
        return float(t)
    p = _w(cfg, "candidates", "threshold.json")
    return float(json.load(open(p))["prob_threshold"]) if p.exists() else None


def _sweep_one(args):
    from .cache import sweep_scan
    row, npz, cfg, labels, thresholds = args
    return sweep_scan(row, nn.load_probability(npz), cfg, labels, thresholds)


def choose_threshold(cfg, workers: int = 3) -> float:
    """Pick candidates.prob_threshold on VALIDATION probability maps (never test): the lowest value of
    candidates.auto_thresholds whose candidates leave at most candidates.auto_max_unmatched_per_scan
    unmatched candidates per scan (the scorer has to remove those); recall is reported for each value.
    Writes candidates/threshold.json and candidates/threshold_sweep.csv."""
    ccfg = cfg["candidates"]
    grid = sorted({float(t) for t in ccfg.get("auto_thresholds", [0.05, 0.02, 0.01, 0.005])}, reverse=True)
    cap = float(ccfg.get("auto_max_unmatched_per_scan", 10.0))
    df, paths, labels = _prob_sources(cfg, "val")
    from types import SimpleNamespace
    rows = [SimpleNamespace(**r._asdict()) for r in df.itertuples() if Path(paths[r.scan_id]).exists()]
    if not rows:
        raise RuntimeError("no validation probability maps: run nnunet_predict(cfg, 'val') first")
    jobs = [(r, paths[r.scan_id], dict(cfg), labels, grid) for r in rows]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        per = pd.concat(list(ex.map(_sweep_one, jobs)), ignore_index=True)
    g = per.groupby("threshold")
    tab = pd.DataFrame({
        "cands_per_scan": g.n_cands.sum() / len(rows),
        "unmatched_per_scan": g.n_unmatched.sum() / len(rows),
        "recall_all": g.hit_all.sum() / g.n_all.sum(),
        "recall_small": g.hit_small.sum() / g.n_small.sum().clip(lower=1),
    }).sort_index(ascending=False).reset_index()
    ok = tab[tab.unmatched_per_scan <= cap]
    t = float(ok.threshold.min()) if len(ok) else float(tab.threshold.max())
    tab["chosen"] = tab.threshold == t
    print(f"candidate threshold sweep on val ({len(rows)} scans; recall = some candidate with IoU >= "
          f"{ccfg['pos_iou']:g}; cap {cap:g} unmatched/scan):")
    print(tab.round(3).to_string(index=False))
    tab.to_csv(_w(cfg, "candidates", "threshold_sweep.csv"), index=False)
    with open(_w(cfg, "candidates", "threshold.json"), "w") as f:
        json.dump({"prob_threshold": t, "rule": f"lowest of {grid} with <= {cap:g} unmatched/scan on val"}, f, indent=2)
    return t


def _resample_one(args):
    (scan_id, t1post_path, seg_path), out_dir, spacing_zyx, margin_mm = args
    import SimpleITK as sitk
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    img_p, seg_p = out_dir / f"{scan_id}_t1post.nii.gz", out_dir / f"{scan_id}_seg.nii.gz"
    if img_p.exists() and seg_p.exists():
        return str(img_p), str(seg_p)
    img = sitk.ReadImage(str(t1post_path))
    seg = sitk.ReadImage(str(seg_path))
    arr = sitk.GetArrayViewFromImage(img)
    nz = np.argwhere(arr != 0)                              # skull-stripped: crop the empty field of view
    sp_zyx = np.asarray(img.GetSpacing()[::-1])
    m = np.ceil(margin_mm / sp_zyx).astype(int)
    lo = np.maximum(nz.min(0) - m, 0) if len(nz) else np.zeros(3, int)
    hi = np.minimum(nz.max(0) + m + 1, arr.shape) if len(nz) else np.asarray(arr.shape)
    idx, size = [int(v) for v in lo[::-1]], [int(v) for v in (hi - lo)[::-1]]
    img, seg = sitk.RegionOfInterest(img, size, idx), sitk.RegionOfInterest(seg, size, idx)
    new_sp = [float(v) for v in spacing_zyx[::-1]]
    new_size = [max(1, int(round(n * s / t))) for n, s, t in zip(img.GetSize(), img.GetSpacing(), new_sp)]

    def rs(x, interp, pixel):
        return sitk.Resample(x, new_size, sitk.Transform(), interp, x.GetOrigin(), new_sp, x.GetDirection(), 0, pixel)

    sitk.WriteImage(rs(img, sitk.sitkLinear, sitk.sitkFloat32), str(img_p), useCompression=True)
    sitk.WriteImage(rs(seg, sitk.sitkNearestNeighbor, seg.GetPixelID()), str(seg_p), useCompression=True)
    return str(img_p), str(seg_p)


def beamster_frame(cfg, workers: int = 3) -> pd.DataFrame:
    """BEAMSTER manifest with t1post/seg pointing at copies cropped to the head and resampled to
    data.beamster.resample_mm (z, y, x). BEAMSTER is 287x512x512 at 1.0x0.48x0.48 mm, ~25x the voxels
    of a UCSF scan: native-resolution probability maps + caches filled the Kaggle disk. Resampling to
    the UCSF training spacing also matches what the detector saw. Files live in scratch (rebuilt per session)."""
    df = pd.read_csv(_w(cfg, "manifests", "beamster_scans.csv"))
    root = cfg["paths"].get("beamster_root")
    if root and len(df) and not Path(df.t1post.iloc[0]).exists():
        # manifest written in an earlier session with BEAMSTER somewhere else (e.g. downloaded into
        # /kaggle/working, now attached under /kaggle/input): find the same files under the current root
        # keyed without ".gz": a Kaggle *dataset* made from the files stores them un-gzipped (.nii)
        index = {q.name.removesuffix(".gz"): str(q) for q in Path(root).rglob("*.nii*")}
        df = df.copy()
        for col in ("t1post", "seg"):
            df[col] = [index.get(Path(v).name.removesuffix(".gz"), v) for v in df[col]]
        lost = [v for v in df.t1post if not Path(v).exists()]
        if lost:
            raise FileNotFoundError(f"{len(lost)} BEAMSTER images not found under {root}, e.g. {lost[:2]}")
    sp = cfg["data"]["beamster"].get("resample_mm")
    if not sp:
        return df
    out = _scratch(cfg, "beamster_rs", "x").parent
    jobs = [((r.scan_id, r.t1post, r.seg), out, np.asarray(sp, float), 10.0) for r in df.itertuples()]
    todo = sum(not (out / f"{r.scan_id}_t1post.nii.gz").exists() for r in df.itertuples())
    if todo:
        print(f"BEAMSTER: crop + resample {todo} scans to {sp} mm -> {out}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        res = list(ex.map(_resample_one, jobs))
    df = df.copy()
    df["t1post"], df["seg"] = [a for a, _ in res], [b for _, b in res]
    return df


def disk_report(cfg) -> None:
    """Free space of the work / scratch disks and the size of every top-level folder in them."""
    import shutil
    import subprocess
    for name in ("work_dir", "scratch_dir"):
        root = Path(cfg["paths"][name])
        if not root.exists():
            continue
        u = shutil.disk_usage(root)
        sizes = []
        for d in sorted(root.iterdir()):
            try:
                out = subprocess.run(["du", "-sm", str(d)], capture_output=True, text=True, timeout=120).stdout
                sizes.append(f"{d.name}={int(out.split()[0]) / 1024:.1f}G")
            except Exception:
                pass
        print(f"disk {name} {root}: free {u.free / 2**30:.1f} of {u.total / 2**30:.1f} GB | " + " ".join(sizes), flush=True)


def load_candidates(cfg, source: str) -> tuple[pd.DataFrame, list]:
    c = pd.read_csv(_w(cfg, "candidates", f"{source}.csv"))
    with open(_w(cfg, "candidates", f"{source}_geometry.pkl"), "rb") as f:
        g = pickle.load(f)
    return c, g


# ------------------------------------------------------------------ 4. pairs
def mine_pairs(cfg, source: str = "oof", std: dict | None = None) -> pd.DataFrame:
    cands, _ = load_candidates(cfg, source)
    cc = f"C{cfg['contrast']['pairing_radius_mm']:g}"
    std_path = _w(cfg, "pairs", "standardizer.json")
    if std is None:
        if source == "oof":
            std = P.fit_standardizer(cands, cc)
            json.dump(std, open(std_path, "w"), indent=2)
        else:
            std = json.load(open(std_path))  # frozen from fit
    pr = P.mine_pairs(cands, std, cfg["pairs"]["caliper_sd"], cfg["pairs"]["match_detector_score"])
    pr.to_csv(_w(cfg, "pairs", f"pairs_{source}.csv"), index=False)
    if len(pr.dropna(subset=["matched_idx"])):
        rep = P.balance_report(cands, pr, cc)
        if source == "oof":
            rep["appearance_only_acc"] = [baselines.appearance_only_pair_accuracy(cands, pr, s, cc, cands)
                                          for s in rep.strategy]
        rep.to_csv(_w(cfg, "pairs", f"balance_{source}.csv"), index=False)
        print(rep.to_string(index=False))
    return pr


# ------------------------------------------------------------------ 5. scorers
class ValEvaluator:
    def __init__(self, cfg, table: pd.DataFrame, geoms: list):
        self.table, self.geoms, self.cfg = table.reset_index(drop=True), geoms, cfg

    def __call__(self, scores: np.ndarray) -> dict:
        ft = froc.build_froc(with_scores(self.geoms, self.table, scores), self.cfg["data"]["small_lesion_mm3"])
        return {"sens_small_1fp": ft.sens_at(1.0, "small")[0], "sens_all_1fp": ft.sens_at(1.0, "all")[0]}


def with_scores(geoms: list, table: pd.DataFrame, scores) -> list:
    """Replace each ScanEval's prediction scores; table rows must be candidates of these scans."""
    t = table.assign(_s=np.asarray(scores, float))
    by = {sid: g.sort_values("cand")._s.values for sid, g in t.groupby("scan_id")}
    return [dataclasses.replace(g, pred_score=by.get(g.scan_id, np.zeros(0))) for g in geoms]


def run_name(cell: str, lam: float, seed: int) -> str:
    return f"{cell}_lam{lam:g}_s{seed}"


def train_scorers(cfg, cells=None, lambdas=None, seeds=None, deadline: float | None = None) -> list[dict]:
    """Train every (seed, lambda, cell) run that has no info.json yet. Returns infos of finished runs;
    stops early (leaving resumable checkpoints) when the deadline is crossed."""
    from .scorer.train import train_cell

    cells = cells or cfg["scorer"]["cells"]
    lambdas = lambdas or [cfg["scorer"]["pair_lambda"]]
    seeds = seeds or cfg["scorer"]["seeds"]
    fit, _ = load_candidates(cfg, "oof")
    pr = pd.read_csv(_w(cfg, "pairs", "pairs_oof.csv"))
    val, vg = load_candidates(cfg, "val")
    ve = ValEvaluator(cfg, val, vg)
    cache_dir = _w(cfg, "cache", "x").parent
    infos = []
    for seed in seeds:
        for lam in lambdas:
            for cell in cells:
                out = _w(cfg, "runs", "scorer", run_name(cell, lam, seed), "x").parent
                if (out / "info.json").exists():
                    print(f"skip {out.name} (done)")
                    infos.append(json.load(open(out / "info.json")))
                    continue
                info = train_cell(cell, fit, pr, cfg, cache_dir, out, ve, lam, seed, deadline=deadline)
                if info is None:
                    return infos
                infos.append(info)
    return infos


# ------------------------------------------------------------------ 6. scoring + evaluation
def score_split(cfg, source: str, runs: list[str] | None = None) -> pd.DataFrame:
    """Scores of every method for all candidates of a split -> scores/<source>.csv."""
    import torch

    from .scorer.train import CELLS, load_model, predict

    cands, _ = load_candidates(cfg, source)
    out = cands[["scan_id", "patient_id", "cand", "label", "gt", "gt_volume_mm3", "volume_mm3", "max_prob"]].copy()
    out["detector"] = cands.max_prob
    fit, _ = load_candidates(cfg, "oof")
    radii = cfg["contrast"]["radii_mm"]
    clf = baselines.train_filter(fit, cfg["project"]["seed"], radii)
    out["girish_filter"] = clf.predict_proba(baselines.feature_matrix(cands, radii))[:, 1]
    run_root = _w(cfg, "runs", "scorer", "x").parent
    runs = runs or sorted(p.name for p in run_root.glob("*") if (p / "best.pt").exists())
    cache_dir = _w(cfg, "cache", "x").parent
    for r in runs:
        m, dev = load_model(run_root / r / "best.pt", cfg)
        out[r] = predict(m, cands, cache_dir, cfg, CELLS[r.split("_")[0]][0], dev,
                         num_workers=cfg["scorer"]["num_workers"])
        del m; torch.cuda.empty_cache() if torch.cuda.is_available() else None
    out.to_csv(_w(cfg, "scores", f"{source}.csv"), index=False)
    return out


def method_columns(scores: pd.DataFrame) -> list[str]:
    return [c for c in scores.columns if c == "detector" or c == "girish_filter" or c[:1] in "ABCD" and "_lam" in c]


def evaluate(cfg, source: str, reference: str | None = None, val_source: str = "val",
             n_boot: int | None = None) -> dict:
    """FROC summary, locked-threshold operating points, bootstrap CIs and paired differences."""
    e = cfg["eval"]
    small = cfg["data"]["small_lesion_mm3"]
    n_boot = n_boot or e["n_bootstrap"]
    cands, geoms = load_candidates(cfg, source)
    sc = pd.read_csv(_w(cfg, "scores", f"{source}.csv"))
    methods = method_columns(sc)
    vsc = pd.read_csv(_w(cfg, "scores", f"{val_source}.csv")) if val_source != source else sc
    _, vgeoms = load_candidates(cfg, val_source)
    tables, rows, lesion_tabs = {}, [], []
    for m in methods:
        ft = froc.build_froc(with_scores(geoms, sc, sc[m]), small, e.get("criterion", "iou0.10"))
        tables[m] = ft
        # operating threshold locked on validation (<= 1 FP/scan there)
        vft = froc.build_froc(with_scores(vgeoms, vsc, vsc[m]), small)
        thr = vft.sens_at(e["primary_fp"], "small")[2]
        op = froc.operating_point(with_scores(geoms, sc, sc[m]), thr)
        b = froc.bootstrap_sens(ft, e["primary_fp"], "small", n_boot)
        row = {"method": m, "sens_small@1FP": b["point"], "ci_low": b["ci_low"], "ci_high": b["ci_high"]}
        for k in e["fp_points"]:
            row[f"small@{k:g}"] = ft.sens_at(k, "small")[0]
            row[f"all@{k:g}"] = ft.sens_at(k, "all")[0]
        row.update({f"locked_{k}": v for k, v in op.items()})
        for crit in e["alt_criteria"]:
            row[f"small@1FP_{crit}"] = froc.build_froc(with_scores(geoms, sc, sc[m]), small, crit).sens_at(1.0, "small")[0]
        lt = froc.lesion_table(with_scores(geoms, sc, sc[m]), thr, small)
        row["lesion_dice_mean"] = lt.dice.mean()
        row["lesion_dice_small"] = lt.loc[lt.small, "dice"].mean()
        lesion_tabs.append(lt.assign(method=m))
        rows.append(row)
    summ = pd.DataFrame(rows)
    res_dir = _w(cfg, "results", source, "x").parent
    summ.to_csv(res_dir / "summary.csv", index=False)
    pd.concat(lesion_tabs).to_csv(res_dir / "lesions.csv", index=False)
    with open(res_dir / "froc.pkl", "wb") as f:
        pickle.dump(tables, f)
    diffs = []
    ref = reference or ("detector" if "detector" in tables else methods[0])
    for m in methods:
        if m != ref:
            diffs.append({"a": m, "b": ref, **froc.bootstrap_diff(tables[m], tables[ref], 1.0, "small", n_boot)})
    # 2x2 contrasts for each lambda/seed suffix
    for suf in sorted({m.split("_", 1)[1] for m in methods if m[:1] in "ABCD" and "_" in m}):
        cell = {c: f"{c}_{suf}" for c in "ABCD"}
        if all(v in tables for v in cell.values()):
            diffs.append({"a": cell["D"], "b": cell["C"], **froc.bootstrap_diff(tables[cell["D"]], tables[cell["C"]], 1.0, "small", n_boot)})
            diffs.append({"a": cell["D"], "b": cell["B"], **froc.bootstrap_diff(tables[cell["D"]], tables[cell["B"]], 1.0, "small", n_boot)})
            diffs.append({"a": f"({cell['D']}-{cell['C']})", "b": f"({cell['B']}-{cell['A']})",
                          **interaction(tables, cell, n_boot)})
    dd = pd.DataFrame(diffs)
    dd.to_csv(res_dir / "paired_differences.csv", index=False)
    print(summ.round(4).to_string(index=False))
    print(dd.round(4).to_string(index=False))
    return {"summary": summ, "differences": dd}


def interaction(tables: dict, cell: dict, n_boot: int, fp=1.0, group="small", seed=0) -> dict:
    A, B, C, D = (tables[cell[k]] for k in "ABCD")
    W = froc._patient_weights(A.patient_ids, np.random.default_rng(seed), n_boot)
    f = lambda w: (D.sens_at(fp, group, w)[0] - C.sens_at(fp, group, w)[0]) - (B.sens_at(fp, group, w)[0] - A.sens_at(fp, group, w)[0])  # noqa: E731
    vals = np.array([f(w) for w in W])
    pt = f(None)
    return {"diff": pt, "ci_low": float(np.quantile(vals, .025)), "ci_high": float(np.quantile(vals, .975)),
            "p_le_0": float((vals <= 0).mean())}


def pair_accuracy(cfg, source: str) -> pd.DataFrame:
    """Mechanism test: fraction of locked appearance-matched pairs (built on `source` with the frozen
    fit rule) where the positive outranks its partner, per method."""
    cands, _ = load_candidates(cfg, source)
    pr = mine_pairs(cfg, source)
    sc = pd.read_csv(_w(cfg, "scores", f"{source}.csv"))
    p = pr.dropna(subset=["matched_idx"])
    rows = []
    for m in method_columns(sc):
        s = sc[m].values
        a, b = s[p.pos_idx.astype(int)], s[p.matched_idx.astype(int)]
        rows.append({"method": m, "pair_accuracy": float((a > b).mean() + 0.5 * (a == b).mean()), "n_pairs": len(p),
                     "positives_covered": len(p) / max(len(pr), 1)})
    out = pd.DataFrame(rows)
    out.to_csv(_w(cfg, "results", source, "pair_accuracy.csv"), index=False)
    return out
