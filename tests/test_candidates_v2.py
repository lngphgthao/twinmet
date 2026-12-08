"""Run-2 changes: auto proposal threshold chosen on validation, stale-candidate reset, BEAMSTER
crop + resample."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("SimpleITK")
pytest.importorskip("skimage")

from twinmet import experiment, io, pipeline as pl  # noqa: E402
from twinmet.config import load_config  # noqa: E402
from twinmet.detector import nnunet as nn  # noqa: E402
from twinmet.synthetic import save_prob, write_dataset  # noqa: E402


def _cfg(tmp_path, *extra):
    data = tmp_path / "ucsf"
    probs = write_dataset(data, n_patients=10, seed=3)
    work = tmp_path / "work"
    cfg = load_config(None, [f"paths.work_dir={work}", f"paths.scratch_dir={work}", f"paths.ucsf_root={data}",
                             "split.test_frac=0.3", "split.val_frac=0.3", "data.ucsf.official_test_hint=null",
                             "split.locked_file=null", "data.ucsf.metadata_xlsx=null", *extra])
    pl.run_inventory(cfg, "ucsf", workers=1)
    df = pl.run_split(cfg)
    for r in df[df.split == "val"].itertuples():
        save_prob(probs[r.scan_id], work / "pred" / "val" / f"{nn.case_name(r.scan_id)}.npz")
    return cfg, work


def test_auto_threshold_on_val_and_stale_reset(tmp_path):
    cfg, work = _cfg(tmp_path, "candidates.auto_thresholds=[0.5, 0.05]")
    assert pl.candidate_threshold(cfg) is None
    with pytest.raises(RuntimeError):
        pl.build_cache(cfg, "val", workers=1)
    t = pl.choose_threshold(cfg, workers=1)
    assert t in (0.5, 0.05) and pl.candidate_threshold(cfg) == t
    sweep = json.load(open(work / "candidates" / "threshold.json"))
    assert sweep["prob_threshold"] == t
    c = pl.build_cache(cfg, "val", workers=1)
    assert len(c) and not pl.candidates_stale(cfg)
    assert experiment.status(cfg).set_index("step").loc["candidates", "detail"].endswith(f"prob_threshold={t}")

    # any change of the candidate settings -> stale -> reset removes candidates + cache, keeps manifests
    cfg["candidates"]["peak_h"] = 0.1
    assert pl.candidates_stale(cfg)
    assert "STALE" in experiment.status(cfg).set_index("step").loc["candidates", "detail"]
    pl.reset_candidates(cfg)
    assert not (work / "cache").exists() and not (work / "candidates" / "val.csv").exists()
    assert (work / "manifests" / "split.csv").exists() and not pl.candidates_stale(cfg)


def test_old_outputs_without_stamp_are_stale(tmp_path):
    work = tmp_path / "work"
    cfg = load_config(None, [f"paths.work_dir={work}", f"paths.scratch_dir={work}"])
    assert not pl.candidates_stale(cfg)                    # nothing built yet
    (work / "candidates").mkdir(parents=True, exist_ok=True)
    (work / "candidates" / "oof.csv").write_text("x\n")    # run-1 output restored from Kaggle
    assert pl.candidates_stale(cfg)


def test_beamster_crop_and_resample(tmp_path):
    import SimpleITK as sitk
    arr = np.zeros((40, 120, 120), np.float32)
    arr[10:30, 30:90, 30:90] = 100.0                          # "head" inside a large empty field of view
    seg = np.zeros(arr.shape, np.uint8)
    seg[18:22, 55:65, 55:65] = 1
    paths = []
    for a, name in ((arr, "img"), (seg, "seg")):
        im = sitk.GetImageFromArray(a)
        im.SetSpacing((0.48, 0.48, 1.0))
        p = tmp_path / f"{name}.nii.gz"
        sitk.WriteImage(im, str(p))
        paths.append(str(p))
    r = SimpleNamespace(scan_id="B_001", t1post=paths[0], seg=paths[1])
    img_p, seg_p = pl._resample_one((r, tmp_path / "rs", np.array([1.5, 0.8594, 0.8594]), 10.0))
    v, s = io.read(img_p), io.read(seg_p, dtype=np.int16)
    assert np.allclose(v.spacing, (1.5, 0.8594, 0.8594), atol=1e-3)
    assert v.array.shape == s.array.shape and v.array.shape[1] < 120 * 0.48 / 0.8594 + 1
    vol_native = seg.sum() * 0.48 * 0.48 * 1.0
    vol_rs = (s.array > 0).sum() * np.prod(v.spacing)
    assert abs(vol_rs - vol_native) / vol_native < 0.35


def test_beamster_manifest_paths_follow_the_attached_root(tmp_path):
    import pandas as pd
    new_root = tmp_path / "input" / "beamster-download" / "beamster" / "dataset" / "Dataset_A"
    new_root.mkdir(parents=True)
    for n in ("Dataset_A_001.nii.gz", "Dataset_A_001_segm.nii.gz"):
        (new_root / n).write_bytes(b"x")
    work = tmp_path / "work"
    cfg = load_config(None, [f"paths.work_dir={work}", f"paths.scratch_dir={work}",
                             f"paths.beamster_root={tmp_path / 'input' / 'beamster-download' / 'beamster'}",
                             "data.beamster.resample_mm=null"])
    old = "/kaggle/working/beamster/dataset/Dataset_A/"
    pd.DataFrame({"scan_id": ["Dataset_A_001"], "t1post": [old + "Dataset_A_001.nii.gz"],
                  "seg": [old + "Dataset_A_001_segm.nii.gz"]}).to_csv(pl._w(cfg, "manifests", "beamster_scans.csv"), index=False)
    df = pl.beamster_frame(cfg)
    assert df.t1post[0] == str(new_root / "Dataset_A_001.nii.gz")
    assert df.seg[0] == str(new_root / "Dataset_A_001_segm.nii.gz")

    # same files un-gzipped (what a Kaggle dataset made from them contains)
    for n in ("Dataset_A_001.nii.gz", "Dataset_A_001_segm.nii.gz"):
        (new_root / n).rename(new_root / n.removesuffix(".gz"))
    df = pl.beamster_frame(cfg)
    assert df.t1post[0] == str(new_root / "Dataset_A_001.nii")
    assert df.seg[0] == str(new_root / "Dataset_A_001_segm.nii")
