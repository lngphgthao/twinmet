"""End-to-end smoke test on synthetic volumes: inventory -> split -> (fake nnU-Net probabilities)
-> cache -> pairs -> scorer cells A-D (1 epoch, CPU) -> score -> evaluate."""
import pandas as pd
import pytest

pytest.importorskip("SimpleITK")
pytest.importorskip("skimage")
torch = pytest.importorskip("torch")

from twinmet import pipeline as pl  # noqa: E402
from twinmet.config import load_config  # noqa: E402
from twinmet.detector import nnunet as nn  # noqa: E402
from twinmet.synthetic import save_prob, write_dataset  # noqa: E402


def test_end_to_end(tmp_path):
    data = tmp_path / "ucsf"
    probs = write_dataset(data, n_patients=14, seed=1)
    work = tmp_path / "work"
    cfg = load_config(None, [f"paths.work_dir={work}", f"paths.scratch_dir={work}", f"paths.ucsf_root={data}",
                             "split.test_frac=0.25", "split.val_frac=0.25", "scorer.epochs=1",
                             "scorer.batch_size=8", "scorer.num_workers=0", "scorer.core_voxels=16",
                             "scorer.context_voxels=16", "scorer.width=8", "scorer.neg_per_scan=5",
                             "scorer.amp=false", "eval.n_bootstrap=50", "pairs.caliper_sd=2.0",
                             "data.ucsf.official_test_hint=null", "split.locked_file=null",
                             "data.ucsf.metadata_xlsx=null"])
    scans, les = pl.run_inventory(cfg, "ucsf", workers=1)
    assert len(scans) >= 14 and les.volume_mm3.min() > 0
    df = pl.run_split(cfg)
    assert set(df.split) == {"fit", "val", "test"}
    assert df.groupby("patient_id").split.nunique().max() == 1

    d = cfg["detector"]
    for r in df.itertuples():
        if r.split == "fit":
            p = nn.fold_dir(str(work / "nnUNet_results"), d["dataset_name"], int(r.fold), d["trainer"]) / "validation"
        else:
            p = work / "pred" / r.split
        save_prob(probs[r.scan_id], p / f"{nn.case_name(r.scan_id)}.npz")

    for src in ("oof", "val", "test"):
        c = pl.build_cache(cfg, src, workers=1)
        assert {"pos", "neg"} <= set(c.label)
    pr = pl.mine_pairs(cfg, "oof")
    assert pr.matched_idx.notna().sum() > 0

    infos = pl.train_scorers(cfg)
    assert {i["cell"] for i in infos} == {"A", "B", "C", "D"}
    for src in ("val", "test"):
        sc = pl.score_split(cfg, src)
        assert sc.filter(like="_lam").shape[1] == 4
    res = pl.evaluate(cfg, "test")
    summ = res["summary"]
    assert set(summ.method) >= {"detector", "girish_filter"}
    assert summ["sens_small@1FP"].between(0, 1).all()
    assert any(res["differences"].a.str.startswith("("))  # interaction term present
    pa = pl.pair_accuracy(cfg, "test")
    assert isinstance(pa, pd.DataFrame)
