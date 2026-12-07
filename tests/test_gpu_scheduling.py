"""GPU scheduling helpers: detector deadline, nnU-Net predict split across GPUs, resource monitor,
overlapped candidate step. No GPU or nnU-Net needed (fake commands)."""
import sys
import time

import pandas as pd
import pytest

from twinmet import experiment, pipeline as pl
from twinmet.config import load_config
from twinmet.detector import nnunet as nn


@pytest.fixture
def cfg(tmp_path):
    return load_config(None, [f"paths.work_dir={tmp_path / 'work'}", f"paths.scratch_dir={tmp_path / 'scratch'}",
                              "detector.epochs=100"])


def _fold_log(cfg, fold, n_epochs, sec):
    d = cfg["detector"]
    fd = nn.fold_dir(experiment._w(cfg, "nnUNet_results"), d["dataset_name"], fold, d["trainer"],
                     configuration=d["configuration"])
    fd.mkdir(parents=True)
    lines = []
    for e in range(n_epochs):
        lines += [f"2026-12-07 01:00:00.000: ", f"2026-12-07 01:00:00.000: Epoch {e}",
                  f"2026-12-07 01:00:00.000: Epoch time: {sec} s"]
    (fd / "training_log_2026_12_7_01_00_00.txt").write_text("\n".join(lines) + "\n")


def test_cmd_predict_parts():
    c = nn.cmd_predict(501, "in", "out", folds=range(2), num_parts=2, part_id=1, npp=1, nps=1)
    assert c[c.index("-num_parts") + 1] == "2" and c[c.index("-part_id") + 1] == "1"
    assert "--continue_prediction" in c and c[c.index("-nps") + 1] == "1"
    assert "-num_parts" not in nn.cmd_predict(501, "in", "out")


def test_current_epoch_counts_resumed_logs_once(tmp_path):
    (tmp_path / "training_log_a.txt").write_text("x: Epoch 0\nx: Epoch 1\nx: Epoch 2\n")
    (tmp_path / "training_log_b.txt").write_text("x: Epoch 1\nx: Epoch 2\nx: Epoch 3\n")   # resumed at 1
    assert nn.current_epoch(tmp_path) == 4


def test_train_deadline(cfg):
    now = time.time()
    deadline = now + 10 * 3600
    # unknown speed -> old conservative rule (keep 1 h)
    assert experiment._train_deadline(cfg, 0, deadline) == pytest.approx(deadline - 3600)
    # 10 epochs done at 600 s/epoch -> 90 left = 15 h: cannot finish -> train until 15 min before the end
    _fold_log(cfg, 0, 10, 600.0)
    assert experiment._train_deadline(cfg, 0, deadline) == pytest.approx(deadline - 900)
    # 95 done at 600 s/epoch -> 5 left: finishes -> keep 1 h for the OOF validation
    _fold_log(cfg, 1, 95, 600.0)
    assert experiment._train_deadline(cfg, 1, deadline) == pytest.approx(deadline - 3600)


def test_sec_per_epoch_from_profile(cfg):
    p = experiment._w(cfg, "logs", "profile_detector.csv")
    p.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"setting": ["2fold_da1", "2fold_da1", "2fold_da2", "2fold_da2", "1fold_da3"],
                  "parallel_folds": [2, 2, 2, 2, 1], "n_proc_da": [1, 1, 2, 2, 3],
                  "sec_per_epoch": [300.0, 310.0, 200.0, 210.0, 150.0]}).to_csv(p, index=False)
    cfg["detector"]["n_proc_da"] = 2
    assert experiment._sec_per_epoch(cfg, 0) == pytest.approx(205.0)
    cfg["detector"]["n_proc_da"] = None            # auto on 2 folds -> cpus//2 - 1
    assert experiment._n_proc_da(cfg, 2) >= 1


def test_background_job(tmp_path):
    ok = tmp_path / "a.out"
    p = pl._popen([sys.executable, "-c", f"open(r'{ok}', 'w').write('1')"], tmp_path / "a.log", {})
    assert pl.BackgroundJob([p], [tmp_path / "a.log"], [ok]).wait(every=1)
    p = pl._popen([sys.executable, "-c", "import time; time.sleep(60)"], tmp_path / "b.log", {})
    assert pl.BackgroundJob([p], [tmp_path / "b.log"]).wait(deadline=time.time() + 2, every=1) is False
    assert p.poll() is not None
    p = pl._popen([sys.executable, "-c", "raise SystemExit(3)"], tmp_path / "c.log", {})
    with pytest.raises(RuntimeError):
        pl.BackgroundJob([p], [tmp_path / "c.log"]).wait(every=1)


def test_candidates_overlap_order(cfg, monkeypatch):
    """Prediction of the next source is launched before the previous source is cached."""
    events = []

    class FakeJob:
        def __init__(self, src):
            self.src = src

        def wait(self, deadline=None):
            events.append(f"wait {self.src}")
            return True

    def fake_predict(cfg, src, wait=True):
        events.append(f"predict {src}")
        return FakeJob(src)

    def fake_cache(cfg, src, workers, delete_npz=False):
        events.append(f"cache {src}")
        experiment._w(cfg, "candidates", f"{src}.csv").parent.mkdir(parents=True, exist_ok=True)
        experiment._w(cfg, "candidates", f"{src}.csv").write_text("x\n")

    monkeypatch.setattr(pl, "nnunet_predict", fake_predict)
    monkeypatch.setattr(pl, "build_cache", fake_cache)
    cfg["candidates"]["prob_threshold"] = 0.05
    experiment._candidates(cfg, 1, lambda h, w: True, time.time() + 3600)
    assert events == ["predict val", "cache oof", "wait val", "predict test", "cache val",
                      "wait test", "cache test"]

    # prob_threshold = auto: val is predicted and the threshold chosen on it before any cache is built
    events.clear()
    for s in ("oof", "val", "test"):
        experiment._w(cfg, "candidates", f"{s}.csv").unlink()
    cfg["candidates"]["prob_threshold"] = "auto"
    pl.reset_candidates(cfg)                       # settings changed -> fresh start

    def fake_choose(cfg, workers=3):
        events.append("choose threshold")
        experiment._w(cfg, "candidates", "threshold.json").write_text('{"prob_threshold": 0.01}')
        return 0.01

    monkeypatch.setattr(pl, "choose_threshold", fake_choose)
    experiment._candidates(cfg, 1, lambda h, w: True, time.time() + 3600)
    assert events == ["predict val", "wait val", "choose threshold", "predict test", "cache oof", "cache val",
                      "wait test", "cache test"]


def test_monitor_without_gpu(tmp_path):
    with experiment.GpuMonitor(tmp_path / "u.csv", every=1) as m:
        time.sleep(1.5)
    assert m.mean_util() == {} or all(0 <= v <= 100 for v in m.mean_util().values())
