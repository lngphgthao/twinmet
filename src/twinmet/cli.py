"""Command line entry point:  python -m twinmet.cli <stage> [options] [--set key=value ...]

Examples
    python -m twinmet.cli status                 # what is done / left
    python -m twinmet.cli profile                # seconds per nnU-Net epoch on this GPU
    python -m twinmet.cli run --hours 11.3       # run every unfinished step (resumable)
  single stages:
    python -m twinmet.cli inventory --which ucsf
    python -m twinmet.cli split
    python -m twinmet.cli nnunet-prepare
    python -m twinmet.cli nnunet-train --fold 0 --gpu 0
    python -m twinmet.cli nnunet-predict --which val
    python -m twinmet.cli cache --source oof
    python -m twinmet.cli pairs
    python -m twinmet.cli scorers --cells A B C D --lambdas 1.0
    python -m twinmet.cli score --source val
    python -m twinmet.cli evaluate --source test
"""
from __future__ import annotations

import argparse

from . import pipeline as pl
from .config import dump, load_config, work_path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="twinmet")
    ap.add_argument("stage", choices=["inventory", "split", "nnunet-prepare", "nnunet-train", "nnunet-predict",
                                      "cache", "pairs", "scorers", "score", "evaluate", "pair-accuracy", "show-config",
                                      "status", "profile", "run"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], help="dotted overrides, e.g. scorer.epochs=10")
    ap.add_argument("--which", default="ucsf")
    ap.add_argument("--source", default="oof")
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--gpu", type=int, default=None)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--cells", nargs="*", default=None)
    ap.add_argument("--lambdas", nargs="*", type=float, default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--delete-npz", action="store_true")
    ap.add_argument("--hours", type=float, default=None, help="run: session budget (default experiment.session_hours)")
    ap.add_argument("--steps", nargs="*", default=None, help="run: subset of twinmet.experiment.STEPS")
    ap.add_argument("--extra-seeds", action="store_true", help="run: also train the optional extra seeds")
    a = ap.parse_args(argv)
    cfg = load_config(a.config, a.set)
    dump(cfg, work_path(cfg, "config_used.yaml"))

    if a.stage == "show-config":
        import yaml, json
        print(yaml.safe_dump(json.loads(json.dumps(cfg)), sort_keys=False, allow_unicode=True))
    elif a.stage == "inventory":
        pl.run_inventory(cfg, a.which, a.workers)
    elif a.stage == "split":
        pl.run_split(cfg)
    elif a.stage == "nnunet-prepare":
        pl.nnunet_prepare(cfg, a.workers)
    elif a.stage == "nnunet-train":
        pl.nnunet_train(cfg, a.fold, a.gpu)
    elif a.stage == "nnunet-predict":
        pl.nnunet_predict(cfg, a.which)
    elif a.stage == "cache":
        pl.build_cache(cfg, a.source, a.workers, a.delete_npz)
    elif a.stage == "pairs":
        pl.mine_pairs(cfg, a.source)
    elif a.stage == "scorers":
        pl.train_scorers(cfg, a.cells, a.lambdas, a.seeds)
    elif a.stage == "score":
        pl.score_split(cfg, a.source)
    elif a.stage == "evaluate":
        pl.evaluate(cfg, a.source)
    elif a.stage == "status":
        from .experiment import status
        print(status(cfg).to_string(index=False))
    elif a.stage == "profile":
        from .experiment import profile_detector
        profile_detector(cfg)
    elif a.stage == "run":
        from .experiment import run
        run(cfg, a.steps, a.hours, a.extra_seeds, a.workers)
    elif a.stage == "pair-accuracy":
        print(pl.pair_accuracy(cfg, a.source))


if __name__ == "__main__":
    main()
