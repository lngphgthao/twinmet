"""Shortened nnU-Net v2 trainer for free-tier GPUs.

Copied into the installed nnunetv2 package by `twinmet.detector.nnunet.install_trainer()` so that
`nnUNetv2_train ... -tr nnUNetTrainer_Short` can find it. Settings come from environment variables
so the same file serves every experiment:

    TWINMET_EPOCHS        (default 120)
    TWINMET_ITERS         (default 250)   iterations per epoch
    TWINMET_SAVE_EVERY    (default 5)     checkpoint_latest frequency -> safe resume after a 12 h cut
    TWINMET_OVERSAMPLE_FG (default 0.5)   fraction of patches forced to contain foreground
"""
import os

import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_Short(nnUNetTrainer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_epochs = int(os.environ.get("TWINMET_EPOCHS", 120))
        self.num_iterations_per_epoch = int(os.environ.get("TWINMET_ITERS", 250))
        self.save_every = int(os.environ.get("TWINMET_SAVE_EVERY", 5))
        self.oversample_foreground_percent = float(os.environ.get("TWINMET_OVERSAMPLE_FG", 0.5))
        # T4/P100: keep AMP on CUDA (default), avoid torch.compile on old GPUs
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 7:
            os.environ.setdefault("nnUNet_compile", "f")
