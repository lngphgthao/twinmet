"""Shortened nnU-Net v2 trainer for free-tier GPUs.

Copied into the installed nnunetv2 package by `twinmet.detector.nnunet.install_trainer()` so that
`nnUNetv2_train ... -tr nnUNetTrainer_Short` can find it. Settings come from environment variables
so the same file serves every experiment:

    TWINMET_EPOCHS        (default 120)
    TWINMET_ITERS         (default 250)   iterations per epoch
    TWINMET_SAVE_EVERY    (default 5)     checkpoint_latest frequency
    TWINMET_OVERSAMPLE_FG (default 0.5)   fraction of patches forced to contain foreground
    TWINMET_TTA           (default 0)     mirroring test-time augmentation in the final OOF validation
                                          (off: ~8x faster and identical to how val/test are predicted)
    TWINMET_DEADLINE      (unix time)     after the epoch that crosses it: save checkpoint_latest, exit(0)
                                          -> the next Kaggle session resumes with --c
    TWINMET_EXIT_AFTER    (epochs)        profiling: stop after N epochs without validation

No __init__ override on purpose: nnUNetTrainer.__init__ records its arguments by reading
inspect.signature(self.__init__) and looking each name up in its own locals(); a subclass
__init__(self, *args, **kwargs) makes that lookup fail with KeyError: 'args'. The settings are
applied in initialize(), which nnU-Net calls before training, before resuming (--c) and before --val.
"""
import os
import sys
import time

import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainer_Short(nnUNetTrainer):
    def _twinmet_settings(self):
        self.num_epochs = int(os.environ.get("TWINMET_EPOCHS", 120))
        self.num_iterations_per_epoch = int(os.environ.get("TWINMET_ITERS", 250))
        self.save_every = int(os.environ.get("TWINMET_SAVE_EVERY", 5))
        self.oversample_foreground_percent = float(os.environ.get("TWINMET_OVERSAMPLE_FG", 0.5))
        self._deadline = float(os.environ.get("TWINMET_DEADLINE", "inf"))
        self._exit_after = int(os.environ.get("TWINMET_EXIT_AFTER", 0))
        # T4/P100: keep AMP on CUDA (default), avoid torch.compile on old GPUs
        if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] < 7:
            os.environ.setdefault("nnUNet_compile", "f")

    def initialize(self):
        if not self.was_initialized:
            self._twinmet_settings()      # before super(): it decides torch.compile there
        super().initialize()

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        out = super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        if os.environ.get("TWINMET_TTA", "0") != "1":
            self.inference_allowed_mirroring_axes = None   # training augmentation keeps mirroring
        return out

    def on_epoch_end(self):
        done = self.current_epoch + 1
        last = done >= self.num_epochs
        stop = not last and (time.time() > self._deadline or (self._exit_after and done >= self._exit_after))
        if stop:
            self.save_every = 1          # make the parent save checkpoint_latest for this epoch
        super().on_epoch_end()
        if stop:
            self.print_to_log_file(f"twinmet: stopping after epoch {done} (deadline/profiling); resume with --c")
            sys.exit(0)
