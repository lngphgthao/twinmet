"""Cheap false-positive filter in the spirit of Girish et al. (BraTS-METS 2026): re-score detector
candidates from confidence, intensity and shape features with a gradient-boosted classifier.
Trained on the same out-of-fold fit candidates as the CNN scorer (labels pos vs neg; ambiguous excluded).

A second, deliberately minimal "appearance-only" classifier (volume + contrast + detector score)
is used to check that appearance-matched pairs are really balanced (proposal §5): if it separates
matched pairs well above chance, the matching left a usable shortcut.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

BASE_FEATURES = ["max_prob", "mean_prob", "log_volume", "max_extent_mm", "int_mean", "int_max", "int_std",
                 "peak_intensity", "elongation", "flatness", "sphericity_proxy", "depth_mm"]


def feature_matrix(c: pd.DataFrame, radii=(1.5, 3.0, 5.0)) -> pd.DataFrame:
    X = c.copy()
    X["log_volume"] = np.log10(X.volume_mm3.clip(lower=1e-3))
    cols = BASE_FEATURES + [f"C{r:g}" for r in radii] + [f"ring_brain{r:g}" for r in radii] + [f"ring_iqr{r:g}" for r in radii]
    return X[[k for k in cols if k in X]]


def train_filter(fit: pd.DataFrame, seed: int = 0, radii=(1.5, 3.0, 5.0)) -> HistGradientBoostingClassifier:
    d = fit[fit.label.isin(["pos", "neg"])]
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                         class_weight="balanced", random_state=seed)
    clf.fit(feature_matrix(d, radii), (d.label == "pos").astype(int))
    return clf


def appearance_only_pair_accuracy(cands: pd.DataFrame, pairs: pd.DataFrame, partner: str, contrast_col: str,
                                  fit: pd.DataFrame, seed: int = 0) -> float:
    """Train volume+contrast+score classifier on fit, return fraction of pairs where pos scores higher."""
    cols = ["log_volume", contrast_col, "max_prob"]
    d = fit[fit.label.isin(["pos", "neg"])].assign(log_volume=lambda x: np.log10(x.volume_mm3.clip(lower=1e-3)))
    clf = HistGradientBoostingClassifier(max_iter=100, random_state=seed).fit(d[cols], (d.label == "pos").astype(int))
    p = pairs.dropna(subset=[f"{partner}_idx"])
    X = cands.assign(log_volume=lambda x: np.log10(x.volume_mm3.clip(lower=1e-3)))[cols]
    sp = clf.predict_proba(X.loc[p.pos_idx.astype(int)])[:, 1]
    sn = clf.predict_proba(X.loc[p[f"{partner}_idx"].astype(int)])[:, 1]
    return float((sp > sn).mean() + 0.5 * (sp == sn).mean())
