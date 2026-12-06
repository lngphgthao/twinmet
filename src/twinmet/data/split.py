"""Patient-level split: fit / val / test, plus K out-of-fold groups inside fit.

All scans of a patient share one split and one fold (no leakage across longitudinal scans).
Stratified on lesion burden and presence of small lesions at patient level.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def patient_table(scans: pd.DataFrame, les: pd.DataFrame, small_mm3: float) -> pd.DataFrame:
    agg = dict(n_scans=("scan_id", "size"), n_lesions=("n_lesions", "sum"), official_test=("official_test", "max"))
    if "prior_surgery" in scans:  # any post-operative scan -> patient counted as post-operative
        agg["prior_surgery"] = ("prior_surgery", "max")
    pt = scans.groupby("patient_id").agg(**agg).reset_index()
    if len(les):
        small = les[les.volume_mm3 < small_mm3].groupby("patient_id").size().rename("n_small")
        pt = pt.merge(small, on="patient_id", how="left")
    else:
        pt["n_small"] = 0
    pt["n_small"] = pt["n_small"].fillna(0).astype(int)
    pt["has_small_lesion"] = (pt.n_small > 0).astype(int)
    pt["lesion_burden_bin"] = pd.cut(pt.n_lesions, [-1, 1, 3, 10, np.inf], labels=False).astype(int)
    return pt


def _stratified_assign(df: pd.DataFrame, strat_cols: list[str], fracs: dict[str, float],
                       rng: np.random.Generator) -> pd.Series:
    """Assign each row to a group with the requested fractions inside every stratum."""
    out = pd.Series(index=df.index, dtype=object)
    names = list(fracs)
    p = np.array([fracs[n] for n in names], dtype=float)
    p /= p.sum()
    key = df[strat_cols].astype(str).agg("|".join, axis=1)
    carry = np.zeros(len(names))  # carry rounding remainders across strata to hit global fractions
    for _, idx in df.groupby(key).groups.items():
        idx = rng.permutation(np.asarray(idx))
        want = np.clip(p * len(idx) + carry, 0, None)
        want = want * len(idx) / max(want.sum(), 1e-9)
        counts = np.floor(want).astype(int)
        rem = len(idx) - counts.sum()
        order = np.argsort(-(want - counts))
        counts[order[:rem]] += 1
        carry = carry + p * len(idx) - counts
        start = 0
        for n, c in zip(names, counts):
            out.loc[idx[start:start + c]] = n
            start += c
    return out


def make_split(scans: pd.DataFrame, les: pd.DataFrame, *, small_mm3: float, test_frac: float,
               val_frac: float, oof_folds: int, stratify_on: list[str], seed: int) -> pd.DataFrame:
    """Return scans with columns `split` in {fit, val, test, official_test} and `fold` (fit only)."""
    rng = np.random.default_rng(seed)
    pt = patient_table(scans, les, small_mm3)
    stratify_on = [c for c in stratify_on if c in pt]
    has_labeled_official = bool(pt.official_test.any()) and scans.loc[scans.official_test, "seg"].notna().all()
    pt["split"] = None
    if has_labeled_official:
        pt.loc[pt.official_test, "split"] = "test"
        dev = pt[~pt.official_test]
        pt.loc[dev.index, "split"] = _stratified_assign(dev, stratify_on,
                                                        {"fit": 1 - val_frac, "val": val_frac}, rng)
    else:
        # Unlabeled official test (if any) is kept aside and never used for metrics.
        pt.loc[pt.official_test, "split"] = "official_test_unlabeled"
        dev = pt[~pt.official_test]
        pt.loc[dev.index, "split"] = _stratified_assign(
            dev, stratify_on, {"fit": 1 - val_frac - test_frac, "val": val_frac, "test": test_frac}, rng)
    pt["fold"] = -1
    fit = pt[pt.split == "fit"]
    folds = _stratified_assign(fit, stratify_on, {str(k): 1.0 for k in range(oof_folds)}, rng)
    pt.loc[fit.index, "fold"] = folds.astype(int)
    out = scans.merge(pt[["patient_id", "split", "fold"]], on="patient_id", how="left")
    _check_no_leak(out)
    return out


def _check_no_leak(df: pd.DataFrame) -> None:
    per_patient = df.groupby("patient_id").agg(ns=("split", "nunique"), nf=("fold", "nunique"))
    bad = per_patient[(per_patient.ns > 1) | (per_patient.nf > 1)]
    if len(bad):
        raise AssertionError(f"Patient leakage across splits/folds: {bad.index.tolist()[:10]}")


def split_report(df: pd.DataFrame, les: pd.DataFrame, small_mm3: float) -> pd.DataFrame:
    les = les.merge(df[["scan_id", "split"]], on="scan_id")
    les["small"] = les.volume_mm3 < small_mm3
    a = df.groupby("split").agg(patients=("patient_id", "nunique"), scans=("scan_id", "size"))
    b = les.groupby("split").agg(lesions=("lesion", "size"), small_lesions=("small", "sum"))
    return a.join(b)
