"""Inventory of a dataset release -> scans.csv + lesions.csv (week-1 deliverable in the proposal).

For each case folder we record: patient id, scan id, file paths, shape, spacing, label values
present, and per-lesion volume (mm^3), longest extent and slice count after binarisation and
26-connected component labelling.
"""
from __future__ import annotations

import fnmatch
import os
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from .. import io, lesions


def _first_match(files: list[str], patterns: list[str]) -> str | None:
    for pat in patterns:
        hits = sorted(f for f in files if fnmatch.fnmatch(os.path.basename(f), pat))
        if hits:
            return hits[0]
    return None


def find_cases(root: str | Path, t1_patterns: list[str], seg_patterns: list[str]) -> list[dict]:
    """A 'case' is any folder that directly contains a file matching the T1-post patterns.
    Also supports flat folders (all cases in one dir) by grouping on the file-name prefix."""
    root = Path(root)
    cases = []
    for dirpath, _, filenames in os.walk(root):
        files = [os.path.join(dirpath, f) for f in filenames if f.endswith((".nii", ".nii.gz"))]
        t1s = [f for f in files if any(fnmatch.fnmatch(os.path.basename(f), p) for p in t1_patterns)]
        if not t1s:
            continue
        if len(t1s) == 1:
            seg = _first_match([f for f in files if f not in t1s], seg_patterns)
            cases.append({"case_dir": dirpath, "t1post": t1s[0], "seg": seg})
        else:  # flat layout: match each T1 with a seg sharing the same prefix
            for t1 in t1s:   # seg shares the image's file stem, e.g. X_001.nii.gz + X_001_segm.nii.gz
                stem = os.path.basename(t1).split(".nii")[0]
                same = [f for f in files if os.path.basename(f).startswith(stem + "_") and f != t1]
                cases.append({"case_dir": dirpath, "t1post": t1, "seg": _first_match(same, seg_patterns),
                              "flat": True})
    return cases


def _scan_id(case: dict) -> str:
    d = Path(case["case_dir"]).name
    f = Path(case["t1post"]).name.split(".nii")[0]
    # Use folder name if it is case-specific, otherwise the file stem
    if case.get("flat") or d.lower() in {"images", "imagestr", "data", "train", "test"}:
        return f
    return d


def patient_id_of(scan_id: str, sep: str | None = None, regex: str | None = None) -> str:
    if regex:
        m = re.match(regex, scan_id)
        if not m:
            raise ValueError(f"scan id {scan_id!r} does not match patient_id_regex {regex!r}")
        return m.group(1)
    return scan_id.split(sep)[0] if sep else scan_id


def _describe(args) -> tuple[dict, list[dict]]:
    case, lesion_labels, sep, test_hint, regex = args
    scan_id = _scan_id(case)
    row = {
        "scan_id": scan_id,
        "patient_id": patient_id_of(scan_id, sep, regex),
        "t1post": case["t1post"],
        "seg": case["seg"],
        "official_test": bool(test_hint) and test_hint.lower() in Path(case["case_dir"]).as_posix().lower().split("/"),
    }
    img = io.read(case["t1post"])
    row.update(shape="x".join(map(str, img.array.shape)),
               spacing="x".join(f"{s:.3f}" for s in img.spacing),
               voxel_mm3=img.voxel_mm3,
               zero_background=float((img.array == 0).mean()))
    les_rows: list[dict] = []
    if case["seg"]:
        seg = io.read(case["seg"], dtype=np.int16)
        row["seg_shape_match"] = seg.array.shape == img.array.shape
        vals = np.unique(seg.array)
        row["label_values"] = " ".join(str(int(v)) for v in vals)
        lab, n = lesions.components(io.binarize_labels(seg.array, lesion_labels))
        stats = lesions.component_stats(lab, n, seg.spacing)
        row["n_lesions"] = len(stats)
        row["total_lesion_mm3"] = float(sum(s["volume_mm3"] for s in stats))
        for s in stats:
            les_rows.append({"scan_id": scan_id, "patient_id": row["patient_id"], "lesion": s["label"],
                             "volume_mm3": s["volume_mm3"], "n_voxels": s["n_voxels"],
                             "max_extent_mm": s["max_extent_mm"], "n_slices_z": s["n_slices_z"],
                             "cz": s["centroid"][0], "cy": s["centroid"][1], "cx": s["centroid"][2]})
    else:
        row.update(seg_shape_match=None, label_values="", n_lesions=np.nan, total_lesion_mm3=np.nan)
    return row, les_rows


def build_inventory(root, t1_patterns, seg_patterns, lesion_labels, patient_sep="_",
                    test_hint=None, workers: int = 4, patient_regex: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    cases = find_cases(root, t1_patterns, seg_patterns)
    if not cases:
        raise FileNotFoundError(f"No T1-post files matching {t1_patterns} under {root}")
    jobs = [(c, lesion_labels, patient_sep, test_hint, patient_regex) for c in cases]
    rows, les = [], []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for r, l in ex.map(_describe, jobs, chunksize=4):
            rows.append(r)
            les.extend(l)
    scans = pd.DataFrame(rows).sort_values("scan_id").reset_index(drop=True)
    if scans["scan_id"].duplicated().any():
        dup = scans.loc[scans.scan_id.duplicated(keep=False), "scan_id"].tolist()
        raise ValueError(f"Duplicate scan ids: {dup[:10]}")
    return scans, pd.DataFrame(les)


def ucsf_metadata(xlsx_path) -> pd.DataFrame:
    """Subject table of UCSF-BMSR (sheet RENAMED): prior surgery, scanner, slice thickness, counts."""
    m = pd.read_excel(xlsx_path, sheet_name=0)
    m = m.rename(columns={"SubjectID": "scan_id", "Prior Craniotomy/Biopsy/Resection": "prior_surgery_str",
                          "ScannerType": "scanner", "Slice Thickness (mm)": "slice_thickness_mm",
                          "NumberMetastases": "n_mets_table", "VolumeMetastases_mm3": "vol_mets_table",
                          "CancerType": "cancer_type", "BraTS_ID": "brats_id"})
    m["prior_surgery"] = (m.prior_surgery_str.astype(str).str.strip().str.lower() == "yes").astype(int)
    m["in_brats_mets"] = m.brats_id.notna().astype(int)
    keep = ["scan_id", "prior_surgery", "scanner", "slice_thickness_mm", "cancer_type", "n_mets_table",
            "vol_mets_table", "in_brats_mets", "brats_id"]
    return m[[c for c in keep if c in m]]


def summarize(scans: pd.DataFrame, les: pd.DataFrame, small_mm3: float = 100.0) -> str:
    lines = [
        f"scans: {len(scans)} | patients: {scans.patient_id.nunique()} | with seg: {scans.seg.notna().sum()}",
        f"official-test scans: {int(scans.official_test.sum())}",
        f"spacings (top 5): {scans.spacing.value_counts().head(5).to_dict()}",
        f"label values seen: {sorted(set(' '.join(scans.label_values.dropna()).split()))}",
    ]
    if len(les):
        small = les.volume_mm3 < small_mm3
        lines += [
            f"lesions: {len(les)} | <{small_mm3:g} mm3: {int(small.sum())} ({small.mean():.1%})",
            f"patients with >=1 small lesion: {les.loc[small, 'patient_id'].nunique()}",
            f"lesion volume mm3 quantiles: {les.volume_mm3.quantile([.1, .25, .5, .75, .9]).round(1).to_dict()}",
            f"scans with 0 lesions: {int((scans.n_lesions == 0).sum())}",
        ]
    if "seg_shape_match" in scans and (scans.seg_shape_match == False).any():  # noqa: E712
        lines.append(f"WARNING: {int((scans.seg_shape_match == False).sum())} seg/image shape mismatches")  # noqa: E712
    return "\n".join(lines)
