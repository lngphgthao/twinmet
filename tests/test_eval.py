"""Hand-checkable evaluator cases (proposal week 2): 1:1 match, split/merged lesions, scans with
no prediction, FP counting across sizes, FROC reading rule and patient bootstrap."""
import numpy as np
import pytest

from twinmet.candidates import extract, label_candidates
from twinmet.eval.froc import bootstrap_diff, bootstrap_sens, build_froc, lesion_table, operating_point
from twinmet.eval.matching import match, prepare_scan

SP = (1.0, 1.0, 1.0)


def ball(shape, c, r):
    zz, yy, xx = np.ogrid[:shape[0], :shape[1], :shape[2]]
    return (zz - c[0]) ** 2 + (yy - c[1]) ** 2 + (xx - c[2]) ** 2 <= r ** 2


def scan(pid, gt_balls, pred_balls, shape=(40, 40, 40)):
    gt = np.zeros(shape, bool)
    for c, r in gt_balls:
        gt |= ball(shape, c, r)
    lab = np.zeros(shape, np.int32)
    scores, peaks = [], []
    for i, (c, r, s) in enumerate(pred_balls, 1):
        lab[ball(shape, c, r) & (lab == 0)] = i
        scores.append(s); peaks.append(c)
    return prepare_scan(f"{pid}_s", pid, gt, lab, np.array(scores), np.array(peaks).reshape(-1, 3), SP)


def test_one_to_one_and_fp():
    # small GT (r=2 -> 33 vox) found; large GT (r=6) found; one FP
    se = scan("p1", [((10, 10, 10), 2), ((25, 25, 25), 6)],
              [((10, 10, 10), 2, 0.9), ((25, 25, 25), 6, 0.8), ((5, 30, 30), 2, 0.7)])
    m = match(se, np.ones(3, bool))
    assert list(m) == [0, 1]
    op = operating_point([se], 0.5)
    assert op["tp"] == 2 and op["fp"] == 1 and op["sensitivity"] == 1.0


def test_one_pred_cannot_match_two_lesions():
    # two touching GT balls -> one component; prediction covers both. Separate balls -> 2 lesions
    se = scan("p1", [((10, 10, 10), 2), ((10, 10, 20), 2)], [((10, 10, 15), 7, 0.9)])
    m = match(se, np.ones(1, bool), "iou0.01")
    assert (m >= 0).sum() == 1


def test_no_prediction_scan_counts_missed():
    se = scan("p2", [((10, 10, 10), 2)], [])
    ft = build_froc([se])
    s, f, _ = ft.sens_at(1.0, "small")
    assert s == 0.0 and f == 0.0 and ft.n_gt["small"].sum() == 1


def test_froc_reading_rule_no_extrapolation():
    # 2 scans, 2 small lesions. Scores: TP 0.9, FP 0.8, FP 0.7, TP 0.6 -> at <=1 FP/scan sens=1 (2 FP / 2 scans)
    a = scan("p1", [((10, 10, 10), 2)], [((10, 10, 10), 2, 0.9), ((30, 30, 30), 2, 0.8)])
    b = scan("p2", [((10, 10, 10), 2)], [((30, 30, 30), 2, 0.7), ((10, 10, 10), 2, 0.6)])
    ft = build_froc([a, b])
    assert ft.sens_at(0.5, "small")[0] == 0.5   # threshold 0.8 -> 1 FP/2 scans, 1/2 found
    assert ft.sens_at(1.0, "small")[0] == 1.0
    assert ft.sens_at(0.0, "small")[0] == 0.5   # threshold 0.9 -> 0 FP


def test_lesion_dice_zero_when_missed():
    se = scan("p1", [((10, 10, 10), 3), ((30, 30, 30), 3)], [((10, 10, 10), 3, 0.9)])
    lt = lesion_table([se], 0.5)
    assert lt.dice.iloc[0] == pytest.approx(1.0) and lt.dice.iloc[1] == 0.0


def test_bootstrap_runs_and_paired_diff_zero_for_identical():
    scans = [scan(f"p{i}", [((10, 10, 10), 2)], [((10, 10, 10), 2, 0.9 - i * 0.01), ((30, 30, 30), 2, 0.5)])
             for i in range(6)]
    ft = build_froc(scans)
    b = bootstrap_sens(ft, n_boot=200)
    assert b["ci_low"] <= b["point"] <= b["ci_high"]
    d = bootstrap_diff(ft, ft, n_boot=200)
    assert d["diff"] == 0 and d["ci_low"] == 0 and d["ci_high"] == 0


def test_candidate_extraction_and_labels():
    shape = (40, 40, 40)
    gt = ball(shape, (10, 10, 10), 2)
    prob = np.zeros(shape, np.float32)
    prob[ball(shape, (10, 10, 10), 3)] = 0.6
    prob[ball(shape, (10, 10, 10), 1)] = 0.9
    prob[ball(shape, (30, 30, 30), 2)] = 0.4      # far away -> negative
    prob[ball(shape, (10, 10, 15), 1)] = 0.3      # touches dilated GT region? 5 vox away -> neg/ambiguous
    lab, cands = extract(prob, SP, threshold=0.05, peak_min_distance_mm=4)
    assert len(cands) >= 2
    cands, les = label_candidates(lab, cands, gt, SP)
    assert (cands.label == "pos").sum() >= 1 and (cands.label == "neg").sum() >= 1
    assert les.covered.all()


def test_saturated_lesion_is_one_candidate_but_separate_peaks_split():
    """nnU-Net probabilities saturate at 1.0; a saturated core broken into patches by shallow dips
    must stay ONE candidate (old local-maximum peaks gave one candidate per patch), while two
    lesions joined by a deep valley are still split by the watershed."""
    sp = (1.5, 0.86, 0.86)
    z, y, x = np.ogrid[:30, :60, :90]

    def dist(c):
        return np.sqrt(((z - c[0]) * sp[0]) ** 2 + ((y - c[1]) * sp[1]) ** 2 + ((x - c[2]) * sp[2]) ** 2)

    big = np.clip(1.6 - dist((15, 30, 25)) / 8, 0, 1)
    rng = np.random.default_rng(0)
    big[(big >= 0.999) & (rng.random(big.shape) < 0.75)] = 0.98      # patchy saturated core
    gt = dist((15, 30, 25)) <= 8
    lab_old, old = extract(big.astype(np.float32), sp, peak_h=None)
    lab, new = extract(big.astype(np.float32), sp)
    assert len(old) > 1 and len(new) == 1
    cands, _ = label_candidates(lab, new, gt, sp)
    assert (cands.iou >= 0.1).all()

    # two peaks 14 mm apart, valley ~0.35 between them -> two candidates
    pair = np.maximum(np.clip(1 - dist((15, 30, 40)) / 10, 0, 1), np.clip(1 - dist((15, 30, 56)) / 10, 0, 1))
    _, two = extract(pair.astype(np.float32), sp)
    assert len(two) == 2
