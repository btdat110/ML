"""Kiểm thử các phân tích bổ sung của D4: phân loại câu đổi dự đoán, tỉ lệ đổi theo độ tự tin,
hiệu ghép cặp và bootstrap cho ECE.

Chạy:  python -m pytest tests/test_quant_effects.py -q
"""

import numpy as np
import pytest

from src.eval.analysis import expected_calibration_error
from src.eval.paired import contingency
from src.eval.quant_effects import (bootstrap_ece_difference, ece_value, flip_breakdown,
                                    flip_rate_by_confidence, paired_mean_difference)


def _random_pair(seed, n=400, flip_prob=0.2):
    """Hai chế độ giả trên cùng n câu: chế độ mới chọn lại ngẫu nhiên ở một phần số câu."""
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 4, n)
    pred_ref = np.where(rng.random(n) < 0.7, labels, rng.integers(0, 4, n))
    pred_new = np.where(rng.random(n) < flip_prob, rng.integers(0, 4, n), pred_ref)
    return labels, pred_ref, pred_new


# --------------------------------------------------------------------------------------
# flip_breakdown
# --------------------------------------------------------------------------------------

def test_flip_breakdown_hand_example():
    labels = np.zeros(6, dtype=int)
    pred_ref = np.array([0, 0, 1, 1, 2, 0])
    pred_new = np.array([0, 1, 0, 2, 2, 3])
    #                    =  Đ→S S→Đ S→S =  Đ→S
    b = flip_breakdown(pred_ref, pred_ref == labels, pred_new, pred_new == labels)
    assert b == {"n": 6, "n_flip": 4, "flip_rate": pytest.approx(4 / 6), "right_to_wrong": 2,
                 "wrong_to_right": 1, "wrong_to_wrong": 1, "net_correct_change": -1}


def test_flip_breakdown_identical_predictions():
    pred = np.array([0, 1, 2, 3])
    correct = np.array([True, False, True, False])
    b = flip_breakdown(pred, correct, pred, correct)
    assert (b["n_flip"], b["flip_rate"], b["net_correct_change"]) == (0, 0.0, 0)


@pytest.mark.parametrize("seed", range(5))
def test_flip_breakdown_is_consistent_with_mcnemar_counts(seed):
    labels, pred_ref, pred_new = _random_pair(seed)
    c_ref, c_new = pred_ref == labels, pred_new == labels
    b = flip_breakdown(pred_ref, c_ref, pred_new, c_new)
    t = contingency(c_ref, c_new)
    assert (b["right_to_wrong"], b["wrong_to_right"]) == (t["n10"], t["n01"])
    assert b["right_to_wrong"] + b["wrong_to_right"] + b["wrong_to_wrong"] == b["n_flip"] == int((pred_ref != pred_new).sum())
    assert b["net_correct_change"] == int(c_new.sum()) - int(c_ref.sum())
    assert b["n_flip"] >= abs(b["net_correct_change"])                 # đổi dự đoán không bao giờ ít hơn hiệu ròng


def test_flip_breakdown_counts_unanswered_question_as_a_flip():
    # Chế độ mới không trả lời (pred = -1, tính là sai) ở một câu chế độ gốc làm đúng
    b = flip_breakdown([2, 1], [True, False], [-1, 1], [False, False])
    assert (b["n_flip"], b["right_to_wrong"], b["wrong_to_wrong"]) == (1, 1, 0)


def test_flip_breakdown_rejects_contradictory_input():
    with pytest.raises(ValueError):
        flip_breakdown([0, 1], [True, False], [0, 1], [False, False])   # cùng phương án, khác đúng/sai
    with pytest.raises(ValueError):
        flip_breakdown([0, 1], [True, False], [2, 1], [True, False])    # khác phương án, cùng đúng
    with pytest.raises(ValueError):
        flip_breakdown([0, 1], [True, False], [0], [True])
    with pytest.raises(ValueError):
        flip_breakdown([], [], [], [])


# --------------------------------------------------------------------------------------
# flip_rate_by_confidence
# --------------------------------------------------------------------------------------

def test_flip_rate_by_confidence_uses_right_closed_bins():
    conf = [0.25, 0.4, 0.40001, 0.5, 0.9, 1.0]
    flipped = [True, True, False, True, False, False]
    rows = flip_rate_by_confidence(conf, flipped, [0.25, 0.4, 0.5, 1.0])
    assert [(r["low"], r["high"]) for r in rows] == [(0.25, 0.4), (0.4, 0.5), (0.5, 1.0)]
    assert [r["n"] for r in rows] == [2, 2, 2]              # 0.25 thuộc khoảng đầu; 0.4 và 0.5 thuộc khoảng phía dưới
    assert [r["n_flip"] for r in rows] == [2, 1, 0]
    assert [r["rate"] for r in rows] == [1.0, 0.5, 0.0]


def test_flip_rate_by_confidence_totals_and_empty_bin():
    rng = np.random.default_rng(3)
    conf = rng.uniform(0.25, 0.8, 500)
    flipped = rng.random(500) < 0.3
    rows = flip_rate_by_confidence(conf, flipped, [0.25, 0.4, 0.6, 0.8, 0.9, 1.0])
    assert sum(r["n"] for r in rows) == 500
    assert sum(r["n_flip"] for r in rows) == int(flipped.sum())
    assert rows[-1]["n"] == 0 and rows[-1]["rate"] is None   # không câu nào tự tin trên 0.9


def test_flip_rate_by_confidence_rejects_bad_input():
    with pytest.raises(ValueError):
        flip_rate_by_confidence([0.2, 0.5], [True, False], [0.25, 1.0])     # 0.2 nằm ngoài
    with pytest.raises(ValueError):
        flip_rate_by_confidence([0.5], [True], [0.25, 0.25, 1.0])           # mốc không tăng
    with pytest.raises(ValueError):
        flip_rate_by_confidence([0.5], [True], [1.0])
    with pytest.raises(ValueError):
        flip_rate_by_confidence([0.5, 0.6], [True], [0.25, 1.0])


# --------------------------------------------------------------------------------------
# paired_mean_difference
# --------------------------------------------------------------------------------------

def test_paired_mean_difference_hand_example():
    r = paired_mean_difference([1.0, 2.0, 3.0, 4.0], [1.5, 2.0, 3.5, 5.0], confidence=0.95)
    d = np.array([0.5, 0.0, 0.5, 1.0])
    assert r["n"] == 4
    assert (r["mean_ref"], r["mean_new"]) == (pytest.approx(2.5), pytest.approx(3.0))
    assert r["diff"] == pytest.approx(0.5)
    assert r["se"] == pytest.approx(d.std(ddof=1) / 2)
    assert r["ci_low"] == pytest.approx(0.5 - 1.959964 * r["se"], abs=1e-6)
    assert r["ci_high"] == pytest.approx(0.5 + 1.959964 * r["se"], abs=1e-6)


def test_paired_mean_difference_agrees_with_scipy_paired_t():
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(7)
    a = rng.normal(0.0, 1.0, 300)
    b = a + rng.normal(0.05, 0.2, 300)
    r = paired_mean_difference(a, b)
    t = stats.ttest_rel(b, a)
    assert r["diff"] / r["se"] == pytest.approx(float(t.statistic))


def test_paired_interval_is_narrower_than_unpaired_when_correlated():
    rng = np.random.default_rng(11)
    a = rng.normal(0.0, 1.0, 500)
    b = a + rng.normal(0.0, 0.1, 500)
    r = paired_mean_difference(a, b)
    unpaired_se = np.sqrt(a.var(ddof=1) / 500 + b.var(ddof=1) / 500)
    assert r["se"] < 0.2 * unpaired_se


def test_paired_mean_difference_gives_calibration_gap():
    # x_i = đúng_i − tự_tin_i  =>  trung bình của x là acc − độ tự tin trung bình
    correct = np.array([1, 0, 1, 1], dtype=float)
    conf_ref, conf_new = np.array([0.9, 0.6, 0.7, 0.8]), np.array([0.95, 0.7, 0.9, 0.85])
    r = paired_mean_difference(correct - conf_ref, correct - conf_new)
    assert r["mean_ref"] == pytest.approx(0.75 - conf_ref.mean())
    assert r["diff"] == pytest.approx(conf_ref.mean() - conf_new.mean())     # cùng đúng/sai: chỉ độ tự tin đổi


def test_paired_mean_difference_edge_cases():
    r = paired_mean_difference([1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    assert (r["diff"], r["se"], r["ci_low"], r["ci_high"]) == (0.0, 0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        paired_mean_difference([1.0], [2.0])
    with pytest.raises(ValueError):
        paired_mean_difference([1.0, 2.0], [2.0])
    with pytest.raises(ValueError):
        paired_mean_difference([1.0, 2.0], [2.0, 3.0], confidence=1.0)


# --------------------------------------------------------------------------------------
# ece_value, bootstrap_ece_difference
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("n_bins", [1, 4, 10, 15])
def test_ece_value_equals_the_reference_implementation(n_bins):
    rng = np.random.default_rng(n_bins)
    conf = np.concatenate([rng.uniform(0.25, 1.0, 600), np.linspace(0.0, 1.0, 11)])   # có cả điểm nằm đúng mốc
    correct = rng.random(conf.size) < conf
    assert ece_value(conf, correct, n_bins) == pytest.approx(
        expected_calibration_error(conf, correct, n_bins)["ece"], abs=1e-12)


def _calibrated(seed, n=2000):
    rng = np.random.default_rng(seed)
    conf = rng.uniform(0.3, 1.0, n)
    return conf, rng.random(n) < conf


def test_bootstrap_point_values_and_reproducibility():
    conf_ref, correct = _calibrated(0)
    conf_new = np.clip(conf_ref + 0.05, 0, 1)
    a = bootstrap_ece_difference(conf_ref, correct, conf_new, correct, n_boot=200, seed=12)
    b = bootstrap_ece_difference(conf_ref, correct, conf_new, correct, n_boot=200, seed=12)
    c = bootstrap_ece_difference(conf_ref, correct, conf_new, correct, n_boot=200, seed=13)
    assert a == b                                            # cùng seed thì cùng kết quả
    assert (a["ci_low"], a["ci_high"]) != (c["ci_low"], c["ci_high"])
    assert a["ece_ref"] == pytest.approx(ece_value(conf_ref, correct))
    assert a["ece_new"] == pytest.approx(ece_value(conf_new, correct))
    assert a["diff"] == pytest.approx(a["ece_new"] - a["ece_ref"])
    assert a["ci_low"] <= a["boot_mean"] <= a["ci_high"]
    assert (a["n"], a["n_boot"], a["n_bins"], a["seed"]) == (2000, 200, 10, 12)


def test_bootstrap_detects_a_clearly_overconfident_mode():
    conf_ref, correct = _calibrated(1)
    conf_new = np.clip(conf_ref + 0.2, 0, 1)                 # cùng câu trả lời, tự tin hơn hẳn mức đáng có
    r = bootstrap_ece_difference(conf_ref, correct, conf_new, correct, n_boot=300)
    assert r["diff"] > 0.1 and r["ci_low"] > 0 and r["excludes_zero"]


def test_bootstrap_identical_modes_give_exactly_zero():
    conf, correct = _calibrated(2, n=500)
    r = bootstrap_ece_difference(conf, correct, conf, correct, n_boot=100)
    assert (r["diff"], r["ci_low"], r["ci_high"], r["boot_mean"]) == (0.0, 0.0, 0.0, 0.0)
    assert not r["excludes_zero"]


def test_bootstrap_two_equally_calibrated_modes_do_not_differ():
    # Hai chế độ cùng hiệu chuẩn tốt, trả lời độc lập trên cùng các câu: hiệu ECE chỉ là nhiễu
    conf_a, correct_a = _calibrated(3)
    rng = np.random.default_rng(99)
    conf_b = rng.uniform(0.3, 1.0, conf_a.size)
    correct_b = rng.random(conf_a.size) < conf_b
    r = bootstrap_ece_difference(conf_a, correct_a, conf_b, correct_b, n_boot=300)
    assert not r["excludes_zero"]


def test_bootstrap_rejects_bad_input():
    conf, correct = _calibrated(4, n=50)
    with pytest.raises(ValueError):
        bootstrap_ece_difference(conf, correct, conf, correct, n_boot=0)
    with pytest.raises(ValueError):
        bootstrap_ece_difference(conf, correct, conf + 1.0, correct)
    with pytest.raises(ValueError):
        bootstrap_ece_difference(conf, correct, conf[:-1], correct[:-1])
    with pytest.raises(ValueError):
        bootstrap_ece_difference(conf, correct, conf, correct, confidence=0.0)
