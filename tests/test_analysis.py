"""Kiểm thử mô-đun phân tích D3: quy tắc lượt khối xác suất thấp, khoảng tin cậy Wilson,
McNemar mọi cặp có hiệu chỉnh Bonferroni, conformal qua nhiều lần chia.

Chạy:  python -m pytest tests/test_analysis.py -q
"""

import math

import numpy as np
import pytest

from src.conformal.split import conformal_quantile
from src.eval.analysis import (accuracy_by_group, accuracy_summary, conformal_trials, coverage_reference,
                               expected_calibration_error, model_table, pairwise_mcnemar, question_probs,
                               split_indices, wilson_interval)
from src.eval.mcq import MCQ, debiased_probs, make_permutations
from src.eval.paired import compare_models

CYCLIC = make_permutations("cyclic")


def _record(qid, perm, p_orig, mass=1.0):
    """Bản ghi chấm điểm tối thiểu: p_orig là phân phối trên phương án GỐC, được xếp lại theo perm."""
    return {"id": qid, "perm": list(perm), "p_pos": [float(p_orig[orig]) for orig in perm], "mass": mass}


def _question(qid, answer):
    return MCQ(id=qid, question="?", options=("a", "b", "c", "d"), answer=answer)


def _random_records(n_questions, rng):
    records = []
    for i in range(n_questions):
        for perm in CYCLIC:
            records.append(_record(f"q{i}", perm, rng.dirichlet(np.ones(4)), mass=float(rng.uniform(0.6, 1.0))))
    return records


# --------------------------------------------------------------------------------------
# 1. Quy tắc lượt khối xác suất thấp
# --------------------------------------------------------------------------------------

def test_question_probs_without_threshold_equals_debiased_probs():
    records = _random_records(20, np.random.default_rng(0))
    ours, ref = question_probs(records), debiased_probs(records)
    assert set(ours) == set(ref)
    for qid, e in ours.items():
        assert e["n_records"] == e["n_used"] == 4
        assert np.allclose(e["p"], ref[qid])
        assert math.isclose(e["p"].sum(), 1.0)


def test_low_mass_records_are_dropped_from_the_average():
    good = np.array([0.1, 0.1, 0.7, 0.1])
    noise = np.array([0.97, 0.01, 0.01, 0.01])        # nhiễu: khối gần 0 nhưng sau chuẩn hóa trông rất "chắc"
    records = [_record("q", CYCLIC[0], good), _record("q", CYCLIC[1], good),
               _record("q", CYCLIC[2], good), _record("q", CYCLIC[3], noise, mass=1e-7)]
    kept = question_probs(records, min_mass=0.5)["q"]
    assert (kept["n_records"], kept["n_used"]) == (4, 3)
    assert np.allclose(kept["p"], good)
    # Không lọc thì nhiễu kéo lệch trung bình
    assert not np.allclose(question_probs(records)["q"]["p"], good)


def test_mass_equal_to_threshold_is_kept():
    records = [_record("q", CYCLIC[0], [0.4, 0.3, 0.2, 0.1], mass=0.5)]
    assert question_probs(records, min_mass=0.5)["q"]["n_used"] == 1


def test_question_with_no_usable_record_is_unanswered():
    p = [1.0, 0.0, 0.0, 0.0]                           # nhiễu chỉ vào đúng đáp án
    records = [_record("q", perm, p, mass=1e-6) for perm in CYCLIC]
    assert question_probs(records, min_mass=0.5)["q"]["p"] is None
    table = model_table([_question("q", 0)], records, min_mass=0.5)
    assert not table["answered"][0] and table["pred"][0] == -1
    assert not table["correct"][0]                     # không trả lời thì tính là sai, dù nhiễu trỏ trúng đáp án
    assert np.allclose(table["probs"][0], 0.25)        # conformal: không có thông tin
    assert model_table([_question("q", 0)], records)["correct"][0]      # không lọc thì "đúng" nhờ nhiễu


def test_model_table_follows_question_order_and_counts():
    rng = np.random.default_rng(1)
    records = _random_records(6, rng)
    questions = [_question(f"q{i}", int(rng.integers(4))) for i in (4, 0, 5, 2)]
    table = model_table(questions, records)
    ref = debiased_probs(records)
    assert table["ids"] == ["q4", "q0", "q5", "q2"]
    for i, q in enumerate(questions):
        assert np.allclose(table["probs"][i], ref[q.id])
        assert table["pred"][i] == int(np.argmax(ref[q.id]))
        assert table["correct"][i] == (table["pred"][i] == q.answer)
    assert table["labels"].tolist() == [q.answer for q in questions]
    assert table["n_records"].tolist() == [4, 4, 4, 4] and table["answered"].all()


def test_model_table_rejects_questions_without_records():
    with pytest.raises(ValueError):
        model_table([_question("q0", 0), _question("khong_co", 1)], _random_records(1, np.random.default_rng(2)))


# --------------------------------------------------------------------------------------
# 2. Khoảng tin cậy Wilson
# --------------------------------------------------------------------------------------

def test_wilson_known_values():
    low, high = wilson_interval(5, 10)
    assert math.isclose(low, 0.2366, abs_tol=5e-5) and math.isclose(high, 0.7634, abs_tol=5e-5)
    z2 = 1.959963984540054 ** 2
    low, high = wilson_interval(0, 10)                 # k = 0: cận dưới bằng 0, cận trên z²/(n + z²)
    assert low == 0.0 and math.isclose(high, z2 / (10 + z2), rel_tol=1e-9)
    low, high = wilson_interval(10, 10)                # đối xứng với trường hợp k = 0
    assert high == 1.0 and math.isclose(low, 10 / (10 + z2), rel_tol=1e-9)


@pytest.mark.parametrize("k,n,conf", [(0, 7, 0.95), (3, 7, 0.95), (7, 7, 0.9), (211, 419, 0.95),
                                      (3426, 5713, 0.95), (4134, 5713, 0.99), (1, 500, 0.95)])
def test_wilson_matches_statsmodels(k, n, conf):
    proportion = pytest.importorskip("statsmodels.stats.proportion")
    ref_low, ref_high = proportion.proportion_confint(k, n, alpha=1 - conf, method="wilson")
    low, high = wilson_interval(k, n, conf)
    assert math.isclose(low, ref_low, abs_tol=1e-12) and math.isclose(high, ref_high, abs_tol=1e-12)


def test_wilson_basic_properties():
    for k, n in [(0, 5), (2, 5), (5, 5), (40, 100), (4000, 10000)]:
        low, high = wilson_interval(k, n)
        assert 0.0 <= low <= k / n <= high <= 1.0
        low2, high2 = wilson_interval(n - k, n)        # đổi "đúng" thành "sai" thì khoảng lật quanh 1/2
        assert math.isclose(low, 1 - high2, abs_tol=1e-12) and math.isclose(high, 1 - low2, abs_tol=1e-12)
    w = [wilson_interval(4 * m, 10 * m)[1] - wilson_interval(4 * m, 10 * m)[0] for m in (1, 10, 100, 1000)]
    assert w[0] > w[1] > w[2] > w[3]                   # nhiều câu hơn thì khoảng hẹp hơn
    lo95, hi95 = wilson_interval(40, 100, 0.95)
    lo99, hi99 = wilson_interval(40, 100, 0.99)
    assert lo99 < lo95 and hi99 > hi95
    with pytest.raises(ValueError):
        wilson_interval(1, 0)
    with pytest.raises(ValueError):
        wilson_interval(6, 5)


def test_wilson_interval_always_contains_the_point_estimate():
    """Với mọi k, n: 0 <= cận dưới <= p̂ <= cận trên <= 1, kể cả hai đầu mút k = 0 và k = n.
    Ở hai đầu mút, cận phải ĐÚNG bằng 0 và 1 trên mọi máy, không lệch cỡ 1e-17 do làm tròn."""
    for n in list(range(1, 61)) + [419, 5713]:
        for conf in (0.9, 0.95, 1 - 0.05 / 3):
            assert wilson_interval(0, n, conf)[0] == 0.0
            assert wilson_interval(n, n, conf)[1] == 1.0
            for k in range(n + 1) if n <= 60 else (0, 1, n // 2, n - 1, n):
                low, high = wilson_interval(k, n, conf)
                assert 0.0 <= low <= k / n <= high <= 1.0
                assert low < high


def test_wilson_exact_coverage_is_close_to_nominal():
    """Độ phủ THẬT của khoảng Wilson, tính bằng cách cộng xác suất nhị thức của mọi k mà khoảng chứa p."""
    n = 40
    for p in (0.05, 0.25, 0.5, 0.6):
        cover = sum(math.comb(n, k) * p ** k * (1 - p) ** (n - k)
                    for k in range(n + 1) if wilson_interval(k, n)[0] <= p <= wilson_interval(k, n)[1])
        assert 0.90 <= cover <= 0.99


def test_accuracy_summary_and_by_group():
    correct = np.array([1, 1, 0, 1, 0, 0, 1, 1], dtype=bool)
    groups = np.array(["Toán", "Toán", "Toán", "Sử", "Sử", "Sử", "Sử", "Toán"])
    s = accuracy_summary(correct)
    assert (s["n"], s["k"], s["acc"]) == (8, 5, 5 / 8)
    assert (s["ci_low"], s["ci_high"]) == wilson_interval(5, 8)
    g = accuracy_by_group(correct, groups)
    assert list(g) == ["Sử", "Toán"]
    assert (g["Toán"]["k"], g["Toán"]["n"]) == (3, 4) and (g["Sử"]["k"], g["Sử"]["n"]) == (2, 4)
    assert sum(v["k"] for v in g.values()) == s["k"]
    with pytest.raises(ValueError):
        accuracy_by_group(correct, groups[:3])


# --------------------------------------------------------------------------------------
# 3. McNemar mọi cặp, hiệu chỉnh Bonferroni
# --------------------------------------------------------------------------------------

def _three_models(n=600, seed=3):
    rng = np.random.default_rng(seed)
    skill = rng.random(n)                              # độ khó chung của câu làm ba mô hình tương quan
    return {"yếu": skill > 0.55, "khá": skill + 0.1 * rng.standard_normal(n) > 0.45,
            "giỏi": skill + 0.1 * rng.standard_normal(n) > 0.30}


def test_pairwise_mcnemar_covers_all_pairs_with_bonferroni():
    correct = _three_models()
    rows = pairwise_mcnemar(correct, alpha=0.05)
    assert [(r["a"], r["b"]) for r in rows] == [("yếu", "khá"), ("yếu", "giỏi"), ("khá", "giỏi")]
    for r in rows:
        ref = compare_models(correct[r["a"]], correct[r["b"]])
        assert r["n_comparisons"] == 3
        assert (r["n10"], r["n01"], r["p_exact"]) == (ref["n10"], ref["n01"], ref["p_exact"])
        assert math.isclose(r["p_bonferroni"], min(1.0, 3 * ref["p_exact"]))
        assert r["significant"] == (r["p_bonferroni"] < 0.05)
        assert math.isclose(r["diff"], r["acc_a"] - r["acc_b"])
        # Khoảng chưa hiệu chỉnh là khoảng 95% thường; khoảng Bonferroni rộng hơn và cùng tâm
        assert math.isclose(r["ci_low_unadjusted"], ref["ci_low"]) and math.isclose(r["ci_high_unadjusted"], ref["ci_high"])
        assert r["ci_low"] < r["ci_low_unadjusted"] < r["diff"] < r["ci_high_unadjusted"] < r["ci_high"]


def test_pairwise_mcnemar_identical_models_and_two_models():
    a = np.random.default_rng(4).random(200) > 0.4
    rows = pairwise_mcnemar({"m1": a, "m2": a.copy()})
    assert len(rows) == 1 and rows[0]["n_comparisons"] == 1
    assert rows[0]["p_exact"] == rows[0]["p_bonferroni"] == 1.0 and not rows[0]["significant"]
    assert rows[0]["ci_low"] == rows[0]["ci_low_unadjusted"]          # một cặp thì không có gì để hiệu chỉnh
    with pytest.raises(ValueError):
        pairwise_mcnemar({"m1": a})


def test_bonferroni_p_is_capped_at_one():
    rng = np.random.default_rng(5)
    correct = {f"m{i}": rng.random(50) > 0.5 for i in range(3)}       # ba mô hình ngẫu nhiên như nhau
    assert all(0.0 <= r["p_exact"] <= r["p_bonferroni"] <= 1.0 for r in pairwise_mcnemar(correct))


# --------------------------------------------------------------------------------------
# 3b. Sai số hiệu chuẩn kỳ vọng (ECE)
# --------------------------------------------------------------------------------------

def test_ece_hand_computed_example():
    # Khoảng (0; 0,1]: một điểm, tự tin 0,05, sai        -> lệch 0,05
    # Khoảng (0,1; 0,2]: hai điểm, tự tin 0,15, đúng 1/2 -> lệch 0,35
    # Khoảng (0,9; 1]: một điểm, tự tin 0,95, đúng       -> lệch 0,05
    res = expected_calibration_error([0.05, 0.15, 0.15, 0.95], [0, 1, 0, 1], n_bins=10)
    assert math.isclose(res["ece"], (1 * 0.05 + 2 * 0.35 + 1 * 0.05) / 4)
    assert math.isclose(res["mce"], 0.35)
    assert [b["n"] for b in res["bins"]] == [1, 2, 0, 0, 0, 0, 0, 0, 0, 1]
    assert res["bins"][2]["confidence"] is None and res["bins"][2]["gap"] is None
    assert math.isclose(res["bins"][1]["gap"], 0.5 - 0.15)
    assert (res["n"], res["n_bins"]) == (4, 10) and math.isclose(res["accuracy"], 0.5)


def test_ece_bins_are_closed_on_the_right():
    # Mốc 0,25; 0,5; 0,75 biểu diễn chính xác trong máy, nên phép thử không phụ thuộc làm tròn
    res = expected_calibration_error([0.0, 0.25, 0.5, 0.75, 1.0, 0.26], [1, 1, 1, 1, 1, 1], n_bins=4)
    assert [b["n"] for b in res["bins"]] == [2, 2, 1, 1]        # 0 và 0,25 | 0,26 và 0,5 | 0,75 | 1


def test_ece_of_constant_overconfidence_and_of_calibrated_model():
    rng = np.random.default_rng(11)
    n = 20000
    # 0,85 nằm hẳn trong khoảng (0,8; 0,9], không trùng mốc nào, nên không phụ thuộc cách máy làm tròn mốc
    over = expected_calibration_error(np.full(n, 0.85), rng.random(n) < 0.6)
    assert math.isclose(over["ece"], 0.25, abs_tol=0.02) and math.isclose(over["ece"], over["mce"])
    assert over["bins"][8]["n"] == n and over["bins"][8]["gap"] < 0     # tự tin quá mức: gap âm
    conf = rng.uniform(0.25, 1.0, size=n)
    good = expected_calibration_error(conf, rng.random(n) < conf)   # đúng với xác suất bằng độ tự tin
    assert good["ece"] < 0.02


def test_ece_identities_and_bounds():
    rng = np.random.default_rng(12)
    conf = rng.uniform(0.25, 1.0, size=3000)
    correct = rng.random(3000) < conf ** 2                      # tự tin quá mức ở mọi mức
    for n_bins in (1, 5, 10, 15):
        res = expected_calibration_error(conf, correct, n_bins)
        used = [b for b in res["bins"] if b["n"]]
        assert sum(b["n"] for b in res["bins"]) == 3000 and len(res["bins"]) == n_bins
        assert 0.0 <= res["ece"] <= res["mce"] <= 1.0
        # Tổng có dấu của các độ lệch, nhân trọng số, bằng độ chính xác trừ độ tự tin trung bình
        signed = sum(b["n"] * b["gap"] for b in used) / 3000
        assert math.isclose(signed, res["accuracy"] - res["mean_confidence"], abs_tol=1e-12)
        assert res["ece"] >= abs(signed) - 1e-12
    one = expected_calibration_error(conf, correct, 1)          # một khoảng: ECE = |acc − conf trung bình|
    assert math.isclose(one["ece"], abs(one["accuracy"] - one["mean_confidence"]))


def test_ece_bins_match_sklearn_calibration_curve():
    calibration = pytest.importorskip("sklearn.calibration")
    rng = np.random.default_rng(13)
    conf = rng.uniform(0.25, 1.0, size=5000)
    correct = rng.random(5000) < 0.2 + 0.7 * conf
    res = expected_calibration_error(conf, correct, n_bins=10)
    prob_true, prob_pred = calibration.calibration_curve(correct, conf, n_bins=10, strategy="uniform")
    used = [b for b in res["bins"] if b["n"]]                   # sklearn chỉ trả về các khoảng không rỗng
    assert len(used) == len(prob_true)
    assert np.allclose([b["accuracy"] for b in used], prob_true)
    assert np.allclose([b["confidence"] for b in used], prob_pred)


def test_ece_rejects_bad_input():
    with pytest.raises(ValueError):
        expected_calibration_error([0.5, 0.6], [1])
    with pytest.raises(ValueError):
        expected_calibration_error([], [])
    with pytest.raises(ValueError):
        expected_calibration_error([0.5, 1.2], [1, 0])
    with pytest.raises(ValueError):
        expected_calibration_error([0.5], [1], n_bins=0)


# --------------------------------------------------------------------------------------
# 4. Conformal qua nhiều lần chia
# --------------------------------------------------------------------------------------

def _calibrated_data(n=4000, seed=6):
    """Xác suất p̂ ngẫu nhiên và nhãn lấy đúng theo p̂, tức mô hình hiệu chuẩn hoàn hảo."""
    rng = np.random.default_rng(seed)
    probs = rng.dirichlet(np.array([0.6, 0.6, 0.6, 0.6]), size=n)
    labels = (rng.random(n)[:, None] > np.cumsum(probs, axis=1)).sum(axis=1).clip(max=3)
    groups = np.array(["A", "B", "C"])[rng.integers(3, size=n)]
    return probs, labels, groups


def test_split_indices_are_reproducible_partitions():
    splits = split_indices(101, n_splits=5, cal_fraction=0.4, seed=12)
    assert len(splits) == 5
    for cal, test in splits:
        assert len(cal) == 40 and len(test) == 61
        assert sorted(np.concatenate([cal, test]).tolist()) == list(range(101))
    again = split_indices(101, n_splits=5, cal_fraction=0.4, seed=12)
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(splits, again))
    assert not np.array_equal(splits[0][0], splits[1][0])                      # các lần chia khác nhau
    assert not np.array_equal(splits[0][0], split_indices(101, 5, 0.4, seed=13)[0][0])


@pytest.mark.parametrize("method", ["lac", "aps", "aps_det"])
@pytest.mark.parametrize("alpha", [0.05, 0.1])
def test_conformal_trials_reach_target_coverage(method, alpha):
    probs, labels, groups = _calibrated_data()
    res = conformal_trials(probs, labels, alpha, method, groups=groups, n_splits=5, seed=12)
    assert len(res["trials"]) == 5
    ref = coverage_reference(2000, 2000, alpha)
    # Trung bình 5 lần chia phải gần mức lý thuyết; bản APS tất định được phép phủ dư
    assert res["coverage_mean"] > ref["expected"] - 4 * ref["std_total"] / math.sqrt(5)
    if method != "aps_det":
        assert res["coverage_mean"] < ref["expected"] + 4 * ref["std_total"] / math.sqrt(5)
    for t in res["trials"]:
        assert t["n_cal"] + t["n_test"] == len(labels)
        assert math.isclose(sum(t["size_dist"]), 1.0)
        assert math.isclose(sum(j * f for j, f in enumerate(t["size_dist"])), t["mean_size"])
        assert sum(g["n"] for g in t["by_group"].values()) == t["n_test"]
        assert math.isclose(sum(g["n"] * g["coverage"] for g in t["by_group"].values()) / t["n_test"], t["coverage"])
    assert set(res["by_group"]) == {"A", "B", "C"}
    assert math.isclose(res["coverage_mean"], np.mean([t["coverage"] for t in res["trials"]]))
    assert math.isclose(res["coverage_std"], np.std([t["coverage"] for t in res["trials"]], ddof=1))


def test_conformal_trials_match_a_direct_computation():
    probs, labels, _ = _calibrated_data(n=600, seed=7)
    res = conformal_trials(probs, labels, 0.1, "lac", n_splits=3, cal_fraction=0.5, seed=12)
    for t, (cal, test) in zip(res["trials"], split_indices(600, 3, 0.5, 12)):
        qhat = conformal_quantile(1 - probs[cal, labels[cal]], 0.1)             # LAC viết lại bằng tay
        hit = (1 - probs[test, labels[test]]) <= qhat
        assert math.isclose(t["qhat"], qhat) and math.isclose(t["coverage"], hit.mean())
        assert math.isclose(t["mean_size"], ((1 - probs[test]) <= qhat).sum(axis=1).mean())


def test_conformal_trials_are_reproducible_and_report_test_accuracy():
    probs, labels, groups = _calibrated_data(n=800, seed=8)
    correct = probs.argmax(axis=1) == labels
    a = conformal_trials(probs, labels, 0.1, "aps", groups=groups, correct=correct, seed=12)
    b = conformal_trials(probs, labels, 0.1, "aps", groups=groups, correct=correct, seed=12)
    assert a == b
    assert a != conformal_trials(probs, labels, 0.1, "aps", groups=groups, correct=correct, seed=13)
    for t, (_, test) in zip(a["trials"], split_indices(800, 5, 0.5, 12)):
        assert math.isclose(t["test_accuracy"], correct[test].mean())
    assert "test_accuracy_mean" not in conformal_trials(probs, labels, 0.1, "lac")


def test_unanswered_rows_do_not_break_validity():
    """Thay 5% số hàng bằng phân phối đều (câu mô hình không trả lời): độ phủ biên vẫn đạt."""
    probs, labels, _ = _calibrated_data(n=4000, seed=9)
    probs[np.random.default_rng(9).random(4000) < 0.05] = 0.25
    res = conformal_trials(probs, labels, 0.1, "lac", n_splits=5, seed=12)
    ref = coverage_reference(2000, 2000, 0.1)
    assert res["coverage_mean"] > ref["expected"] - 4 * ref["std_total"] / math.sqrt(5)


def test_coverage_reference_bounds_and_simulation():
    for n_cal, alpha in [(20, 0.1), (99, 0.05), (2856, 0.1), (2856, 0.05)]:
        ref = coverage_reference(n_cal, 500, alpha)
        assert ref["lower_bound"] - 1e-12 <= ref["expected"] <= ref["upper_bound"] + 1e-12
        assert ref["std_total"] > ref["std_calibration"] > 0
    # Mô phỏng: điểm không phù hợp đều trên [0, 1], q̂ là thống kê thứ tự thứ k
    n_cal, n_test, alpha, n_trials = 50, 200, 0.1, 20000
    rng = np.random.default_rng(10)
    ref = coverage_reference(n_cal, n_test, alpha)
    qhat = np.sort(rng.random((n_trials, n_cal)), axis=1)[:, ref["k"] - 1]
    cover = (rng.random((n_trials, n_test)) <= qhat[:, None]).mean(axis=1)
    assert math.isclose(cover.mean(), ref["expected"], abs_tol=4 * ref["std_total"] / math.sqrt(n_trials))
    assert math.isclose(cover.std(ddof=1), ref["std_total"], rel_tol=0.03)
    assert math.isclose(qhat.std(ddof=1), ref["std_calibration"], rel_tol=0.03)   # độ phủ có điều kiện chính là q̂


def test_coverage_reference_when_calibration_set_is_too_small():
    ref = coverage_reference(5, 100, 0.05)             # k = ⌈6 × 0,95⌉ = 6 > 5: q̂ = +∞
    assert ref["k"] == 6 and ref["expected"] == 1.0 and ref["std_total"] == 0.0
