"""Kiểm thử mô-đun D5: dạng phương án, entropy, quy tắc từ chối theo kích thước tập dự đoán,
mốc so sánh theo độ tự tin, hiệu chuẩn theo tầng và vòng lặp qua nhiều lần chia.

Chạy:  python -m pytest tests/test_abstain.py -q
"""

import math

import numpy as np
import pytest

from src.conformal.simulate import make_synthetic
from src.conformal.split import conformal_predict, coverage, set_sizes
from src.eval.abstain import (OPTION_FORMATS, abstention_metrics, abstention_trials, accuracy_of_most_confident,
                              answer_mask, conformal_sets, entropy_bits, group_stats, option_format)
from src.eval.analysis import conformal_trials, split_indices


def _data(n, seed, **kw):
    rng = np.random.default_rng(seed)
    probs, labels = make_synthetic(n, rng, **kw)
    return probs, labels, probs.argmax(axis=1) == labels


# --------------------------------------------------------------------------------------
# Đặc trưng của câu hỏi
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("options,expected", [
    (("1", "2", "3", "4"), "một chữ số"),
    (("$1$", "$2$", " 3 ", "4."), "một chữ số"),
    (("0", "5", "7", "9"), "một chữ số"),
    (("10", "2", "3", "4"), "số khác"),
    (("$2,5$", "$-3$", "0.75", "+12"), "số khác"),
    (("−1", "1", "2", "3"), "số khác"),                    # dấu trừ Unicode: có dấu nên không phải "một chữ số"
    (("1 m", "2", "3", "4"), "không phải số"),
    (("$\\frac{1}{2}$", "1", "2", "3"), "không phải số"),
    (("Hà Nội", "Huế", "Đà Nẵng", "Cần Thơ"), "không phải số"),
    (("1", "2", "3", ""), "không phải số"),
])
def test_option_format(options, expected):
    assert option_format(options) == expected
    assert expected in OPTION_FORMATS


def test_entropy_bits():
    h = entropy_bits([[0.25, 0.25, 0.25, 0.25], [1.0, 0.0, 0.0, 0.0], [0.5, 0.5, 0.0, 0.0]])
    assert h == pytest.approx([2.0, 0.0, 1.0])
    assert np.all(entropy_bits(np.random.default_rng(0).dirichlet(np.ones(4), size=50)) <= 2.0 + 1e-12)
    with pytest.raises(ValueError):
        entropy_bits([0.5, 0.5])


# --------------------------------------------------------------------------------------
# Quy tắc từ chối và thước đo
# --------------------------------------------------------------------------------------

def test_answer_mask_by_set_size():
    sets = np.array([[0, 0, 0, 0], [0, 1, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]], dtype=bool)
    assert answer_mask(sets, 1).tolist() == [False, True, False, False, False]      # tập rỗng cũng bị từ chối
    assert answer_mask(sets, 2).tolist() == [False, True, True, False, False]
    assert answer_mask(sets, 4).tolist() == [False, True, True, True, True]
    with pytest.raises(ValueError):
        answer_mask(sets, 0)


def test_abstention_metrics_hand_example():
    answered = [1, 1, 1, 0, 0, 0, 0, 1]
    correct = [1, 1, 0, 1, 0, 0, 0, 1]
    m = abstention_metrics(answered, correct)
    assert (m["n"], m["n_answered"]) == (8, 4)
    assert m["answer_rate"] == 0.5
    assert m["selective_accuracy"] == 0.75                 # 3 đúng trong 4 câu được trả lời
    assert m["answered_wrong_rate"] == 1 / 8               # 1 câu trả lời sai trên 8 câu
    assert m["errors_avoided"] == 3 / 4                    # 4 câu sai, từ chối 3
    assert m["correct_lost"] == 1 / 4                      # 4 câu đúng, từ chối oan 1
    # đẳng thức: tỉ lệ trả lời sai = tỉ lệ trả lời × (1 − độ chính xác trong các câu được trả lời)
    assert m["answered_wrong_rate"] == pytest.approx(m["answer_rate"] * (1 - m["selective_accuracy"]))


def test_abstention_metrics_degenerate_cases():
    none = abstention_metrics([0, 0, 0], [1, 0, 1])
    assert none["answer_rate"] == 0 and none["selective_accuracy"] is None and none["answered_wrong_rate"] == 0
    assert none["errors_avoided"] == 1.0 and none["correct_lost"] == 1.0
    all_right = abstention_metrics([1, 0], [1, 1])
    assert all_right["errors_avoided"] is None and all_right["correct_lost"] == 0.5
    all_wrong = abstention_metrics([1, 0], [0, 0])
    assert all_wrong["correct_lost"] is None and all_wrong["selective_accuracy"] == 0.0
    with pytest.raises(ValueError):
        abstention_metrics([], [])
    with pytest.raises(ValueError):
        abstention_metrics([1, 0], [1])


def test_accuracy_of_most_confident():
    conf = [0.9, 0.8, 0.7, 0.6, 0.5]
    correct = [1, 0, 1, 1, 0]
    assert accuracy_of_most_confident(conf, correct, 0) is None
    assert accuracy_of_most_confident(conf, correct, 1) == 1.0
    assert accuracy_of_most_confident(conf, correct, 2) == 0.5
    assert accuracy_of_most_confident(conf, correct, 5) == pytest.approx(0.6)       # trả lời hết = độ chính xác chung
    # thứ tự câu không ảnh hưởng
    assert accuracy_of_most_confident(conf[::-1], correct[::-1], 3) == pytest.approx(2 / 3)
    with pytest.raises(ValueError):
        accuracy_of_most_confident(conf, correct, 6)


def test_accuracy_of_most_confident_ties_use_expectation():
    conf = [0.9, 0.7, 0.7, 0.7, 0.1]
    correct = [1, 1, 0, 0, 1]
    # m = 2: câu 0 chắc chắn được chọn; câu thứ hai rút ngẫu nhiên trong ba câu bằng nhau (đúng 1/3)
    assert accuracy_of_most_confident(conf, correct, 2) == pytest.approx((1 + 1 / 3) / 2)
    assert accuracy_of_most_confident(conf, correct, 4) == pytest.approx(2 / 4)


# --------------------------------------------------------------------------------------
# Tập dự đoán
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["lac", "aps", "aps_det"])
def test_conformal_sets_without_strata_equals_conformal_predict(method):
    probs, labels, _ = _data(400, 1)
    cal, test = np.arange(0, 200), np.arange(200, 400)
    a, qa = conformal_sets(probs, labels, cal, test, 0.1, method, np.random.default_rng(7))
    b, qb = conformal_predict(probs[cal], labels[cal], probs[test], 0.1, method, np.random.default_rng(7))
    assert np.array_equal(a, b) and qa == qb


@pytest.mark.parametrize("method", ["lac", "aps", "aps_det"])
def test_singleton_set_is_the_top_option(method):
    # Cơ sở của bảo đảm Pr(trả lời ∧ sai) ≤ α: tập một phương án luôn là phương án xác suất cao nhất
    probs, labels, _ = _data(3000, 2)
    cal, test = np.arange(0, 1500), np.arange(1500, 3000)
    n_single = 0
    for alpha in (0.05, 0.2, 0.4):
        sets, _ = conformal_sets(probs, labels, cal, test, alpha, method, np.random.default_rng(3))
        single = set_sizes(sets) == 1
        n_single += int(single.sum())
        assert np.array_equal(sets[single].argmax(axis=1), probs[test][single].argmax(axis=1))
    assert n_single > 100                                  # phép kiểm trên không rỗng (APS tất định cho ít tập đơn)


def test_lac_singleton_rule_is_a_probability_threshold():
    # Với LAC: trả lời  ⇔  p lớn nhất ≥ c  và  p lớn nhì < c,  với c = 1 − q̂
    probs, labels, _ = _data(2000, 4)
    cal, test = np.arange(0, 1000), np.arange(1000, 2000)
    for alpha in (0.05, 0.1, 0.3):
        sets, qhat = conformal_sets(probs, labels, cal, test, alpha, "lac")
        top2 = np.sort(probs[test], axis=1)[:, ::-1][:, :2]
        expected = (1 - top2[:, 0] <= qhat) & (1 - top2[:, 1] > qhat)
        assert np.array_equal(answer_mask(sets, 1), expected)


def test_stratified_calibration_restores_coverage_in_the_hard_group():
    # Nhóm "khó": mô hình quá tự tin (temperature 3). Ngưỡng chung phủ thiếu nhóm này; ngưỡng riêng thì không.
    rng = np.random.default_rng(5)
    p_easy, y_easy = make_synthetic(6000, rng)
    p_hard, y_hard = make_synthetic(2000, rng, temperature=3.0)
    probs, labels = np.vstack([p_easy, p_hard]), np.concatenate([y_easy, y_hard])
    strata = np.array(["dễ"] * 6000 + ["khó"] * 2000)
    perm = rng.permutation(8000)
    cal, test = perm[:4000], perm[4000:]
    alpha = 0.1
    hard = strata[test] == "khó"
    plain, _ = conformal_sets(probs, labels, cal, test, alpha, "lac")
    strat, qhat = conformal_sets(probs, labels, cal, test, alpha, "lac", strata=strata)
    cov_plain = coverage(plain[hard], labels[test][hard])
    cov_strat = coverage(strat[hard], labels[test][hard])
    assert cov_plain < 1 - alpha - 0.05                    # phủ thiếu rõ
    assert abs(cov_strat - (1 - alpha)) < 0.04             # gần mục tiêu (n kiểm tra ≈ 1000, sai số chuẩn ≈ 0,01)
    assert abs(coverage(strat[~hard], labels[test][~hard]) - (1 - alpha)) < 0.03
    assert set(qhat) == {"dễ", "khó"} and qhat["khó"] > qhat["dễ"]


def test_stratum_without_calibration_points_gets_full_sets():
    probs, labels, _ = _data(100, 6)
    strata = np.array(["a"] * 90 + ["b"] * 10)
    cal, test = np.arange(0, 80), np.arange(80, 100)       # tầng "b" chỉ có ở phần kiểm tra
    sets, qhat = conformal_sets(probs, labels, cal, test, 0.1, "lac", strata=strata)
    assert math.isinf(qhat["b"]) and sets[strata[test] == "b"].all()
    with pytest.raises(ValueError):
        conformal_sets(probs, labels, cal, test, 0.1, "lac", strata=strata[:50])


def test_group_stats_hand_example():
    sets = np.array([[1, 0, 0, 0], [1, 1, 0, 0], [0, 0, 1, 0], [1, 1, 1, 1]], dtype=bool)
    labels = [0, 2, 2, 3]
    correct = [True, False, True, False]
    answered = answer_mask(sets, 1)
    g = group_stats(sets, labels, correct, answered, ["x", "x", "y", "y"])
    assert g["x"] == {"n": 2, "accuracy": 0.5, "coverage": 0.5, "mean_size": 1.5, "share_size_1": 0.5,
                      "share_full": 0.0, "answer_rate": 0.5, "selective_accuracy": 1.0, "answered_wrong_rate": 0.0}
    assert g["y"]["coverage"] == 1.0 and g["y"]["mean_size"] == 2.5 and g["y"]["share_full"] == 0.5
    assert g["y"]["answer_rate"] == 0.5 and g["y"]["selective_accuracy"] == 1.0


# --------------------------------------------------------------------------------------
# Lặp qua nhiều lần chia
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["lac", "aps"])
def test_trials_use_the_same_sets_as_d3(method):
    probs, labels, correct = _data(1200, 8)
    d5 = abstention_trials(probs, labels, correct, 0.1, method, n_splits=4, seed=12)
    d3 = conformal_trials(probs, labels, 0.1, method, correct=correct, n_splits=4, seed=12)
    for a, b in zip(d5["trials"], d3["trials"]):
        assert (a["coverage"], a["mean_size"], a["size_dist"], a["test_accuracy"]) == \
               (b["coverage"], b["mean_size"], b["size_dist"], b["test_accuracy"])
        assert a["qhat"] == b["qhat"]
    assert d5["coverage_mean"] == d3["coverage_mean"] and d5["mean_size_std"] == d3["mean_size_std"]


def test_trials_metrics_are_consistent():
    probs, labels, correct = _data(2000, 9, temperature=1.5)
    groups = {"nhóm": np.array(["a", "b", "c", "d"])[np.arange(2000) % 4], "một nhóm": np.array(["tất cả"] * 2000)}
    res = abstention_trials(probs, labels, correct, 0.1, "lac", max_size=1, groups=groups, n_splits=5, seed=3)
    assert res["max_size"] == 1 and not res["stratified"] and res["selective_n_splits"] == 5
    for t, (cal, test) in zip(res["trials"], split_indices(2000, 5, 0.5, 3)):
        assert t["n_cal"] == len(cal) and t["n_test"] == len(test) == t["n"]
        assert t["answer_rate"] == pytest.approx(t["size_dist"][1])                  # trả lời ⇔ tập một phương án
        assert t["answered_wrong_rate"] == pytest.approx(t["answer_rate"] * (1 - t["selective_accuracy"]))
        # chọn theo độ tự tin với cùng số câu không thể kém hơn nhiều: với LAC, quy tắc là một ngưỡng trên p
        assert t["baseline_accuracy"] >= t["selective_accuracy"] - 0.03
        whole = t["by_group"]["một nhóm"]["tất cả"]
        assert whole["n"] == t["n"] and whole["coverage"] == t["coverage"] and whole["mean_size"] == t["mean_size"]
        assert whole["answer_rate"] == t["answer_rate"] and whole["selective_accuracy"] == t["selective_accuracy"]
        assert sum(e["n"] for e in t["by_group"]["nhóm"].values()) == t["n"]
    whole = res["by_group"]["một nhóm"]["tất cả"]
    assert whole["answer_rate_mean"] == pytest.approx(res["answer_rate_mean"])
    assert whole["selective_accuracy_std"] == pytest.approx(res["selective_accuracy_std"])
    assert whole["share_size_1_mean"] == pytest.approx(res["size_dist_mean"][1])
    assert whole["share_full_mean"] == pytest.approx(res["size_dist_mean"][4])
    assert set(res["by_group"]["nhóm"]) == {"a", "b", "c", "d"}


def test_larger_max_size_answers_more_and_is_less_accurate():
    probs, labels, correct = _data(4000, 10)
    r1 = abstention_trials(probs, labels, correct, 0.1, "lac", max_size=1)
    r2 = abstention_trials(probs, labels, correct, 0.1, "lac", max_size=2)
    r4 = abstention_trials(probs, labels, correct, 0.1, "lac", max_size=4)
    assert r1["answer_rate_mean"] < r2["answer_rate_mean"] < r4["answer_rate_mean"]
    assert r1["selective_accuracy_mean"] > r2["selective_accuracy_mean"] > r4["selective_accuracy_mean"]
    assert r4["answer_rate_mean"] == pytest.approx(1 - r4["size_dist_mean"][0])
    # trả lời hết (trừ tập rỗng, ở đây không có) thì độ chính xác là độ chính xác chung
    assert r4["size_dist_mean"][0] == 0 and r4["selective_accuracy_mean"] == pytest.approx(r4["test_accuracy_mean"])


@pytest.mark.parametrize("method,kw", [("lac", {}), ("lac", {"temperature": 3.0}), ("aps", {"temperature": 0.5}),
                                       ("lac", {"bias": [1.5, 0.0, 0.0, 0.0]})])
def test_answered_wrong_rate_is_bounded_by_alpha(method, kw):
    # Bảo đảm của quy tắc tập một phương án: Pr(trả lời ∧ sai) ≤ α, kể cả khi mô hình hiệu chuẩn kém.
    # 200 lần chia của 3 000 câu: trung bình phải nằm dưới α (cộng một khoảng nhỏ cho sai số mô phỏng).
    probs, labels, correct = _data(3000, 11, **kw)
    for alpha in (0.05, 0.1, 0.2):
        res = abstention_trials(probs, labels, correct, alpha, method, max_size=1, n_splits=200, seed=1)
        assert res["answered_wrong_rate_mean"] <= alpha + 0.006
        assert res["coverage_mean"] >= 1 - alpha - 0.006
        # cận cho sai số trong các câu được trả lời: α / tỉ lệ trả lời
        assert 1 - res["selective_accuracy_mean"] <= alpha / res["answer_rate_mean"] + 0.02


def test_max_size_two_has_no_such_guarantee():
    # Mô hình quá tự tin: với tập ≤ 2 phương án, tỉ lệ trả lời sai vượt α rõ rệt (vẫn đúng với tập một phương án)
    probs, labels, correct = _data(4000, 12, temperature=3.0)
    alpha = 0.05
    r1 = abstention_trials(probs, labels, correct, alpha, "lac", max_size=1, n_splits=50)
    r2 = abstention_trials(probs, labels, correct, alpha, "lac", max_size=2, n_splits=50)
    assert r1["answered_wrong_rate_mean"] <= alpha + 0.006
    assert r2["answered_wrong_rate_mean"] > alpha + 0.03


def test_stratified_trials_report_per_stratum_thresholds_and_bound_each_stratum():
    # 5 000 câu "dễ" (mô hình hiệu chuẩn đúng) và 1 000 câu "khó" (mô hình rất quá tự tin): ngưỡng chung do
    # nhóm đông quyết định, nên nhóm khó bị trả lời sai nhiều.
    rng = np.random.default_rng(13)
    p_easy, y_easy = make_synthetic(5000, rng)
    p_hard, y_hard = make_synthetic(1000, rng, temperature=6.0)
    probs, labels = np.vstack([p_easy, p_hard]), np.concatenate([y_easy, y_hard])
    correct = probs.argmax(axis=1) == labels
    strata = np.array(["dễ"] * 5000 + ["khó"] * 1000)
    alpha = 0.1
    plain = abstention_trials(probs, labels, correct, alpha, "lac", groups={"tầng": strata}, n_splits=40)
    strat = abstention_trials(probs, labels, correct, alpha, "lac", groups={"tầng": strata}, strata=strata, n_splits=40)
    assert strat["stratified"] and set(strat["trials"][0]["qhat"]) == {"dễ", "khó"}
    hard_plain, hard_strat = plain["by_group"]["tầng"]["khó"], strat["by_group"]["tầng"]["khó"]
    assert hard_plain["answered_wrong_rate_mean"] > alpha + 0.1           # ngưỡng chung: nhóm khó vượt α xa
    assert hard_plain["coverage_mean"] < 1 - alpha - 0.1                  # và bị phủ thiếu
    assert hard_strat["answered_wrong_rate_mean"] <= alpha                # ngưỡng riêng: từng tầng đều dưới α
    assert strat["by_group"]["tầng"]["dễ"]["answered_wrong_rate_mean"] <= alpha
    assert abs(hard_strat["coverage_mean"] - (1 - alpha)) < 0.02


def test_group_never_answered_gives_none_not_nan():
    # Nhóm "u": phân phối đều, tập luôn gồm 4 hoặc 0 phương án nên không bao giờ được trả lời
    probs, labels, correct = _data(600, 14)
    probs[:100] = 0.25
    correct[:100] = False
    groups = {"g": np.array(["u"] * 100 + ["v"] * 500)}
    res = abstention_trials(probs, labels, correct, 0.1, "lac", groups=groups, n_splits=3)
    u = res["by_group"]["g"]["u"]
    assert u["answer_rate_mean"] == 0.0 and u["selective_accuracy_mean"] is None and u["selective_n_splits"] == 0
    assert res["by_group"]["g"]["v"]["selective_n_splits"] == 3


def test_trials_reject_bad_shapes():
    probs, labels, correct = _data(50, 15)
    with pytest.raises(ValueError):
        abstention_trials(probs, labels[:10], correct, 0.1)
    with pytest.raises(ValueError):
        abstention_trials(probs, labels, correct, 0.1, groups={"g": np.zeros(7)})
    with pytest.raises(ValueError):
        abstention_trials(probs, labels, correct, 0.1, max_size=0)
