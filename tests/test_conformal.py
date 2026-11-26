"""Kiểm thử split conformal và APS (A2), gồm kiểm tra độ phủ trên dữ liệu giả lập.

Chạy:  python -m pytest tests/test_conformal.py -q
"""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

from src.conformal.simulate import coverage_experiment, make_synthetic
from src.conformal.split import (aps_score_matrix, calibrate, conformal_predict, conformal_quantile,
                                 conformal_rank, coverage, coverage_by_group, coverage_by_size,
                                 lac_score_matrix, mean_set_size, predict_sets, random_split,
                                 score_matrix, set_sizes, true_label_scores)


# --------------------------------------------------------------------------------------
# Ngưỡng q̂
# --------------------------------------------------------------------------------------

def test_rank_formula():
    assert conformal_rank(20, 0.1) == 19      # ⌈21 × 0,9⌉ = ⌈18,9⌉ (đúng cỡ của bài C4)
    assert conformal_rank(100, 0.1) == 91     # ⌈101 × 0,9⌉ = ⌈90,9⌉
    assert conformal_rank(100, 0.05) == 96    # ⌈101 × 0,95⌉ = ⌈95,95⌉
    assert conformal_rank(9, 0.1) == 9        # ⌈10 × 0,9⌉ = 9


def test_rank_is_robust_to_floating_point():
    # 150 × 0,82 = 123 đúng, nhưng dấu phẩy động cho 123,00000000000001 nên ⌈·⌉ ngây thơ ra 124
    assert math.ceil((149 + 1) * (1 - 0.18)) == 124
    assert conformal_rank(149, 0.18) == 123
    # Đối chiếu với số học hữu tỉ chính xác trên một dải rộng
    from fractions import Fraction
    for a in ("0.05", "0.1", "0.18", "0.2"):
        for n in range(1, 1500):
            assert conformal_rank(n, float(a)) == math.ceil((n + 1) * (1 - Fraction(a)))


def test_quantile_is_kth_smallest():
    scores = np.array([0.9, 0.1, 0.5, 0.3, 0.7, 0.2, 0.8, 0.4, 0.6])   # n = 9, k = 9
    assert conformal_quantile(scores, 0.1) == 0.9
    assert conformal_quantile(scores, 0.5) == 0.5                        # k = ⌈10 × 0,5⌉ = 5


def test_quantile_is_infinite_when_calibration_set_too_small():
    # n = 5, α = 0,1: k = ⌈6 × 0,9⌉ = 6 > 5 nên phải lấy mọi nhãn
    qhat = conformal_quantile([0.1, 0.2, 0.3, 0.4, 0.5], 0.1)
    assert qhat == math.inf
    assert predict_sets(np.array([[0.99, 0.5, 0.2, 0.1]]), qhat).all()


def test_quantile_matches_numpy_reference():
    # Đối chiếu với thư viện chuẩn. Phân vị kiểu "inverted_cdf" của NumPy tại mức q trả về
    # giá trị nhỏ nhất có tỉ lệ tích lũy ≥ q; lấy q = (k − 0,5)/n thì đó là giá trị nhỏ thứ k.
    rng = np.random.default_rng(0)
    n_checked = 0
    for n in (7, 20, 53, 200):
        for alpha in (0.05, 0.1, 0.2):
            scores = rng.random(n)
            k = conformal_rank(n, alpha)
            if k > n:
                continue
            ours = conformal_quantile(scores, alpha)
            assert ours == np.quantile(scores, (k - 0.5) / n, method="inverted_cdf")
            # Mẹo np.quantile(scores, k/n, method="higher") hay gặp trong các bài hướng dẫn
            # trả về giá trị nhỏ thứ k + 1 khi k < n: vẫn hợp lệ nhưng thận trọng hơn cần thiết.
            if k < n:
                assert np.quantile(scores, k / n, method="higher") == np.sort(scores)[k]
            n_checked += 1
    assert n_checked >= 10


def test_invalid_inputs():
    with pytest.raises(ValueError):
        conformal_quantile([], 0.1)
    with pytest.raises(ValueError):
        conformal_quantile([0.1], 1.5)
    with pytest.raises(ValueError):
        lac_score_matrix([[0.5, 0.2, 0.2, 0.2]])     # tổng khác 1
    with pytest.raises(ValueError):
        score_matrix([[0.25] * 4], "aps")            # APS ngẫu nhiên hóa mà thiếu rng


# --------------------------------------------------------------------------------------
# Hàm điểm (tính tay)
# --------------------------------------------------------------------------------------

P = np.array([
    [0.50, 0.30, 0.15, 0.05],
    [0.05, 0.15, 0.30, 0.50],     # cùng các giá trị nhưng thứ tự ngược
])


def test_lac_scores_by_hand():
    s = lac_score_matrix(P)
    assert np.allclose(s[0], [0.50, 0.70, 0.85, 0.95])
    assert np.allclose(true_label_scores(s, [1, 3]), [0.70, 0.50])


def test_aps_deterministic_scores_by_hand():
    s = aps_score_matrix(P)
    assert np.allclose(s[0], [0.50, 0.80, 0.95, 1.00])     # tổng tích lũy theo xác suất giảm dần
    assert np.allclose(s[1], [1.00, 0.95, 0.80, 0.50])     # điểm bám theo nhãn, không theo cột


def test_aps_randomized_scores_by_hand():
    s = aps_score_matrix(P, u=[0.5, 0.0])
    assert np.allclose(s[0], [0.25, 0.65, 0.875, 0.975])   # (tổng phía trên) + 0,5 × p
    assert np.allclose(s[1], [0.95, 0.80, 0.50, 0.00])     # u = 0: chỉ tổng phía trên


def test_prediction_sets_by_hand():
    # LAC với q̂ = 0,75: lấy nhãn có p̂ ≥ 0,25
    assert predict_sets(lac_score_matrix(P), 0.75).tolist() == [[True, True, False, False],
                                                                 [False, False, True, True]]
    # APS tất định với q̂ = 0,9: lấy các nhãn xác suất cao nhất cho tới khi tổng tích lũy vượt 0,9
    sets = predict_sets(aps_score_matrix(P), 0.9)
    assert sets.tolist() == [[True, True, False, False], [False, False, True, True]]
    assert set_sizes(sets).tolist() == [2, 2]


def test_sets_grow_with_threshold_and_aps_sets_are_top_k():
    rng = np.random.default_rng(1)
    p, _ = make_synthetic(200, rng)
    for method in ("lac", "aps_det"):
        s = score_matrix(p, method)
        small, big = predict_sets(s, 0.4), predict_sets(s, 0.8)
        assert (big | ~small).all()                         # tập với ngưỡng nhỏ nằm trong tập với ngưỡng lớn
    # Tập APS tất định luôn là "k nhãn có xác suất cao nhất"
    sets = predict_sets(aps_score_matrix(p), 0.8)
    for row_p, row_s in zip(p, sets):
        k = row_s.sum()
        assert set(np.argsort(-row_p)[:k]) == set(np.flatnonzero(row_s))


# --------------------------------------------------------------------------------------
# Độ phủ thực nghiệm trên dữ liệu giả lập (kiểm chứng số học cho B1)
# --------------------------------------------------------------------------------------

TOL = 0.004   # dung sai Monte Carlo, khoảng 5 lần sai số chuẩn của trung bình với 2000 lần lặp


@pytest.mark.parametrize("method", ["lac", "aps"])
@pytest.mark.parametrize("alpha,n_cal", [(0.1, 20), (0.1, 100), (0.05, 100), (0.1, 500)])
def test_coverage_matches_theory(method, alpha, n_cal):
    r = coverage_experiment(method, alpha, n_cal, n_test=200, n_trials=2000, seed=7)
    # Điểm liên tục nên độ phủ trung bình bằng đúng k/(n+1) ...
    assert r["coverage_mean"] == pytest.approx(r["theory_exact"], abs=TOL)
    # ... và nằm trong hai cận của mệnh đề B1
    assert r["lower_bound"] - TOL <= r["coverage_mean"] <= r["upper_bound"] + TOL


def test_deterministic_aps_keeps_coverage_with_larger_sets():
    det = coverage_experiment("aps_det", 0.1, 100, seed=7)
    rnd = coverage_experiment("aps", 0.1, 100, seed=7)
    lac = coverage_experiment("lac", 0.1, 100, seed=7)
    assert det["coverage_mean"] >= 0.9 - TOL                  # vẫn đạt bảo đảm
    # Cùng độ phủ, nhưng kích thước tập: LAC < APS ngẫu nhiên hóa < APS tất định
    assert lac["size_mean"] < rnd["size_mean"] < det["size_mean"]


def test_deterministic_aps_overcovers_when_scores_tie():
    # Mô hình chỉ báo vài mức xác suất rời rạc -> nhiều điểm trùng nhau -> phủ thừa.
    # Bản ngẫu nhiên hóa phá thế trùng nên độ phủ trở về sát k/(n+1).
    rng = np.random.default_rng(11)
    levels = np.array([[0.7, 0.1, 0.1, 0.1], [0.4, 0.3, 0.2, 0.1]])
    covs = {"aps": [], "aps_det": []}
    for _ in range(1000):
        p = levels[rng.integers(0, 2, size=300)]
        for i in range(len(p)):
            p[i] = rng.permutation(p[i])
        y = np.array([rng.choice(4, p=row) for row in p])
        for method in covs:
            sets, _ = conformal_predict(p[:100], y[:100], p[100:], 0.1, method, rng)
            covs[method].append(coverage(sets, y[100:]))
    assert np.mean(covs["aps_det"]) > 0.93
    assert np.mean(covs["aps"]) == pytest.approx(91 / 101, abs=0.006)


def test_coverage_holds_for_miscalibrated_model():
    # Mô hình quá tự tin và thiên về phương án A: bảo đảm phủ không cần mô hình tốt
    bad = dict(temperature=3.0, bias=(1.5, 0, 0, 0))
    good = coverage_experiment("lac", 0.1, 100, seed=7)
    for method in ("lac", "aps"):
        r = coverage_experiment(method, 0.1, 100, seed=7, data_kw=bad)
        assert r["coverage_mean"] == pytest.approx(r["theory_exact"], abs=TOL)
    # Cái giá của mô hình kém là tập dự đoán lớn hơn
    assert coverage_experiment("lac", 0.1, 100, seed=7, data_kw=bad)["size_mean"] > good["size_mean"]


def test_coverage_breaks_under_distribution_shift():
    # Hiệu chuẩn trên câu dễ, kiểm tra trên câu khó: giả thiết hoán đổi được bị phá
    easy, hard = dict(concentration=0.2), dict(concentration=3.0)
    r = coverage_experiment("lac", 0.1, 100, seed=7, data_kw=easy, test_kw=hard)
    assert r["coverage_mean"] < 0.85

    # Với mô hình hiệu chuẩn hoàn hảo, APS ngẫu nhiên hóa vẫn giữ được độ phủ dưới dịch chuyển này:
    # điểm của nhãn thật có phân phối đều trên [0, 1] ở mọi mức độ khó, nên ngưỡng không phụ thuộc độ khó.
    r = coverage_experiment("aps", 0.1, 100, seed=7, data_kw=easy, test_kw=hard)
    assert r["coverage_mean"] == pytest.approx(0.9, abs=0.01)

    # Khi mô hình còn bị méo (quá tự tin), độ phủ của cả hai phương pháp không còn bằng k/(n+1).
    # Lý thuyết không nói trước được hướng lệch; trong cấu hình này LAC phủ thiếu, APS phủ thừa.
    over = dict(temperature=3.0)
    lac = coverage_experiment("lac", 0.1, 100, seed=7, data_kw=dict(**easy, **over), test_kw=dict(**hard, **over))
    aps = coverage_experiment("aps", 0.1, 100, seed=7, data_kw=dict(**easy, **over), test_kw=dict(**hard, **over))
    assert lac["coverage_mean"] < 0.9 - 2 * TOL
    assert abs(aps["coverage_mean"] - aps["theory_exact"]) > TOL


def test_experiment_is_reproducible():
    a = coverage_experiment("aps", 0.1, 50, n_trials=50, seed=3)
    b = coverage_experiment("aps", 0.1, 50, n_trials=50, seed=3)
    c = coverage_experiment("aps", 0.1, 50, n_trials=50, seed=4)
    assert a == b and a["coverage_mean"] != c["coverage_mean"]


# --------------------------------------------------------------------------------------
# Quy trình đầy đủ và các thước đo
# --------------------------------------------------------------------------------------

def test_end_to_end_and_metrics():
    rng = np.random.default_rng(5)
    p, y = make_synthetic(3000, rng)
    cal, test = random_split(len(y), 0.5, rng)
    assert len(cal) == 1500 and len(set(cal) | set(test)) == 3000 and not set(cal) & set(test)

    sets, qhat = conformal_predict(p[cal], y[cal], p[test], alpha=0.1, method="lac")
    assert qhat == calibrate(lac_score_matrix(p[cal]), y[cal], 0.1)
    assert 0.87 <= coverage(sets, y[test]) <= 0.93
    assert 1.0 <= mean_set_size(sets) <= 4.0

    by_size = coverage_by_size(sets, y[test])
    assert sum(v["n"] for v in by_size.values()) == len(test)

    groups = np.where(np.arange(len(test)) % 2 == 0, "Toán", "Văn")
    by_group = coverage_by_group(sets, y[test], groups)
    assert set(by_group) == {"Toán", "Văn"}
    assert by_group["Toán"]["n"] + by_group["Văn"]["n"] == len(test)
    total = sum(v["coverage"] * v["n"] for v in by_group.values()) / len(test)
    assert total == pytest.approx(coverage(sets, y[test]))


def test_synthetic_model_is_calibrated_by_default():
    # Kiểm tra bộ sinh dữ liệu: với mô hình không méo, trong các câu mô hình cho p̂ ≈ 0,7
    # cho phương án A thì A đúng khoảng 70% số lần.
    rng = np.random.default_rng(9)
    p, y = make_synthetic(200_000, rng)
    m = (p[:, 0] > 0.65) & (p[:, 0] < 0.75)
    assert (y[m] == 0).mean() == pytest.approx(p[m, 0].mean(), abs=0.01)


# --------------------------------------------------------------------------------------
# B1: kiểm chứng định lý bằng cách liệt kê mọi hoán vị (không dùng số ngẫu nhiên)
# --------------------------------------------------------------------------------------
# Giả thiết "hoán đổi được" được dựng đúng nghĩa: lấy n + 1 giá trị cố định rồi xét mọi cách xếp
# chúng, mỗi cách xếp có xác suất như nhau. Trong mỗi cách xếp, n giá trị đầu là điểm hiệu chuẩn,
# giá trị cuối là điểm của câu kiểm tra. Độ phủ đúng = số cách xếp phủ được / tổng số cách xếp.

B1_ALPHAS = ("0.05", "0.1", "0.2", "0.5", "0.9")


def _exact_coverage(values, alpha: float) -> Fraction:
    n = len(values) - 1
    k = conformal_rank(n, alpha)
    hits = total = 0
    for perm in itertools.permutations(values):
        covered = perm[-1] <= conformal_quantile(perm[:-1], alpha)
        # Bổ đề 1 của B1: phủ được <=> có nhiều nhất k - 1 điểm hiệu chuẩn nhỏ hơn hẳn điểm kiểm tra
        assert covered == (sum(v < perm[-1] for v in perm[:-1]) <= k - 1)
        hits += covered
        total += 1
    return Fraction(hits, total)


@pytest.mark.parametrize("n", [1, 2, 5, 6])
@pytest.mark.parametrize("alpha", B1_ALPHAS)
def test_b1_coverage_is_exactly_k_over_n_plus_1_without_ties(n, alpha):
    a = Fraction(alpha)
    k = conformal_rank(n, float(alpha))
    cov = _exact_coverage(tuple(range(n + 1)), float(alpha))       # n + 1 giá trị đôi một khác nhau
    assert cov == Fraction(k, n + 1)
    assert 1 - a <= cov < 1 - a + Fraction(1, n + 1)               # hai cận của B1


@pytest.mark.parametrize("values", [(0, 0, 1, 1, 1, 2), (0, 1, 1, 2, 3, 3), (5, 5, 5, 5, 5, 5)])
@pytest.mark.parametrize("alpha", B1_ALPHAS)
def test_b1_lower_bound_survives_ties(values, alpha):
    n = len(values) - 1
    cov = _exact_coverage(values, float(alpha))
    assert cov >= Fraction(conformal_rank(n, float(alpha)), n + 1) >= 1 - Fraction(alpha)


def test_b1_upper_bound_needs_distinct_scores():
    # Mọi điểm bằng nhau: câu kiểm tra luôn được phủ, độ phủ = 1 > 1 - α + 1/(n + 1) = 2/3
    assert _exact_coverage((5, 5, 5, 5, 5, 5), 0.5) == 1 > Fraction(1, 2) + Fraction(1, 6)
