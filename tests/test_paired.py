"""Kiểm thử kiểm định McNemar và so sánh ghép cặp (B6, dùng ở D3).

Chạy:  python -m pytest tests/test_paired.py -q
"""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest

from src.eval.paired import (binom_half_two_sided_p, chi2_sf_df1, compare_models, contingency, mcnemar,
                             paired_difference, simulate_rejection_rates, two_proportion_z,
                             variance_comparison)


# --------------------------------------------------------------------------------------
# 1. Mệnh đề B6, kiểm bằng cách liệt kê (không dùng mã của src)
# --------------------------------------------------------------------------------------

def _multinomial_outcomes(n: int, probs):
    """Mọi bộ (n11, n10, n01, n00) có tổng n, kèm xác suất chính xác theo phân phối đa thức."""
    p11, p10, p01, p00 = probs
    for n11, n10, n01 in itertools.product(range(n + 1), repeat=3):
        n00 = n - n11 - n10 - n01
        if n00 < 0:
            continue
        ways = math.factorial(n) // (math.factorial(n11) * math.factorial(n10)
                                     * math.factorial(n01) * math.factorial(n00))
        yield (n11, n10, n01, n00), ways * p11 ** n11 * p10 ** n10 * p01 ** n01 * p00 ** n00


@pytest.mark.parametrize("probs", [
    ("1/2", "1/8", "1/8", "1/4"),      # cùng độ chính xác: p10 = p01
    ("3/10", "1/5", "1/5", "3/10"),    # cùng độ chính xác, nhiều câu lệch hơn
    ("1/2", "1/5", "1/10", "1/5"),     # A tốt hơn B: p10 = 2·p01
])
def test_b6_n10_given_discordant_count_is_binomial(probs):
    probs = tuple(Fraction(p) for p in probs)
    assert sum(probs) == 1
    theta = probs[1] / (probs[1] + probs[2])               # = 1/2 khi và chỉ khi p10 = p01
    n = 7
    joint = {}
    for (n11, n10, n01, n00), pr in _multinomial_outcomes(n, probs):
        joint[(n10, n01)] = joint.get((n10, n01), 0) + pr
    assert sum(joint.values()) == 1
    for m in range(n + 1):
        p_m = sum(pr for (n10, n01), pr in joint.items() if n10 + n01 == m)
        for k in range(m + 1):
            conditional = joint[(k, m - k)] / p_m
            assert conditional == math.comb(m, k) * theta ** k * (1 - theta) ** (m - k)   # Bin(m, θ)
    assert (theta == Fraction(1, 2)) == (probs[1] == probs[2])


# --------------------------------------------------------------------------------------
# 2. Bảng đếm và kiểm định
# --------------------------------------------------------------------------------------

def test_contingency_by_hand():
    a = [1, 1, 1, 0, 0, 1, 0]
    b = [1, 0, 1, 1, 0, 0, 0]
    assert contingency(a, b) == {"n11": 2, "n10": 2, "n01": 1, "n00": 2}
    with pytest.raises(ValueError):
        contingency([1, 0], [1])


def test_exact_p_value_by_hand():
    # m = 10, k = 2:  2 · [C(10,0) + C(10,1) + C(10,2)] / 2^10 = 2 · 56 / 1024
    assert binom_half_two_sided_p(2, 10) == pytest.approx(112 / 1024)
    assert binom_half_two_sided_p(8, 10) == binom_half_two_sided_p(2, 10)      # đối xứng
    assert binom_half_two_sided_p(5, 10) == 1.0                                 # đúng giữa
    assert binom_half_two_sided_p(0, 0) == 1.0                                  # không có câu lệch
    assert binom_half_two_sided_p(0, 5) == pytest.approx(2 / 32)
    with pytest.raises(ValueError):
        binom_half_two_sided_p(6, 5)


def test_exact_p_value_matches_definition():
    # Định nghĩa: tổng xác suất của mọi giá trị x có |x − m/2| ≥ |k − m/2|
    for m in range(1, 14):
        for k in range(m + 1):
            brute = Fraction(sum(math.comb(m, x) for x in range(m + 1)
                                 if abs(2 * x - m) >= abs(2 * k - m)), 2 ** m)
            assert binom_half_two_sided_p(k, m) == pytest.approx(float(brute), rel=1e-12)


def test_exact_p_value_large_counts_do_not_overflow():
    p = binom_half_two_sided_p(2400, 5000)
    assert 0 < p < 1
    z = (2400 - 2500) / math.sqrt(5000 / 4)                 # xấp xỉ chuẩn có hiệu chỉnh liên tục
    approx = math.erfc((abs(2400 - 2500) - 0.5) / math.sqrt(5000 / 4) / math.sqrt(2))
    assert p == pytest.approx(approx, rel=0.01) and z < 0
    assert binom_half_two_sided_p(100, 5000) < 1e-300 or binom_half_two_sided_p(100, 5000) == 0.0


def test_mcnemar_statistics():
    r = mcnemar(15, 5)
    assert r["n_discordant"] == 20
    assert r["chi2"] == pytest.approx(100 / 20)
    assert r["chi2_cc"] == pytest.approx(81 / 20)
    assert r["p_chi2"] == pytest.approx(math.erfc(abs(15 - 5) / math.sqrt(20) / math.sqrt(2)))   # z = (n10−n01)/√m
    assert r["p_exact"] == pytest.approx(2 * sum(math.comb(20, j) for j in range(6)) / 2 ** 20)
    assert mcnemar(7, 7)["p_exact"] == 1.0 and mcnemar(7, 7)["chi2"] == 0.0
    assert mcnemar(0, 0)["p_exact"] == 1.0 and mcnemar(0, 0)["p_chi2"] == 1.0
    assert mcnemar(5, 15)["p_exact"] == r["p_exact"]                                             # đổi vai A, B
    assert chi2_sf_df1(3.841458820694124) == pytest.approx(0.05, abs=1e-9)
    with pytest.raises(ValueError):
        mcnemar(-1, 3)


def test_matches_scipy_binomtest():
    stats = pytest.importorskip("scipy.stats")
    for n10, n01 in [(15, 5), (3, 9), (0, 6), (40, 41), (120, 80), (7, 7), (1, 0)]:
        ref = stats.binomtest(n10, n10 + n01, 0.5, alternative="two-sided").pvalue
        assert mcnemar(n10, n01)["p_exact"] == pytest.approx(ref, rel=1e-10)
    assert chi2_sf_df1(2.7) == pytest.approx(stats.chi2.sf(2.7, 1), rel=1e-12)


def test_matches_statsmodels_mcnemar():
    tables = pytest.importorskip("statsmodels.stats.contingency_tables")
    for n11, n10, n01, n00 in [(50, 15, 5, 30), (10, 3, 9, 8), (200, 120, 80, 100), (5, 0, 6, 5)]:
        table = [[n11, n10], [n01, n00]]
        ours = mcnemar(n10, n01)
        assert ours["p_exact"] == pytest.approx(tables.mcnemar(table, exact=True).pvalue, rel=1e-10)
        plain = tables.mcnemar(table, exact=False, correction=False)
        assert ours["chi2"] == pytest.approx(plain.statistic) and ours["p_chi2"] == pytest.approx(plain.pvalue)
        cc = tables.mcnemar(table, exact=False, correction=True)
        assert ours["chi2_cc"] == pytest.approx(cc.statistic) and ours["p_chi2_cc"] == pytest.approx(cc.pvalue)


# --------------------------------------------------------------------------------------
# 3. Hiệu độ chính xác và phương sai ghép cặp
# --------------------------------------------------------------------------------------

def test_paired_difference_equals_sample_variance_of_per_question_differences():
    rng = np.random.default_rng(1)
    a = rng.random(400) < 0.7
    b = np.where(rng.random(400) < 0.8, a, rng.random(400) < 0.6)      # B phần lớn đúng/sai cùng A
    t = contingency(a, b)
    r = paired_difference(t["n10"], t["n01"], 400)
    d = a.astype(float) - b.astype(float)
    assert r["diff"] == pytest.approx(d.mean())
    assert r["se"] == pytest.approx(d.std() / math.sqrt(400))           # std tổng thể (chia cho n)
    assert r["ci_low"] < r["diff"] < r["ci_high"]
    assert r["ci_high"] - r["diff"] == pytest.approx(1.959963984540054 * r["se"])
    full = compare_models(a, b)
    assert full["acc_a"] - full["acc_b"] == pytest.approx(full["diff"])
    assert full["n"] == 400 and full["p_exact"] == mcnemar(t["n10"], t["n01"])["p_exact"]


def test_paired_variance_is_independent_variance_minus_twice_covariance():
    for p11, p10, p01 in [(0.585, 0.115, 0.085), (0.6, 0.1, 0.1), (0.2, 0.3, 0.3), (0.49, 0.21, 0.21)]:
        v = variance_comparison(p11, p10, p01)
        assert v["paired"] == pytest.approx(v["independent"] - 2 * v["cov"])
        if p10 == p01:                                                   # cùng độ chính xác: tỉ số = 1 − ρ
            assert v["ratio"] == pytest.approx(1 - v["rho"])
    assert variance_comparison(0.49, 0.21, 0.21)["rho"] == pytest.approx(0.0)   # hai mô hình độc lập
    assert variance_comparison(0.2, 0.3, 0.3)["ratio"] > 1                      # tương quan âm: ghép cặp kém hơn


def test_z_ratio_identity():
    # z của McNemar / z của kiểm định hai tỉ lệ độc lập = √(2·p̄(1 − p̄) / tỉ lệ câu lệch)
    rng = np.random.default_rng(2)
    for _ in range(20):
        n11, n10, n01, n00 = rng.multinomial(500, [0.5, 0.15, 0.1, 0.25])
        if n10 == n01:
            continue
        n = 500
        z_m = (n10 - n01) / math.sqrt(n10 + n01)
        z_u = two_proportion_z(n11 + n10, n11 + n01, n)["z"]
        pbar = (2 * n11 + n10 + n01) / (2 * n)
        assert z_m / z_u == pytest.approx(math.sqrt(2 * pbar * (1 - pbar) / ((n10 + n01) / n)))


# --------------------------------------------------------------------------------------
# 4. Mô phỏng: sai lầm loại I và độ mạnh
# --------------------------------------------------------------------------------------

def test_simulation_type_one_error_and_power():
    # Hai mô hình đúng/sai cùng nhau ở phần lớn câu (ρ ≈ 0,52), 2000 câu.
    null = simulate_rejection_rates(0.60, 0.10, 0.10, n=2000)            # cùng độ chính xác 0,70
    assert null["mcnemar"] == pytest.approx(0.05, abs=0.006)             # giữ đúng mức 5%
    assert null["unpaired_on_paired"] < 0.01                             # quá dè dặt: gần như không bao giờ bác bỏ
    assert null["independent"] == pytest.approx(0.05, abs=0.006)

    alt = simulate_rejection_rates(0.585, 0.115, 0.085, n=2000)          # 0,70 so với 0,67
    assert alt["mcnemar"] > 0.8
    assert alt["mcnemar"] > alt["independent"] + 0.2                     # hơn thiết kế hai bộ câu hỏi riêng
    assert alt["mcnemar"] > alt["unpaired_on_paired"] + 0.2              # hơn việc áp sai kiểm định độc lập
    assert simulate_rejection_rates(0.585, 0.115, 0.085, n=2000) == alt  # tái lập được
