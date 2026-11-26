"""B6/D3 – So sánh GHÉP CẶP hai mô hình trên cùng một bộ câu hỏi: kiểm định McNemar.

Mỗi câu hỏi cho một cặp (A đúng/sai, B đúng/sai). Đếm bốn loại câu:

                    B đúng    B sai
        A đúng       n11       n10
        A sai        n01       n00

Độ chính xác của A là (n11 + n10)/n, của B là (n11 + n01)/n, nên hiệu hai độ chính xác bằng
(n10 − n01)/n: chỉ các câu LỆCH (một mô hình đúng, một mô hình sai) mới nói lên mô hình nào hơn.

Mệnh đề B6: nếu hai mô hình có cùng độ chính xác thì, khi đã biết số câu lệch m = n10 + n01,
n10 có phân phối nhị thức Bin(m, 1/2). Kiểm định McNemar chính xác là kiểm định nhị thức đó.

Tệp này tự cài bằng Python thuần và NumPy; đối chiếu với scipy và statsmodels ở tests/test_paired.py.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Sequence

import numpy as np


def contingency(correct_a: Sequence, correct_b: Sequence) -> dict:
    """Đếm n11, n10, n01, n00 từ hai dãy đúng/sai của hai mô hình trên CÙNG các câu, cùng thứ tự."""
    a = np.asarray(correct_a).astype(bool)
    b = np.asarray(correct_b).astype(bool)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("Hai dãy phải là một chiều và cùng độ dài (cùng bộ câu hỏi)")
    return {"n11": int((a & b).sum()), "n10": int((a & ~b).sum()),
            "n01": int((~a & b).sum()), "n00": int((~a & ~b).sum())}


def binom_half_two_sided_p(k: int, m: int) -> float:
    """Giá trị p hai phía CHÍNH XÁC của X ~ Bin(m, 1/2) tại X = k:  P(|X − m/2| ≥ |k − m/2|).

    Vì Bin(m, 1/2) đối xứng quanh m/2 nên giá trị này bằng 2·P(X ≤ min(k, m − k)), chặn trên bởi 1.
    Tính bằng số nguyên lớn của Python nên không có sai số làm tròn, kể cả khi m vài nghìn.
    """
    if not 0 <= k <= m:
        raise ValueError("Cần 0 <= k <= m")
    if m == 0:
        return 1.0                                   # không có câu lệch nào: không có bằng chứng gì
    lo = min(k, m - k)
    coef, tail = 1, 0                                # coef = C(m, j), cập nhật dần
    for j in range(lo + 1):
        tail += coef
        coef = coef * (m - j) // (j + 1)
    return min(1.0, 2 * tail / 2 ** m)


def chi2_sf_df1(x: float) -> float:
    """Xác suất đuôi phải của khi-bình-phương 1 bậc tự do: P(Z² ≥ x) = erfc(√(x/2))."""
    return math.erfc(math.sqrt(x / 2)) if x > 0 else 1.0


def mcnemar(n10: int, n01: int) -> dict:
    """Kiểm định McNemar cho H0: hai mô hình cùng độ chính xác.

    p_exact     kiểm định nhị thức chính xác (dùng con số này để báo cáo)
    chi2        (n10 − n01)² / (n10 + n01), xấp xỉ khi-bình-phương 1 bậc tự do khi m lớn
    chi2_cc     bản có hiệu chỉnh liên tục: (|n10 − n01| − 1)² / (n10 + n01)
    """
    if n10 < 0 or n01 < 0:
        raise ValueError("Số đếm phải không âm")
    m = n10 + n01
    chi2 = (n10 - n01) ** 2 / m if m else 0.0
    chi2_cc = max(abs(n10 - n01) - 1, 0) ** 2 / m if m else 0.0
    return {"n10": n10, "n01": n01, "n_discordant": m,
            "p_exact": binom_half_two_sided_p(n10, m),
            "chi2": chi2, "p_chi2": chi2_sf_df1(chi2),
            "chi2_cc": chi2_cc, "p_chi2_cc": chi2_sf_df1(chi2_cc)}


def paired_difference(n10: int, n01: int, n: int, confidence: float = 0.95) -> dict:
    """Hiệu độ chính xác acc_A − acc_B = (n10 − n01)/n và khoảng tin cậy Wald với phương sai ghép cặp.

    Với d_i = (A đúng câu i) − (B đúng câu i) ∈ {−1, 0, 1}:  E[d] = p10 − p01,  E[d²] = p10 + p01,
    nên Var(hiệu) = [p10 + p01 − (p10 − p01)²] / n.
    """
    if n <= 0 or n10 + n01 > n:
        raise ValueError("Cần n > 0 và n10 + n01 <= n")
    diff = (n10 - n01) / n
    se = math.sqrt(max((n10 + n01) / n - diff * diff, 0.0) / n)
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    return {"diff": diff, "se": se, "ci_low": diff - z * se, "ci_high": diff + z * se}


def two_proportion_z(k_a: int, k_b: int, n_a: int, n_b: int = None) -> dict:
    """Kiểm định hai tỉ lệ ĐỘC LẬP (phương sai gộp). Chỉ đúng khi hai mô hình được chấm trên hai bộ
    câu hỏi khác nhau. Có ở đây để so sánh với McNemar, KHÔNG dùng cho dữ liệu ghép cặp."""
    n_b = n_a if n_b is None else n_b
    pool = (k_a + k_b) / (n_a + n_b)
    se = math.sqrt(pool * (1 - pool) * (1 / n_a + 1 / n_b))
    z = (k_a / n_a - k_b / n_b) / se if se > 0 else 0.0
    return {"z": z, "se": se, "p": math.erfc(abs(z) / math.sqrt(2))}


def compare_models(correct_a: Sequence, correct_b: Sequence, confidence: float = 0.95) -> dict:
    """Gói mọi thứ D3 cần cho một cặp mô hình: bảng đếm, hai độ chính xác, hiệu kèm khoảng tin cậy,
    và kiểm định McNemar."""
    t = contingency(correct_a, correct_b)
    n = sum(t.values())
    if n == 0:
        raise ValueError("Không có câu hỏi nào")
    return {**t, "n": n,
            "acc_a": (t["n11"] + t["n10"]) / n, "acc_b": (t["n11"] + t["n01"]) / n,
            **paired_difference(t["n10"], t["n01"], n, confidence),
            **mcnemar(t["n10"], t["n01"])}


# --------------------------------------------------------------------------------------
# Vì sao ghép cặp mạnh hơn: công thức và mô phỏng
# --------------------------------------------------------------------------------------

def variance_comparison(p11: float, p10: float, p01: float) -> dict:
    """Phương sai (nhân với n) của hiệu hai độ chính xác theo hai thiết kế, từ xác suất của bốn ô.

    paired       p10 + p01 − (p10 − p01)²        hai mô hình chấm trên cùng n câu
    independent  a(1 − a) + b(1 − b)             mỗi mô hình chấm trên n câu riêng
    Hai đại lượng liên hệ bởi:  paired = independent − 2·Cov,  Cov = p11 − a·b.
    rho là hệ số tương quan giữa "A đúng" và "B đúng" trên cùng một câu.
    """
    a, b = p11 + p10, p11 + p01
    cov = p11 - a * b
    indep = a * (1 - a) + b * (1 - b)
    paired = p10 + p01 - (p10 - p01) ** 2
    denom = math.sqrt(a * (1 - a) * b * (1 - b))
    return {"acc_a": a, "acc_b": b, "cov": cov, "rho": cov / denom if denom > 0 else 0.0,
            "paired": paired, "independent": indep, "ratio": paired / indep if indep > 0 else float("nan")}


def simulate_rejection_rates(p11: float, p10: float, p01: float, n: int, n_trials: int = 20000,
                             alpha: float = 0.05, seed: int = 12) -> dict:
    """Tỉ lệ bác bỏ H0 ở mức alpha của ba cách làm, trên dữ liệu giả lập.

    mcnemar              McNemar (bản khi-bình-phương) trên n câu chung
    unpaired_on_paired   kiểm định hai tỉ lệ độc lập áp SAI lên chính dữ liệu ghép cặp đó
    independent          kiểm định hai tỉ lệ độc lập khi mỗi mô hình chấm trên n câu riêng
    Khi p10 = p01 (H0 đúng) đây là xác suất sai lầm loại I; khi p10 ≠ p01 đây là độ mạnh.
    """
    rng = np.random.default_rng(seed)
    counts = rng.multinomial(n, [p11, p10, p01, 1 - p11 - p10 - p01], size=n_trials)
    n11, n10, n01 = counts[:, 0], counts[:, 1], counts[:, 2]
    z_crit = NormalDist().inv_cdf(1 - alpha / 2)

    def z_unpaired(k_a, k_b):
        pool = (k_a + k_b) / (2 * n)
        se = np.sqrt(pool * (1 - pool) * 2 / n)
        return np.where(se > 0, (k_a - k_b) / n / np.where(se > 0, se, 1.0), 0.0)

    m = n10 + n01
    z_mcnemar = np.where(m > 0, (n10 - n01) / np.sqrt(np.maximum(m, 1)), 0.0)
    k_a, k_b = n11 + n10, n11 + n01
    k_b_other = rng.binomial(n, p11 + p01, size=n_trials)          # B chấm trên một bộ câu hỏi khác
    return {"mcnemar": float((np.abs(z_mcnemar) > z_crit).mean()),
            "unpaired_on_paired": float((np.abs(z_unpaired(k_a, k_b)) > z_crit).mean()),
            "independent": float((np.abs(z_unpaired(k_a, k_b_other)) > z_crit).mean()),
            "n": n, "n_trials": n_trials, "alpha": alpha, "seed": seed}
