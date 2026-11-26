"""Kiểm tra độ phủ thực nghiệm của conformal trên dữ liệu giả lập (kiểm chứng số học cho B1).

Dữ liệu giả lập bài toán trắc nghiệm K = 4 phương án:
  - p_true(· | x) ~ Dirichlet(concentration): phân phối thật trên 4 phương án của mỗi câu.
  - y ~ Categorical(p_true): đáp án đúng.
  - Mô hình báo cáo p̂ = p_true nếu được hiệu chuẩn hoàn hảo; có thể làm méo bằng
    `temperature` (> 1: quá tự tin, < 1: thiếu tự tin) và `bias` (thiên lệch về một vị trí).

Lý thuyết (B1): với điểm hoán đổi được và phân biệt hầu chắc chắn, độ phủ trung bình
trên mọi cách rút tập hiệu chuẩn bằng đúng k / (n + 1) với k = ⌈(n + 1)(1 − α)⌉,
nên nằm trong [1 − α, 1 − α + 1/(n + 1)].

Chạy:  python -m src.conformal.simulate
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from src.conformal.split import (calibrate, conformal_rank, coverage, mean_set_size,
                                 predict_sets, score_matrix)


def make_synthetic(n: int, rng: np.random.Generator, k: int = 4, concentration: float = 0.5,
                   temperature: float = 1.0, bias: Optional[Sequence[float]] = None):
    """Sinh n câu hỏi giả lập. Trả về (p_model, y)."""
    p_true = rng.dirichlet(np.full(k, concentration), size=n)

    # Rút đáp án đúng theo p_true bằng phương pháp nghịch đảo hàm phân phối
    cum = np.cumsum(p_true, axis=1)
    y = np.minimum((rng.random(n)[:, None] > cum).sum(axis=1), k - 1)

    # Xác suất mô hình báo cáo: làm méo p_true trong không gian log
    logits = temperature * np.log(np.clip(p_true, 1e-300, None))
    if bias is not None:
        logits = logits + np.asarray(bias, dtype=np.float64)
    logits -= logits.max(axis=1, keepdims=True)
    p_model = np.exp(logits)
    p_model /= p_model.sum(axis=1, keepdims=True)
    return p_model, y


def coverage_experiment(method: str = "lac", alpha: float = 0.1, n_cal: int = 100, n_test: int = 200,
                        n_trials: int = 2000, seed: int = 0, data_kw: Optional[dict] = None,
                        test_kw: Optional[dict] = None) -> dict:
    """Lặp n_trials lần: rút tập hiệu chuẩn và tập kiểm tra mới, hiệu chuẩn, đo độ phủ.

    data_kw: tham số sinh dữ liệu cho tập hiệu chuẩn (và tập kiểm tra nếu test_kw = None).
    test_kw: nếu khác None, tập kiểm tra được sinh với tham số KHÁC tập hiệu chuẩn,
             tức cố ý phá giả thiết hoán đổi được để xem bảo đảm phủ sụp thế nào.
    """
    rng = np.random.default_rng(seed)
    data_kw = data_kw or {}
    test_kw = data_kw if test_kw is None else test_kw

    covs, sizes = np.empty(n_trials), np.empty(n_trials)
    for t in range(n_trials):
        p_cal, y_cal = make_synthetic(n_cal, rng, **data_kw)
        p_test, y_test = make_synthetic(n_test, rng, **test_kw)
        qhat = calibrate(score_matrix(p_cal, method, rng), y_cal, alpha)
        sets = predict_sets(score_matrix(p_test, method, rng), qhat)
        covs[t] = coverage(sets, y_test)
        sizes[t] = mean_set_size(sets)

    k = conformal_rank(n_cal, alpha)
    return {
        "method": method, "alpha": alpha, "n_cal": n_cal, "n_test": n_test, "n_trials": n_trials,
        "coverage_mean": float(covs.mean()),
        "coverage_std": float(covs.std(ddof=1)),            # dao động giữa các lần rút tập hiệu chuẩn
        "coverage_se": float(covs.std(ddof=1) / np.sqrt(n_trials)),   # sai số chuẩn của trung bình
        "size_mean": float(sizes.mean()),
        "theory_exact": min(k, n_cal + 1) / (n_cal + 1),    # k/(n+1), đúng khi điểm phân biệt
        "lower_bound": 1 - alpha,
        "upper_bound": 1 - alpha + 1 / (n_cal + 1),
    }


def _row(name: str, r: dict) -> str:
    return (f"{name:<34} {r['alpha']:>5} {r['n_cal']:>6} "
            f"{r['coverage_mean']:>8.4f} ±{r['coverage_se']:.4f}   "
            f"[{r['lower_bound']:.4f}, {r['upper_bound']:.4f}]  {r['theory_exact']:>7.4f}  {r['size_mean']:>6.3f}")


def main():
    print("Độ phủ thực nghiệm trên dữ liệu giả lập (K = 4, 2000 lần lặp, 200 điểm kiểm tra mỗi lần)")
    print(f"{'cấu hình':<34} {'alpha':>5} {'n_cal':>6} {'độ phủ TB':>8} {'±SE':<8}  "
          f"{'[cận dưới, cận trên]':<18} {'k/(n+1)':>8}  {'cỡ tập':>6}")

    print("\n-- Mô hình hiệu chuẩn tốt, dữ liệu hoán đổi được --")
    for alpha in (0.05, 0.1):
        for n_cal in (20, 100, 500):
            for method in ("lac", "aps", "aps_det"):
                r = coverage_experiment(method, alpha, n_cal, seed=12)
                print(_row(method, r))

    print("\n-- Mô hình bị méo (quá tự tin, thiên về phương án A), dữ liệu vẫn hoán đổi được --")
    bad = dict(temperature=3.0, bias=(1.5, 0, 0, 0))
    for method in ("lac", "aps", "aps_det"):
        print(_row(f"{method} (mô hình méo)", coverage_experiment(method, 0.1, 100, seed=12, data_kw=bad)))

    print("\n-- Phá giả thiết hoán đổi được: hiệu chuẩn trên câu dễ, kiểm tra trên câu khó --")
    easy, hard = dict(concentration=0.2), dict(concentration=3.0)
    for method in ("lac", "aps"):
        r = coverage_experiment(method, 0.1, 100, seed=12, data_kw=easy, test_kw=hard)
        print(_row(f"{method} (dịch chuyển phân phối)", r))
    over = dict(temperature=3.0)
    for method in ("lac", "aps"):
        r = coverage_experiment(method, 0.1, 100, seed=12,
                                data_kw=dict(**easy, **over), test_kw=dict(**hard, **over))
        print(_row(f"{method} (dịch chuyển + mô hình méo)", r))


if __name__ == "__main__":
    main()
