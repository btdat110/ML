"""Kiểm thử src/eval/specdec_speed.py (D4: tăng tốc của speculative decoding).

Không cần torch, trừ một test đối chiếu công thức với src/specdec/core.py (tự bỏ qua nếu máy không
có torch). Số trong các test đều tính tay được.

Chạy:  python -m pytest tests/test_specdec_speed.py -q
"""

import numpy as np
import pytest

from src.eval.specdec_speed import (COUNT_KEYS, TIME_KEYS, accepted_count_distribution, choose_gamma,
                                    expected_tokens_per_round, paired_speedup, pool_runs, predicted_speedup)


def run(**kw):
    """Một lần sinh dạng SpecStats.as_dict(): mọi bộ đếm và thời gian bằng 0, trừ những gì được truyền vào.
    Thêm vài trường mà as_dict() có nhưng pool_runs phải bỏ qua (tỉ số của riêng lần sinh đó)."""
    d = {k: 0 for k in COUNT_KEYS}
    d.update({k: 0.0 for k in TIME_KEYS})
    d.update(beta_sum=0.0, gamma=0, alpha_hat=float("nan"), alpha_beta=float("nan"), ms_per_token=-1.0)
    d.update(kw)
    return d


A = run(gamma=2, n_new=10, rounds=4, target_calls=5, target_prefill_calls=1, draft_calls=8, n_drafted=8,
        n_evaluated=7, n_accepted=5, beta_sum=5.0, time_draft=0.2, time_target=0.5, time_snapshot=0.05,
        time_verify=0.1, time_total=1.0)
B = run(gamma=2, n_new=30, rounds=6, target_calls=7, target_prefill_calls=1, draft_calls=12, n_drafted=12,
        n_evaluated=9, n_accepted=8, beta_sum=8.0, time_draft=0.3, time_target=0.9, time_snapshot=0.1,
        time_verify=0.1, time_total=2.0)


# --------------------------------------------------------------------------------------
# pool_runs
# --------------------------------------------------------------------------------------

def test_pool_runs_sums_counts_and_times():
    p = pool_runs([A, B])
    assert (p["n_prompts"], p["n_new"], p["rounds"], p["target_calls"], p["draft_calls"]) == (2, 40, 10, 12, 20)
    assert (p["n_evaluated"], p["n_accepted"], p["target_prefill_calls"]) == (16, 13, 2)
    assert p["time_total"] == pytest.approx(3.0) and p["time_target"] == pytest.approx(1.4)
    assert p["beta_sum"] == pytest.approx(13.0)


def test_pool_runs_divides_totals_not_averages_of_ratios():
    p = pool_runs([A, B])
    assert p["ms_per_token"] == pytest.approx(75.0)                    # 3 giây / 40 token
    # Trung bình của hai tỉ số riêng (100 và 66,7 ms/token) là 83,3: KHÔNG phải cách tính ở đây
    assert abs(p["ms_per_token"] - (100.0 + 2000.0 / 30) / 2) > 8
    assert p["alpha_hat"] == pytest.approx(13 / 16) and p["alpha_beta"] == pytest.approx(13 / 16)
    assert p["tokens_per_round"] == pytest.approx(4.0)
    assert p["tokens_per_target_call"] == pytest.approx(40 / 12)
    assert p["ms_per_round"] == pytest.approx(300.0)
    assert p["ms_per_draft_call"] == pytest.approx(25.0)               # 0,5 giây / 20 lượt
    assert p["ms_per_target_call"] == pytest.approx(1400.0 / 12)


def test_pool_runs_time_shares():
    p = pool_runs([A, B])
    assert p["time_other"] == pytest.approx(3.0 - 0.5 - 1.4 - 0.2)
    assert p["share_draft"] + p["share_target"] + p["share_verify"] + p["share_other"] == pytest.approx(1.0)
    assert p["share_draft"] == pytest.approx(0.5 / 3) and p["share_target"] == pytest.approx(1.4 / 3)
    # Phần sao chép trạng thái nằm trong hai phần trên, không phải phần thứ năm
    assert p["share_snapshot"] == pytest.approx(0.05)


def test_pool_runs_plain_decoding_has_no_acceptance_rate():
    base = run(n_new=12, rounds=12, target_calls=12, time_target=0.9, time_total=1.2)
    p = pool_runs([base])
    assert p["alpha_hat"] is None and p["alpha_beta"] is None and p["ms_per_draft_call"] is None
    assert p["tokens_per_round"] == pytest.approx(1.0) and p["ms_per_token"] == pytest.approx(100.0)


def test_pool_runs_rejects_empty_input():
    with pytest.raises(ValueError):
        pool_runs([])
    with pytest.raises(ValueError):
        pool_runs([run()])                                             # không sinh token nào


def test_speedup_identity_tokens_per_round_over_cost_per_round():
    # tăng tốc = ms/token thường ÷ ms/token suy đoán = (token mỗi vòng) ÷ (chi phí mỗi vòng theo đơn vị token thường)
    base = pool_runs([run(n_new=40, rounds=40, target_calls=40, time_target=3.6, time_total=4.0)])
    spec = pool_runs([A, B])
    speedup = base["ms_per_token"] / spec["ms_per_token"]
    cost_per_round = spec["ms_per_round"] / base["ms_per_token"]
    assert speedup == pytest.approx(spec["tokens_per_round"] / cost_per_round)
    assert speedup == pytest.approx(100.0 / 75.0)


# --------------------------------------------------------------------------------------
# Công thức lý thuyết
# --------------------------------------------------------------------------------------

def test_expected_tokens_special_cases():
    assert expected_tokens_per_round(0.0, 5) == pytest.approx(1.0)     # nháp luôn sai: chỉ có token do đích sửa
    assert expected_tokens_per_round(1.0, 5) == pytest.approx(6.0)     # nháp luôn đúng: gamma token + 1 token thêm
    assert expected_tokens_per_round(0.7, 0) == pytest.approx(1.0)     # không nháp
    assert expected_tokens_per_round(0.5, 1) == pytest.approx(1.5)


@pytest.mark.parametrize("alpha", [0.1, 0.5, 0.8, 0.99])
@pytest.mark.parametrize("gamma", [1, 2, 4, 8])
def test_expected_tokens_is_geometric_sum_and_matches_count_distribution(alpha, gamma):
    e = expected_tokens_per_round(alpha, gamma)
    assert e == pytest.approx(sum(alpha ** k for k in range(gamma + 1)))
    # Mỗi vòng cho (số token nháp được nhận) + 1 token, nên E = E[K] + 1 với K theo phân bố hình học bị chặn
    rows = accepted_count_distribution([], [], gamma, alpha=alpha)
    assert sum(r["expected_rate"] for r in rows) == pytest.approx(1.0)
    assert e == pytest.approx(1.0 + sum(r["k"] * r["expected_rate"] for r in rows))


def test_expected_tokens_rejects_bad_input():
    for alpha, gamma in ((-0.1, 2), (1.1, 2), (0.5, -1)):
        with pytest.raises(ValueError):
            expected_tokens_per_round(alpha, gamma)


def test_predicted_speedup_special_cases():
    assert predicted_speedup(0.8, 0, 0.3) == pytest.approx(1.0)        # gamma = 0 là giải mã thường
    assert predicted_speedup(1.0, 4, 0.0) == pytest.approx(5.0)        # nháp miễn phí và luôn đúng
    assert predicted_speedup(0.0, 4, 0.25) == pytest.approx(0.5)       # nháp luôn sai: 1 / (4 · 0,25 + 1)


def test_predicted_speedup_break_even_depends_on_draft_cost():
    # alpha = 0,8, gamma = 4: 3,3616 token mỗi vòng. Nháp rẻ (c = 0,5) thì lợi, nháp đắt (c = 0,7) thì thiệt
    assert expected_tokens_per_round(0.8, 4) == pytest.approx(3.3616)
    assert predicted_speedup(0.8, 4, 0.5) == pytest.approx(3.3616 / 3.0)
    assert predicted_speedup(0.8, 4, 0.5) > 1.0 > predicted_speedup(0.8, 4, 0.7)
    # Lượt chấm của mô hình đích đắt hơn một bước thường thì tăng tốc giảm đúng theo mẫu số
    assert predicted_speedup(0.8, 4, 0.5, c_target=1.5) == pytest.approx(3.3616 / 3.5)


def test_predicted_speedup_rejects_bad_costs():
    with pytest.raises(ValueError):
        predicted_speedup(0.8, 4, -0.1)
    with pytest.raises(ValueError):
        predicted_speedup(0.8, 4, 0.2, c_target=0.0)


def test_formulas_match_specdec_core():
    pytest.importorskip("torch")
    from src.specdec import core

    for alpha in (0.0, 0.3, 0.8, 0.999, 1.0):
        for gamma in (0, 1, 4, 8):
            assert expected_tokens_per_round(alpha, gamma) == pytest.approx(core.expected_tokens_per_round(alpha, gamma))
            for c in (0.05, 0.3, 0.9):
                assert predicted_speedup(alpha, gamma, c) == pytest.approx(core.theoretical_speedup(alpha, gamma, c))


# --------------------------------------------------------------------------------------
# Tăng tốc ghép cặp
# --------------------------------------------------------------------------------------

def test_paired_speedup_by_hand():
    s = paired_speedup([100.0, 110.0, 90.0], [50.0, 55.0, 60.0])       # tỉ số từng lượt: 2; 2; 1,5
    assert s["n"] == 3 and s["mean"] == pytest.approx(5.5 / 3)
    assert s["std"] == pytest.approx(np.sqrt(1 / 12))                  # độ lệch chuẩn mẫu của (2; 2; 1,5)
    assert (s["min"], s["max"]) == (pytest.approx(1.5), pytest.approx(2.0))
    assert s["ratio_of_means"] == pytest.approx(100.0 / 55.0)


def test_paired_speedup_cancels_common_drift():
    # Máy chậm dần 10% mỗi lượt ở CẢ hai phép đo: tỉ số từng lượt không đổi, độ lệch chuẩn gần 0
    base = [100.0 * 1.1 ** i for i in range(5)]
    spec = [80.0 * 1.1 ** i for i in range(5)]
    s = paired_speedup(base, spec)
    assert s["mean"] == pytest.approx(1.25) and s["std"] < 1e-12


def test_paired_speedup_single_pass_and_errors():
    assert paired_speedup([90.0], [60.0])["std"] is None
    for base, spec in (([], []), ([1.0, 2.0], [1.0]), ([1.0, 0.0], [1.0, 1.0])):
        with pytest.raises(ValueError):
            paired_speedup(base, spec)


# --------------------------------------------------------------------------------------
# Phân bố số token được nhận mỗi vòng
# --------------------------------------------------------------------------------------

def test_accepted_count_distribution_by_hand():
    # Vòng cuối chỉ nháp 1 token (bị cắt) nên không tính. Bốn vòng đủ: nhận 2, 0, 1, 2
    rows = accepted_count_distribution([2, 0, 1, 2, 1], [2, 2, 2, 2, 1], gamma=2)
    assert [r["observed"] for r in rows] == [1, 1, 2]
    assert [r["observed_rate"] for r in rows] == [pytest.approx(0.25), pytest.approx(0.25), pytest.approx(0.5)]
    # Số token được xét: 2 + 1 + 2 + 2 = 7 (vòng nhận 0 chỉ xét 1 token); được nhận 5; alpha = 5/7
    assert [r["expected_rate"] for r in rows] == [pytest.approx(2 / 7), pytest.approx(10 / 49), pytest.approx(25 / 49)]


def test_accepted_count_distribution_with_given_alpha_and_no_rounds():
    rows = accepted_count_distribution([1, 3], [3, 3], gamma=3, alpha=0.5)
    assert [r["expected_rate"] for r in rows] == [pytest.approx(v) for v in (0.5, 0.25, 0.125, 0.125)]
    empty = accepted_count_distribution([1], [1], gamma=3, alpha=0.5)   # không vòng nào đủ 3 token nháp
    assert all(r["observed"] == 0 and r["observed_rate"] is None for r in empty)


def test_accepted_count_distribution_recovers_independent_acceptance():
    # Mô phỏng đúng giả định của B3: mỗi token nháp được nhận độc lập với xác suất 0,7
    rng = np.random.default_rng(12)
    gamma, alpha, n_rounds = 4, 0.7, 20000
    ok = rng.random((n_rounds, gamma)) < alpha
    accepted = [int(gamma if row.all() else np.argmin(row)) for row in ok]     # số token nhận trước lần từ chối đầu
    rows = accepted_count_distribution(accepted, [gamma] * n_rounds, gamma)
    assert sum(r["observed"] for r in rows) == n_rounds
    for r in rows:
        assert abs(r["observed_rate"] - r["expected_rate"]) < 0.015
    mean_tokens = 1.0 + sum(r["k"] * r["observed_rate"] for r in rows)
    assert abs(mean_tokens - expected_tokens_per_round(alpha, gamma)) < 0.03


def test_accepted_count_distribution_rejects_bad_input():
    with pytest.raises(ValueError):
        accepted_count_distribution([0], [0], gamma=0)
    with pytest.raises(ValueError):
        accepted_count_distribution([1, 2], [2], gamma=2)
    with pytest.raises(ValueError):
        accepted_count_distribution([3], [2], gamma=2)                 # nhận nhiều hơn số token nháp


# --------------------------------------------------------------------------------------
# Chọn gamma trên tập validation
# --------------------------------------------------------------------------------------

def test_choose_gamma_picks_fastest_and_breaks_ties_toward_small_gamma():
    c = choose_gamma({0: 100.0, 1: 90.0, 2: 80.0, 4: 85.0})
    assert (c["gamma"], c["helps"]) == (2, True) and c["speedup"] == pytest.approx(1.25)
    assert choose_gamma({0: 100.0, 4: 80.0, 2: 80.0})["gamma"] == 2
    assert choose_gamma({"0": 100.0, "2": 50.0})["gamma"] == 2          # khóa dạng chuỗi (đọc lại từ JSON)


def test_choose_gamma_reports_when_no_gamma_helps():
    c = choose_gamma({0: 60.0, 1: 90.0, 2: 100.0})
    assert (c["gamma"], c["helps"]) == (1, False)                       # gamma "ít chậm nhất", và nói rõ là không lợi
    assert c["speedup"] == pytest.approx(60.0 / 90.0) and c["baseline_ms_per_token"] == pytest.approx(60.0)


def test_choose_gamma_rejects_bad_input():
    for table in ({1: 90.0, 2: 80.0}, {0: 100.0}, {0: 100.0, 2: 0.0}):
        with pytest.raises(ValueError):
            choose_gamma(table)
