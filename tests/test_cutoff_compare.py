"""Kiểm thử src/eval/cutoff_compare.py (D2c): trạng thái trước/sau mốc, phép so có phân tầng, hiệu của hiệu.

Mọi dữ liệu ở đây là dữ liệu tự sinh. Không cần torch.

Chạy:  python3 -m pytest tests/test_cutoff_compare.py -q
"""

import itertools
import math

import numpy as np
import pytest

from src.eval.cutoff_compare import (READINGS, STATUSES, cutoff_contrast, exposure, gap_contrast, reading,
                                     stratified_contrast)
from src.eval.paired import two_proportion_z


# --------------------------------------------------------------------------------------
# Trạng thái của câu đối với mô hình
# --------------------------------------------------------------------------------------

def test_exposure_announced_cutoff():
    # Mốc công bố, đứng sớm nhất (Gemma 4, 1/2025): đợt 0 là trước, đợt 1 và 2 là sau
    assert [exposure(p, 0) for p in (0, 1, 2)] == ["truoc", "sau", "sau"]
    # Mốc công bố đứng thứ hai: đợt 1 vẫn là trước mốc đó
    assert [exposure(p, 1) for p in (0, 1, 2)] == ["truoc", "truoc", "sau"]


def test_exposure_upper_bound_cutoff():
    # Chỉ biết cận trên, đứng thứ hai (Qwen3.5, 3/2026): đợt giữa không rõ, đợt 0 coi là trước
    assert [exposure(p, 1, upper_bound=True) for p in (0, 1, 2)] == ["truoc", "khong_ro", "sau"]
    # Cận trên mà đứng sớm nhất thì không có đợt giữa
    assert [exposure(p, 0, upper_bound=True) for p in (0, 1)] == ["truoc", "sau"]
    assert set(exposure(p, r, u) for p in range(4) for r in range(3) for u in (False, True)) <= set(STATUSES)
    with pytest.raises(ValueError):
        exposure(-1, 0)


# --------------------------------------------------------------------------------------
# Phép so có phân tầng
# --------------------------------------------------------------------------------------

def test_stratified_contrast_hand_computed():
    # Tầng "x": a = (1, 1, 0), b = (0, 0)   -> d = 2/3, h = 3·2/5 = 1,2
    # Tầng "y": a = (1, 0),    b = (1, 1, 1, 0) -> d = 1/2 − 3/4 = −1/4, h = 2·4/6 = 4/3
    values = [1, 1, 0, 0, 0, 1, 0, 1, 1, 1, 0]
    group = [1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0]
    strata = ["x"] * 5 + ["y"] * 6
    r = stratified_contrast(values, group, strata, n_perm=0)
    h = [1.2, 4 / 3]
    assert r["delta"] == pytest.approx((h[0] * 2 / 3 + h[1] * -0.25) / sum(h))
    assert [s["weight"] for s in r["strata"]] == pytest.approx([h[0] / sum(h), h[1] / sum(h)])
    assert (r["n_a"], r["n_b"], r["n_strata"]) == (5, 6, 2) and r["p_perm"] is None
    assert r["mean_a"] == pytest.approx(3 / 5) and r["mean_b"] == pytest.approx(3 / 6)
    assert r["raw_delta"] == pytest.approx(0.1)
    # SE²: mỗi tầng (h_s/Σh)² · (s²_a/n_a + s²_b/n_b), phương sai mẫu chia (n − 1)
    var_x = (1 / 3) / 3 + 0 / 2
    var_y = 0.5 / 2 + 0.25 / 4
    se2 = (h[0] / sum(h)) ** 2 * var_x + (h[1] / sum(h)) ** 2 * var_y
    assert r["se"] == pytest.approx(math.sqrt(se2))
    assert r["ci_low"] < r["delta"] < r["ci_high"]
    # Kiểm định xáo nhãn: T = Σ h·d, V = Σ n_a n_b / N · S² (S² chia N − 1)
    # Giá trị 0/1 nên có hiệu chỉnh liên tục: z = dấu(T) · max(|T| − 1/2, 0) / √V
    t = h[0] * 2 / 3 + h[1] * -0.25
    v = 1.2 * np.var([1, 1, 0, 0, 0], ddof=1) + (4 / 3) * np.var([1, 0, 1, 1, 1, 0], ddof=1)
    assert r["z_raw"] == pytest.approx(t / math.sqrt(v)) and r["continuity"] == 0.5
    assert 0 < t < 0.5 and r["z"] == 0 and r["p"] == 1            # |T| < 1/2: T quan sát là điểm lưới gần 0 nhất
    # Ép mức hiệu chỉnh nhỏ hơn để thấy công thức
    rq = stratified_contrast(values, group, strata, n_perm=0, continuity=0.25)
    assert rq["z"] == pytest.approx((t - 0.25) / math.sqrt(v))
    assert rq["p"] == pytest.approx(math.erfc(abs(rq["z"]) / math.sqrt(2)))
    # Ép không hiệu chỉnh; và giá trị không nguyên thì tự động không hiệu chỉnh
    r0 = stratified_contrast(values, group, strata, n_perm=0, continuity=0)
    assert r0["z"] == r0["z_raw"] == pytest.approx(r["z_raw"]) and r0["delta"] == r["delta"]
    rf = stratified_contrast([x + 0.25 for x in values], group, strata, n_perm=0)
    assert rf["continuity"] == 0 and rf["z"] == pytest.approx(r["z_raw"])        # cộng hằng số không đổi T và V


def _cmh_by_counts(values, group, strata, correction=True):
    """Thống kê CMH tính thẳng từ bảng 2×2 của từng tầng (công thức sách giáo khoa)."""
    num = var = 0.0
    for key in sorted(set(strata)):
        idx = [i for i, s in enumerate(strata) if s == key]
        a = sum(values[i] for i in idx if group[i])               # đúng, nhóm a
        n1 = sum(1 for i in idx if group[i])
        n0 = len(idx) - n1
        m1 = sum(values[i] for i in idx)                          # đúng, cả tầng
        n = len(idx)
        num += a - n1 * m1 / n
        var += n1 * n0 * m1 * (n - m1) / (n * n * (n - 1))
    return (max(abs(num) - 0.5, 0.0) if correction else abs(num)) ** 2 / var


def _binary_example(seed=3, sizes=((40, 55), (9, 12), (25, 18), (60, 31)), p_a=(0.55, 0.3, 0.7, 0.6),
                    p_b=(0.7, 0.5, 0.75, 0.62)):
    rng = np.random.default_rng(seed)
    values, group, strata = [], [], []
    for k, ((na, nb), pa, pb) in enumerate(zip(sizes, p_a, p_b)):
        values += list((rng.random(na) < pa).astype(int)) + list((rng.random(nb) < pb).astype(int))
        group += [True] * na + [False] * nb
        strata += [f"tầng {k}"] * (na + nb)
    return [int(x) for x in values], group, strata


def test_binary_test_is_cmh():
    values, group, strata = _binary_example()
    r = stratified_contrast(values, group, strata, n_perm=0)
    assert r["z"] ** 2 == pytest.approx(_cmh_by_counts(values, group, strata))
    assert r["z_raw"] ** 2 == pytest.approx(_cmh_by_counts(values, group, strata, correction=False))


def test_binary_test_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.stats.contingency_tables")
    values, group, strata = _binary_example(seed=8)
    tables = []
    for key in sorted(set(strata)):
        idx = [i for i, s in enumerate(strata) if s == key]
        a1 = sum(values[i] for i in idx if group[i])
        a0 = sum(1 - values[i] for i in idx if group[i])
        b1 = sum(values[i] for i in idx if not group[i])
        b0 = sum(1 - values[i] for i in idx if not group[i])
        tables.append([[a1, a0], [b1, b0]])
    r = stratified_contrast(values, group, strata, n_perm=0)
    ref = sm.StratifiedTable(tables).test_null_odds(correction=True)         # có hiệu chỉnh liên tục: phép thử chính
    assert r["z"] ** 2 == pytest.approx(ref.statistic)
    assert r["p"] == pytest.approx(ref.pvalue)
    raw = sm.StratifiedTable(tables).test_null_odds(correction=False)
    assert r["z_raw"] ** 2 == pytest.approx(raw.statistic)


def test_single_stratum_reduces_to_two_sample():
    rng = np.random.default_rng(5)
    a = (rng.random(80) < 0.6).astype(int)
    b = (rng.random(120) < 0.75).astype(int)
    values, group = list(a) + list(b), [True] * 80 + [False] * 120
    r = stratified_contrast(values, group, ["một tầng"] * 200, n_perm=0)
    assert r["delta"] == pytest.approx(a.mean() - b.mean()) == pytest.approx(r["raw_delta"])
    assert r["se"] == pytest.approx(math.sqrt(a.var(ddof=1) / 80 + b.var(ddof=1) / 120))
    # Một tầng: thống kê xáo nhãn bằng (N − 1)/N lần khi-bình phương gộp của hai tỉ lệ
    z_pooled = two_proportion_z(int(a.sum()), int(b.sum()), 80, 120)["z"]
    assert r["z_raw"] ** 2 == pytest.approx(z_pooled ** 2 * 199 / 200)


def test_permutation_p_matches_exact_enumeration():
    # Hai tầng nhỏ: liệt kê hết mọi cách chia nhãn để có p chính xác của phép xáo nhãn
    values = [3.0, 1.0, 4.0, 1.5, 9.0, 2.0, 6.0, 5.0, 3.5, 8.0, 7.0]
    group = [1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 0]
    strata = ["x"] * 5 + ["y"] * 6
    r = stratified_contrast(values, group, strata, n_perm=20000, seed=1)

    def t_stat(gx, gy):
        t = 0.0
        for vals, pick in ((values[:5], gx), (values[5:], gy)):
            t += sum(vals[i] for i in pick) - len(pick) * sum(vals) / len(vals)
        return t

    t_obs = t_stat((0, 1), (0, 1, 2))
    every = [t_stat(gx, gy) for gx in itertools.combinations(range(5), 2) for gy in itertools.combinations(range(6), 3)]
    upper = sum(t >= t_obs - 1e-12 for t in every) / len(every)
    lower = sum(t <= t_obs + 1e-12 for t in every) / len(every)
    exact = min(1.0, 2 * min(upper, lower))                        # hai phía = gấp đôi đuôi nhỏ hơn
    assert len(every) == 10 * 20 and 0 < exact < 1
    assert r["p_perm"] == pytest.approx(exact, abs=0.012)          # sai số Monte Carlo với 20 000 lần xáo
    assert r["n_perm"] == 20000


def test_permutation_is_reproducible_and_close_to_normal():
    values, group, strata = _binary_example(seed=11)
    r1 = stratified_contrast(values, group, strata, n_perm=4000, seed=12)
    r2 = stratified_contrast(values, group, strata, n_perm=4000, seed=12)
    r3 = stratified_contrast(values, group, strata, n_perm=4000, seed=13)
    assert r1 == r2                                                # cùng seed: trùng từng số
    assert {k: v for k, v in r3.items() if k != "p_perm"} == {k: v for k, v in r1.items() if k != "p_perm"}
    assert r3["p_perm"] == pytest.approx(r1["p_perm"], abs=0.03)   # seed khác chỉ đổi p Monte Carlo, trong sai số
    assert r1["p_perm"] == pytest.approx(r1["p"], abs=0.03)        # có hiệu chỉnh liên tục: xấp xỉ chuẩn sát phép xáo
    assert 1 / 4001 <= r1["p_perm"] <= 1


def test_identical_values_and_ties():
    # Mọi giá trị trong từng tầng bằng nhau: hiệu đúng bằng 0, p = 1, phép xáo nào cũng "bằng" quan sát
    r = stratified_contrast([1, 1, 1, 1, 0, 0, 0, 0], [1, 1, 0, 0, 1, 1, 0, 0], list("xxxxyyyy"), n_perm=200)
    assert r["delta"] == 0 and r["se"] == 0 and r["z"] == 0 and r["p"] == 1 and r["p_perm"] == 1


def test_continuity_correction_tracks_exact_permutation_p():
    # Dữ liệu 0/1 với các tầng nhỏ: p có hiệu chỉnh liên tục sát p của phép xáo nhãn (gấp đôi một đuôi) hơn hẳn
    # p không hiệu chỉnh; khi |T| < 1/2 thì p đúng bằng 1 (T quan sát là điểm lưới gần 0 nhất).
    gaps_with, gaps_without = [], []
    for seed in range(12):
        values, group, strata = _binary_example(seed=100 + seed, sizes=((12, 15), (9, 12), (10, 8), (14, 11)),
                                                p_a=(0.6, 0.5, 0.7, 0.55), p_b=(0.6, 0.5, 0.7, 0.55))
        r = stratified_contrast(values, group, strata, n_perm=20000, seed=seed)
        gaps_with.append(abs(r["p"] - r["p_perm"]))
        gaps_without.append(abs(math.erfc(abs(r["z_raw"]) / math.sqrt(2)) - r["p_perm"]))
        if r["z"] == 0:
            assert r["p"] == 1 and r["p_perm"] > 0.85
    assert np.mean(gaps_with) < 0.03 and np.mean(gaps_with) < 0.5 * np.mean(gaps_without)


def test_drops_strata_without_both_sides():
    values = [1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1]
    group = [1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1]
    strata = ["đủ"] * 4 + ["chỉ a"] * 3 + ["chỉ b"] * 3 + ["a quá ít"]
    r = stratified_contrast(values, group, strata, n_perm=0)
    assert [s["stratum"] for s in r["strata"]] == ["đủ"]
    assert sorted((d["stratum"], d["n_a"], d["n_b"]) for d in r["dropped"]) == [
        ("a quá ít", 1, 0), ("chỉ a", 3, 0), ("chỉ b", 0, 3)]
    assert (r["n_a"], r["n_b"]) == (2, 2)
    with pytest.raises(ValueError, match="Không tầng nào"):
        stratified_contrast([1, 0, 1], [1, 1, 1], ["x"] * 3)


def test_input_validation():
    with pytest.raises(ValueError):
        stratified_contrast([1, 0], [1], ["x", "x"])
    with pytest.raises(ValueError):
        stratified_contrast([1, 0, 1, 0], [1, 1, 0, 0], ["x"] * 4, confidence=1.0)
    with pytest.raises(ValueError):
        stratified_contrast([1, 0, 1, 0], [1, 1, 0, 0], ["x"] * 4, min_per_side=1)


def test_stratification_removes_subject_mix():
    # Hai môn có độ chính xác khác hẳn nhau nhưng KHÔNG đổi giữa trước và sau; phía "sau" nhiều câu môn khó hơn.
    # Hiệu thô âm rõ, hiệu có phân tầng gần 0.
    rng = np.random.default_rng(2)
    spec = [("dễ", True, 100, 0.9), ("dễ", False, 400, 0.9), ("khó", True, 400, 0.3), ("khó", False, 100, 0.3)]
    values, group, strata = [], [], []
    for name, is_a, n, p in spec:
        values += list((rng.random(n) < p).astype(int))
        group += [is_a] * n
        strata += [name] * n
    r = stratified_contrast(values, group, strata, n_perm=0)
    assert r["raw_delta"] < -0.3
    assert abs(r["delta"]) < 2.5 * r["se"] and r["p"] > 0.01


# --------------------------------------------------------------------------------------
# Phép so A và B
# --------------------------------------------------------------------------------------

def _simulate(rng, n_per=120, drop=0.0, subjects=("Toán", "Sử", "Anh")):
    """Một mô hình: xác suất đúng theo môn; câu sau mốc bị trừ `drop`."""
    base = dict(zip(subjects, (0.5, 0.7, 0.8)))
    correct, status, strata = [], [], []
    for subj in subjects:
        for st, shift in (("truoc", 0.0), ("khong_ro", 0.0), ("sau", -drop)):
            correct += list(rng.random(n_per) < base[subj] + shift)
            status += [st] * n_per
            strata += [subj] * n_per
    return np.array(correct), np.array(status), np.array(strata)


def test_cutoff_contrast_ignores_unknown():
    rng = np.random.default_rng(4)
    correct, status, strata = _simulate(rng)
    r = cutoff_contrast(correct, status, strata, n_perm=0)
    keep = status != "khong_ro"
    ref = stratified_contrast(correct[keep], status[keep] == "sau", strata[keep], n_perm=0)
    assert r["n_unknown"] == 360 and (r["n_a"], r["n_b"]) == (360, 360)
    assert {k: v for k, v in r.items() if k != "n_unknown"} == ref
    with pytest.raises(ValueError, match="không hợp lệ"):
        cutoff_contrast([1, 0], ["sau", "trước"], ["x", "x"])


def test_cutoff_contrast_error_rates():
    # Không có hiệu ứng: tỉ lệ báo động giả quanh mức danh nghĩa. Cài mức tụt 0,2: phát hiện gần như luôn luôn.
    rng = np.random.default_rng(12)
    false_alarm = sum(cutoff_contrast(*_simulate(rng), n_perm=0)["p"] < 0.05 for _ in range(400))
    assert false_alarm / 400 < 0.09
    hits = []
    for _ in range(100):
        r = cutoff_contrast(*_simulate(rng, drop=0.2), n_perm=0)
        hits.append(r["delta"] < 0 and r["p"] < 0.05 / 3)
    assert sum(hits) >= 95


def test_gap_contrast_cancels_difficulty_and_detects_exposure():
    rng = np.random.default_rng(6)
    n = 600
    in_x = np.arange(2 * n) < n                 # X: đề mà mô hình a có thể đã gặp; Y: đề cả hai chưa gặp
    in_y = ~in_x
    strata = np.tile(np.array(["Toán", "Sử", "Anh"]), 2 * n // 3)
    hard = np.where(in_x, -0.15, 0.0)           # đề X khó hơn đề Y với CẢ HAI mô hình
    b = rng.random(2 * n) < 0.6 + hard
    a_clean = rng.random(2 * n) < 0.7 + hard
    r0 = gap_contrast(a_clean, b, in_x, in_y, strata, n_perm=0)
    assert abs(r0["delta"]) < 2.5 * r0["se"]                       # độ khó triệt tiêu trong hiệu của hiệu
    assert r0["acc_a_x"] < r0["acc_a_y"] and r0["acc_b_x"] < r0["acc_b_y"]
    assert r0["delta"] == pytest.approx((r0["acc_a_x"] - r0["acc_b_x"]) - (r0["acc_a_y"] - r0["acc_b_y"]), abs=0.02)

    a_seen = rng.random(2 * n) < 0.7 + hard + np.where(in_x, 0.2, 0.0)     # mô hình a được lợi 0,2 trên X
    r1 = gap_contrast(a_seen, b, in_x, in_y, strata, n_perm=0)
    assert r1["delta"] > 0.1 and r1["p"] < 0.01

    with pytest.raises(ValueError, match="rời nhau"):
        gap_contrast(a_seen, b, in_x, in_x, strata)
    # Câu không thuộc X hay Y bị bỏ
    half = np.arange(2 * n) % 2 == 0
    r2 = gap_contrast(a_seen, b, in_x & half, in_y & half, strata, n_perm=0)
    assert r2["n_a"] + r2["n_b"] == n


def test_gap_contrast_values_are_paired_differences():
    a = np.array([1, 1, 0, 0, 1, 0, 1, 1])
    b = np.array([0, 1, 1, 0, 0, 0, 1, 0])
    x = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=bool)
    r = gap_contrast(a, b, x, ~x, ["s"] * 8, n_perm=0)
    assert r["mean_a"] == pytest.approx(0.0) and r["mean_b"] == pytest.approx(0.5)     # g = (1,0,−1,0) và (1,0,0,1)
    assert r["delta"] == pytest.approx(-0.5)
    assert (r["acc_a_x"], r["acc_b_x"], r["acc_a_y"], r["acc_b_y"]) == pytest.approx((0.5, 0.5, 0.75, 0.25))


def test_reading_labels():
    assert reading(-0.1, 0.001)["label"] == READINGS[0] == "tụt sau mốc"
    assert reading(-0.1, 0.02)["label"] == READINGS[1]             # 0,02 · 3 = 0,06 không dưới 0,05
    assert reading(-0.1, 0.02, n_tests=1)["label"] == READINGS[0]
    assert reading(+0.1, 0.001)["label"] == READINGS[2]
    r = reading(0.0, 0.9)
    assert r == {"significant": False, "p_adjusted": 1.0, "label": READINGS[1]}
    assert reading(-0.05, 0.01)["p_adjusted"] == pytest.approx(0.03)
