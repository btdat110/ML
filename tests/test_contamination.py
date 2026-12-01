"""Kiểm thử mô-đun D2(a): phát hiện ghi nhớ bằng hoán vị thứ tự phương án.

Trọng tâm: (1) phép lấy trung bình theo tầng đáp án gốc khử được thiên lệch vị trí, còn hiệu thô thì
không; (2) kiểm định giữ đúng mức sai lầm loại I khi không có ghi nhớ; (3) phương pháp phát hiện được
ghi nhớ cài sẵn và phân biệt được "nhớ chữ cái" với "nhớ nguyên khối".

Chạy:  python -m pytest tests/test_contamination.py -q
"""

import math

import numpy as np
import pytest

from src.eval.contamination import (CYCLIC, advantage_by_group, correctness_patterns, identity_vs_shifts_mcnemar,
                                    letter_anchoring, letter_anchoring_contrast, level_by_shift,
                                    make_synthetic_table, mean_by_gold_position, minimum_detectable_effect,
                                    permutation_table, plant_letter_memory, relative_choice, shift_advantage,
                                    shift_contrast, stratified_mean, subset_table, table_to_records,
                                    weighted_trend)
from src.eval.mcq import MCQ, make_permutations, summarize
from src.eval.paired import compare_models

KEY_LECH = (0.4, 0.3, 0.2, 0.1)          # đáp án gốc dồn về A: làm lộ thiên lệch vị trí trong hiệu thô
THIEN_LECH = (1.0, 0.0, 0.0, -1.0)       # mô hình ưa vị trí A, ghét vị trí D


def _questions(table):
    return [MCQ(id=qid, question="?", options=("a", "b", "c", "d"), answer=int(a))
            for qid, a in zip(table["ids"], table["labels"])]


def _position_only_table(counts=(40, 10, 30, 20), favoured=2):
    """Mô hình KHÔNG biết gì, luôn chọn vị trí `favoured`: đúng khi và chỉ khi đáp án đúng đứng ở đó."""
    labels = np.repeat(np.arange(4), counts)
    n = labels.size
    probs = np.zeros((n, 4, 4))
    for s in range(4):
        probs[:, s, (favoured + s) % 4] = 1.0          # vị trí favoured hiển thị phương án (favoured + s) mod 4
    pred = probs.argmax(axis=2)
    return {"ids": [f"q{i}" for i in range(n)], "labels": labels, "probs": probs, "pred": pred,
            "correct": pred == labels[:, None], "p_gold": probs[np.arange(n), :, labels],
            "mass": np.ones((n, 4)), "usable": np.ones(n, dtype=bool)}


# --------------------------------------------------------------------------------------
# 1. Bảng theo câu × độ dịch
# --------------------------------------------------------------------------------------

def test_cyclic_matches_mcq_convention():
    assert CYCLIC == [tuple(p) for p in make_permutations("cyclic")]
    assert CYCLIC[0] == (0, 1, 2, 3) and CYCLIC[1] == (1, 2, 3, 0)


def test_table_round_trip_through_records():
    t = make_synthetic_table(60, np.random.default_rng(0), key_probs=KEY_LECH, position_bias=THIEN_LECH)
    records = table_to_records(t)
    rng = np.random.default_rng(1)
    rng.shuffle(records)                                # thứ tự bản ghi trong tệp không được ảnh hưởng
    back = permutation_table(_questions(t), records)
    assert back["ids"] == t["ids"]
    for key in ("labels", "pred", "correct"):
        assert np.array_equal(back[key], t[key])
    for key in ("probs", "p_gold", "mass"):
        assert np.allclose(back[key], t[key])
    assert back["usable"].all()


def test_table_follows_question_order():
    t = make_synthetic_table(12, np.random.default_rng(2))
    qs = _questions(t)[::-1]
    back = permutation_table(qs, table_to_records(t))
    assert back["ids"] == t["ids"][::-1]
    assert np.array_equal(back["correct"], t["correct"][::-1])


def test_table_agrees_with_mcq_summarize():
    """Đối chiếu với cách tính độc lập ở A1 (src/eval/mcq.py)."""
    t = make_synthetic_table(400, np.random.default_rng(3), key_probs=KEY_LECH, position_bias=THIEN_LECH)
    s = summarize(table_to_records(t))
    assert np.allclose(list(s["acc_per_perm"].values()), t["correct"].mean(axis=0))
    assert np.allclose(s["acc_by_gold_pos"], mean_by_gold_position(t["correct"], t["labels"]))
    assert math.isclose(s["consistency"], correctness_patterns(t["correct"], t["pred"])["consistency"])
    assert np.allclose(level_by_shift(t["correct"], t["labels"])["raw"], t["correct"].mean(axis=0))


def test_table_rejects_bad_input():
    t = make_synthetic_table(5, np.random.default_rng(4))
    qs, records = _questions(t), table_to_records(t)
    with pytest.raises(ValueError, match="đủ 4 lượt"):
        permutation_table(qs, records[1:])
    lech = [dict(r) for r in records]
    lech[0]["perm"] = [1, 0, 2, 3]
    with pytest.raises(ValueError, match="dịch vòng"):
        permutation_table(qs, lech)
    sai_dap_an = [dict(r) for r in records]
    sai_dap_an[0]["gold_orig"] = (sai_dap_an[0]["gold_orig"] + 1) % 4
    with pytest.raises(ValueError, match="đáp án"):
        permutation_table(qs, sai_dap_an)


def test_low_mass_drops_the_whole_question():
    t = make_synthetic_table(8, np.random.default_rng(5))
    t["mass"][3, 2] = 0.1
    back = permutation_table(_questions(t), table_to_records(t), min_mass=0.5)
    assert back["usable"].tolist() == [True, True, True, False, True, True, True, True]
    assert permutation_table(_questions(t), table_to_records(t))["usable"].all()      # mặc định không lọc
    kept = subset_table(back, back["usable"])
    assert len(kept["ids"]) == 7 and "gia-000003" not in kept["ids"]
    assert kept["probs"].shape == (7, 4, 4) and kept["correct"].shape == (7, 4)


# --------------------------------------------------------------------------------------
# 2. Trung bình theo tầng
# --------------------------------------------------------------------------------------

def test_stratified_mean_by_hand():
    values = [1.0, 3.0, 10.0, 14.0, 18.0]
    res = stratified_mean(values, [0, 0, 1, 1, 1], n_strata=2)
    # tầng 0: trung bình 2, phương sai 2, n = 2; tầng 1: trung bình 14, phương sai 16, n = 3
    assert math.isclose(res["estimate"], 8.0)
    assert math.isclose(res["se"], math.sqrt(2 / 2 + 16 / 3) / 2)
    assert res["strata_n"] == [2, 3] and np.allclose(res["strata_mean"], [2.0, 14.0])
    assert math.isclose(res["z"], res["estimate"] / res["se"])
    assert math.isclose(res["ci_high"] - res["ci_low"], 2 * 1.959963984540054 * res["se"])
    assert res["n"] == 5


def test_stratified_mean_ignores_stratum_sizes():
    """Trọng số bằng nhau: nhân đôi số câu của một tầng không đổi ước lượng (trung bình thường thì đổi)."""
    rng = np.random.default_rng(6)
    a, b = rng.normal(0, 1, 50), rng.normal(5, 1, 50)
    one = stratified_mean(np.concatenate([a, b]), [0] * 50 + [1] * 50, n_strata=2)
    two = stratified_mean(np.concatenate([a, b, b]), [0] * 50 + [1] * 100, n_strata=2)
    assert math.isclose(one["estimate"], two["estimate"])
    assert not math.isclose(np.concatenate([a, b]).mean(), np.concatenate([a, b, b]).mean())


def test_single_stratum_is_plain_z_test():
    weightstats = pytest.importorskip("statsmodels.stats.weightstats")
    x = np.random.default_rng(7).normal(0.2, 1.0, 300)
    res = stratified_mean(x, np.zeros(300, dtype=int), n_strata=1)
    z, p = weightstats.ztest(x, value=0.0)
    assert math.isclose(res["estimate"], x.mean())
    assert math.isclose(res["z"], z, rel_tol=1e-9) and math.isclose(res["p"], p, rel_tol=1e-9)


def test_stratified_mean_edge_cases():
    with pytest.raises(ValueError, match="ít nhất 2"):
        stratified_mean([1.0, 2.0, 3.0], [0, 0, 1], n_strata=2)
    with pytest.raises(ValueError, match="ngoài các tầng"):
        stratified_mean([1.0, 2.0, 3.0, 4.0, 5.0], [0, 0, 1, 1, 2], n_strata=2)
    with pytest.raises(ValueError, match="cùng độ dài"):
        stratified_mean([1.0, 2.0], [0], n_strata=1)
    zero = stratified_mean([0.0, 0.0, 0.0, 0.0], [0, 0, 1, 1], n_strata=2)
    assert zero["se"] == 0 and zero["p"] == 1.0
    const = stratified_mean([2.0, 2.0, 2.0, 2.0], [0, 0, 1, 1], n_strata=2)
    assert const["se"] == 0 and const["p"] == 0.0


def test_shift_contrast():
    x = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 1.0, 1.0], [0.5, 0.5, 0.5, 0.5]])
    assert np.allclose(shift_contrast(x, 0), [1.0, -1.0, 0.0])
    assert np.allclose(shift_contrast(x, 2), [-1 / 3, 1 / 3, 0.0])
    assert np.allclose(sum(shift_contrast(x, s) for s in range(4)), 0.0)      # bốn phép so cộng lại bằng 0
    with pytest.raises(ValueError):
        shift_contrast(np.zeros((3, 3)))


# --------------------------------------------------------------------------------------
# 3. Khử thiên lệch vị trí
# --------------------------------------------------------------------------------------

def test_position_only_model_adjusted_is_zero_raw_is_not():
    """Mô hình chỉ có thiên lệch vị trí, đáp án gốc phân bố lệch: hiệu thô khác 0, hiệu theo tầng bằng 0."""
    t = _position_only_table(counts=(40, 10, 30, 20), favoured=2)
    assert np.allclose(mean_by_gold_position(t["correct"], t["labels"]), [0, 0, 1, 0])
    res = shift_advantage(t["correct"], t["labels"], shift=0)
    assert math.isclose(res["raw"]["estimate"], (30 - 70 / 3) / 100)          # tầng C: +1; ba tầng kia: −1/3
    assert abs(res["adjusted"]["estimate"]) < 1e-12
    for s in (1, 2, 3):                                                       # giả dược cũng bằng 0
        assert abs(shift_advantage(t["correct"], t["labels"], shift=s)["adjusted"]["estimate"]) < 1e-12


def test_latin_square_of_cells():
    t = _position_only_table(counts=(5, 6, 7, 8), favoured=1)
    lv = level_by_shift(t["correct"], t["labels"])
    cells = np.array(lv["cells"])
    for a in range(4):
        for s in range(4):
            assert cells[a, s] == (1.0 if (a - s) % 4 == 1 else 0.0)          # đáp án đúng đứng ở (a − s) mod 4
    assert np.allclose(lv["adjusted"], 0.25)                                  # mỗi độ dịch: đúng 1 trong 4 tầng
    assert not np.allclose(lv["raw"], 0.25)


def test_null_is_calibrated_and_raw_is_not():
    """Không có ghi nhớ, thiên lệch vị trí mạnh, đáp án gốc lệch: kiểm định theo tầng bác bỏ khoảng 5%
    số lần; kiểm định trên hiệu thô bác bỏ hầu như mọi lần (báo động giả)."""
    rng = np.random.default_rng(12)
    n_rep, adj, raw, placebo = 400, 0, 0, 0
    for _ in range(n_rep):
        t = make_synthetic_table(1500, rng, key_probs=KEY_LECH, position_bias=THIEN_LECH)
        res = shift_advantage(t["p_gold"], t["labels"], shift=0)
        adj += res["adjusted"]["p"] < 0.05
        raw += res["raw"]["p"] < 0.05
        placebo += shift_advantage(t["correct"], t["labels"], shift=2)["adjusted"]["p"] < 0.05
    assert 0.02 <= adj / n_rep <= 0.10
    assert 0.02 <= placebo / n_rep <= 0.10
    assert raw / n_rep > 0.9


def test_confidence_interval_covers_true_effect():
    """Có ghi nhớ kiểu "nhớ nguyên khối" ở 10% số câu: khoảng tin cậy 95% chứa hiệu thật khoảng 95% số lần."""
    kw = dict(key_probs=KEY_LECH, position_bias=THIEN_LECH, memo_frac=0.1, memo_mode="layout")
    big = make_synthetic_table(400_000, np.random.default_rng(100), **kw)
    truth = shift_advantage(big["p_gold"], big["labels"])["adjusted"]["estimate"]
    assert truth > 0.02
    rng = np.random.default_rng(13)
    hit = 0
    for _ in range(300):
        t = make_synthetic_table(1500, rng, **kw)
        r = shift_advantage(t["p_gold"], t["labels"])["adjusted"]
        hit += r["ci_low"] <= truth <= r["ci_high"]
    assert 0.91 <= hit / 300 <= 0.99


# --------------------------------------------------------------------------------------
# 4. Phát hiện ghi nhớ cài sẵn
# --------------------------------------------------------------------------------------

def test_detects_letter_memory_and_anchoring():
    t = make_synthetic_table(6000, np.random.default_rng(14), key_probs=KEY_LECH, position_bias=THIEN_LECH,
                             memo_frac=0.08, memo_mode="letter")
    adv = shift_advantage(t["correct"], t["labels"])["adjusted"]
    anchor = letter_anchoring(t)
    assert adv["ci_low"] > 0 and adv["p"] < 1e-6
    assert anchor["ci_low"] > 0 and anchor["p"] < 1e-6
    assert anchor["rate_original_letter"] > anchor["rate_other_wrong"]
    for s in (1, 2, 3):                                  # thứ tự xoay bị thiệt như nhau, không cái nào "được nhớ"
        assert shift_advantage(t["correct"], t["labels"], shift=s)["adjusted"]["estimate"] < 0


def test_layout_memory_shows_advantage_without_anchoring():
    """Nhớ nguyên khối: lợi thế ở thứ tự gốc, nhưng ở lượt đã xoay mô hình không bị kéo về chữ cái gốc."""
    t = make_synthetic_table(6000, np.random.default_rng(15), key_probs=KEY_LECH, position_bias=THIEN_LECH,
                             memo_frac=0.08, memo_mode="layout")
    assert shift_advantage(t["correct"], t["labels"])["adjusted"]["ci_low"] > 0
    anchor = letter_anchoring(t)
    assert anchor["ci_low"] < 0 < anchor["ci_high"]


def test_no_memory_no_anchoring_despite_position_bias():
    rng = np.random.default_rng(16)
    reject = 0
    for _ in range(200):
        t = make_synthetic_table(1500, rng, key_probs=KEY_LECH, position_bias=THIEN_LECH)
        reject += letter_anchoring(t)["p"] < 0.05
    assert 0.01 <= reject / 200 <= 0.10


def test_plant_letter_memory():
    t = make_synthetic_table(2000, np.random.default_rng(17), position_bias=THIEN_LECH)
    before = {k: v.copy() for k, v in t.items() if isinstance(v, np.ndarray)}
    mask = np.zeros(2000, dtype=bool)
    mask[::20] = True                                    # 5% số câu
    planted = plant_letter_memory(t, mask)
    for k, v in before.items():                          # bảng gốc không bị sửa
        assert np.array_equal(t[k], v)
    assert np.array_equal(planted["correct"][mask], np.tile([True, False, False, False], (100, 1)))
    assert np.array_equal(planted["correct"][~mask], t["correct"][~mask])
    a = t["labels"][mask]
    for s in range(4):
        assert np.array_equal(planted["pred"][mask, s], (a + s) % 4)
    assert np.allclose(planted["probs"].sum(axis=2), 1.0)
    # Câu bị cài có hiệu "gốc − xoay" bằng 1 và mức bám chữ cái bằng 1
    assert np.allclose(shift_contrast(planted["correct"], 0)[mask], 1.0)
    rel = relative_choice(np.eye(4)[planted["pred"]], planted["labels"])
    assert np.allclose(letter_anchoring_contrast(rel)[mask], 1.0)
    # Và lợi thế của thứ tự gốc tăng lên rõ so với bảng chưa cài
    d0 = shift_advantage(t["correct"], t["labels"])["adjusted"]["estimate"]
    d1 = shift_advantage(planted["correct"], planted["labels"])["adjusted"]
    assert d1["estimate"] > d0 + 0.03 and d1["ci_low"] > 0


# --------------------------------------------------------------------------------------
# 5. Bám chữ cái gốc: tính tay
# --------------------------------------------------------------------------------------

def test_relative_choice_and_anchoring_by_hand():
    # Một câu, đáp án gốc a = 2 (C). pred[s] là phương án gốc được chọn ở độ dịch s.
    labels = np.array([2])
    pred = np.array([[2, 3, 2, 1]])       # s=1: chọn phương án 3 = (a+1): đúng vị trí chữ cái gốc; s=3: (a+3) = 1 cũng vậy
    rel = relative_choice(np.eye(4)[pred], labels)
    assert rel[0, 0].tolist() == [1, 0, 0, 0]            # s=0: chọn đáp án đúng (lệch 0)
    assert rel[0, 1].tolist() == [0, 1, 0, 0]            # s=1: chọn phương án lệch 1
    assert rel[0, 3].tolist() == [0, 0, 0, 1]            # s=3: chọn phương án lệch 3
    # s=1: x=1, y=0; s=2: x=0, y=0; s=3: x=1, y=0  ->  trung bình 2/3
    assert math.isclose(letter_anchoring_contrast(rel)[0], 2 / 3)
    # Luôn chọn cùng một phương án sai (lệch 1) ở mọi lượt xoay: x_1 = 1, y_1 = 1 -> không phải bám chữ cái
    same = relative_choice(np.eye(4)[np.array([[2, 3, 3, 3]])], labels)
    assert math.isclose(letter_anchoring_contrast(same)[0], 0.0, abs_tol=1e-12)
    with pytest.raises(ValueError):
        letter_anchoring_contrast(np.zeros((2, 4, 3)))


def test_anchoring_ignores_the_identity_run():
    t = make_synthetic_table(300, np.random.default_rng(18), position_bias=THIEN_LECH)
    base = letter_anchoring(t)["estimate"]
    t["pred"][:, 0] = (t["pred"][:, 0] + 1) % 4          # phá lượt thứ tự gốc
    t["probs"][:, 0] = np.roll(t["probs"][:, 0], 1, axis=1)
    assert math.isclose(letter_anchoring(t)["estimate"], base)
    assert math.isclose(letter_anchoring(t, use_probs=True)["estimate"],
                        letter_anchoring(make_synthetic_table(300, np.random.default_rng(18), position_bias=THIEN_LECH),
                                         use_probs=True)["estimate"])


# --------------------------------------------------------------------------------------
# 6. Kiểu đúng/sai, McNemar ngây thơ, theo nhóm, xu hướng
# --------------------------------------------------------------------------------------

def test_correctness_patterns_by_hand():
    c = np.array([[1, 1, 1, 1], [1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 1, 1], [1, 1, 0, 1], [0, 0, 0, 0], [1, 1, 0, 0]],
                 dtype=bool)
    pred = np.array([[0, 0, 0, 0], [1, 2, 2, 2], [3, 3, 3, 3], [0, 1, 1, 1], [2, 2, 0, 2], [1, 1, 1, 1], [0, 0, 1, 2]])
    res = correctness_patterns(c, pred)
    assert res["n"] == 7 and res["by_count"] == [1, 2, 1, 2, 1]
    assert res["only_correct_at"] == [1, 0, 1, 0] and res["only_wrong_at"] == [1, 0, 1, 0]
    assert math.isclose(res["consistency"], 3 / 7)
    assert "consistency" not in correctness_patterns(c)


def test_naive_mcnemar_matches_compare_models():
    t = make_synthetic_table(800, np.random.default_rng(19), key_probs=KEY_LECH, position_bias=THIEN_LECH)
    rows = identity_vs_shifts_mcnemar(t["correct"])
    assert [r["shift"] for r in rows] == [1, 2, 3]
    for r in rows:
        ref = compare_models(t["correct"][:, 0], t["correct"][:, r["shift"]])
        assert (r["n10"], r["n01"]) == (ref["n10"], ref["n01"])
        assert math.isclose(r["p_exact"], ref["p_exact"])
        assert math.isclose(r["p_bonferroni"], min(1.0, 3 * ref["p_exact"]))
        assert r["significant"] == (r["p_bonferroni"] < 0.05)


def test_advantage_by_group():
    t = make_synthetic_table(3000, np.random.default_rng(20), position_bias=THIEN_LECH)
    groups = np.array(["x", "y", "z"])[np.arange(3000) % 3]
    res = advantage_by_group(t["correct"], t["labels"], groups, alpha=0.05)
    assert sorted(res) == ["x", "y", "z"]
    for g, r in res.items():
        m = groups == g
        ref = stratified_mean(shift_contrast(t["correct"][m], 0), t["labels"][m], confidence=1 - 0.05 / 3)
        assert math.isclose(r["estimate"], ref["estimate"]) and math.isclose(r["ci_low"], ref["ci_low"])
        assert r["n_comparisons"] == 3 and math.isclose(r["p_bonferroni"], min(1.0, 3 * r["p"]))
    # Nhóm thiếu câu ở một tầng: không ước lượng được, và không tính vào số phép so
    groups2 = groups.astype(object)                      # kiểu object: không cắt cụt tên nhóm dài hơn
    small = np.flatnonzero(t["labels"] == 0)[:1]
    groups2[small] = "nhỏ"
    res2 = advantage_by_group(t["correct"], t["labels"], groups2)
    assert res2["nhỏ"] is None and res2["x"]["n_comparisons"] == 3


def test_weighted_trend():
    x = np.array([2017.0, 2018, 2019, 2020, 2021])
    y = 0.01 - 0.002 * (x - 2019)
    res = weighted_trend(x, y, [0.01, 0.02, 0.01, 0.03, 0.01])
    assert math.isclose(res["slope"], -0.002, rel_tol=1e-9)
    # Đối chiếu với numpy.polyfit (trọng số của polyfit là 1/SE) trên dữ liệu có nhiễu
    rng = np.random.default_rng(21)
    se = rng.uniform(0.005, 0.03, 5)
    y2 = y + rng.normal(0, se)
    ours = weighted_trend(x, y2, se)
    coef, cov = np.polyfit(x - x.mean(), y2, 1, w=1 / se, cov="unscaled")
    assert math.isclose(ours["slope"], coef[0], rel_tol=1e-8)
    assert math.isclose(ours["se"], math.sqrt(cov[0, 0]), rel_tol=1e-8)
    assert math.isclose(ours["p"], math.erfc(abs(ours["z"]) / math.sqrt(2)))
    with pytest.raises(ValueError):
        weighted_trend([1, 2], [0.1, 0.2], [0.1, 0.1])
    with pytest.raises(ValueError):
        weighted_trend([1, 2, 3], [0.1, 0.2, 0.3], [0.1, 0.0, 0.1])
    with pytest.raises(ValueError):
        weighted_trend([2, 2, 2], [0.1, 0.2, 0.3], [0.1, 0.1, 0.1])


def test_minimum_detectable_effect():
    assert math.isclose(minimum_detectable_effect(0.01), (1.959963984540054 + 0.8416212335729143) * 0.01)
    assert minimum_detectable_effect(0.01, power=0.9) > minimum_detectable_effect(0.01, power=0.8)
    # Kiểm bằng mô phỏng: hiệu thật đúng bằng mức này thì bị phát hiện khoảng 80% số lần
    rng = np.random.default_rng(22)
    n, sd = 400, 1.0
    effect = minimum_detectable_effect(sd / math.sqrt(n))
    found = sum(stratified_mean(rng.normal(effect, sd, n), np.zeros(n, dtype=int), 1)["p"] < 0.05 for _ in range(2000))
    assert 0.76 <= found / 2000 <= 0.84
