"""Kiểm thử phép so gốc với biến thể (D2b, bước 3). Không cần GPU: bản ghi chấm được dựng bằng tay.

Chạy:  python -m pytest tests/test_variant_compare.py -q
"""

import math

import numpy as np
import pytest

from src.eval.analysis import wilson_interval
from src.eval.mcq import MCQ, make_permutations
from src.eval.paired import binom_half_two_sided_p
from src.eval.variant_compare import (READINGS, compare_by_group, compare_forms, invalid_drop_bounds, invalid_rate,
                                      paired_form_table, reading)

PERMS = [tuple(p) for p in make_permutations("cyclic")]


def _q(i, answer=0, subject="Lịch sử"):
    return MCQ(id=f"q{i:03d}", question=f"Câu hỏi số {i} của bộ đề?", options=("một", "hai", "ba", "bốn"),
               answer=answer, subject=subject, year=2020)


def _records(q, choice, masses=(1.0, 1.0, 1.0, 1.0), confidence=0.7, gold=None):
    """Bốn bản ghi (4 phép dịch vòng) của một câu mà mô hình dồn `confidence` vào phương án GỐC `choice`."""
    p_orig = [(1 - confidence) / 3] * 4
    p_orig[choice] = confidence
    out = []
    for perm, mass in zip(PERMS, masses):
        p_pos = [p_orig[orig] for orig in perm]
        out.append({"id": q.id, "perm": list(perm), "gold_orig": q.answer if gold is None else gold, "p_pos": p_pos,
                    "mass": mass})
    return out


def _table(pattern, answer=0):
    """Bảng ghép cặp từ một dãy ký hiệu: "11" đúng cả hai dạng, "10" đúng gốc sai biến thể, "01", "00"."""
    qs = [_q(i, answer) for i in range(len(pattern))]
    wrong = (answer + 1) % 4
    orig = [r for q, s in zip(qs, pattern) for r in _records(q, answer if s[0] == "1" else wrong)]
    var = [r for q, s in zip(qs, pattern) for r in _records(q, answer if s[1] == "1" else wrong)]
    return qs, paired_form_table(qs, orig, var)


# --------------------------------------------------------------------------------------
# 1. Bảng ghép cặp
# --------------------------------------------------------------------------------------

def test_table_follows_question_order_and_reads_both_forms():
    qs, t = _table(["11", "10", "01", "00"], answer=2)
    assert t["ids"] == [q.id for q in qs] and t["labels"].tolist() == [2, 2, 2, 2]
    assert t["correct_orig"].tolist() == [True, True, False, False]
    assert t["correct_var"].tolist() == [True, False, True, False]
    assert np.allclose(t["p_gold_orig"], [0.7, 0.7, 0.1, 0.1]) and np.allclose(t["p_gold_var"], [0.7, 0.1, 0.7, 0.1])
    assert t["answered_orig"].all() and t["answered_var"].all()


def test_table_ignores_record_order_and_other_questions():
    qs = [_q(i) for i in range(3)]
    orig = [r for q in qs for r in _records(q, 0)] + _records(_q(99), 1)        # câu lạ bị bỏ qua
    var = [r for q in reversed(qs) for r in _records(q, 1)][::-1]
    t = paired_form_table(qs[:2], orig, var)
    assert t["ids"] == ["q000", "q001"] and t["correct_orig"].all() and not t["correct_var"].any()


def test_low_mass_shifts_are_dropped_and_a_question_with_none_left_counts_as_wrong():
    q0, q1 = _q(0), _q(1)
    # q0: lượt duy nhất còn dùng được chọn đúng; q1: không còn lượt nào ở dạng biến thể
    orig = _records(q0, 0) + _records(q1, 0)
    var = _records(q0, 0, masses=(0.9, 0.1, 0.1, 0.1)) + _records(q1, 0, masses=(0.4, 0.3, 0.2, 0.1))
    t = paired_form_table([q0, q1], orig, var, min_mass=0.5)
    assert t["answered_var"].tolist() == [True, False] and t["correct_var"].tolist() == [True, False]
    assert t["correct_orig"].tolist() == [True, True] and t["p_gold_var"][1] == pytest.approx(0.25)
    assert paired_form_table([q0, q1], orig, var, min_mass=0.0)["correct_var"].tolist() == [True, True]


def test_table_refuses_missing_records_and_a_different_answer_key():
    qs = [_q(0), _q(1)]
    full = [r for q in qs for r in _records(q, 0)]
    with pytest.raises(ValueError, match="chưa có bản ghi"):
        paired_form_table(qs, full, _records(qs[0], 0))
    with pytest.raises(ValueError, match="đáp án khác"):
        paired_form_table(qs, full, _records(qs[0], 0) + _records(qs[1], 0, gold=3))


# --------------------------------------------------------------------------------------
# 2. Phép so ghép cặp
# --------------------------------------------------------------------------------------

def test_compare_forms_matches_hand_counts():
    pattern = ["11"] * 50 + ["10"] * 12 + ["01"] * 4 + ["00"] * 34
    _, t = _table(pattern)
    c = compare_forms(t)
    assert c["n"] == 100 and c["acc_orig"] == pytest.approx(0.62) and c["acc_var"] == pytest.approx(0.54)
    assert c["delta"] == pytest.approx(-0.08) and c["n_loss"] == 12 and c["n_gain"] == 4
    assert c["p_exact"] == pytest.approx(binom_half_two_sided_p(4, 16))
    se = math.sqrt((16 / 100 - 0.08 ** 2) / 100)                       # Var(d) = p10 + p01 − (p10 − p01)²
    assert c["se"] == pytest.approx(se) and c["ci_low"] == pytest.approx(-0.08 - 1.959964 * se, abs=1e-6)
    assert c["mde"] == pytest.approx((1.959964 + 0.841621) * se, abs=1e-6)
    # Xác suất trên đáp án đúng: 12 câu mất 0,6, 4 câu được 0,6, còn lại không đổi
    assert c["d_p_gold"] == pytest.approx((4 - 12) * 0.6 / 100)
    assert c["ci_low_p_gold"] < c["d_p_gold"] < c["ci_high_p_gold"]


def test_identical_forms_give_zero_difference():
    _, t = _table(["11"] * 7 + ["00"] * 5)
    c = compare_forms(t)
    assert c["delta"] == 0 and c["n_gain"] == c["n_loss"] == 0 and c["p_exact"] == 1.0 and c["se"] == 0
    assert c["d_p_gold"] == 0 and c["mde"] == 0


def test_compare_forms_on_a_mask_and_refusals():
    _, t = _table(["10"] * 3 + ["01"] * 5 + ["11"] * 2)
    c = compare_forms(t, mask=[True] * 3 + [False] * 5 + [True] * 2)
    assert c["n"] == 5 and c["n_loss"] == 3 and c["n_gain"] == 0 and c["delta"] == pytest.approx(-0.6)
    with pytest.raises(ValueError, match="cùng độ dài"):
        compare_forms(t, mask=[True, False])
    with pytest.raises(ValueError, match="Không có câu"):
        compare_forms(t, mask=[False] * 10)


def test_groups_partition_the_table():
    pattern = ["10"] * 6 + ["01"] * 2 + ["11"] * 10 + ["00"] * 6
    _, t = _table(pattern)
    groups = ["a", "b", "c"] * 8
    by = compare_by_group(t, groups)
    total = compare_forms(t)
    assert list(by) == ["a", "b", "c"] and sum(g["n"] for g in by.values()) == total["n"]
    assert sum(g["n_loss"] for g in by.values()) == 6 and sum(g["n_gain"] for g in by.values()) == 2
    assert sum(g["n"] * g["delta"] for g in by.values()) / total["n"] == pytest.approx(total["delta"])
    with pytest.raises(ValueError, match="cùng độ dài"):
        compare_by_group(t, groups[:5])


# --------------------------------------------------------------------------------------
# 3. Biến thể hỏng và cách đọc đã chốt trước
# --------------------------------------------------------------------------------------

def test_invalid_rate_counts_rows_with_fewer_than_two_valid_votes():
    votes = [(1, 1, 1)] * 94 + [(1, 1, 0)] * 3 + [(1, 0, 0)] * 1 + [(0, 0, 0)] * 2
    r = invalid_rate(votes)
    assert r["n"] == 100 and r["n_invalid"] == 3 and r["rate"] == pytest.approx(0.03)
    assert (r["lower"], r["upper"]) == wilson_interval(3, 100) and 0.08 < r["upper"] < 0.09
    assert invalid_rate(votes, min_votes=3)["n_invalid"] == 6
    assert invalid_rate([(1, 1, 1)] * 100)["upper"] == pytest.approx(1.959964 ** 2 / (100 + 1.959964 ** 2), abs=1e-6)
    with pytest.raises(ValueError, match="rỗng"):
        invalid_rate([])


def test_invalid_drop_bounds():
    b = invalid_drop_bounds(0.08, 0.5)
    assert b == {"even": pytest.approx(0.04), "free": 0.08}
    with pytest.raises(ValueError):
        invalid_drop_bounds(1.2, 0.5)


def test_even_bound_is_what_evenly_spread_invalid_variants_cost():
    """200 câu, độ chính xác gốc 0,6; 10% biến thể hỏng rải đều trên câu đúng và câu sai, đều bị trả lời sai:
    mức tụt đúng bằng r · acc_gốc."""
    pattern = ["10"] * 12 + ["11"] * 108 + ["00"] * 80                  # 12 = 10% của 120 câu vốn đúng bị hỏng
    _, t = _table(pattern)
    c = compare_forms(t)
    assert c["acc_orig"] == pytest.approx(0.6) and -c["delta"] == pytest.approx(invalid_drop_bounds(0.1, 0.6)["even"])


@pytest.mark.parametrize("delta, p, label", [
    (-0.10, 0.001, READINGS[0]),          # tụt rõ, vượt mức r_U · acc_gốc = 0,04
    (-0.03, 0.001, READINGS[1]),          # tụt có ý nghĩa nhưng không vượt mức đó
    (-0.10, 0.020, READINGS[2]),          # p·3 = 0,06: không còn ý nghĩa sau Bonferroni
    (+0.05, 0.001, READINGS[3]),
    (0.0, 1.0, READINGS[2]),
])
def test_reading_follows_the_preregistered_rule(delta, p, label):
    r = reading(delta, p, r_upper=0.08, acc_orig=0.5)
    assert r["label"] == label and r["p_adjusted"] == pytest.approx(min(1.0, 3 * p))
    assert r["bound_even"] == pytest.approx(0.04) and r["bound_free"] == 0.08
    assert r["exceeds_even"] == (delta < -0.04) and r["exceeds_free"] == (delta < -0.08)


def test_reading_uses_the_number_of_tests():
    assert reading(-0.10, 0.02, 0.08, 0.5, n_tests=1)["label"] == READINGS[0]
    assert reading(-0.10, 0.02, 0.08, 0.5, n_tests=3)["label"] == READINGS[2]
