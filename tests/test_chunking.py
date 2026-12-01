"""Test cho src/eval/chunking.py (không cần torch, không cần GPU)."""

import zlib

import numpy as np
import pytest

from src.eval.chunking import call_plan, common_prefix, compare_logits, prediction_rows, summarize_comparison

V = 23


# ---------------------------------------------------------------------------------------------
# Mô hình giả: logit của token kế tiếp chỉ phụ thuộc dãy đã đọc; có thể cộng thêm một nhiễu phụ
# thuộc việc lượt gọi chứa những token nào (bắt chước mô hình "phụ thuộc cách chia lượt gọi").
# ---------------------------------------------------------------------------------------------

def _rand(key: str, n: int) -> np.ndarray:
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    return rng.standard_normal(n)


class FakeLM:
    def __init__(self, chunk_noise: float = 0.0):
        self.chunk_noise = chunk_noise
        self.ids = []
        self.calls = []

    def feed(self, tokens):
        self.calls.append(len(tokens))
        rows = []
        for t in tokens:
            self.ids.append(int(t))
            row = 3.0 * _rand("ctx|" + ",".join(map(str, self.ids)), V)
            if self.chunk_noise:
                # nhiễu phụ thuộc CẢ lượt gọi, như cơ chế cột ngoại lai của INT8
                row = row + self.chunk_noise * _rand(f"call|{len(self.ids)}|" + ",".join(map(str, tokens)), V)
            rows.append(row)
        return np.stack(rows)


def run_plan(lm, seq, n_prompt, n_new, chunk):
    plan = call_plan(n_prompt, n_new, chunk)
    where = prediction_rows(plan, n_prompt, n_new)
    outs = [lm.feed(seq[s:e]) for s, e in plan]
    return np.stack([outs[c][r] for c, r in where])


def greedy(n_prompt_ids, n_new):
    """Giải mã thường bằng mô hình giả không nhiễu: mỗi lượt một token."""
    lm = FakeLM()
    seq = list(n_prompt_ids)
    row = lm.feed(seq)[-1]
    for _ in range(n_new):
        seq.append(int(np.argmax(row)))
        row = lm.feed(seq[-1:])[-1]
    return seq[len(n_prompt_ids):]


# ---------------------------------------------------------------------------------------------
# call_plan
# ---------------------------------------------------------------------------------------------

def test_plan_chunk_1_matches_plain_decoding_counts_of_notebook_09():
    # Notebook 09, câu kiểm tra đầu, giải mã thường: prompt 155 token, 160 token mới,
    # target_calls = 160 và target_tokens_fed = 314.
    plan = call_plan(155, 160, 1)
    assert len(plan) == 160
    assert sum(e - s for s, e in plan) == 314
    assert plan[0] == (0, 155) and plan[1] == (155, 156) and plan[-1] == (313, 314)


def test_plan_chunk_4_is_prefill_then_groups_of_four():
    plan = call_plan(155, 160, 4)
    assert plan[0] == (0, 154)                       # đọc trước prompt trừ token cuối
    assert plan[1] == (154, 158)                     # token cuối của prompt + 3 token sinh đầu
    assert all(e - s == 4 for s, e in plan[1:-1])
    assert 1 <= plan[-1][1] - plan[-1][0] <= 4
    assert len(plan) == 1 + 40                       # 160 hàng cần lấy, mỗi lượt 4 hàng


@pytest.mark.parametrize("n_prompt,n_new,chunk", [(1, 1, 1), (1, 1, 4), (1, 7, 3), (5, 1, 4), (9, 10, 4),
                                                  (9, 11, 4), (30, 17, 2), (30, 17, 9), (2, 5, 64)])
def test_plan_reads_every_needed_token_exactly_once(n_prompt, n_new, chunk):
    plan = call_plan(n_prompt, n_new, chunk)
    covered = [i for s, e in plan for i in range(s, e)]
    assert covered == list(range(n_prompt + n_new - 1))          # liên tiếp, không sót, không lặp
    assert all(e > s for s, e in plan)
    if chunk >= 2:
        groups = plan[1:] if n_prompt > 1 else plan
        assert all(e - s <= chunk for s, e in groups)


def test_plan_with_one_token_prompt_has_no_prefill():
    assert call_plan(1, 6, 4) == [(0, 4), (4, 6)]
    assert call_plan(1, 3, 1) == [(0, 1), (1, 2), (2, 3)]


def test_plan_rejects_bad_arguments():
    for args in [(0, 5, 1), (5, 0, 1), (5, 5, 0), (5, 5, -2)]:
        with pytest.raises(ValueError):
            call_plan(*args)


# ---------------------------------------------------------------------------------------------
# prediction_rows
# ---------------------------------------------------------------------------------------------

@pytest.mark.parametrize("n_prompt,n_new,chunk", [(1, 1, 1), (1, 9, 4), (7, 12, 1), (7, 12, 4), (7, 13, 5), (40, 33, 3)])
def test_prediction_rows_point_at_the_token_just_before(n_prompt, n_new, chunk):
    plan = call_plan(n_prompt, n_new, chunk)
    rows = prediction_rows(plan, n_prompt, n_new)
    assert len(rows) == n_new
    for j, (c, r) in enumerate(rows):
        start, stop = plan[c]
        assert start + r == n_prompt - 1 + j and start + r < stop


def test_prediction_rows_reject_a_plan_with_a_gap():
    with pytest.raises(ValueError):
        prediction_rows([(0, 4), (5, 9)], n_prompt=5, n_new=5)     # thiếu vị trí 4


# ---------------------------------------------------------------------------------------------
# Hai cách chia trên mô hình giả
# ---------------------------------------------------------------------------------------------

def test_chunk_1_reproduces_plain_greedy_decoding():
    prompt = [3, 1, 4, 1, 5, 9, 2, 6]
    new = greedy(prompt, 30)
    la = run_plan(FakeLM(), prompt + new, len(prompt), len(new), 1)
    cmp = compare_logits(la, la, forced=new)
    assert all(cmp["forced_is_top1_a"])                    # cách chia 1 chính là giải mã thường
    assert cmp["top1_a"] == new


@pytest.mark.parametrize("chunk", [2, 4, 7])
def test_chunk_independent_model_gives_identical_logits(chunk):
    prompt = [3, 1, 4, 1, 5, 9, 2, 6]
    new = greedy(prompt, 30)
    seq = prompt + new
    la = run_plan(FakeLM(), seq, len(prompt), len(new), 1)
    lb = run_plan(FakeLM(), seq, len(prompt), len(new), chunk)
    assert np.array_equal(la, lb)
    s = summarize_comparison([compare_logits(la, lb, forced=new)])
    assert s["flips"] == 0 and s["tv_max"] == 0.0 and s["shift_max"] == 0.0 and s["first_flip"] == [None]
    assert s["flip_margin_max"] is None


def test_chunk_dependent_model_is_detected_and_flips_only_where_margin_is_small():
    prompt = [3, 1, 4, 1, 5, 9, 2, 6]
    new = greedy(prompt, 120)
    seq = prompt + new
    la = run_plan(FakeLM(), seq, len(prompt), len(new), 1)
    lb = run_plan(FakeLM(chunk_noise=0.6), seq, len(prompt), len(new), 4)
    cmp = compare_logits(la, lb, forced=new)
    s = summarize_comparison([cmp])
    assert s["tv_median"] > 0.05 and s["shift_median"] > 0.1
    assert 0 < s["flips"] < 120
    # token chỉ đổi khi mức xê dịch vượt được khoảng cách vốn có: |margin_b − margin_a| >= margin_a
    for a, b, f in zip(cmp["margin_a"], cmp["margin_b"], cmp["flip"]):
        if b < 0:
            assert f                                        # cặp dẫn đầu đảo thứ tự thì top-1 chắc chắn đổi
    assert s["flip_margin_max"] <= max(cmp["margin_a"])
    assert s["first_flip"][0] == cmp["flip"].index(True)
    # nhiễu nhỏ hơn nhiều thì đổi ít hơn
    lb_small = run_plan(FakeLM(chunk_noise=0.01), seq, len(prompt), len(new), 4)
    assert summarize_comparison([compare_logits(la, lb_small)])["flips"] < s["flips"]


# ---------------------------------------------------------------------------------------------
# compare_logits trên ví dụ tính tay
# ---------------------------------------------------------------------------------------------

def test_compare_logits_hand_example():
    ln = np.log
    la = np.array([ln([0.5, 0.3, 0.2]), ln([0.6, 0.3, 0.1])])
    lb = np.array([ln([0.3, 0.5, 0.2]), ln([0.6, 0.3, 0.1])])
    c = compare_logits(la, lb, forced=[0, 1])
    assert c["top1_a"] == [0, 0] and c["top2_a"] == [1, 1] and c["top1_b"] == [1, 0]
    assert c["flip"] == [True, False]
    assert c["margin_a"] == pytest.approx([ln(0.5 / 0.3), ln(2.0)])
    assert c["margin_b"] == pytest.approx([ln(0.3 / 0.5), ln(2.0)])
    assert c["tv"] == pytest.approx([0.2, 0.0], abs=1e-12)      # 0.5·(0.2 + 0.2 + 0)
    assert c["forced_is_top1_a"] == [True, False]


def test_compare_logits_ignores_a_constant_added_to_a_row():
    rng = np.random.default_rng(12)
    la = rng.standard_normal((5, V))
    lb = la + rng.standard_normal((5, 1)) * 7.0                  # mỗi hàng cộng một hằng số riêng
    c = compare_logits(la, lb)
    assert not any(c["flip"])
    assert c["tv"] == pytest.approx([0.0] * 5, abs=1e-12)
    assert c["margin_b"] == pytest.approx(c["margin_a"])


def test_compare_logits_accepts_float32_and_exact_ties():
    la = np.array([[1.0, 1.0, 0.0]], dtype=np.float32)           # hòa: argmax lấy chỉ số nhỏ hơn
    lb = np.array([[1.0, 1.5, 0.0]], dtype=np.float32)
    c = compare_logits(la, lb)
    assert c["top1_a"] == [0] and c["top2_a"] == [1] and c["margin_a"] == [0.0]
    assert c["top1_b"] == [1] and c["flip"] == [True] and c["margin_b"] == [-0.5]
    assert 0.0 < c["tv"][0] < 1.0


def test_compare_logits_rejects_bad_shapes():
    with pytest.raises(ValueError):
        compare_logits(np.zeros((2, 3)), np.zeros((2, 4)))
    with pytest.raises(ValueError):
        compare_logits(np.zeros(3), np.zeros(3))
    with pytest.raises(ValueError):
        compare_logits(np.zeros((2, 1)), np.zeros((2, 1)))
    with pytest.raises(ValueError):
        compare_logits(np.zeros((2, 3)), np.zeros((2, 3)), forced=[0])


# ---------------------------------------------------------------------------------------------
# summarize_comparison, common_prefix
# ---------------------------------------------------------------------------------------------

def test_summarize_comparison_hand_example():
    q1 = {"flip": [False, True, False, True], "tv": [0.0, 0.4, 0.1, 0.2],
          "margin_a": [2.0, 0.1, 1.0, 0.3], "margin_b": [2.0, -0.2, 0.5, -0.1]}
    q2 = {"flip": [False, False], "tv": [0.0, 0.1], "margin_a": [3.0, 4.0], "margin_b": [3.5, 4.0]}
    s = summarize_comparison([q1, q2])
    assert s["n"] == 6 and s["flips"] == 2 and s["flip_rate"] == pytest.approx(1 / 3)
    assert s["first_flip"] == [1, None]
    assert s["tv_max"] == 0.4 and s["tv_median"] == pytest.approx(0.1)
    # |margin_b − margin_a| = 0, 0.3, 0.5, 0.4, 0.5, 0
    assert s["shift_max"] == pytest.approx(0.5) and s["shift_median"] == pytest.approx(0.35)
    assert s["margin_median"] == pytest.approx(1.5)
    assert s["flip_margin_max"] == pytest.approx(0.3)


def test_summarize_comparison_rejects_empty_or_ragged_input():
    with pytest.raises(ValueError):
        summarize_comparison([])
    with pytest.raises(ValueError):
        summarize_comparison([{"flip": [], "tv": [], "margin_a": [], "margin_b": []}])
    with pytest.raises(ValueError):
        summarize_comparison([{"flip": [True], "tv": [0.1, 0.2], "margin_a": [1.0], "margin_b": [1.0]}])


def test_common_prefix():
    assert common_prefix([1, 2, 3], [1, 2, 3]) == 3
    assert common_prefix([1, 2, 3], [1, 9, 3]) == 1
    assert common_prefix([], [1]) == 0
    assert common_prefix([5, 6], [5, 6, 7]) == 2
