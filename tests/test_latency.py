"""Kiểm thử mô-đun đo độ trễ (D4): dùng đồng hồ giả và phiên mô hình giả, không cần GPU.

Đồng hồ giả chỉ chạy khi phiên giả "tính toán", nên mọi con số thời gian kiểm được chính xác.

Chạy:  python -m pytest tests/test_latency.py -q
"""

import math

import numpy as np
import pytest

from src.eval.latency import (generation_pass_stats, greedy_decode_timed, ratio_with_se, relative_change,
                              summarize, time_calls)

V = 11            # cỡ từ vựng của mô hình giả
BASE = 0.010      # giây cố định của một lượt gọi
PER_TOKEN = 0.002 # giây cho mỗi token đưa vào


class FakeClock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


class FakeLM:
    """Phiên mô hình giả. Token tham lam kế tiếp = (tổng mọi token đã đọc) mod V; phương án đứng nhì
    là token liền sau. Một lượt feed tốn BASE + PER_TOKEN·(số token) giây theo đồng hồ giả.

    asynchronous=True mô phỏng GPU: feed trả về ngay, thời gian tính chỉ "trôi" khi gọi sync().
    """

    def __init__(self, clock, asynchronous=False):
        self.clock = clock
        self.asynchronous = asynchronous
        self.pending = 0.0
        self.n_sync = 0
        self.reset()

    def reset(self):
        self.ctx, self.fed, self.outputs = [], [], []

    def feed(self, tokens):
        assert len(tokens) > 0
        self.fed.append(list(tokens))
        cost = BASE + PER_TOKEN * len(tokens)
        if self.asynchronous:
            self.pending += cost
        else:
            self.clock.advance(cost)
        rows = []
        for t in tokens:
            self.ctx.append(int(t))
            row = np.zeros(V)
            best = sum(self.ctx) % V
            row[best], row[(best + 1) % V] = 5.0, 4.0
            rows.append(row)
        out = np.array(rows)
        self.outputs.append(out)
        return out

    def sync(self):
        self.n_sync += 1
        self.clock.advance(self.pending)
        self.pending = 0.0


def reference_tokens(prompt, n_new, banned=()):
    """Sinh tham lam tính trực tiếp từ quy tắc của mô hình giả (tối đa một token bị cấm)."""
    ctx, out = list(prompt), []
    for _ in range(n_new):
        best = sum(ctx) % V
        if best in banned:
            best = (best + 1) % V
        out.append(best)
        ctx.append(best)
    return out


PROMPT = [3, 1, 4, 1, 5, 9, 2, 6]


# --------------------------------------------------------------------------------------
# greedy_decode_timed
# --------------------------------------------------------------------------------------

def test_decode_tokens_match_direct_greedy_and_call_pattern():
    clock = FakeClock()
    lm = FakeLM(clock)
    r = greedy_decode_timed(lm, PROMPT, 7, clock=clock)
    assert r["tokens"] == reference_tokens(PROMPT, 7)
    assert lm.fed[0] == PROMPT                               # lượt đầu đọc cả prompt
    assert all(len(f) == 1 for f in lm.fed[1:])              # các lượt sau mỗi lượt một token
    assert len(lm.fed) == 7                                  # token cuối cùng được chọn nhưng không đưa vào
    assert r["n_prompt"] == len(PROMPT)
    assert r["n_ctx_end"] == len(PROMPT) + 6 == len(lm.ctx)


def test_decode_separates_prefill_from_steps():
    clock = FakeClock()
    r = greedy_decode_timed(FakeLM(clock), PROMPT, 5, clock=clock)
    assert r["prefill_s"] == pytest.approx(BASE + PER_TOKEN * len(PROMPT))
    assert len(r["step_s"]) == 4
    assert r["step_s"] == pytest.approx([BASE + PER_TOKEN] * 4)


def test_decode_single_token_has_no_steps():
    clock = FakeClock()
    lm = FakeLM(clock)
    r = greedy_decode_timed(lm, PROMPT, 1, clock=clock)
    assert r["tokens"] == reference_tokens(PROMPT, 1) and r["step_s"] == [] and len(lm.fed) == 1
    assert r["n_ctx_end"] == len(PROMPT)


def test_decode_resets_session_first():
    clock = FakeClock()
    lm = FakeLM(clock)
    lm.feed([7, 7, 7])                                       # rác còn lại từ lần dùng trước
    r = greedy_decode_timed(lm, PROMPT, 4, clock=clock)
    assert r["tokens"] == reference_tokens(PROMPT, 4)


def test_banned_tokens_are_never_chosen_and_logits_are_left_intact():
    clock = FakeClock()
    plain = reference_tokens(PROMPT, 12)
    banned = plain[0]
    lm = FakeLM(clock)
    r = greedy_decode_timed(lm, PROMPT, 12, banned_ids=[banned], clock=clock)
    assert banned not in r["tokens"]
    assert r["tokens"] == reference_tokens(PROMPT, 12, banned=(banned,))
    assert r["tokens"] != plain
    for out in lm.outputs:                                   # hàm đo không được sửa logits của phiên
        assert np.isfinite(out).all() and out.max() == 5.0


def test_banned_tokens_work_with_tensor_like_logits():
    class Row:
        """Giống tensor ở chỗ có clone(); ghi lại xem bản gốc có bị sửa không."""

        def __init__(self, values):
            self.values = np.array(values, dtype=float)
            self.touched = False

        def clone(self):
            return Row(self.values)

        def __setitem__(self, key, value):
            self.touched = True
            self.values[key] = value

        def argmax(self):
            return self.values.argmax()

    class LM:
        def __init__(self):
            self.rows = []

        def reset(self):
            pass

        def feed(self, tokens):
            row = Row([0.0, 9.0, 3.0, 1.0])
            self.rows.append(row)
            return [row]

    lm = LM()
    r = greedy_decode_timed(lm, [1, 2], 3, banned_ids=[1], clock=FakeClock())
    assert r["tokens"] == [2, 2, 2]
    assert not any(row.touched for row in lm.rows)


def test_probe_runs_outside_the_timed_regions():
    clock = FakeClock()
    lm = FakeLM(clock)
    seen = []

    def probe(session):
        clock.advance(1000.0)                                # việc đo cache rất chậm
        seen.append(len(session.ctx))
        return len(session.ctx)

    r = greedy_decode_timed(lm, PROMPT, 6, clock=clock, probe=probe)
    assert seen == [len(PROMPT), len(PROMPT) + 5]
    assert (r["probe_prefill"], r["probe_end"]) == (len(PROMPT), len(PROMPT) + 5)
    assert r["prefill_s"] == pytest.approx(BASE + PER_TOKEN * len(PROMPT))
    assert r["step_s"] == pytest.approx([BASE + PER_TOKEN] * 5)


def test_sync_makes_asynchronous_work_show_up_in_the_right_region():
    clock = FakeClock()
    lm = FakeLM(clock, asynchronous=True)
    lm.pending = 5.0                                         # việc GPU còn dở từ trước khi đo
    r = greedy_decode_timed(lm, PROMPT, 5, clock=clock, sync=lm.sync)
    assert r["prefill_s"] == pytest.approx(BASE + PER_TOKEN * len(PROMPT))     # không gánh 5 giây cũ
    assert r["step_s"] == pytest.approx([BASE + PER_TOKEN] * 4)
    assert lm.n_sync == 2 * 5                                # trước và sau mỗi đoạn bấm giờ


def test_without_sync_asynchronous_work_is_not_measured():
    # Lý do phải truyền sync: không có nó, đồng hồ dừng trước khi GPU tính xong.
    clock = FakeClock()
    lm = FakeLM(clock, asynchronous=True)
    r = greedy_decode_timed(lm, PROMPT, 5, clock=clock)
    assert r["prefill_s"] == 0.0 and r["step_s"] == [0.0] * 4


@pytest.mark.parametrize("prompt, n_new", [([], 3), (PROMPT, 0), (PROMPT, -1)])
def test_decode_rejects_bad_arguments(prompt, n_new):
    with pytest.raises(ValueError):
        greedy_decode_timed(FakeLM(FakeClock()), prompt, n_new)


# --------------------------------------------------------------------------------------
# time_calls, summarize, generation_pass_stats, ratio_with_se, relative_change
# --------------------------------------------------------------------------------------

def test_time_calls_measures_each_call_and_keeps_outputs():
    clock = FakeClock()
    n_sync = []

    def fn(x):
        clock.advance(x)
        return x * 10

    seconds, outputs = time_calls(fn, [0.5, 0.25, 2.0], clock=clock, sync=lambda: n_sync.append(1))
    assert seconds == pytest.approx([0.5, 0.25, 2.0])
    assert outputs == [5.0, 2.5, 20.0]
    assert len(n_sync) == 6


def test_time_calls_on_empty_input():
    assert time_calls(lambda x: x, [], clock=FakeClock()) == ([], [])


def test_summarize_uses_sample_standard_deviation():
    values = [50.0, 52.0, 49.0, 51.0, 53.0]
    s = summarize(values)
    assert s["n"] == 5
    assert s["mean"] == pytest.approx(51.0)
    assert s["std"] == pytest.approx(np.std(values, ddof=1)) == pytest.approx(math.sqrt(2.5))
    assert (s["median"], s["min"], s["max"]) == (51.0, 49.0, 53.0)


def test_summarize_single_value_and_empty():
    assert summarize([3.0])["std"] is None
    with pytest.raises(ValueError):
        summarize([])


def test_generation_pass_stats_weights_every_token_equally():
    results = [
        {"tokens": [1, 2, 3], "prefill_s": 0.2, "step_s": [0.01, 0.03]},
        {"tokens": [4, 5], "prefill_s": 0.4, "step_s": [0.02]},
    ]
    s = generation_pass_stats(results)
    assert (s["n_prompts"], s["n_tokens"], s["n_steps"]) == (2, 5, 3)
    assert s["ttft_ms"] == pytest.approx(300.0)
    assert s["decode_ms_per_token"] == pytest.approx(20.0)        # 60 ms / 3 bước, không phải (20 + 20) / 2
    assert s["tokens_per_s"] == pytest.approx(50.0)
    assert s["total_ms_per_token"] == pytest.approx(1000 * 0.66 / 5)


def test_generation_pass_stats_without_decode_steps():
    s = generation_pass_stats([{"tokens": [1], "prefill_s": 0.2, "step_s": []}])
    assert s["decode_ms_per_token"] is None and s["tokens_per_s"] is None
    assert s["ttft_ms"] == pytest.approx(200.0) == pytest.approx(s["total_ms_per_token"])
    with pytest.raises(ValueError):
        generation_pass_stats([])


def test_generation_pass_stats_on_a_real_decode():
    clock = FakeClock()
    lm = FakeLM(clock)
    results = [greedy_decode_timed(lm, PROMPT[:k], 9, clock=clock) for k in (3, 8)]
    s = generation_pass_stats(results)
    assert s["decode_ms_per_token"] == pytest.approx(1000 * (BASE + PER_TOKEN))
    assert s["ttft_ms"] == pytest.approx(1000 * (BASE + PER_TOKEN * 5.5))     # prompt dài hơn thì TTFT lớn hơn
    assert results[1]["prefill_s"] > results[0]["prefill_s"]


def test_ratio_with_se_matches_delta_method():
    r = ratio_with_se(230.0, 4.0, 5, 68.0, 1.5, 5)
    assert r["ratio"] == pytest.approx(230.0 / 68.0)
    expected = (230.0 / 68.0) * math.sqrt(4.0 ** 2 / (5 * 230.0 ** 2) + 1.5 ** 2 / (5 * 68.0 ** 2))
    assert r["se"] == pytest.approx(expected)
    # Đổi đơn vị cả hai vế (ms -> giây) không làm đổi tỉ số hay sai số của nó
    r2 = ratio_with_se(0.230, 0.004, 5, 0.068, 0.0015, 5)
    assert r2["ratio"] == pytest.approx(r["ratio"]) and r2["se"] == pytest.approx(r["se"])


def test_ratio_with_se_edge_cases():
    assert ratio_with_se(10.0, 0.0, 5, 10.0, 0.0, 5) == {"ratio": 1.0, "se": 0.0}
    assert ratio_with_se(10.0, None, 1, 5.0, 1.0, 5) == {"ratio": 2.0, "se": None}
    with pytest.raises(ValueError):
        ratio_with_se(1.0, 0.1, 5, 0.0, 0.1, 5)


def test_relative_change():
    assert relative_change(200.0, 210.0) == pytest.approx(0.05)
    assert relative_change(200.0, 190.0) == pytest.approx(-0.05)
    with pytest.raises(ValueError):
        relative_change(0.0, 1.0)
