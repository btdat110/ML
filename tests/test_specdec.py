"""Kiểm thử speculative decoding (A4).

Phần 1–4 dùng mô hình giả nên chạy được trên máy không có GPU, và phân phối đích tính được
chính xác để so với phân phối thực nghiệm của thuật toán.
Phần 5 dùng mô hình Qwen3.5 tí hon với trọng số ngẫu nhiên (không tải gì từ mạng) để kiểm tra
lớp bọc Hugging Face: cache, snapshot/restore, và đối chiếu với model.generate của thư viện.
Phần 5 luôn chạy trên CPU bằng bản tham chiếu PyTorch của lớp Gated DeltaNet, kể cả khi máy có
cài flash-linear-attention (xem fixture qwen35_reference_kernels).

Chạy:  python -m pytest tests/test_specdec.py -q
"""

import importlib
import inspect
import itertools
import math
from fractions import Fraction

import pytest
import torch

from src.specdec import core
from src.specdec.core import (
    FunctionLM, acceptance_prob, best_gamma, expected_tokens_per_round, residual,
    speculative_generate, theoretical_speedup, to_probs, verify,
)


# --------------------------------------------------------------------------------------
# Mô hình giả
# --------------------------------------------------------------------------------------

def make_fn(vocab: int, seed: int, scale: float = 1.0, rows: int = 97):
    """Hàm logits giả phụ thuộc TOÀN BỘ lịch sử (qua một mã băm cuộn). Nhờ vậy nếu vòng lặp
    sinh để trạng thái mô hình lệch khỏi ngữ cảnh dù chỉ một token, phân phối sẽ sai ngay."""
    g = torch.Generator().manual_seed(seed)
    table = torch.randn(rows, vocab, generator=g, dtype=torch.float64) * scale

    def fn(ids):
        h = 0
        for t in ids:
            h = (h * 31 + t + 1) % 1_000_003
        return table[h % rows]

    return fn


def const_fn(probs):
    """Mô hình giả không phụ thuộc ngữ cảnh: token nào cũng theo cùng một phân phối."""
    logits = torch.tensor(probs, dtype=torch.float64).log()
    return lambda ids: logits


def greedy_reference(fn, prompt, n):
    """Giải mã tham lam viết trực tiếp, không qua speculative_generate."""
    ids = list(prompt)
    for _ in range(n):
        ids.append(int(fn(tuple(ids)).argmax()))
    return ids[len(prompt):]


def joint_probs(fn, prompt, vocab, n, temperature=1.0):
    """Xác suất chính xác của mọi dãy n token theo mô hình fn (tích các xác suất có điều kiện)."""
    out = {}
    for seq in itertools.product(range(vocab), repeat=n):
        ids, p = list(prompt), 1.0
        for tok in seq:
            p *= float(to_probs(fn(tuple(ids)), temperature)[tok])
            ids.append(tok)
        out[seq] = p
    return out


def chi2_stat(counts: dict, probs: dict, n: int, min_expected: float = 5.0):
    """Thống kê khi-bình phương và số bậc tự do; các ô có kỳ vọng nhỏ được gộp làm một."""
    stat, cells, small_o, small_e = 0.0, 0, 0.0, 0.0
    for key, p in probs.items():
        o, e = counts.get(key, 0), n * p
        if e < min_expected:
            small_o, small_e = small_o + o, small_e + e
        else:
            stat, cells = stat + (o - e) ** 2 / e, cells + 1
    if small_e > 0:
        stat, cells = stat + (small_o - small_e) ** 2 / small_e, cells + 1
    return stat, cells - 1


def chi2_limit(df: int, n_sigma: float = 4.0) -> float:
    """Ngưỡng bác bỏ: kỳ vọng + n_sigma độ lệch chuẩn của phân phối khi-bình phương (df bậc)."""
    return df + n_sigma * math.sqrt(2 * df)


def sample_sequences(target_fn, draft_fn, prompt, n_tokens, gamma, n_samples, temperature=1.0):
    counts = {}
    target, draft = FunctionLM(target_fn), FunctionLM(draft_fn)
    for seed in range(n_samples):
        toks, _ = speculative_generate(target, draft, prompt, n_tokens, gamma=gamma,
                                       temperature=temperature, seed=seed)
        counts[tuple(toks)] = counts.get(tuple(toks), 0) + 1
    return counts


# --------------------------------------------------------------------------------------
# 1. Phần toán
# --------------------------------------------------------------------------------------

def test_to_probs_softmax_and_temperature():
    logits = torch.tensor([1.0, 2.0, 4.0])
    assert torch.allclose(to_probs(logits, 1.0), torch.softmax(logits.double(), -1))
    assert torch.allclose(to_probs(logits, 2.0), torch.softmax(logits.double() / 2, -1))
    assert to_probs(logits, 1.0).dtype == torch.float64


def test_to_probs_zero_temperature_is_one_hot():
    logits = torch.tensor([[1.0, 5.0, 2.0], [3.0, 0.0, -1.0]])
    assert to_probs(logits, 0.0).tolist() == [[0.0, 1.0, 0.0], [1.0, 0.0, 0.0]]
    with pytest.raises(ValueError):
        to_probs(logits, -1.0)


def test_hand_example():
    """Ví dụ tính tay: p = (0.5, 0.3, 0.2), q = (0.2, 0.5, 0.3)."""
    p = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float64)
    q = torch.tensor([0.2, 0.5, 0.3], dtype=torch.float64)
    assert float(acceptance_prob(p, q)) == pytest.approx(0.7)            # 0.2 + 0.3 + 0.2
    assert residual(p, q).tolist() == pytest.approx([1.0, 0.0, 0.0])     # chỉ token 0 có p > q
    accept = torch.minimum(torch.ones(3, dtype=torch.float64), p / q)
    assert accept.tolist() == pytest.approx([1.0, 0.6, 2 / 3])


@pytest.mark.parametrize("seed", range(5))
def test_one_step_identity(seed):
    """Đẳng thức cốt lõi của chứng minh:  q(x) min(1, p(x)/q(x)) + (1 - beta) r(x) = p(x)."""
    g = torch.Generator().manual_seed(seed)
    p = torch.softmax(torch.randn(7, generator=g, dtype=torch.float64) * 2, -1)
    q = torch.softmax(torch.randn(7, generator=g, dtype=torch.float64) * 2, -1)
    beta = acceptance_prob(p, q)
    out = torch.minimum(p, q) + (1 - beta) * residual(p, q)
    assert torch.allclose(out, p, atol=1e-12)


def test_residual_when_equal_and_disjoint():
    p = torch.tensor([0.25, 0.75], dtype=torch.float64)
    assert residual(p, p).tolist() == [0.25, 0.75]                       # p = q: trả về p
    q = torch.tensor([1.0, 0.0], dtype=torch.float64)
    p2 = torch.tensor([0.0, 1.0], dtype=torch.float64)
    assert float(acceptance_prob(p2, q)) == 0.0                          # giá rời nhau: luôn từ chối
    assert residual(p2, q).tolist() == [0.0, 1.0]


def _sparse_dist(g: torch.Generator, vocab: int, n_zero: int) -> torch.Tensor:
    """Phân phối ngẫu nhiên trên `vocab` token, trong đó `n_zero` token có xác suất đúng bằng 0."""
    w = torch.rand(vocab, generator=g, dtype=torch.float64) + 0.05
    w[torch.randperm(vocab, generator=g)[:n_zero]] = 0.0
    return w / w.sum()


@pytest.mark.parametrize("seed", range(5))
def test_b2_acceptance_equals_one_minus_tv(seed):
    """B2 (a): xác suất chấp nhận = 1 - d_TV(p, q), với d_TV tính theo cả hai định nghĩa."""
    g = torch.Generator().manual_seed(100 + seed)
    p, q = _sparse_dist(g, 6, 2), _sparse_dist(g, 6, 2)
    beta = float(acceptance_prob(p, q))
    tv_l1 = 0.5 * float((p - q).abs().sum())                        # nửa tổng |p - q|
    tv_sup = max(abs(float(p[list(a)].sum() - q[list(a)].sum()))     # max trên mọi tập con A
                 for size in range(7) for a in itertools.combinations(range(6), size))
    assert tv_sup == pytest.approx(tv_l1, abs=1e-12)
    assert beta == pytest.approx(1 - tv_l1, abs=1e-12)
    # Tính thẳng từ thuật toán: tổng q(x) min(1, p(x)/q(x)) trên các token mà nháp có thể đề xuất
    s = q > 0
    direct = float((q[s] * torch.clamp(p[s] / q[s], max=1.0)).sum())
    assert direct == pytest.approx(beta, abs=1e-12)


@pytest.mark.parametrize("seed", range(5))
def test_b2_output_is_target_when_supports_differ(seed):
    """B2 (b) khi p và q có token xác suất 0: token có q = 0 chỉ đến được qua phân phối dư,
    token có p = 0 không bao giờ được xuất. Phân phối đầu ra vẫn đúng bằng p."""
    g = torch.Generator().manual_seed(200 + seed)
    p, q = _sparse_dist(g, 8, 3), _sparse_dist(g, 8, 3)
    s = q > 0
    accepted = torch.zeros_like(p)
    accepted[s] = q[s] * torch.clamp(p[s] / q[s], max=1.0)          # Pr(X = x, chấp nhận)
    r = residual(p, q)
    out = accepted + (1 - acceptance_prob(p, q)) * r                 # + Pr(từ chối) r(x)
    assert torch.allclose(out, p, atol=1e-12)
    assert torch.all(out[p == 0] == 0)
    assert float(r.sum()) == pytest.approx(1.0)
    assert torch.all(r[p <= q] == 0)                                 # dư chỉ nằm ở nơi p > q


def test_verify_accepts_all_when_identical():
    gen = torch.Generator().manual_seed(0)
    q = torch.softmax(torch.randn(4, 6, generator=gen, dtype=torch.float64), -1)
    p = torch.cat([q, q[:1]])
    xs = [core.sample(q[i], gen) for i in range(4)]
    n, t, beta = verify(p, q, xs, gen)
    assert n == 4 and 0 <= t < 6
    assert torch.allclose(beta, torch.ones(4, dtype=torch.float64))


def test_verify_greedy_mismatch_takes_target_argmax():
    gen = torch.Generator().manual_seed(0)
    q = to_probs(torch.tensor([[0.0, 9.0, 0.0], [9.0, 0.0, 0.0]]), 0.0)
    p = to_probs(torch.tensor([[0.0, 9.0, 0.0], [0.0, 0.0, 9.0], [9.0, 0.0, 0.0]]), 0.0)
    n, t, _ = verify(p, q, [1, 0], gen)      # token nháp thứ hai (0) khác argmax của đích (2)
    assert (n, t) == (1, 2)


def test_verify_without_draft_samples_from_target():
    gen = torch.Generator().manual_seed(0)
    p = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float64)
    assert verify(p, None, [], gen)[:2] == (0, 2)


def test_first_token_distribution_monte_carlo():
    """Lấy mẫu nhiều lần một bước nháp-chấm: token ra phải theo p, không theo q."""
    p = torch.tensor([0.45, 0.05, 0.30, 0.20], dtype=torch.float64)
    q = torch.tensor([0.10, 0.40, 0.25, 0.25], dtype=torch.float64)
    n_samples, counts = 20000, [0, 0, 0, 0]
    gen = torch.Generator().manual_seed(123)
    P = torch.stack([p, p])
    for _ in range(n_samples):
        x = core.sample(q, gen)
        n, t, _ = verify(P, q.unsqueeze(0), [x], gen)
        counts[x if n == 1 else t] += 1
    for k in range(4):
        sigma = math.sqrt(p[k] * (1 - p[k]) / n_samples)
        assert abs(counts[k] / n_samples - float(p[k])) < 4 * sigma
    assert abs(counts[1] / n_samples - float(q[1])) > 0.2                # rõ ràng không phải q


# --------------------------------------------------------------------------------------
# 2. Tính đúng của cả vòng lặp sinh: phân phối đầu ra trùng phân phối đích
# --------------------------------------------------------------------------------------

VOCAB, PROMPT, N_TOK, N_SAMPLES = 3, [1, 0, 2], 3, 3000


@pytest.mark.parametrize("gamma", [1, 2, 4])
def test_output_distribution_equals_target(gamma):
    """Phân phối thực nghiệm của dãy 3 token so với phân phối đích chính xác (khi-bình phương)."""
    target_fn, draft_fn = make_fn(VOCAB, 1), make_fn(VOCAB, 2)
    counts = sample_sequences(target_fn, draft_fn, PROMPT, N_TOK, gamma, N_SAMPLES)

    stat, df = chi2_stat(counts, joint_probs(target_fn, PROMPT, VOCAB, N_TOK), N_SAMPLES)
    assert stat < chi2_limit(df), f"lệch khỏi phân phối đích: chi2={stat:.1f}, df={df}"

    # Phép thử có đủ độ nhạy: cùng dữ liệu đó bị bác bỏ rõ ràng nếu so với phân phối của mô hình nháp
    stat_q, df_q = chi2_stat(counts, joint_probs(draft_fn, PROMPT, VOCAB, N_TOK), N_SAMPLES)
    assert stat_q > 5 * chi2_limit(df_q)


def test_wrong_residual_is_detected(monkeypatch):
    """Đối chứng âm: nếu khi từ chối ta lấy mẫu lại từ p thay vì từ phân phối dư thì đầu ra
    bị lệch, và phép thử ở trên phát hiện được."""
    monkeypatch.setattr(core, "residual", lambda p, q: p)
    target_fn, draft_fn = make_fn(VOCAB, 1), make_fn(VOCAB, 2)
    counts = sample_sequences(target_fn, draft_fn, PROMPT, N_TOK, 2, N_SAMPLES)
    stat, df = chi2_stat(counts, joint_probs(target_fn, PROMPT, VOCAB, N_TOK), N_SAMPLES)
    assert stat > chi2_limit(df)


def test_output_distribution_with_temperature():
    """Nhiệt độ khác 1 và nhiệt độ nháp khác nhiệt độ đích: đầu ra vẫn theo đích."""
    target_fn, draft_fn = make_fn(VOCAB, 3), make_fn(VOCAB, 4)
    counts, target, draft = {}, FunctionLM(target_fn), FunctionLM(draft_fn)
    for seed in range(N_SAMPLES):
        toks, _ = speculative_generate(target, draft, PROMPT, N_TOK, gamma=3, temperature=0.7,
                                       draft_temperature=1.3, seed=seed)
        counts[tuple(toks)] = counts.get(tuple(toks), 0) + 1
    stat, df = chi2_stat(counts, joint_probs(target_fn, PROMPT, VOCAB, N_TOK, 0.7), N_SAMPLES)
    assert stat < chi2_limit(df)


@pytest.mark.parametrize("gamma", [0, 1, 2, 3, 5, 8])
@pytest.mark.parametrize("n_new", [1, 2, 3, 7, 20])
def test_greedy_equals_target_greedy(gamma, n_new):
    """T = 0: đầu ra trùng từng token với giải mã tham lam của mô hình đích, với mọi gamma."""
    for seed in range(4):
        target_fn, draft_fn = make_fn(11, 10 + seed, 2.0), make_fn(11, 50 + seed, 2.0)
        toks, st = speculative_generate(FunctionLM(target_fn), FunctionLM(draft_fn), [3, 1, 4], n_new,
                                        gamma=gamma, temperature=0.0, seed=seed)
        assert toks == greedy_reference(target_fn, [3, 1, 4], n_new)
        assert st.n_new == n_new


def test_gamma_zero_is_plain_sampling():
    """gamma = 0: đúng là lấy mẫu tự hồi quy từ mô hình đích với cùng dãy số ngẫu nhiên."""
    fn = make_fn(9, 7)
    toks, st = speculative_generate(FunctionLM(fn), None, [2, 5], 15, gamma=4, temperature=1.0, seed=42)
    gen, ids = torch.Generator().manual_seed(42), [2, 5]
    for _ in range(15):
        ids.append(core.sample(to_probs(fn(tuple(ids)), 1.0), gen))
    assert toks == ids[2:]
    assert st.target_calls == 15 and st.draft_calls == 0 and st.n_drafted == 0
    assert st.target_prefill_calls == 0 and st.target_commit_calls == 0


def test_baseline_never_prefills_or_commits_on_long_prompt():
    """Giải mã thường với prompt dài: đúng một lượt gọi đích cho mỗi token, như generate của thư viện."""
    fn = make_fn(9, 7)
    prompt = list(range(9)) * 5                              # 45 token, dài hơn max_pending
    toks, st = speculative_generate(FunctionLM(fn), None, prompt, 10, gamma=0, temperature=0.0)
    assert toks == greedy_reference(fn, prompt, 10)
    assert st.target_calls == 10 and st.target_tokens_fed == 45 + 9


def test_long_prompt_is_read_once():
    """Speculative với prompt dài: prompt chỉ được mô hình đích đọc một lần dù vòng đầu bị từ chối."""
    target_fn, draft_fn = make_fn(9, 7, 2.0), make_fn(9, 8, 2.0)
    prompt = list(range(9)) * 5
    sizes = []

    class Recording(FunctionLM):                             # ghi lại số token của từng lượt gọi
        def feed(self, tokens):
            sizes.append(len(tokens))
            return super().feed(tokens)

    toks, st = speculative_generate(Recording(target_fn), FunctionLM(draft_fn), prompt, 12, gamma=3,
                                    temperature=0.0, max_pending=16)
    assert toks == greedy_reference(target_fn, prompt, 12)
    assert st.target_prefill_calls == 1 and sizes[0] == 44   # lượt đầu: prompt trừ token cuối
    assert max(sizes[1:]) <= 16 + 3                          # các lượt sau: tối đa max_pending token chờ + gamma


# --------------------------------------------------------------------------------------
# 3. Số liệu thống kê và việc đếm lượt gọi
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("gamma", [1, 3, 4])
def test_identical_models_accept_everything(gamma):
    fn = make_fn(8, 5)
    n_new = 25
    toks, st = speculative_generate(FunctionLM(fn), FunctionLM(fn), [1], n_new, gamma=gamma, seed=3)
    assert len(toks) == n_new
    assert st.n_accepted == st.n_drafted == st.n_evaluated
    assert st.alpha_hat == 1.0 and st.alpha_beta == pytest.approx(1.0)
    assert st.rounds == math.ceil(n_new / (gamma + 1))
    assert st.target_calls == st.rounds and st.target_commit_calls == 0   # prompt 1 token: không đọc trước


def test_call_counts():
    target, draft = FunctionLM(make_fn(6, 1)), FunctionLM(make_fn(6, 2))
    toks, st = speculative_generate(target, draft, [0, 1, 2], 40, gamma=3, seed=0)
    assert st.n_new == len(toks) == 40
    assert st.draft_calls == st.n_drafted == sum(st.drafted_per_round)   # mỗi token nháp một lượt gọi
    assert st.draft_calls == draft.n_calls and st.target_calls == target.n_calls
    assert st.target_prefill_calls == 1                                  # đọc trước prompt đúng một lần
    assert st.target_calls == st.rounds + st.target_commit_calls + st.target_prefill_calls
    assert st.n_new == sum(a + 1 for a in st.accepted_per_round)         # mỗi vòng: n token nhận + 1
    assert st.n_accepted <= st.n_evaluated <= st.n_drafted
    assert st.target_tokens_fed == target.n_tokens >= 3 + 40 - 1


@pytest.mark.parametrize("max_pending", [0, 1, 4, 10**9])
def test_max_pending_does_not_change_tokens(max_pending):
    """Lượt đồng bộ chỉ là chuyện tính toán: không được làm đổi dãy token sinh ra."""
    target_fn, draft_fn = make_fn(6, 1), make_fn(6, 2)
    ref, _ = speculative_generate(FunctionLM(target_fn), FunctionLM(draft_fn), [0, 1], 30, gamma=4, seed=9)
    toks, st = speculative_generate(FunctionLM(target_fn), FunctionLM(draft_fn), [0, 1], 30, gamma=4, seed=9,
                                    max_pending=max_pending)
    assert toks == ref
    if max_pending == 10**9:
        assert st.target_commit_calls == 0
    if max_pending == 0:
        assert st.target_commit_calls > 0


def test_acceptance_rate_matches_theory_iid():
    """Mô hình không phụ thuộc ngữ cảnh: alpha = sum min(p, q), và số token mỗi vòng theo công thức."""
    p, q, gamma = [0.5, 0.3, 0.2], [0.2, 0.5, 0.3], 3
    beta = 0.7
    toks, st = speculative_generate(FunctionLM(const_fn(p)), FunctionLM(const_fn(q)), [0], 4000,
                                    gamma=gamma, seed=1)
    assert st.alpha_beta == pytest.approx(beta, abs=1e-9)                # ước lượng beta là chính xác
    sigma = math.sqrt(beta * (1 - beta) / st.n_evaluated)
    assert abs(st.alpha_hat - beta) < 4 * sigma
    per_round = st.n_new / st.rounds
    assert per_round == pytest.approx(expected_tokens_per_round(beta, gamma), rel=0.05)
    freq = [toks.count(k) / len(toks) for k in range(3)]                 # và token vẫn theo p
    assert freq == pytest.approx(p, abs=0.03)


def test_eos_stops_generation():
    fn = make_fn(5, 3, 2.0)
    full, _ = speculative_generate(FunctionLM(fn), FunctionLM(make_fn(5, 4, 2.0)), [1, 2], 30, gamma=3,
                                   temperature=0.0)
    eos = full[6]
    first = full.index(eos)
    toks, st = speculative_generate(FunctionLM(fn), FunctionLM(make_fn(5, 4, 2.0)), [1, 2], 30, gamma=3,
                                    temperature=0.0, eos_ids=[eos])
    assert toks == full[: first + 1] and toks[-1] == eos and st.n_new == first + 1


def test_invalid_arguments():
    lm = FunctionLM(make_fn(4, 0))
    with pytest.raises(ValueError):
        speculative_generate(lm, lm, [], 3)
    with pytest.raises(ValueError):
        speculative_generate(lm, lm, [1], 3, gamma=-1)
    assert speculative_generate(lm, lm, [1], 0)[0] == []


# --------------------------------------------------------------------------------------
# 4. Công thức lý thuyết
# --------------------------------------------------------------------------------------

def test_expected_tokens_per_round():
    assert expected_tokens_per_round(0.0, 5) == 1.0          # luôn từ chối: mỗi vòng đúng 1 token
    assert expected_tokens_per_round(1.0, 5) == 6.0          # luôn nhận: gamma + 1 token
    assert expected_tokens_per_round(0.5, 2) == pytest.approx(1 + 0.5 + 0.25)


def _round_outcomes(a: Fraction, gamma: int):
    """Liệt kê mọi dãy nhận/từ chối của gamma token nháp, mỗi token được nhận độc lập với xác suất a.
    Sinh ra các cặp (xác suất của dãy, số token nháp đứng trước lần từ chối đầu tiên)."""
    for pattern in itertools.product((True, False), repeat=gamma):
        prob = Fraction(1)
        for ok in pattern:
            prob *= a if ok else 1 - a
        yield prob, next((i for i, ok in enumerate(pattern) if not ok), gamma)


@pytest.mark.parametrize("gamma", [0, 1, 2, 4, 8])
@pytest.mark.parametrize("a", ["0", "1/5", "1/2", "4/5", "1"])
def test_b3_expected_tokens_by_enumeration(a, gamma):
    """B3: tính đúng bằng số hữu tỉ trên toàn bộ 2^gamma dãy nhận/từ chối, không dùng số ngẫu nhiên."""
    a = Fraction(a)
    outcomes = list(_round_outcomes(a, gamma))
    assert sum(pr for pr, _ in outcomes) == 1
    for j in range(gamma + 1):
        assert sum(pr for pr, n in outcomes if n >= j) == a ** j          # Pr(N >= j) = a^j
    exact = sum(pr * (n + 1) for pr, n in outcomes)                       # mỗi lượt xuất N + 1 token
    assert exact == sum(a ** j for j in range(gamma + 1))                 # = 1 + a + ... + a^gamma
    assert expected_tokens_per_round(float(a), gamma) == pytest.approx(float(exact), rel=1e-12)
    # Ước lượng alpha_hat: E[số được nhận] = a * E[số được xét], số được xét = min(N + 1, gamma)
    accepted = sum(pr * n for pr, n in outcomes)
    evaluated = sum(pr * min(n + 1, gamma) for pr, n in outcomes)
    assert accepted == a * evaluated


def test_b3_bounds_and_monotonicity():
    grid = [0.0, 0.2, 0.5, 0.8, 0.95]
    for gamma in range(0, 9):
        vals = [expected_tokens_per_round(a, gamma) for a in grid]
        assert vals == sorted(vals)                                       # tăng theo a
        for a, v in zip(grid, vals):
            assert v <= min(gamma + 1, 1 / (1 - a)) + 1e-12               # hai cận trên
            assert expected_tokens_per_round(a, gamma + 1) >= v           # tăng theo gamma


def test_b3_iid_formula_underestimates_when_rounds_differ():
    """Nhận xét của B3: nếu xác suất chấp nhận không đổi trong một lượt nhưng khác nhau giữa các lượt
    (ở đây 0,6 hoặc 1,0 với xác suất bằng nhau, trung bình 0,8) thì số token mỗi lượt lớn hơn công
    thức tính với trung bình 0,8. Với gamma = 1 hàm là bậc nhất nên hai bên bằng nhau."""
    for gamma in (1, 2, 4, 8):
        mixed = 0.5 * expected_tokens_per_round(0.6, gamma) + 0.5 * expected_tokens_per_round(1.0, gamma)
        iid = expected_tokens_per_round(0.8, gamma)
        assert mixed == pytest.approx(iid) if gamma == 1 else mixed > iid + 1e-9


def test_b3_speedup_possible_iff_acceptance_exceeds_cost_ratio():
    """Hệ quả của B3: có gamma >= 1 cho hệ số tăng tốc > 1 khi và chỉ khi a > c."""
    for c in (0.05, 0.3, 0.74):
        for a in (0.0, 0.2, 0.5, 0.73, 0.75, 0.9, 0.99):
            helps = any(theoretical_speedup(a, g, c) > 1 for g in range(1, 33))
            assert helps == (a > c)


def test_theoretical_speedup():
    assert theoretical_speedup(0.8, 0, 0.3) == 1.0                       # không nháp: không đổi
    assert theoretical_speedup(0.8, 1, 0.74) == pytest.approx(1.8 / 1.74)
    assert theoretical_speedup(1.0, 4, 0.0) == 5.0
    # Với gamma = 1: có lợi khi và chỉ khi alpha > c
    assert theoretical_speedup(0.75, 1, 0.74) > 1 > theoretical_speedup(0.73, 1, 0.74)


def test_best_gamma():
    assert best_gamma(0.5, 0.74)[0] == 0                     # alpha < c: tốt nhất là không dùng nháp
    g, s = best_gamma(0.9, 0.2)
    assert g >= 2 and s > 1.5
    assert s == max(theoretical_speedup(0.9, k, 0.2) for k in range(17))


# --------------------------------------------------------------------------------------
# 5. Lớp bọc Hugging Face trên mô hình tí hon (trọng số ngẫu nhiên, không tải từ mạng)
# --------------------------------------------------------------------------------------

try:
    import transformers
except ImportError:                                          # thiếu transformers: chỉ bỏ qua Phần 5
    transformers = None

needs_transformers = pytest.mark.skipif(transformers is None, reason="chưa cài transformers")
needs_qwen35 = pytest.mark.skipif(not hasattr(transformers, "Qwen3_5ForCausalLM"),
                                  reason="bản transformers này chưa có Qwen3.5")

# Bốn hàm của lớp Gated DeltaNet mà transformers sẽ thay bằng nhân tối ưu nếu máy có cài
# flash-linear-attention / causal-conv1d.
KERNEL_FUNCS = ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule",
                "causal_conv1d_fn", "causal_conv1d_update")


def reference_only(fn):
    """Lấy bản tham chiếu PyTorch nằm bên trong hàm đã được transformers bọc (functools.wraps giữ
    lại nó ở __wrapped__), và lọc tham số theo chữ ký của bản tham chiếu như chính transformers làm."""
    ref = inspect.unwrap(fn)
    params = tuple(inspect.signature(ref).parameters)

    def call(*args, **kwargs):
        return ref(*args, **{k: v for k, v in kwargs.items() if k in params})

    return call


@pytest.fixture(scope="module", autouse=True)
def qwen35_reference_kernels():
    """Trên Colab có cài flash-linear-attention. Nhân Triton của gói đó chỉ nhận tensor trên GPU,
    còn các mô hình tí hon ở Phần 5 nằm trên CPU, nên nếu để nguyên thì mọi lượt truyền thẳng đều
    báo "Pointer argument cannot be accessed from Triton (cpu tensor?)".
    Trong lúc chạy tệp test này, ép Qwen3.5 dùng bản tham chiếu PyTorch của transformers: chạy được
    trên CPU, cho kết quả tất định, và giống nhau giữa máy có và không có gói tối ưu.
    Đường chạy bằng nhân tối ưu trên GPU được kiểm ở Mục 7 của notebook 03, trên mô hình thật."""
    if not hasattr(transformers, "Qwen3_5ForCausalLM"):
        yield
        return
    module = importlib.import_module("transformers.models.qwen3_5.modeling_qwen3_5")
    patch = pytest.MonkeyPatch()
    for name in KERNEL_FUNCS:
        if hasattr(module, name):
            patch.setattr(module, name, reference_only(getattr(module, name)))
    yield
    patch.undo()


def tiny_qwen35(n_layers: int, seed: int):
    """Qwen3.5 thu nhỏ: cứ 3 lớp Gated DeltaNet thì 1 lớp attention, như mô hình thật."""
    torch.manual_seed(seed)
    cfg = transformers.Qwen3_5TextConfig(
        vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=n_layers,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8, linear_key_head_dim=8,
        linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
        max_position_embeddings=256, pad_token_id=0,
    )
    return transformers.Qwen3_5ForCausalLM(cfg).eval()


def tiny_gpt2(n_layers: int, seed: int):
    """Mô hình chỉ có attention thường: thư viện hỗ trợ assisted decoding nên dùng để đối chiếu."""
    torch.manual_seed(seed)
    cfg = transformers.GPT2Config(vocab_size=50, n_positions=128, n_embd=32, n_layer=n_layers, n_head=4,
                                  bos_token_id=None, eos_token_id=None, pad_token_id=0)
    return transformers.GPT2LMHeadModel(cfg).eval()


@pytest.fixture(scope="module")
def qwen_pair():
    return tiny_qwen35(8, seed=0), tiny_qwen35(4, seed=1)


IDS = [7, 3, 19, 42, 5, 11, 30, 2, 8, 25, 14, 9]


@needs_qwen35
def test_hf_cached_matches_full_forward(qwen_pair):
    from src.specdec.hf import HFCachedLM
    model = qwen_pair[0]
    with torch.inference_mode():
        full = model(input_ids=torch.tensor([IDS])).logits[0]
    lm = HFCachedLM(model)
    chunks = [IDS[:5], IDS[5:6], IDS[6:10], IDS[10:]]        # trộn lượt nhiều token và lượt một token
    got = torch.cat([lm.feed(c) for c in chunks])
    assert torch.allclose(got, full, atol=1e-5)
    assert lm.n_calls == 4 and lm.n_tokens == len(IDS)

    ref = HFCachedLM(model, use_cache=False)                 # bản tham chiếu không cache
    got_ref = torch.cat([ref.feed(c) for c in chunks])
    assert torch.allclose(got_ref, full, atol=1e-5)


@needs_qwen35
def test_hf_snapshot_restore(qwen_pair):
    """Quay lui qua lớp có trạng thái hồi quy: đọc nhánh khác rồi khôi phục vẫn ra đúng logits."""
    from src.specdec.hf import HFCachedLM
    model = qwen_pair[0]
    with torch.inference_mode():
        full = model(input_ids=torch.tensor([IDS])).logits[0]
    lm = HFCachedLM(model)
    lm.feed(IDS[:5])
    snap = lm.snapshot()
    lm.feed([1, 2, 3, 4])                                    # nhánh sẽ bị bỏ
    lm.restore(snap)
    assert torch.allclose(lm.feed(IDS[5:]), full[5:], atol=1e-5)

    empty = HFCachedLM(model)                                # chụp khi chưa đọc gì
    snap0 = empty.snapshot()
    empty.feed([9, 9, 9])
    empty.restore(snap0)
    assert torch.allclose(empty.feed(IDS), full, atol=1e-5)


@needs_qwen35
@pytest.mark.parametrize("gamma", [0, 1, 2, 4, 6])
def test_hf_greedy_matches_library_generate(qwen_pair, gamma):
    """Đối chiếu với thư viện chuẩn: T = 0 phải trùng model.generate(do_sample=False) của mô hình đích."""
    from src.specdec.hf import HFCachedLM
    target, draft = qwen_pair
    prompt, n_new = IDS[:5], 24
    with torch.inference_mode():
        ref = target.generate(torch.tensor([prompt]), max_new_tokens=n_new, do_sample=False)[0, 5:].tolist()
    toks, st = speculative_generate(HFCachedLM(target), HFCachedLM(draft), prompt, n_new, gamma=gamma,
                                    temperature=0.0)
    assert toks == ref
    # Bản có cache và bản không cache phải cho cùng kết quả
    toks_nc, _ = speculative_generate(HFCachedLM(target, use_cache=False), HFCachedLM(draft, use_cache=False),
                                      prompt, n_new, gamma=gamma, temperature=0.0)
    assert toks_nc == ref


@needs_qwen35
def test_hf_sampling_cached_equals_uncached(qwen_pair):
    """Khi lấy mẫu (T = 1), cùng seed thì bản có cache và bản tính lại từ đầu sinh cùng dãy token:
    việc lưu/khôi phục trạng thái không làm đổi phân phối."""
    from src.specdec.hf import HFCachedLM
    target, draft = qwen_pair
    accepted = evaluated = partial = 0
    for seed in range(4):
        # T = 0.25 để phân phối của mô hình khởi tạo ngẫu nhiên đủ nhọn, có cả nhận lẫn từ chối
        kw = dict(gamma=4, temperature=0.25, seed=seed)
        a, st = speculative_generate(HFCachedLM(target), HFCachedLM(draft), IDS[:4], 30, **kw)
        b, _ = speculative_generate(HFCachedLM(target, use_cache=False), HFCachedLM(draft, use_cache=False),
                                    IDS[:4], 30, **kw)
        assert a == b
        accepted, evaluated = accepted + st.n_accepted, evaluated + st.n_evaluated
        partial += sum(0 < n < g for n, g in zip(st.accepted_per_round, st.drafted_per_round))
    assert 0 < accepted < evaluated
    assert partial > 0                                       # có vòng nhận một phần rồi quay lui


@needs_qwen35
def test_hf_model_as_its_own_draft(qwen_pair):
    """Nháp trùng đích: mọi token đều được nhận, số lượt gọi đích giảm đúng (gamma + 1) lần."""
    from src.specdec.hf import HFCachedLM
    target = qwen_pair[0]
    toks, st = speculative_generate(HFCachedLM(target), HFCachedLM(target), IDS[:5], 24, gamma=3, seed=5)
    assert len(toks) == 24 and st.n_accepted == st.n_drafted
    assert st.target_calls == math.ceil(24 / 4) + 1          # cộng một lượt đọc trước prompt


@pytest.mark.skipif(not hasattr(transformers, "Qwen3_5ForConditionalGeneration"),
                    reason="bản transformers này chưa có Qwen3.5")
def test_hf_multimodal_model_class_text_only():
    """Trên Colab mô hình được tải bằng lớp đa phương thức (có tháp thị giác). Kiểm tra lớp bọc
    cũng đúng với lớp đó khi chỉ đưa văn bản."""
    from src.specdec.hf import HFCachedLM

    def tiny(n_layers, seed):
        torch.manual_seed(seed)
        text = dict(vocab_size=60, hidden_size=32, intermediate_size=64, num_hidden_layers=n_layers,
                    num_attention_heads=4, num_key_value_heads=2, head_dim=8, linear_key_head_dim=8,
                    linear_value_head_dim=8, linear_num_key_heads=2, linear_num_value_heads=4,
                    max_position_embeddings=256, pad_token_id=0)
        vision = dict(depth=1, hidden_size=16, intermediate_size=32, num_heads=2, out_hidden_size=32,
                      patch_size=4, num_position_embeddings=16)
        cfg = transformers.Qwen3_5Config(text_config=text, vision_config=vision)
        return transformers.Qwen3_5ForConditionalGeneration(cfg).eval()

    target, draft = tiny(8, 0), tiny(4, 1)
    with torch.inference_mode():
        full = target(input_ids=torch.tensor([IDS])).logits[0]
        ref = target.generate(torch.tensor([IDS[:5]]), max_new_tokens=20, do_sample=False)[0, 5:].tolist()
    lm = HFCachedLM(target)
    lm.feed(IDS[:5])
    snap = lm.snapshot()
    lm.feed([4, 4, 4])
    lm.restore(snap)
    assert torch.allclose(lm.feed(IDS[5:]), full[5:], atol=1e-5)
    toks, _ = speculative_generate(HFCachedLM(target), HFCachedLM(draft), IDS[:5], 20, gamma=3, temperature=0.0)
    assert toks == ref


@needs_qwen35
def test_library_assisted_decoding_rejects_qwen35(qwen_pair):
    """Ghi nhận lý do phải tự cài: thư viện không chạy assisted decoding với mô hình có trạng thái
    hồi quy. Nếu bản thư viện sau này hỗ trợ thì kết quả của nó phải trùng giải mã tham lam."""
    target, draft = qwen_pair
    x = torch.tensor([IDS[:5]])
    with torch.inference_mode():
        ref = target.generate(x, max_new_tokens=12, do_sample=False)
        try:
            out = target.generate(x, max_new_tokens=12, do_sample=False, assistant_model=draft)
        except Exception:
            return
    assert out.tolist() == ref.tolist()


@needs_transformers
def test_hf_matches_library_assisted_decoding_on_attention_model():
    """Trên mô hình chỉ có attention, ba cách phải trùng nhau ở T = 0: speculative tự cài,
    assisted decoding của thư viện, và giải mã tham lam của thư viện."""
    from src.specdec.hf import HFCachedLM
    target, draft = tiny_gpt2(4, seed=0), tiny_gpt2(2, seed=1)
    prompt, n_new = IDS[:5], 24
    x = torch.tensor([prompt])
    with torch.inference_mode():
        greedy = target.generate(x, max_new_tokens=n_new, do_sample=False)[0, 5:].tolist()
        assisted = target.generate(x, max_new_tokens=n_new, do_sample=False, assistant_model=draft)[0, 5:].tolist()
    assert assisted == greedy
    for gamma in (1, 3, 5):
        toks, _ = speculative_generate(HFCachedLM(target), HFCachedLM(draft), prompt, n_new, gamma=gamma,
                                       temperature=0.0)
        assert toks == greedy
