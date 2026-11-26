"""A4 – Speculative decoding (giải mã suy đoán), tự cài bằng PyTorch.

Ý tưởng (Leviathan và cộng sự 2023; Chen và cộng sự 2023):
  - Mô hình NHÁP q (nhỏ, nhanh) sinh trước gamma token, mỗi token một lượt gọi.
  - Mô hình ĐÍCH p (lớn, chậm) chấm cả gamma token đó trong MỘT lượt gọi.
  - Token nháp x được CHẤP NHẬN với xác suất min(1, p(x)/q(x)).
  - Gặp token đầu tiên bị từ chối thì bỏ nó và mọi token phía sau, rồi lấy mẫu lại vị trí đó
    từ PHÂN PHỐI DƯ  r(x) = max(0, p(x) - q(x)) / sum_y max(0, p(y) - q(y)).
  - Nếu cả gamma token đều được nhận thì lấy thêm một token từ p ở vị trí kế tiếp (miễn phí,
    vì lượt gọi đích đã tính sẵn phân phối đó).
Kết quả: dãy token sinh ra có ĐÚNG phân phối của mô hình đích (chứng minh ở phần B), nhưng số
lượt gọi mô hình đích ít hơn số token.

Tệp này không phụ thuộc transformers. Mô hình được truy cập qua một "phiên" (session) có 4 hàm:
    reset()            xóa trạng thái
    feed(tokens)       đọc thêm các token, trả logits [len(tokens), V]; hàng j là phân phối của
                       token đứng NGAY SAU token thứ j vừa đọc
    snapshot()         chụp lại trạng thái hiện tại
    restore(snap)      quay về trạng thái đã chụp
cùng hàm sync() (chờ GPU tính xong, để bấm giờ đúng) và bộ đếm n_calls, n_tokens.
Dùng snapshot/restore thay cho "cắt bớt KV cache" vì Qwen3.5 có các lớp Gated DeltaNet giữ
trạng thái hồi quy: trạng thái đó là bản tóm tắt của mọi token đã đọc, không cắt ngược được.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch


# --------------------------------------------------------------------------------------
# Phần toán: phân phối, xác suất chấp nhận, phân phối dư
# --------------------------------------------------------------------------------------

def to_probs(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Đổi logits thành xác suất (float64) theo nhiệt độ T.

    T > 0: softmax(logits / T).  T = 0: giải mã tham lam, viết thành phân phối one-hot tại argmax,
    nhờ vậy cùng một công thức chấp nhận/từ chối dùng được cho cả lấy mẫu lẫn tham lam.
    """
    if temperature < 0:
        raise ValueError("Nhiệt độ phải >= 0")
    logits = logits.to(torch.float64)
    if temperature == 0:
        probs = torch.zeros_like(logits)
        probs.scatter_(-1, logits.argmax(dim=-1, keepdim=True), 1.0)
        return probs
    return torch.softmax(logits / temperature, dim=-1)


def acceptance_prob(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Xác suất một token nháp được nhận:  beta = sum_x min(p(x), q(x)) = 1 - TV(p, q)."""
    return torch.minimum(p, q).sum(dim=-1)


def residual(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Phân phối dư  max(0, p - q)  đã chuẩn hóa. Khi p = q (không bao giờ bị từ chối) trả về p."""
    r = (p - q).clamp_min(0.0)
    s = r.sum(dim=-1, keepdim=True)
    return torch.where(s > 0, r / torch.where(s > 0, s, torch.ones_like(s)), p)


def sample(probs: torch.Tensor, gen: torch.Generator) -> int:
    """Lấy một mẫu từ phân phối rời rạc (không cần chuẩn hóa sẵn)."""
    return int(torch.multinomial(probs, 1, generator=gen).item())


def verify(P: torch.Tensor, Q: torch.Tensor, xs: list, gen: torch.Generator) -> tuple:
    """Bước chấm của mô hình đích.

    P: [g+1, V]  phân phối đích tại g vị trí nháp và 1 vị trí kế tiếp.
    Q: [g, V]    phân phối nháp ĐÃ DÙNG để sinh xs (phải đúng là phân phối đã lấy mẫu).
    xs: g token nháp.
    Trả về (n, t, beta): n token nháp đầu được nhận; t là token bổ sung (từ phân phối dư nếu
    n < g, từ P[g] nếu n = g); beta[i] là xác suất chấp nhận lý thuyết tại vị trí i.
    """
    g = len(xs)
    if g == 0:
        return 0, sample(P[0], gen), P.new_zeros(0)

    idx = torch.tensor(xs, device=P.device).unsqueeze(-1)
    p_x = P[:g].gather(-1, idx).squeeze(-1)
    q_x = Q.gather(-1, idx).squeeze(-1)          # > 0 vì xs được lấy mẫu từ Q
    u = torch.rand(g, generator=gen, device=P.device, dtype=torch.float64)
    accepted = u < p_x / q_x                      # u thuộc [0, 1): tỉ số >= 1 thì chắc chắn nhận
    beta = acceptance_prob(P[:g], Q)

    rejected = (~accepted).nonzero()
    n = g if rejected.numel() == 0 else int(rejected[0].item())
    if n == g:
        t = sample(P[g], gen)                     # mọi token nháp đều được nhận: thêm một token từ p
    else:
        t = sample(residual(P[n], Q[n]), gen)     # sửa vị trí bị từ chối bằng phân phối dư
    return n, t, beta


# --------------------------------------------------------------------------------------
# Công thức lý thuyết (dùng để so với số đo)
# --------------------------------------------------------------------------------------

def expected_tokens_per_round(alpha: float, gamma: int) -> float:
    """Số token kỳ vọng mỗi vòng khi các lần chấp nhận độc lập cùng xác suất alpha:
    (1 - alpha^(gamma+1)) / (1 - alpha)."""
    if alpha >= 1.0:
        return float(gamma + 1)
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def theoretical_speedup(alpha: float, gamma: int, c: float) -> float:
    """Hệ số tăng tốc kỳ vọng so với giải mã thường; c = (thời gian một lượt nháp)/(một lượt đích).
    Mỗi vòng tốn gamma lượt nháp và 1 lượt đích, tức (gamma*c + 1) đơn vị thời gian."""
    return expected_tokens_per_round(alpha, gamma) / (gamma * c + 1.0)


def best_gamma(alpha: float, c: float, max_gamma: int = 16) -> tuple:
    """gamma (từ 0 tới max_gamma) cho hệ số tăng tốc lý thuyết lớn nhất; gamma = 0 là không dùng nháp."""
    best = max(range(max_gamma + 1), key=lambda g: theoretical_speedup(alpha, g, c))
    return best, theoretical_speedup(alpha, best, c)


# --------------------------------------------------------------------------------------
# Mô hình giả cho kiểm thử
# --------------------------------------------------------------------------------------

class FunctionLM:
    """Mô hình ngôn ngữ giả, không có cache: logits_fn(ids) trả logits [V] của token kế tiếp
    khi đã đọc dãy ids. Dùng cho kiểm thử vì phân phối đích tính được chính xác."""

    def __init__(self, logits_fn):
        self.logits_fn = logits_fn
        self.reset()

    def reset(self) -> None:
        self.ids = []
        self.n_calls = 0
        self.n_tokens = 0

    def feed(self, tokens: list) -> torch.Tensor:
        self.n_calls += 1
        self.n_tokens += len(tokens)
        rows = []
        for tok in tokens:
            self.ids.append(int(tok))
            rows.append(self.logits_fn(tuple(self.ids)))
        return torch.stack(rows)

    def snapshot(self):
        return list(self.ids)

    def restore(self, snap) -> None:
        self.ids = list(snap)

    def sync(self) -> None:
        pass


# --------------------------------------------------------------------------------------
# Vòng lặp sinh
# --------------------------------------------------------------------------------------

@dataclass
class SpecStats:
    """Số liệu của một lần sinh."""
    gamma: int = 0
    n_new: int = 0                 # số token sinh ra
    rounds: int = 0                # số vòng nháp-chấm
    target_calls: int = 0          # tổng số lượt gọi mô hình đích (gồm lượt đọc prompt và lượt đồng bộ)
    target_prefill_calls: int = 0  # trong đó: lượt đọc trước prompt (0 hoặc 1)
    target_commit_calls: int = 0   # trong đó: lượt gọi chỉ để đồng bộ trạng thái
    target_tokens_fed: int = 0     # tổng số token đã đưa vào mô hình đích
    draft_calls: int = 0
    draft_tokens_fed: int = 0
    n_drafted: int = 0             # số token nháp đã sinh
    n_evaluated: int = 0           # số token nháp thật sự được xét (tới token bị từ chối đầu tiên)
    n_accepted: int = 0
    beta_sum: float = 0.0          # tổng xác suất chấp nhận lý thuyết trên các vị trí được xét
    accepted_per_round: list = field(default_factory=list)
    drafted_per_round: list = field(default_factory=list)
    time_draft: float = 0.0        # giây
    time_target: float = 0.0
    time_snapshot: float = 0.0
    time_verify: float = 0.0
    time_total: float = 0.0

    @property
    def alpha_hat(self) -> float:
        """Tỉ lệ chấp nhận thực nghiệm: số token được nhận / số token được xét."""
        return self.n_accepted / self.n_evaluated if self.n_evaluated else float("nan")

    @property
    def alpha_beta(self) -> float:
        """Ước lượng alpha bằng trung bình của beta = sum min(p, q) trên các vị trí được xét.
        Cùng kỳ vọng với alpha_hat nhưng phương sai nhỏ hơn vì không phụ thuộc số ngẫu nhiên u."""
        return self.beta_sum / self.n_evaluated if self.n_evaluated else float("nan")

    @property
    def tokens_per_target_call(self) -> float:
        return self.n_new / self.target_calls if self.target_calls else float("nan")

    @property
    def ms_per_token(self) -> float:
        return 1000.0 * self.time_total / self.n_new if self.n_new else float("nan")

    def as_dict(self) -> dict:
        d = {k: v for k, v in self.__dict__.items() if not isinstance(v, list)}
        d.update(alpha_hat=self.alpha_hat, alpha_beta=self.alpha_beta,
                 tokens_per_target_call=self.tokens_per_target_call, ms_per_token=self.ms_per_token)
        return d


class _Track:
    """Theo dõi một phiên mô hình: trạng thái hiện tại đã đọc `n_seen` token đầu của ngữ cảnh."""

    def __init__(self, lm):
        self.lm = lm
        self.n_seen = 0
        self._snap = None
        self._snap_seen = 0
        lm.reset()

    def feed(self, ids: list) -> torch.Tensor:
        """Cho mô hình đọc nốt phần chưa đọc của dãy ids; trả logits của các token vừa đọc."""
        new = ids[self.n_seen:]
        logits = self.lm.feed(new)
        self.n_seen = len(ids)
        return logits

    def save(self) -> None:
        self._snap = self.lm.snapshot()
        self._snap_seen = self.n_seen

    def rewind(self) -> None:
        self.lm.restore(self._snap)
        self.n_seen = self._snap_seen
        self._snap = None


def _clock(lm) -> float:
    lm.sync()                      # trên GPU phải chờ tính xong mới bấm giờ
    return time.perf_counter()


@torch.inference_mode()
def speculative_generate(
    target,
    draft,
    prompt_ids: list,
    max_new_tokens: int,
    gamma: int = 4,
    temperature: float = 1.0,
    draft_temperature: float | None = None,
    eos_ids=(),
    seed: int = 0,
    max_pending: int = 16,
) -> tuple:
    """Sinh tối đa max_new_tokens token nối sau prompt_ids. Trả về (danh sách token mới, SpecStats).

    gamma = 0 (hoặc draft=None) là giải mã tự hồi quy thông thường bằng chính vòng lặp này:
    dùng làm mốc so sánh thời gian để hai bên chịu cùng một chi phí phụ.

    draft_temperature: nhiệt độ của mô hình nháp (mặc định bằng temperature). Tính đúng không
    phụ thuộc nhiệt độ này; nó chỉ ảnh hưởng tới tỉ lệ chấp nhận.

    max_pending: sau một lần từ chối, mô hình đích quay về trạng thái trước lượt chấm, các token
    đã nhận sẽ được đọc lại gộp vào lượt chấm kế tiếp (không tốn thêm lượt gọi). Nếu số token chờ
    đọc lại vượt max_pending thì tốn một lượt gọi riêng để đồng bộ (đếm trong target_commit_calls).
    """
    if draft is None:
        gamma = 0
    if gamma < 0 or max_new_tokens < 0:
        raise ValueError("gamma và max_new_tokens phải >= 0")
    if len(prompt_ids) == 0:
        raise ValueError("prompt_ids rỗng")
    t_q = temperature if draft_temperature is None else draft_temperature
    eos = set(int(e) for e in eos_ids)

    st = SpecStats(gamma=gamma)
    ctx = [int(t) for t in prompt_ids]
    n_prompt = len(ctx)
    T = _Track(target)
    D = _Track(draft) if gamma > 0 else None
    gen = None
    t_start = _clock(target)

    # Đọc trước prompt (trừ token cuối) bằng một lượt gọi riêng, để bản chụp trạng thái ở vòng đầu
    # đã chứa prompt: nếu vòng đầu bị từ chối thì không phải đọc lại cả prompt.
    # Giải mã thường (gamma = 0) không bao giờ quay lui nên không cần bước này.
    if gamma > 0 and len(ctx) > 1 and max_new_tokens > 1:
        T.feed(ctx[:-1])
        st.target_calls += 1
        st.target_prefill_calls += 1
        st.time_target += _clock(target) - t_start

    while st.n_new < max_new_tokens:
        L = len(ctx)
        g = min(gamma, max_new_tokens - st.n_new - 1)   # không nháp quá số token còn được sinh

        # ---- 1. Mô hình nháp sinh g token, mỗi token một lượt gọi ----
        xs, Q = [], []
        if g > 0:
            t0 = _clock(draft)
            logits = D.feed(ctx)[-1]                    # đọc bù các token nháp chưa đọc (1 lượt gọi)
            st.draft_calls += 1
            if gen is None:
                gen = torch.Generator(device=logits.device).manual_seed(seed)
            if g >= 2:
                t1 = _clock(draft)
                D.save()                                # g = 1 thì mô hình nháp không bao giờ phải quay lui
                st.time_snapshot += _clock(draft) - t1
            for i in range(g):
                q = to_probs(logits, t_q)
                xs.append(sample(q, gen))
                Q.append(q)
                if i < g - 1:
                    logits = D.feed(ctx + xs)[-1]
                    st.draft_calls += 1
            st.time_draft += _clock(draft) - t0

        # ---- 2. Mô hình đích chấm cả g token trong một lượt gọi ----
        t0 = _clock(target)
        if g > 0 and L - T.n_seen > max(1, max_pending):   # quá nhiều token chờ đọc lại: đồng bộ riêng
            T.feed(ctx[:-1])
            st.target_calls += 1
            st.target_commit_calls += 1
        if g > 0:
            t1 = _clock(target)
            T.save()
            st.time_snapshot += _clock(target) - t1
        out = T.feed(ctx + xs)                          # g+1 hàng cuối là p_1 ... p_{g+1}
        st.target_calls += 1
        st.time_target += _clock(target) - t0

        # ---- 3. Chấp nhận / từ chối ----
        t0 = _clock(target)
        if gen is None:
            gen = torch.Generator(device=out.device).manual_seed(seed)
        P = to_probs(out[-(g + 1):], temperature)
        n, t, beta = verify(P, torch.stack(Q) if g > 0 else None, xs, gen)
        st.time_verify += _clock(target) - t0

        st.rounds += 1
        st.n_drafted += g
        n_eval = n + (1 if n < g else 0)                # các vị trí sau token bị từ chối không được xét
        st.n_evaluated += n_eval
        st.n_accepted += n
        st.beta_sum += float(beta[:n_eval].sum()) if g > 0 else 0.0
        st.accepted_per_round.append(n)
        st.drafted_per_round.append(g)

        new = xs[:n] + [t]
        hit_eos = next((j for j, tok in enumerate(new) if tok in eos), None)
        if hit_eos is not None:
            new = new[: hit_eos + 1]                    # dừng tại token kết thúc đầu tiên
        ctx.extend(new)
        st.n_new += len(new)
        if hit_eos is not None:
            break

        # ---- 4. Đưa trạng thái hai mô hình về khớp với ngữ cảnh mới ----
        if n < g:
            T.rewind()                                  # đích đã đọc cả các token nháp bị bỏ
        if g > 0 and D.n_seen > L + n:
            D.rewind()                                  # nháp đã đọc quá token bị từ chối

    st.time_total = _clock(target) - t_start
    st.target_tokens_fed = target.n_tokens
    st.draft_tokens_fed = draft.n_tokens if D is not None else 0
    return ctx[n_prompt:], st
