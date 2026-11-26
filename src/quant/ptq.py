"""A3 – Lượng tử hóa trọng số sau huấn luyện (post-training quantization, PTQ) theo nhóm.

Cài đặt từ đầu bằng PyTorch (chỉ dùng phép toán tensor cơ bản), chạy được trên CPU lẫn GPU.

Ý tưởng. Thay mỗi trọng số thực w bằng một số nguyên q có b bit, kèm vài tham số thực dùng chung
cho cả một NHÓM trọng số. Khi suy luận, trọng số được khôi phục xấp xỉ ŵ từ q.

  - Đối xứng (sym):       ŵ = Δ · q,           q ∈ {−Q, …, Q},      Q = 2^(b−1) − 1,
                          Δ = max|w| / Q       (chuẩn hóa theo absmax của nhóm).
                          Mỗi nhóm lưu 1 tham số (Δ). Số 0 luôn được biểu diễn chính xác.
  - Bất đối xứng (asym):  ŵ = w_min + Δ · q,   q ∈ {0, …, L},       L = 2^b − 1,
                          Δ = (w_max − w_min) / L.
                          Mỗi nhóm lưu 2 tham số (Δ và w_min). Dùng trọn cả L + 1 mức kể cả khi
                          nhóm lệch về một phía; "điểm không" quen thuộc là z = −w_min / Δ.

Trong cả hai trường hợp q = làm tròn về mức gần nhất, nên |w − ŵ| ≤ Δ/2 với MỌI trọng số
(không có trọng số nào bị cắt vì khoảng lượng tử hóa lấy đúng theo min/max của nhóm).

Nhóm (tham số `group`):
  - số nguyên g: cắt tensor đã trải phẳng theo hàng thành các khối g trọng số liên tiếp
                 (giống "blocksize" của bitsandbytes 4 bit; khối cuối có thể ngắn hơn);
  - "row":       mỗi hàng của ma trận (một nơ-ron đầu ra) là một nhóm (giống bitsandbytes 8 bit);
  - "tensor":    cả tensor là một nhóm.
Nhóm càng nhỏ thì Δ càng sát với trọng số trong nhóm (sai số nhỏ hơn) nhưng tốn thêm bit lưu tham số.

Lưu ý về "điểm không nguyên": trong lượng tử hóa cho số học thuần nguyên (lượng tử hóa cả kích hoạt),
người ta ép z là số nguyên để số 0 thực được biểu diễn chính xác. Ở đây chỉ lượng tử hóa trọng số và
giải lượng tử về số thực trước khi nhân ma trận, nên lưu w_min dạng số thực là đủ và sai số nhỏ hơn.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple, Union

import torch

SCHEMES = ("sym", "asym")
Group = Union[int, str]


# --------------------------------------------------------------------------------------
# Cấu hình
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class QuantConfig:
    """Một cấu hình lượng tử hóa: số bit, kiểu (sym/asym) và cách chia nhóm."""
    bits: int
    scheme: str
    group: Group = 64

    @property
    def name(self) -> str:
        g = f"g{self.group}" if isinstance(self.group, int) else str(self.group)
        return f"int{self.bits}-{self.scheme}-{g}"


def int_range(bits: int, scheme: str) -> Tuple[int, int]:
    """Khoảng số nguyên [q_min, q_max] của mã lượng tử.

    Đối xứng dùng khoảng "thu hẹp" [−(2^(b−1) − 1), 2^(b−1) − 1] (bỏ mức −2^(b−1)) để hai phía
    âm dương cân nhau: 8 bit là ±127, 4 bit là ±7.
    """
    if not 2 <= bits <= 8:
        raise ValueError("Chỉ hỗ trợ 2–8 bit")
    if scheme == "sym":
        q = 2 ** (bits - 1) - 1
        return -q, q
    if scheme == "asym":
        return 0, 2 ** bits - 1
    raise ValueError(f"Kiểu lượng tử hóa không hợp lệ: {scheme}")


# --------------------------------------------------------------------------------------
# Chia nhóm
# --------------------------------------------------------------------------------------

def group_size_of(shape, group: Group) -> int:
    """Số trọng số trong một nhóm ứng với tham số `group`."""
    numel = math.prod(shape)
    if group == "tensor":
        return numel
    if group == "row":
        return numel // shape[0]
    if isinstance(group, int) and group >= 1:
        return min(group, numel)
    raise ValueError(f"Cách chia nhóm không hợp lệ: {group!r}")


def to_groups(w: torch.Tensor, group: Group) -> torch.Tensor:
    """Trải phẳng w theo hàng rồi cắt thành ma trận (số nhóm, g), kiểu float32.

    Nếu số phần tử không chia hết cho g thì khối cuối được ĐỆM bằng chính phần tử cuối cùng:
    cách đệm này không làm thay đổi min, max hay absmax của khối nên không ảnh hưởng tham số.
    """
    g = group_size_of(w.shape, group)
    flat = w.detach().reshape(-1).to(torch.float32)
    pad = (-flat.numel()) % g
    if pad:
        flat = torch.cat([flat, flat[-1:].expand(pad)])
    return flat.view(-1, g)


def from_groups(groups: torch.Tensor, shape) -> torch.Tensor:
    """Ngược của to_groups: bỏ phần đệm và trả về hình dạng ban đầu."""
    return groups.reshape(-1)[: math.prod(shape)].reshape(shape)


# --------------------------------------------------------------------------------------
# Lượng tử hóa và giải lượng tử
# --------------------------------------------------------------------------------------

@dataclass
class QTensor:
    """Tensor đã lượng tử hóa: mã nguyên + tham số của từng nhóm.

    q       (G, g)  int8 (sym) hoặc uint8 (asym): mã nguyên, G nhóm, mỗi nhóm g phần tử (có thể có đệm)
    scale   (G, 1)  float32: bước lượng tử Δ của từng nhóm
    offset  (G, 1)  float32: w_min của từng nhóm (bằng 0 với kiểu đối xứng)
    """
    q: torch.Tensor
    scale: torch.Tensor
    offset: torch.Tensor
    shape: tuple
    bits: int
    scheme: str

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def n_groups(self) -> int:
        return self.q.shape[0]

    def dequantize(self) -> torch.Tensor:
        """Khôi phục ŵ = offset + Δ · q (float32, hình dạng ban đầu)."""
        return from_groups(self.offset + self.scale * self.q.to(torch.float32), self.shape)

    def step(self) -> torch.Tensor:
        """Bước lượng tử Δ ứng với TỪNG trọng số (float32, hình dạng ban đầu)."""
        return from_groups(self.scale.expand(-1, self.q.shape[1]), self.shape)

    def storage_bits(self, param_bits: int = 16) -> int:
        """Số bit cần để lưu: mã của các trọng số + tham số của các nhóm (mỗi tham số param_bits bit)."""
        n_params = 1 if self.scheme == "sym" else 2
        return self.numel * self.bits + self.n_groups * n_params * param_bits

    def bits_per_weight(self, param_bits: int = 16) -> float:
        """Số bit trung bình cho một trọng số, đã tính cả chi phí tham số nhóm."""
        return self.storage_bits(param_bits) / self.numel


def quantize(w: torch.Tensor, bits: int, scheme: str, group: Group = 64) -> QTensor:
    """Lượng tử hóa tensor w theo nhóm. Tính toán ở float32 để không bị nhiễu bởi sai số FP16."""
    qmin, qmax = int_range(bits, scheme)
    x = to_groups(w, group)                                   # (G, g)

    if scheme == "sym":
        absmax = x.abs().amax(dim=1, keepdim=True)
        scale = absmax / qmax                                 # Δ = max|w| / Q
        offset = torch.zeros_like(scale)
    else:
        lo = x.amin(dim=1, keepdim=True)
        hi = x.amax(dim=1, keepdim=True)
        scale = (hi - lo) / (qmax - qmin)                     # Δ = (max − min) / (2^b − 1)
        offset = lo

    # Nhóm hằng (ví dụ toàn số 0) có Δ = 0: chia cho 1 để tránh 0/0, khi đó q = 0 và ŵ = offset là chính xác
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    # torch.round làm tròn về số nguyên gần nhất (trường hợp .5 thì về số chẵn);
    # clamp chỉ để chặn sai số dấu phẩy động ở hai đầu mút, không cắt trọng số nào
    q = torch.round((x - offset) / safe).clamp_(qmin, qmax)
    q = q.to(torch.int8 if scheme == "sym" else torch.uint8)
    return QTensor(q=q, scale=scale, offset=offset, shape=tuple(w.shape), bits=bits, scheme=scheme)


def fake_quantize(w: torch.Tensor, bits: int, scheme: str, group: Group = 64) -> torch.Tensor:
    """Lượng tử hóa rồi giải lượng tử ngay: trả về ŵ (float32). Dùng để mô phỏng mô hình lượng tử hóa
    mà vẫn chạy bằng các phép nhân ma trận số thực thông thường."""
    return quantize(w, bits, scheme, group).dequantize()


def codebook_quantize(w: torch.Tensor, code: torch.Tensor, group: Group = 64,
                      chunk: int = 1 << 20) -> torch.Tensor:
    """Mở rộng: lượng tử hóa KHÔNG ĐỀU theo một bảng mức cho trước trong [−1, 1].

    Mỗi nhóm được chia cho absmax của nó rồi mỗi phần tử được thay bằng mức gần nhất trong `code`.
    Lượng tử hóa đối xứng đều là trường hợp riêng với code = {−1, …, −1/Q, 0, 1/Q, …, 1}.
    Hàm này dùng để tái hiện NF4 của bitsandbytes (bảng 16 mức đặt theo phân vị của phân phối chuẩn),
    qua đó tách bạch: khác biệt giữa bản tự cài và NF4 là do BẢNG MỨC, không phải do cách chia nhóm.
    """
    x = to_groups(w, group)
    absmax = x.abs().amax(dim=1, keepdim=True)
    safe = torch.where(absmax > 0, absmax, torch.ones_like(absmax))
    code = code.to(device=x.device, dtype=torch.float32)
    out = torch.empty_like(x)
    rows = max(1, chunk // x.shape[1])                        # xử lý từng phần để không tốn bộ nhớ
    for i in range(0, x.shape[0], rows):
        xn = x[i:i + rows] / safe[i:i + rows]
        idx = (xn.unsqueeze(-1) - code).abs().argmin(dim=-1)  # chỉ số mức gần nhất
        out[i:i + rows] = code[idx] * absmax[i:i + rows]
    return from_groups(out, w.shape)


# --------------------------------------------------------------------------------------
# Đóng gói 4 bit (chứng minh mức tiết kiệm bộ nhớ là thật, không chỉ trên giấy)
# --------------------------------------------------------------------------------------

def pack_nibbles(codes: torch.Tensor) -> torch.Tensor:
    """Gói các mã 4 bit (giá trị 0..15) thành uint8, hai mã một byte."""
    flat = codes.reshape(-1).to(torch.uint8)
    if flat.numel() % 2:
        flat = torch.cat([flat, flat.new_zeros(1)])
    return (flat[0::2] << 4) | flat[1::2]


def unpack_nibbles(packed: torch.Tensor, n: int) -> torch.Tensor:
    """Ngược của pack_nibbles: trả về n mã 4 bit đầu tiên."""
    out = torch.stack([packed >> 4, packed & 0xF], dim=1).reshape(-1)
    return out[:n]


def pack(qt: QTensor) -> torch.Tensor:
    """Dãy byte thực sự cần lưu cho phần mã: 8 bit thì 1 byte/mã, 4 bit thì 2 mã/byte.
    Mã đối xứng được dịch về số không âm trước khi gói."""
    qmin, _ = int_range(qt.bits, qt.scheme)
    codes = (qt.q.to(torch.int16) - qmin).to(torch.uint8)     # về khoảng 0 .. 2^b − 1
    if qt.bits <= 4:
        return pack_nibbles(codes)
    return codes.reshape(-1)


def unpack(packed: torch.Tensor, like: QTensor) -> torch.Tensor:
    """Khôi phục ma trận mã q từ dãy byte đã gói (cùng hình dạng, kiểu với like.q)."""
    qmin, _ = int_range(like.bits, like.scheme)
    n = like.q.numel()
    codes = unpack_nibbles(packed, n) if like.bits <= 4 else packed[:n]
    return (codes.to(torch.int16) + qmin).to(like.q.dtype).view_as(like.q)


# --------------------------------------------------------------------------------------
# Thước đo sai số tái tạo
# --------------------------------------------------------------------------------------

def error_stats(w: torch.Tensor, w_hat: torch.Tensor, step: torch.Tensor = None) -> dict:
    """Sai số tái tạo của một tensor trọng số.

    mse         trung bình (w − ŵ)²
    max_abs     max |w − ŵ|
    rel_fro     ‖W − Ŵ‖_F / ‖W‖_F  (sai số tương đối, so sánh được giữa các lớp có độ lớn khác nhau)
    sqnr_db     10·log10(‖W‖² / ‖W − Ŵ‖²), tỉ số tín hiệu trên nhiễu lượng tử hóa
    Nếu cho `step` (Δ của từng trọng số):
    mse_theory  trung bình Δ²/12: dự đoán của mệnh đề B4 khi sai số phân phối đều trên [−Δ/2, Δ/2]
    max_over_half_step   max |w − ŵ| / (Δ/2): phải ≤ 1
    """
    w = w.detach().to(torch.float32)
    d = w - w_hat.to(torch.float32)
    # Cộng dồn ở float64 (dtype=...) để tổng chính xác mà không phải nhân đôi bộ nhớ của tensor
    err2 = float((d * d).sum(dtype=torch.float64))
    ref2 = float((w * w).sum(dtype=torch.float64))
    out = {
        "mse": err2 / d.numel(),
        "max_abs": float(d.abs().max()),
        "rel_fro": math.sqrt(err2 / ref2) if ref2 > 0 else 0.0,
        "sqnr_db": 10 * math.log10(ref2 / err2) if err2 > 0 and ref2 > 0 else math.inf,
    }
    if step is not None:
        s = step.to(torch.float32)
        out["mse_theory"] = float((s * s).mean(dtype=torch.float64)) / 12
        half = s / 2
        ok = half > 0
        out["max_over_half_step"] = float((d.abs()[ok] / half[ok]).max()) if bool(ok.any()) else 0.0
    return out


def output_error_bound(qt: QTensor, x: torch.Tensor) -> torch.Tensor:
    """Cận trên của sai số đầu ra theo mệnh đề B4, cho lớp tuyến tính y = W x.

    Với hàng w của W:  |wᵀx − ŵᵀx| = |Σ_j (w_j − ŵ_j) x_j| ≤ Σ_j (Δ_j / 2) |x_j|.
    Khi mọi trọng số của hàng dùng chung một Δ thì vế phải là (Δ/2)‖x‖₁ như trong đề bài;
    với lượng tử hóa theo nhóm, mỗi trọng số dùng Δ của nhóm chứa nó.
    x có dạng (..., số đầu vào); kết quả có dạng (..., số đầu ra).
    """
    if len(qt.shape) != 2:
        raise ValueError("Chỉ áp dụng cho ma trận trọng số 2 chiều")
    half = qt.step() / 2                                      # (out, in)
    return x.abs().to(torch.float32) @ half.T
