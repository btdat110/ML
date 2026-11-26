"""A3 – Áp lượng tử hóa lên trọng số của một mô hình và đo sai số tái tạo theo từng lớp.

Ba phép đo:
  1. weight_error_rows:  sai số trên TRỌNG SỐ của từng lớp tuyến tính, ‖W − Ŵ‖.
  2. OutputErrorProbe:   sai số trên ĐẦU RA của từng lớp, ‖Wx − Ŵx‖, với x là kích hoạt thật mà lớp đó
                         nhận được khi mô hình FP16 đọc một số prompt; kèm kiểm tra cận của mệnh đề B4.
  3. quantize_model_:    thay trọng số bằng bản đã lượng tử hóa rồi giải lượng tử ("lượng tử hóa mô phỏng")
                         để đo ảnh hưởng lên đầu ra cuối cùng của cả mô hình.

Và phần đối chiếu với bitsandbytes (bnb_int8_compare, bnb_nf4_compare) trên cùng một ma trận trọng số.

Lưu ý: lượng tử hóa mô phỏng vẫn lưu ŵ ở dạng số thực nên KHÔNG giảm bộ nhớ GPU; mục đích là đo sai số.
Mức bộ nhớ khi lưu thật được tính bằng QTensor.storage_bits và kiểm chứng bằng ptq.pack.
"""

from __future__ import annotations

import re
from typing import Iterable, List, Optional, Sequence, Tuple

import torch
from torch import nn

from src.quant.ptq import (QuantConfig, codebook_quantize, error_stats, fake_quantize,
                           output_error_bound, quantize)

# Mặc định không lượng tử hóa lớp đầu ra (lm_head), giống cách transformers dùng bitsandbytes
DEFAULT_SKIP = ("lm_head",)

_BLOCK_RE = re.compile(r"(?:^|\.)(?:layers|layer|h|blocks)\.(\d+)\.")


def block_index(name: str) -> Optional[int]:
    """Chỉ số khối (tầng) của mô hình mà lớp thuộc về, lấy từ tên: '...layers.12.mlp.fc1' -> 12."""
    m = _BLOCK_RE.search(name)
    return int(m.group(1)) if m else None


def tower_of(name: str) -> str:
    """Lớp thuộc phần nào của mô hình đa phương thức, suy từ tên:
    'language' (mô hình ngôn ngữ), 'vision' (tháp thị giác), 'audio' (tháp âm thanh), 'other'.

    Cần tách vì (1) câu hỏi dạng chữ chỉ đi qua phần ngôn ngữ, và (2) chỉ số khối của các tháp
    trùng nhau (khối 0 của tháp thị giác khác khối 0 của mô hình ngôn ngữ), gộp chung sẽ sai.
    """
    low = name.lower()
    if "language_model" in low or "text_model" in low:
        return "language"
    if "visual" in low or "vision" in low:
        return "vision"
    if "audio" in low:
        return "audio"
    return "other"


def linear_layers(model: nn.Module, skip: Sequence[str] = DEFAULT_SKIP) -> List[Tuple[str, nn.Linear]]:
    """Các lớp nn.Linear sẽ được lượng tử hóa: bỏ lớp có tên chứa một chuỗi trong `skip`
    và lớp dùng chung trọng số với một bảng embedding (trọng số buộc – tied weights)."""
    emb_ptrs = {m.weight.data_ptr() for m in model.modules() if isinstance(m, nn.Embedding)}
    out = []
    for name, m in model.named_modules():
        if not isinstance(m, nn.Linear) or m.weight.dim() != 2:
            continue
        if any(s in name for s in skip) or m.weight.data_ptr() in emb_ptrs:
            continue
        out.append((name, m))
    return out


def param_census(model: nn.Module, skip: Sequence[str] = DEFAULT_SKIP) -> dict:
    """Đếm tham số theo loại: phần nào được lượng tử hóa, phần nào giữ nguyên.

    Trả lời câu hỏi "vì sao bộ nhớ không giảm đúng 2 lần / 4 lần": chỉ ma trận của lớp tuyến tính
    được lượng tử hóa; bảng embedding, lớp đầu ra, chuẩn hóa, tích chập... vẫn ở FP16.
    """
    target = {id(m.weight) for _, m in linear_layers(model, skip)}
    seen = set()
    counts = {"linear_luong_tu_hoa": 0, "embedding": 0, "linear_bo_qua": 0, "khac": 0}
    for m in model.modules():
        for p in m._parameters.values():
            if p is None or id(p) in seen:
                continue
            seen.add(id(p))
            if id(p) in target:
                kind = "linear_luong_tu_hoa"
            elif isinstance(m, nn.Embedding):
                kind = "embedding"
            elif isinstance(m, nn.Linear) and p.dim() == 2:
                kind = "linear_bo_qua"
            else:
                kind = "khac"                 # bias, chuẩn hóa, tích chập, tham số lẻ
            counts[kind] += p.numel()
    total = sum(counts.values())
    out = {"tong": total}
    for k, v in counts.items():
        out[k] = v
        out[f"ti_le_{k}"] = v / total if total else 0.0
    return out


def bytes_by_module_class(model: nn.Module) -> dict:
    """Số byte tham số theo tên lớp Python của mô-đun chứa nó (ví dụ Linear4bit, Embedding).
    Dùng cho mô hình tải qua bitsandbytes để thấy phần nào thật sự đã được lượng tử hóa."""
    seen, out = set(), {}
    for m in model.modules():
        for p in m._parameters.values():
            if p is None or id(p) in seen:
                continue
            seen.add(id(p))
            key = type(m).__name__
            out[key] = out.get(key, 0) + p.numel() * p.element_size()
    return dict(sorted(out.items(), key=lambda kv: -kv[1]))


# --------------------------------------------------------------------------------------
# 1. Sai số trên trọng số của từng lớp
# --------------------------------------------------------------------------------------

def _layer_info(name: str, w: torch.Tensor) -> dict:
    w32 = w.detach().float()
    std = float(w32.std())
    absmax = float(w32.abs().max())
    return {
        "layer": name,
        "tower": tower_of(name),
        "block": block_index(name),
        "kind": name.rsplit(".", 1)[-1],           # loại lớp: q_proj, down_proj, ...
        "shape": list(w.shape),
        "n_params": w.numel(),
        "w_std": std,
        "w_absmax": absmax,
        # max|w| / độ lệch chuẩn: càng lớn thì lớp càng có trọng số ngoại lai
        "absmax_over_std": absmax / std if std > 0 else 0.0,
    }


@torch.no_grad()
def weight_error_rows(layers: Iterable[Tuple[str, nn.Linear]], configs: Sequence[QuantConfig],
                      log_every: int = 0) -> List[dict]:
    """Với mỗi (lớp, cấu hình): lượng tử hóa trọng số và đo sai số tái tạo. Không sửa mô hình."""
    rows = []
    for i, (name, m) in enumerate(layers):
        w = m.weight.detach().float()
        info = _layer_info(name, w)
        for cfg in configs:
            qt = quantize(w, cfg.bits, cfg.scheme, cfg.group)
            stats = error_stats(w, qt.dequantize(), qt.step())
            rows.append({**info, "config": cfg.name, "bits": cfg.bits, "scheme": cfg.scheme,
                         "group": cfg.group, "bits_per_weight": qt.bits_per_weight(), **stats})
            del qt
        if log_every and (i + 1) % log_every == 0:
            print(f"  đã đo {i + 1} lớp")
    return rows


# --------------------------------------------------------------------------------------
# 2. Sai số trên đầu ra của từng lớp, với kích hoạt thật
# --------------------------------------------------------------------------------------

class OutputErrorProbe:
    """Gắn móc (forward hook) vào các lớp tuyến tính của mô hình FP16.

    Mỗi lần mô hình chạy, tại mỗi lớp ta có đầu vào thật x. Với từng cấu hình lượng tử hóa, tính
        sai số đầu ra  e = Ŵx − Wx = (Ŵ − W) x   (tính ở float32),
    rồi cộng dồn ‖e‖² và ‖Wx‖². Đây là sai số CỤC BỘ của từng lớp: đầu vào x vẫn là của mô hình
    gốc, chưa tính sai số dồn từ các lớp phía trước (phần đó được đo ở mức cả mô hình).

    Đồng thời kiểm tra cận B4:  |e_i| ≤ Σ_j (Δ_ij / 2)|x_j|  cho mọi đầu ra i.

    Cách dùng:
        with OutputErrorProbe(layers, configs) as probe:
            for inputs in batches: model(**inputs)
        rows = probe.rows()
    """

    def __init__(self, layers: Sequence[Tuple[str, nn.Linear]], configs: Sequence[QuantConfig],
                 check_bound: bool = True):
        self.layers = list(layers)
        self.configs = list(configs)
        self.check_bound = check_bound
        self.acc = {}
        self._handles = []

    def _make_hook(self, name: str):
        @torch.no_grad()
        def hook(module, inputs, output):
            if not inputs:                                     # lớp được gọi bằng tham số có tên: bỏ qua
                return
            x = inputs[0].detach().float()
            x = x.reshape(-1, x.shape[-1])                     # (số vị trí, số đầu vào)
            w = module.weight.detach().float()
            ref2 = float((x @ w.T).pow(2).sum(dtype=torch.float64))      # ‖Wx‖² (không tính bias vì bias không đổi)
            x_abs_max = float(x.abs().max())
            x_rms = float(x.pow(2).mean(dtype=torch.float64).sqrt())
            for cfg in self.configs:
                qt = quantize(w, cfg.bits, cfg.scheme, cfg.group)
                err = x @ (qt.dequantize() - w).T              # (số vị trí, số đầu ra)
                a = self.acc.setdefault((name, cfg.name), {
                    "err2": 0.0, "ref2": 0.0, "n": 0, "bound_ratio_max": 0.0,
                    "abs_err_sum": 0.0, "bound_sum": 0.0, "x_abs_max": 0.0, "x_rms2_sum": 0.0, "calls": 0})
                a["err2"] += float(err.pow(2).sum(dtype=torch.float64))
                a["ref2"] += ref2
                a["n"] += err.numel()
                a["calls"] += 1
                a["x_abs_max"] = max(a["x_abs_max"], x_abs_max)
                a["x_rms2_sum"] += x_rms ** 2
                if self.check_bound:
                    bound = output_error_bound(qt, x)
                    ok = bound > 0
                    if bool(ok.any()):
                        a["bound_ratio_max"] = max(a["bound_ratio_max"],
                                                   float((err.abs()[ok] / bound[ok]).max()))
                    a["abs_err_sum"] += float(err.abs().sum(dtype=torch.float64))
                    a["bound_sum"] += float(bound.sum(dtype=torch.float64))
                del qt, err
        return hook

    def __enter__(self):
        for name, m in self.layers:
            self._handles.append(m.register_forward_hook(self._make_hook(name)))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []
        return False

    def rows(self) -> List[dict]:
        cfg_by_name = {c.name: c for c in self.configs}
        out = []
        for (name, cname), a in self.acc.items():
            cfg = cfg_by_name[cname]
            row = {
                "layer": name, "tower": tower_of(name), "block": block_index(name),
                "kind": name.rsplit(".", 1)[-1],
                "config": cname, "bits": cfg.bits, "scheme": cfg.scheme, "group": cfg.group,
                # sai số tương đối của đầu ra: ‖Ŵx − Wx‖ / ‖Wx‖
                "out_rel_err": (a["err2"] / a["ref2"]) ** 0.5 if a["ref2"] > 0 else 0.0,
                "out_mse": a["err2"] / a["n"],
                # độ "ngoại lai" của kích hoạt đầu vào: max|x| / RMS(x)
                "x_abs_max": a["x_abs_max"],
                "x_peak_over_rms": a["x_abs_max"] / (a["x_rms2_sum"] / a["calls"]) ** 0.5
                if a["x_rms2_sum"] > 0 else 0.0,
            }
            if self.check_bound:
                row["bound_ratio_max"] = a["bound_ratio_max"]            # phải ≤ 1 (B4)
                # cận lỏng đến mức nào: trung bình |e| chia trung bình cận
                row["bound_tightness"] = a["abs_err_sum"] / a["bound_sum"] if a["bound_sum"] > 0 else 0.0
            out.append(row)
        return out


# --------------------------------------------------------------------------------------
# 3. Lượng tử hóa mô phỏng cả mô hình
# --------------------------------------------------------------------------------------

@torch.no_grad()
def quantize_model_(model: nn.Module, cfg: QuantConfig,
                    layers: Optional[Sequence[Tuple[str, nn.Linear]]] = None) -> dict:
    """Thay TẠI CHỖ trọng số của các lớp tuyến tính bằng ŵ (giữ nguyên kiểu dữ liệu của mô hình).

    Không hoàn tác được: muốn thử cấu hình khác phải tải lại mô hình.
    Trả về tổng số trọng số đã lượng tử hóa và số bit trung bình mỗi trọng số.
    """
    layers = linear_layers(model) if layers is None else layers
    n, bits = 0, 0
    for _, m in layers:
        w = m.weight.detach().float()
        qt = quantize(w, cfg.bits, cfg.scheme, cfg.group)
        m.weight.copy_(qt.dequantize().to(m.weight.dtype))
        n += qt.numel
        bits += qt.storage_bits()
        del qt, w
    return {"config": cfg.name, "n_layers": len(layers), "n_weights": n,
            "bits_per_weight": bits / n if n else 0.0}


# --------------------------------------------------------------------------------------
# Đối chiếu với bitsandbytes (thư viện chuẩn), trên cùng một ma trận trọng số
# --------------------------------------------------------------------------------------

def bnb_int8_compare(w: torch.Tensor) -> dict:
    """So bản tự cài (8 bit, đối xứng, mỗi hàng một nhóm) với bitsandbytes INT8.

    bitsandbytes (thuật toán LLM.int8()) lượng tử hóa trọng số theo từng hàng: chia cho absmax của hàng,
    nhân 127, làm tròn. Đó chính là cấu hình int8-sym-row của ta, nên mã nguyên phải trùng nhau,
    trừ một tỉ lệ rất nhỏ các trường hợp sát ranh giới làm tròn khi bitsandbytes tính trên FP16.
    """
    import bitsandbytes.functional as BF

    cb, scb, _ = BF.int8_vectorwise_quant(w.detach())          # mã int8 và absmax từng hàng
    w32 = w.detach().float()
    qt = quantize(w32, 8, "sym", "row")
    ours_codes = qt.q.view_as(cb).to(torch.int16)
    diff = (ours_codes - cb.to(torch.int16)).abs()
    ours_absmax = qt.scale.reshape(-1) * 127
    w_bnb = cb.float() * (scb.float().reshape(-1, 1) / 127)    # giải lượng tử của bitsandbytes
    return {
        "frac_codes_equal": float((diff == 0).float().mean()),
        "max_code_diff": int(diff.max()),
        "max_absmax_rel_diff": float(((ours_absmax - scb.float().reshape(-1)).abs()
                                      / ours_absmax.clamp_min(1e-30)).max()),
        "mse_ours": error_stats(w32, qt.dequantize())["mse"],
        "mse_bnb": error_stats(w32, w_bnb)["mse"],
    }


def bnb_nf4_compare(w: torch.Tensor, blocksize: int = 64) -> dict:
    """So các bản 4 bit tự cài (nhóm = blocksize) với bitsandbytes NF4.

    NF4 cũng chia khối và chuẩn hóa theo absmax của khối, nhưng 16 mức đặt KHÔNG ĐỀU (dày ở gần 0,
    theo phân vị của phân phối chuẩn). Vì thế MSE của NF4 không trùng với lượng tử hóa đều; để chứng
    tỏ khác biệt chỉ nằm ở bảng mức, ta tái hiện NF4 bằng codebook_quantize với đúng bảng mức của
    bitsandbytes và kiểm tra kết quả trùng khớp.
    """
    import bitsandbytes.functional as BF

    w32 = w.detach().float()
    packed, state = BF.quantize_4bit(w.detach(), blocksize=blocksize, quant_type="nf4")
    w_bnb = BF.dequantize_4bit(packed, state).float()
    w_code = codebook_quantize(w32, state.code, blocksize)
    scale = w32.abs().max().clamp_min(1e-30)
    return {
        "mse_bnb_nf4": error_stats(w32, w_bnb)["mse"],
        "mse_ours_nf4_codebook": error_stats(w32, w_code)["mse"],
        "mse_ours_sym": error_stats(w32, fake_quantize(w32, 4, "sym", blocksize))["mse"],
        "mse_ours_asym": error_stats(w32, fake_quantize(w32, 4, "asym", blocksize))["mse"],
        # mức trùng khớp giữa NF4 tự tái hiện và NF4 của thư viện
        "nf4_max_abs_diff_over_absmax": float((w_code - w_bnb).abs().max() / scale),
        "nf4_frac_close": float(((w_code - w_bnb).abs() <= 1e-3 * scale).float().mean()),
    }
