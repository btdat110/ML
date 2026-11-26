"""Kiểm thử lượng tử hóa trọng số theo nhóm (A3). Chạy trên CPU, không cần GPU hay mô hình thật.

Chạy:  python -m pytest tests/test_quant.py -q
Các test đối chiếu với bitsandbytes tự bỏ qua nếu máy không cài thư viện này.
"""

import math

import numpy as np
import pytest
import torch
from torch import nn

from src.quant.model import (OutputErrorProbe, block_index, bnb_int8_compare, bnb_nf4_compare,
                             bytes_by_module_class, linear_layers, param_census, quantize_model_,
                             tower_of, weight_error_rows)
from src.quant.ptq import (QuantConfig, codebook_quantize, error_stats, fake_quantize, from_groups,
                           int_range, output_error_bound, pack, pack_nibbles, quantize, to_groups,
                           unpack, unpack_nibbles)

ALL_CASES = [(b, s, g) for b in (8, 4) for s in ("sym", "asym") for g in (16, 64, "row", "tensor")]


def gaussian(shape, seed=0, std=0.02):
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed)) * std


# --------------------------------------------------------------------------------------
# Cài đặt tham chiếu bằng NumPy, viết bằng vòng lặp tường minh từng nhóm
# --------------------------------------------------------------------------------------

def reference_fake_quantize(w: np.ndarray, bits: int, scheme: str, g: int) -> np.ndarray:
    flat = w.astype(np.float32).reshape(-1)
    out = np.empty_like(flat)
    for start in range(0, flat.size, g):
        blk = flat[start:start + g]
        if scheme == "sym":
            qmax = 2 ** (bits - 1) - 1
            delta = np.float32(np.abs(blk).max()) / np.float32(qmax)
            if delta == 0:
                out[start:start + g] = 0
                continue
            q = np.clip(np.rint(blk / delta), -qmax, qmax)
            out[start:start + g] = delta * q
        else:
            levels = 2 ** bits - 1
            lo = blk.min()
            delta = (blk.max() - lo) / np.float32(levels)
            if delta == 0:
                out[start:start + g] = lo
                continue
            q = np.clip(np.rint((blk - lo) / delta), 0, levels)
            out[start:start + g] = lo + delta * q
    return out.reshape(w.shape)


# --------------------------------------------------------------------------------------
# Khoảng mã và ví dụ tính tay
# --------------------------------------------------------------------------------------

def test_int_range():
    assert int_range(8, "sym") == (-127, 127)
    assert int_range(4, "sym") == (-7, 7)
    assert int_range(8, "asym") == (0, 255)
    assert int_range(4, "asym") == (0, 15)
    with pytest.raises(ValueError):
        int_range(4, "khac")
    with pytest.raises(ValueError):
        int_range(16, "sym")


def test_hand_example_symmetric_4bit():
    # Véc-tơ của bài C2: Δ = 2,4 / 7; mã = làm tròn(w / Δ) = (0, −1, 1, 7)
    w = torch.tensor([0.12, -0.5, 0.31, 2.4])
    qt = quantize(w, 4, "sym", "tensor")
    delta = 2.4 / 7
    assert qt.q.flatten().tolist() == [0, -1, 1, 7]
    assert qt.scale.item() == pytest.approx(delta, rel=1e-6)
    assert qt.dequantize().tolist() == pytest.approx([0.0, -delta, delta, 2.4], abs=1e-6)
    # Giá trị ngoại lai 2,4 kéo Δ lên, nên 0,12 bị làm tròn hẳn về 0
    assert (w - qt.dequantize()).abs().max().item() == pytest.approx(0.5 - delta, abs=1e-6)


def test_hand_example_asymmetric_2bit():
    # 2 bit: 4 mức, Δ = (2 − (−1)) / 3 = 1, các mức là −1, 0, 1, 2
    w = torch.tensor([-1.0, 0.2, 0.6, 2.0])
    qt = quantize(w, 2, "asym", "tensor")
    assert qt.q.flatten().tolist() == [0, 1, 2, 3]
    assert qt.scale.item() == pytest.approx(1.0)
    assert qt.offset.item() == pytest.approx(-1.0)
    assert qt.dequantize().tolist() == pytest.approx([-1.0, 0.0, 1.0, 2.0])


# --------------------------------------------------------------------------------------
# Chia nhóm
# --------------------------------------------------------------------------------------

def test_grouping_roundtrip_and_padding():
    w = torch.arange(5 * 50, dtype=torch.float32).reshape(5, 50)     # 250 không chia hết cho 64
    groups = to_groups(w, 64)
    assert groups.shape == (4, 64)
    assert torch.equal(from_groups(groups, w.shape), w)
    assert (groups[-1, 58:] == w[-1, -1]).all()                      # đệm bằng phần tử cuối
    assert to_groups(w, "row").shape == (5, 50)
    assert to_groups(w, "tensor").shape == (1, 250)
    with pytest.raises(ValueError):
        to_groups(w, "cot")


def test_padding_does_not_change_group_parameters():
    w = gaussian((5, 50), seed=1)
    qt = quantize(w, 4, "asym", 64)
    last = w.flatten()[192:]                                         # 58 phần tử thật của khối cuối
    assert qt.offset[-1].item() == pytest.approx(last.min().item())
    assert qt.scale[-1].item() == pytest.approx((last.max() - last.min()).item() / 15, rel=1e-6)


# --------------------------------------------------------------------------------------
# Tính đúng của phép lượng tử hóa
# --------------------------------------------------------------------------------------

@pytest.mark.parametrize("bits,scheme,group", ALL_CASES)
def test_matches_numpy_reference(bits, scheme, group):
    w = gaussian((12, 80), seed=2)
    g = {"row": 80, "tensor": w.numel()}.get(group, group)
    ours = fake_quantize(w, bits, scheme, group).numpy()
    ref = reference_fake_quantize(w.numpy(), bits, scheme, g)
    np.testing.assert_allclose(ours, ref, rtol=0, atol=1e-7)


@pytest.mark.parametrize("bits,scheme,group", ALL_CASES)
def test_error_at_most_half_step(bits, scheme, group):
    w = gaussian((12, 80), seed=3)
    qt = quantize(w, bits, scheme, group)
    stats = error_stats(w, qt.dequantize(), qt.step())
    assert stats["max_over_half_step"] <= 1 + 1e-4
    qmin, qmax = int_range(bits, scheme)
    assert qt.q.min().item() >= qmin and qt.q.max().item() <= qmax


@pytest.mark.parametrize("bits,scheme,group", ALL_CASES)
def test_idempotent(bits, scheme, group):
    # Lượng tử hóa một tensor đã lượng tử hóa thì không đổi gì nữa
    w = gaussian((12, 80), seed=4)
    once = fake_quantize(w, bits, scheme, group)
    twice = fake_quantize(once, bits, scheme, group)
    assert torch.allclose(once, twice, atol=1e-7)


def test_extremes_are_exact():
    w = gaussian((4, 64), seed=5)
    sym = fake_quantize(w, 4, "sym", "row")
    asym = fake_quantize(w, 4, "asym", "row")
    for i in range(4):
        j = w[i].abs().argmax()
        assert sym[i, j].item() == pytest.approx(w[i, j].item(), rel=1e-6)   # absmax giữ nguyên
        assert asym[i].min().item() == pytest.approx(w[i].min().item(), rel=1e-6)
        assert asym[i].max().item() == pytest.approx(w[i].max().item(), rel=1e-5)


def test_constant_and_zero_groups():
    w = torch.cat([torch.zeros(1, 16), torch.full((1, 16), 0.37), gaussian((1, 16), seed=6)])
    for scheme in ("sym", "asym"):
        w_hat = fake_quantize(w, 4, scheme, "row")
        assert torch.isfinite(w_hat).all()
        assert torch.equal(w_hat[0], w[0])                           # nhóm toàn 0 giữ nguyên
        assert torch.allclose(w_hat[1], w[1], atol=1e-7)             # nhóm hằng giữ nguyên


def test_symmetric_keeps_zero_exact_and_is_odd():
    w = gaussian((6, 64), seed=7)
    w[0, :5] = 0.0
    w_hat = fake_quantize(w, 4, "sym", 64)
    assert (w_hat[0, :5] == 0).all()
    assert torch.allclose(fake_quantize(-w, 4, "sym", 64), -w_hat, atol=1e-7)


def test_fp16_input_gives_float32_result():
    w = gaussian((8, 64), seed=8).to(torch.float16)
    qt = quantize(w, 8, "sym", 64)
    assert qt.dequantize().dtype == torch.float32
    assert qt.q.dtype == torch.int8
    assert quantize(w, 8, "asym", 64).q.dtype == torch.uint8


# --------------------------------------------------------------------------------------
# Tính chất của sai số
# --------------------------------------------------------------------------------------

def test_more_bits_and_smaller_groups_reduce_error():
    w = gaussian((64, 256), seed=9)
    mse = lambda b, s, g: error_stats(w, fake_quantize(w, b, s, g))["mse"]
    for scheme in ("sym", "asym"):
        assert mse(8, scheme, 64) < mse(4, scheme, 64) / 100         # thêm 4 bit: Δ nhỏ đi ~16 lần
        assert mse(4, scheme, 16) < mse(4, scheme, 64) < mse(4, scheme, "tensor")


def test_asymmetric_not_worse_on_skewed_groups():
    # Nhóm chỉ gồm số dương: đối xứng lãng phí một nửa số mức cho phía âm
    w = gaussian((32, 64), seed=10).abs() + 0.05
    sym = error_stats(w, fake_quantize(w, 4, "sym", 64))["mse"]
    asym = error_stats(w, fake_quantize(w, 4, "asym", 64))["mse"]
    assert asym < sym / 4


def test_mse_close_to_step_squared_over_12():
    # Mệnh đề B4: nếu sai số phân phối đều trên [−Δ/2, Δ/2] thì MSE = Δ²/12.
    # Ở 8 bit, Δ rất nhỏ so với độ rộng phân phối nên giả thiết gần đúng.
    w = gaussian((256, 512), seed=11)
    for scheme in ("sym", "asym"):
        qt = quantize(w, 8, scheme, 64)
        stats = error_stats(w, qt.dequantize(), qt.step())
        assert stats["mse"] / stats["mse_theory"] == pytest.approx(1.0, abs=0.05)


def test_outlier_hurts_only_its_own_group():
    w = gaussian((1, 256), seed=12)
    base = (w - fake_quantize(w, 4, "sym", 64)).abs()
    w_out = w.clone()
    w_out[0, 3] = 2.0                                                # ngoại lai nằm trong khối đầu tiên
    err = (w_out - fake_quantize(w_out, 4, "sym", 64)).abs()
    assert torch.allclose(err[0, 64:], base[0, 64:])                 # ba khối còn lại không bị ảnh hưởng
    assert err[0, :64].mean() > 5 * base[0, :64].mean()              # khối chứa ngoại lai xấu đi nhiều
    # Một nhóm cho cả tensor thì ngoại lai làm hỏng mọi trọng số
    err_tensor = (w_out - fake_quantize(w_out, 4, "sym", "tensor")).abs()
    assert err_tensor[0, 64:].mean() > 5 * base[0, 64:].mean()


def test_error_stats_values():
    w = torch.tensor([[1.0, -2.0], [3.0, 4.0]])
    w_hat = torch.tensor([[1.0, -2.0], [3.0, 3.0]])
    s = error_stats(w, w_hat)
    assert s["mse"] == pytest.approx(0.25)
    assert s["max_abs"] == pytest.approx(1.0)
    assert s["rel_fro"] == pytest.approx(1 / math.sqrt(30))
    assert s["sqnr_db"] == pytest.approx(10 * math.log10(30))
    assert error_stats(w, w)["sqnr_db"] == math.inf


def test_output_error_bound_holds():
    # B4: |wᵀx − ŵᵀx| ≤ Σ_j (Δ_j / 2)|x_j|, kể cả khi x có thành phần ngoại lai
    w = gaussian((32, 128), seed=13)
    x = torch.randn(20, 128, generator=torch.Generator().manual_seed(14))
    x[:, 7] *= 50
    for bits, scheme, group in ALL_CASES:
        qt = quantize(w, bits, scheme, group)
        err = (x @ (qt.dequantize() - w).T).abs()
        bound = output_error_bound(qt, x)
        assert bound.shape == err.shape
        assert (err <= bound * (1 + 1e-4) + 1e-7).all()
    # Một nhóm cho cả hàng: cận đúng bằng (Δ/2)‖x‖₁ như trong đề bài
    qt = quantize(w, 4, "sym", "row")
    expected = (qt.scale.reshape(1, -1) / 2) * x.abs().sum(dim=1, keepdim=True)
    assert torch.allclose(output_error_bound(qt, x), expected, rtol=1e-4)


# --------------------------------------------------------------------------------------
# B4: kiểm các mệnh đề của chứng minh trên chính hàm của A3
# --------------------------------------------------------------------------------------

def test_b4_mse_is_step_squared_over_12_for_uniform_weights():
    # Trọng số rải đều trên [−1, 1], một bước Δ chung: vị trí của w trong mỗi khoảng là đều,
    # đúng giả thiết của B4, nên MSE = Δ²/12 (không phải xấp xỉ thống kê mà là tổng Riemann).
    w = torch.linspace(-1.0, 1.0, 200_001).reshape(1, -1)
    for bits, scheme in ((4, "sym"), (8, "sym"), (4, "asym")):
        qt = quantize(w, bits, scheme, "tensor")
        stats = error_stats(w, qt.dequantize(), qt.step())
        assert stats["mse"] / stats["mse_theory"] == pytest.approx(1.0, abs=2e-3)
        assert stats["max_over_half_step"] <= 1 + 1e-4


@pytest.mark.parametrize("bits", [8, 4])
@pytest.mark.parametrize("group,scheme", [(16, "sym"), (64, "sym"), (16, "asym"), (64, "asym")])
def test_b4_mse_ratio_reflects_exact_group_extremes(bits, group, scheme):
    # Phần tử dùng để đặt Δ được biểu diễn chính xác: 1 phần tử mỗi nhóm (đối xứng), 2 (bất đối xứng).
    # Vì vậy MSE/(Δ²/12) ≈ (g − 1)/g hoặc (g − 2)/g chứ không phải 1.
    w = gaussian((512, 1024), seed=21)
    qt = quantize(w, bits, scheme, group)
    stats = error_stats(w, qt.dequantize(), qt.step())
    exact = 1 if scheme == "sym" else 2
    assert stats["mse"] / stats["mse_theory"] == pytest.approx((group - exact) / group, abs=0.006)


def test_b4_bound_is_attained_in_the_worst_case():
    # Mỗi trọng số nằm sát điểm giữa hai mức, lệch về phía cùng dấu với x: mọi số hạng e_i x_i
    # cùng dấu và |e_i| ≈ Δ/2, nên sai số đầu ra đạt cận (Δ/2)‖x‖₁.
    step, eps = 0.25, 1e-3
    g = torch.Generator().manual_seed(31)
    k = torch.randint(-5, 6, (63,), generator=g).float()               # mức gần nhất của từng trọng số
    sign = torch.where(torch.rand(63, generator=g) < 0.5, -1.0, 1.0)
    w = torch.cat([torch.tensor([7 * step]), (k + sign * (0.5 - eps)) * step]).reshape(1, -1)
    x = torch.cat([torch.zeros(1), sign * (torch.rand(63, generator=g) + 0.1)])
    qt = quantize(w, 4, "sym", "row")                                  # phần tử đầu ghim Δ = 0,25
    assert float(qt.scale) == pytest.approx(step)
    err = float(((w - qt.dequantize()) @ x).abs())
    bound = float(output_error_bound(qt, x.reshape(1, -1)))
    assert bound == pytest.approx(step / 2 * float(x.abs().sum()), rel=1e-5)
    assert (1 - 2 * eps) * bound * (1 - 1e-4) <= err <= bound * (1 + 1e-5)


def test_b4_typical_error_follows_l2_norm_and_one_outlier_dominates():
    # Sai số đầu ra điển hình là (Δ/√12)‖x‖₂. Một kích hoạt ngoại lai làm ‖x‖₁ tăng ít nhưng
    # ‖x‖₂ tăng mạnh, và riêng nó chiếm phần lớn phương sai của sai số.
    w = gaussian((4000, 1024), seed=22)                                # 4000 hàng = 4000 lần lặp
    x = torch.randn(1024, generator=torch.Generator().manual_seed(23))
    x_out = x.clone()
    x_out[7] = 50.0
    qt = quantize(w, 4, "sym", "row")
    e = w - qt.dequantize()
    sigma = math.sqrt(float((qt.scale ** 2).mean()) / 12)

    def rms(v):
        return float((e @ v).pow(2).mean().sqrt())

    assert rms(x) == pytest.approx(sigma * float(x.norm()), rel=0.05)
    assert rms(x_out) == pytest.approx(sigma * float(x_out.norm()), rel=0.05)
    assert float(x_out.abs().sum() / x.abs().sum()) < 1.1              # cận xấu nhất gần như không đổi
    assert rms(x_out) / rms(x) > 1.7                                    # sai số điển hình gần gấp đôi
    share = float((e[:, 7] * 50.0).pow(2).mean()) / rms(x_out) ** 2
    assert share > 0.6
    # Giữ cột ngoại lai ở độ chính xác gốc: sai số trở về mức của phần còn lại, và cận bỏ được số hạng đó
    e_fixed = e.clone()
    e_fixed[:, 7] = 0.0
    x_rest = x_out.clone()
    x_rest[7] = 0.0
    assert float((e_fixed @ x_out).pow(2).mean().sqrt()) < 1.05 * rms(x)
    assert ((e_fixed @ x_out).abs() <= output_error_bound(qt, x_rest.reshape(1, -1)).reshape(-1) * (1 + 1e-4)).all()


# --------------------------------------------------------------------------------------
# Lưu trữ
# --------------------------------------------------------------------------------------

def test_bits_per_weight():
    w = gaussian((64, 256), seed=15)
    assert quantize(w, 4, "sym", 64).bits_per_weight() == pytest.approx(4 + 16 / 64)       # 4,25
    assert quantize(w, 4, "asym", 64).bits_per_weight() == pytest.approx(4 + 32 / 64)      # 4,5
    assert quantize(w, 8, "sym", "row").bits_per_weight() == pytest.approx(8 + 16 / 256)
    assert quantize(w, 8, "sym", "tensor").storage_bits() == w.numel() * 8 + 16


def test_nibble_packing_roundtrip():
    codes = torch.randint(0, 16, (1001,), generator=torch.Generator().manual_seed(16))
    packed = pack_nibbles(codes)
    assert packed.dtype == torch.uint8 and packed.numel() == 501
    assert torch.equal(unpack_nibbles(packed, 1001), codes.to(torch.uint8))


@pytest.mark.parametrize("bits,scheme", [(4, "sym"), (4, "asym"), (8, "sym"), (8, "asym")])
def test_pack_unpack_preserves_weights(bits, scheme):
    w = gaussian((16, 96), seed=17)
    qt = quantize(w, bits, scheme, 64)
    packed = pack(qt)
    assert packed.numel() == math.ceil(qt.q.numel() * bits / 8)       # đúng số byte lý thuyết
    q2 = unpack(packed, qt)
    assert torch.equal(q2, qt.q)


# --------------------------------------------------------------------------------------
# Mức mô hình
# --------------------------------------------------------------------------------------

class TinyLM(nn.Module):
    """Mô hình tí hon có đủ các loại tham số: embedding, lớp tuyến tính trong khối, chuẩn hóa, lm_head buộc."""

    def __init__(self, vocab=50, d=32):
        super().__init__()
        self.embed = nn.Embedding(vocab, d)
        self.layers = nn.ModuleList([nn.ModuleDict({
            "fc1": nn.Linear(d, 4 * d), "fc2": nn.Linear(4 * d, d), "norm": nn.LayerNorm(d)})
            for _ in range(2)])
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.embed.weight                       # trọng số buộc

    def forward(self, input_ids):
        h = self.embed(input_ids)
        for blk in self.layers:
            h = blk["norm"](h + blk["fc2"](torch.relu(blk["fc1"](h))))
        return self.lm_head(h)


def tiny():
    torch.manual_seed(0)
    return TinyLM().eval()


def test_block_index():
    assert block_index("model.language_model.layers.12.mlp.down_proj") == 12
    assert block_index("layers.0.fc1") == 0
    assert block_index("transformer.h.3.attn.c_proj") == 3
    assert block_index("lm_head") is None


def test_tower_of():
    assert tower_of("model.language_model.layers.26.linear_attn.in_proj_qkv") == "language"
    assert tower_of("model.visual.blocks.0.mlp.linear_fc2") == "vision"
    assert tower_of("model.vision_tower.encoder.layers.3.mlp.fc1") == "vision"
    assert tower_of("model.audio_tower.layers.2.attn.q_proj") == "audio"
    assert tower_of("model.multi_modal_projector.linear") == "other"


def test_linear_layers_skip_head_and_tied_weights():
    model = tiny()
    names = [n for n, _ in linear_layers(model)]
    assert names == ["layers.0.fc1", "layers.0.fc2", "layers.1.fc1", "layers.1.fc2"]
    # Kể cả khi không lọc theo tên, lm_head vẫn bị bỏ vì dùng chung trọng số với embedding
    assert "lm_head" not in [n for n, _ in linear_layers(model, skip=())]


def test_param_census_adds_up():
    model = tiny()
    c = param_census(model)
    assert c["tong"] == sum(p.numel() for p in model.parameters())
    assert c["linear_luong_tu_hoa"] == 2 * (32 * 128 + 128 * 32)
    assert c["embedding"] == 50 * 32
    assert c["linear_bo_qua"] == 0                                    # lm_head buộc, đã đếm ở embedding
    assert c["khac"] == 2 * (128 + 32 + 64)                           # bias và LayerNorm
    by_class = bytes_by_module_class(model)
    assert by_class["Embedding"] == 50 * 32 * 4


def test_weight_error_rows():
    model = tiny()
    configs = [QuantConfig(8, "sym", "row"), QuantConfig(4, "asym", 64)]
    rows = weight_error_rows(linear_layers(model), configs)
    assert len(rows) == 4 * 2
    r = rows[0]
    assert r["layer"] == "layers.0.fc1" and r["block"] == 0 and r["kind"] == "fc1"
    assert r["tower"] == "other"
    assert r["config"] == "int8-sym-row" and r["shape"] == [128, 32]
    w = model.layers[0]["fc1"].weight
    assert r["mse"] == pytest.approx(error_stats(w, fake_quantize(w, 8, "sym", "row"))["mse"])
    assert rows[1]["config"] == "int4-asym-g64" and rows[1]["mse"] > r["mse"]
    assert all(row["max_over_half_step"] <= 1 + 1e-4 for row in rows)


def test_quantize_model_inplace():
    model = tiny()
    before = {n: m.weight.clone() for n, m in linear_layers(model)}
    emb_before = model.embed.weight.clone()
    info = quantize_model_(model, QuantConfig(4, "sym", 64))
    assert info["n_layers"] == 4 and info["bits_per_weight"] == pytest.approx(4.25)
    for n, m in linear_layers(model):
        assert torch.allclose(m.weight, fake_quantize(before[n], 4, "sym", 64), atol=1e-7)
        assert not torch.equal(m.weight, before[n])
        assert m.weight.dtype == before[n].dtype
    assert torch.equal(model.embed.weight, emb_before)               # embedding và lm_head không đổi


def test_quantize_model_keeps_half_precision_dtype():
    model = tiny().to(torch.float16)
    quantize_model_(model, QuantConfig(8, "asym", 64))
    assert all(m.weight.dtype == torch.float16 for _, m in linear_layers(model))


def test_output_error_probe_matches_direct_computation():
    model = tiny()
    layers = linear_layers(model)
    configs = [QuantConfig(4, "sym", 64), QuantConfig(8, "asym", "row")]
    ids = [torch.randint(0, 50, (1, 9), generator=torch.Generator().manual_seed(s)) for s in (1, 2)]

    # Tính trực tiếp cho lớp đầu tiên: đầu vào của layers.0.fc1 chính là embedding
    w = model.layers[0]["fc1"].weight.detach()
    xs = torch.cat([model.embed(i).reshape(-1, 32) for i in ids]).detach()
    e = xs @ (fake_quantize(w, 4, "sym", 64) - w).T
    expected = (e.pow(2).sum() / (xs @ w.T).pow(2).sum()).sqrt().item()

    out_before = model(ids[0]).clone()
    with OutputErrorProbe(layers, configs) as probe:
        with torch.no_grad():
            for i in ids:
                model(i)
    rows = {(r["layer"], r["config"]): r for r in probe.rows()}
    assert len(rows) == 4 * 2
    r = rows[("layers.0.fc1", "int4-sym-g64")]
    assert r["out_rel_err"] == pytest.approx(expected, rel=1e-4)
    assert all(row["bound_ratio_max"] <= 1 + 1e-3 for row in rows.values())      # cận B4
    assert all(0 < row["bound_tightness"] < 1 for row in rows.values())
    # 8 bit phải tốt hơn 4 bit ở mọi lớp
    for name, _ in layers:
        assert rows[(name, "int8-asym-row")]["out_rel_err"] < rows[(name, "int4-sym-g64")]["out_rel_err"]
    # Móc đã được gỡ và mô hình không bị sửa
    assert all(len(m._forward_hooks) == 0 for _, m in layers)
    assert torch.equal(model(ids[0]), out_before)


# --------------------------------------------------------------------------------------
# Đối chiếu với thư viện chuẩn: bitsandbytes
# --------------------------------------------------------------------------------------

def test_codebook_with_uniform_levels_equals_symmetric():
    w = gaussian((16, 64), seed=18)
    code = torch.arange(-7, 8, dtype=torch.float32) / 7
    assert torch.allclose(codebook_quantize(w, code, 64), fake_quantize(w, 4, "sym", 64), atol=1e-7)


def test_matches_bitsandbytes_int8():
    pytest.importorskip("bitsandbytes")
    w = gaussian((48, 200), seed=19)                                  # float32: không có nhiễu FP16
    try:
        r = bnb_int8_compare(w)
    except Exception as e:                                            # bản bitsandbytes không chạy được trên CPU
        pytest.skip(f"bitsandbytes không chạy được trên máy này: {e!r}")
    assert r["frac_codes_equal"] == 1.0 and r["max_code_diff"] == 0
    assert r["max_absmax_rel_diff"] < 1e-6
    assert r["mse_ours"] == pytest.approx(r["mse_bnb"], rel=1e-5)


def test_matches_bitsandbytes_nf4_blocks():
    pytest.importorskip("bitsandbytes")
    w = gaussian((48, 200), seed=20)                                  # 9600 phần tử = 150 khối 64
    try:
        r = bnb_nf4_compare(w)
    except Exception as e:
        pytest.skip(f"bitsandbytes không chạy được trên máy này: {e!r}")
    # Tái hiện NF4 bằng bảng mức của thư viện: phải trùng khớp
    assert r["nf4_frac_close"] == 1.0
    assert r["mse_ours_nf4_codebook"] == pytest.approx(r["mse_bnb_nf4"], rel=1e-4)
    # Trên trọng số phân phối chuẩn, NF4 (mức không đều) tốt hơn lượng tử hóa đều đối xứng
    assert r["mse_bnb_nf4"] < r["mse_ours_sym"]
