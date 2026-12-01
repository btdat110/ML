"""Kiểm thử kích thước KV cache (B5, dùng lại ở C1).

Phần 1 kiểm công thức bằng số tính tay. Phần 2 dựng mô hình tí hon bằng transformers, chạy một
lượt có cache rồi so số byte ĐO được trên cache thật với công thức và với dự đoán từ cấu hình.
Phần 2 tự bỏ qua nếu máy chưa cài transformers hoặc bản transformers chưa có lớp mô hình đó.

Chạy:  python -m pytest tests/test_kvcache.py -q
"""

import pytest
import torch

from src.utils.kvcache import cache_tensors, kv_cache_bytes, measure_cache_bytes, predict_cache_bytes
# Dùng lại đúng fixture của test_specdec: trên máy có flash-linear-attention, nó ép Qwen3.5 tí hon
# (nằm trên CPU) chạy bằng bản tham chiếu PyTorch. Fixture là autouse nên chỉ cần nhập vào đây.
from tests.test_specdec import qwen35_reference_kernels  # noqa: F401

try:
    import transformers
except ImportError:
    transformers = None


def needs(*class_names):
    missing = transformers is None or any(not hasattr(transformers, n) for n in class_names)
    return pytest.mark.skipif(missing, reason="chưa cài transformers hoặc bản này chưa có lớp mô hình cần dùng")


def run_cache(model, n_tokens: int, seed: int = 0):
    """Chạy một lượt có cache trên n_tokens token ngẫu nhiên, trả về đối tượng cache."""
    ids = torch.randint(3, 50, (1, n_tokens), generator=torch.Generator().manual_seed(seed))
    with torch.no_grad():
        out = model(input_ids=ids, use_cache=True)
    cache = getattr(out, "cache", None)
    return cache if cache is not None else out.past_key_values


# --------------------------------------------------------------------------------------
# 1. Công thức
# --------------------------------------------------------------------------------------

def test_formula_by_hand():
    # 2 tensor × 3 lớp × 5 token × 4 đầu × 8 chiều × 4 byte
    assert kv_cache_bytes(3, 5, 4, 8, bytes_per_value=4) == 2 * 3 * 5 * 4 * 8 * 4 == 3840
    assert kv_cache_bytes(3, 5, 4, 8, bytes_per_value=4, batch=2) == 7680
    assert kv_cache_bytes(3, 0, 4, 8) == 0
    with pytest.raises(ValueError):
        kv_cache_bytes(3, -1, 4, 8)


def test_formula_c1_model_mha_and_gqa():
    # Mô hình của bài C1: 32 lớp, d_model 4096, ngữ cảnh 4096, FP16.
    mha = kv_cache_bytes(32, 4096, n_kv=32, d_head=128)          # n_kv · d_head = d_model
    assert mha == 2 ** 31                                         # đúng 2 GiB
    assert mha == 2 * 32 * 4096 * 4096 * 2                        # dạng 2 · L · n_ctx · d_model · b
    gqa = kv_cache_bytes(32, 4096, n_kv=8, d_head=128)
    assert gqa * (32 // 8) == mha and gqa == 2 ** 29              # giảm đúng n_head / n_kv = 4 lần
    assert kv_cache_bytes(32, 4096, n_kv=1, d_head=128) * 32 == mha   # MQA: giảm n_head lần


def test_linear_in_context_and_batch():
    base = kv_cache_bytes(6, 1000, 2, 256)
    assert kv_cache_bytes(6, 3000, 2, 256) == 3 * base
    assert kv_cache_bytes(6, 1000, 2, 256, batch=5) == 5 * base


def test_cache_tensors_counts_shared_storage_once():
    k = torch.zeros(1, 2, 5, 8)
    cache = {"a": (k, k[:, :1]), "b": [k, torch.zeros(3, dtype=torch.float16)]}
    tensors = cache_tensors(cache)
    assert sum(t is k for t in tensors) == 1
    assert measure_cache_bytes(((k, k.clone()),)) == 2 * k.numel() * 4
    assert measure_cache_bytes(None) == 0


# --------------------------------------------------------------------------------------
# 2. Đối chiếu với cache thật của transformers
# --------------------------------------------------------------------------------------

@needs("GPT2LMHeadModel")
@pytest.mark.parametrize("n_tokens", [1, 5, 9])
def test_mha_model_matches_formula(n_tokens):
    # GPT-2: mọi lớp là attention thường, mỗi đầu truy vấn có K, V riêng (MHA): n_kv = n_head
    cfg = transformers.GPT2Config(vocab_size=50, n_positions=128, n_embd=32, n_layer=3, n_head=4,
                                  bos_token_id=None, eos_token_id=None, pad_token_id=0)
    model = transformers.GPT2LMHeadModel(cfg).eval()
    measured = measure_cache_bytes(run_cache(model, n_tokens))
    assert measured == kv_cache_bytes(3, n_tokens, n_kv=4, d_head=8, bytes_per_value=4)
    assert measured == predict_cache_bytes(cfg, n_tokens, bytes_per_value=4)["total_bytes"]


def tiny_qwen35(n_kv: int, n_layers: int = 8):
    cfg = transformers.Qwen3_5TextConfig(
        vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=n_layers,
        num_attention_heads=4, num_key_value_heads=n_kv, head_dim=8, linear_key_head_dim=6,
        linear_value_head_dim=10, linear_num_key_heads=2, linear_num_value_heads=4,
        max_position_embeddings=256, pad_token_id=0,
    )
    return cfg, transformers.Qwen3_5ForCausalLM(cfg).eval()


@needs("Qwen3_5ForCausalLM")
def test_qwen35_only_attention_layers_grow_with_context():
    cfg, model = tiny_qwen35(n_kv=2)
    assert cfg.layer_types.count("full_attention") == 2 and cfg.layer_types.count("linear_attention") == 6
    sizes = {t: measure_cache_bytes(run_cache(model, t)) for t in (4, 12, 20)}
    # Mỗi token thêm đúng lượng của công thức B5, nhưng chỉ tính 2 lớp attention chứ không phải 8 lớp
    per_token = kv_cache_bytes(2, 1, n_kv=2, d_head=8, bytes_per_value=4)
    assert sizes[12] - sizes[4] == 8 * per_token and sizes[20] - sizes[12] == 8 * per_token
    # Phần còn lại là trạng thái cố định của 6 lớp Gated DeltaNet
    state = sizes[4] - 4 * per_token
    for t, measured in sizes.items():
        pred = predict_cache_bytes(cfg, t, bytes_per_value=4)
        assert pred["kv_bytes"] == t * per_token and pred["state_bytes"] == state
        assert pred["total_bytes"] == measured
    assert pred["layers"] == {"full": 2, "sliding": 0, "linear": 6, "shared": 0}


@needs("Qwen3_5ForCausalLM")
def test_gqa_shrinks_cache_by_head_ratio():
    # Cùng 4 đầu truy vấn; số đầu K, V là 4 (MHA), 2 (GQA) hoặc 1 (MQA)
    growth = {}
    for n_kv in (4, 2, 1):
        _, model = tiny_qwen35(n_kv)
        growth[n_kv] = measure_cache_bytes(run_cache(model, 12)) - measure_cache_bytes(run_cache(model, 4))
    assert growth[4] == 2 * growth[2] == 4 * growth[1]


@needs("Gemma4ForCausalLM", "Gemma4TextConfig")
@pytest.mark.parametrize("n_shared", [0, 4])
def test_gemma4_sliding_window_global_heads_and_shared_layers(n_shared):
    cfg = transformers.Gemma4TextConfig(
        vocab_size=50, hidden_size=32, intermediate_size=64, num_hidden_layers=10, num_attention_heads=4,
        num_key_value_heads=1, head_dim=8, global_head_dim=16, sliding_window=4,
        num_kv_shared_layers=n_shared, hidden_size_per_layer_input=8, max_position_embeddings=256,
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    model = transformers.Gemma4ForCausalLM(cfg).eval()
    for n_tokens in (2, 3, 10, 17):
        pred = predict_cache_bytes(cfg, n_tokens, bytes_per_value=4)
        assert measure_cache_bytes(run_cache(model, n_tokens)) == pred["total_bytes"]
    assert pred["layers"]["shared"] == n_shared and pred["state_bytes"] == 0
    # Lớp cửa sổ trượt đã đầy nên chỉ các lớp toàn cục còn tăng theo số token
    n_full = pred["layers"]["full"]
    grow = predict_cache_bytes(cfg, 17, 4)["total_bytes"] - predict_cache_bytes(cfg, 10, 4)["total_bytes"]
    assert grow == kv_cache_bytes(n_full, 7, n_kv=1, d_head=16, bytes_per_value=4)


# Cấu hình phần văn bản của ba mô hình của nhóm, chép từ config.json trên Hugging Face Hub ngày 26/11/2026
_QWEN_PATTERN = ["linear_attention"] * 3 + ["full_attention"]
QWEN_08B = dict(num_hidden_layers=24, num_attention_heads=8, num_key_value_heads=2, head_dim=256,
                hidden_size=1024, linear_key_head_dim=128, linear_value_head_dim=128,
                linear_num_key_heads=16, linear_num_value_heads=16, linear_conv_kernel_dim=4,
                layer_types=_QWEN_PATTERN * 6)
QWEN_4B = dict(num_hidden_layers=32, num_attention_heads=16, num_key_value_heads=4, head_dim=256,
               hidden_size=2560, linear_key_head_dim=128, linear_value_head_dim=128,
               linear_num_key_heads=16, linear_num_value_heads=32, linear_conv_kernel_dim=4,
               layer_types=_QWEN_PATTERN * 8)
GEMMA_E2B = dict(num_hidden_layers=35, num_attention_heads=8, num_key_value_heads=1, head_dim=256,
                 global_head_dim=512, num_global_key_value_heads=None, hidden_size=1536,
                 sliding_window=512, num_kv_shared_layers=20,
                 layer_types=(["sliding_attention"] * 4 + ["full_attention"]) * 7)

# Số byte ĐO được trên cache thật của Qwen3.5-4B, Colab T4, ngày 27/11/2026 (notebook 08, phiên ee23e50a):
# {số token trong cache: số byte}. Bốn prompt, đo sau khi đọc prompt và sau khi sinh thêm 95 token.
# FP16, INT4 (NF4), INT8 và FP16 đo lại cuối phiên đều cho ĐÚNG các số này.
QWEN_4B_MEASURED = {84: 54_657_024, 125: 56_000_512, 134: 56_295_424, 179: 57_769_984,
                    214: 58_916_864, 220: 59_113_472, 229: 59_408_384, 309: 62_029_824}


def test_qwen35_4b_prediction_equals_colab_measurement():
    for n_ctx, measured in QWEN_4B_MEASURED.items():
        p = predict_cache_bytes(QWEN_4B, n_ctx)
        assert p["total_bytes"] == measured
        assert p["kv_bytes"] == kv_cache_bytes(8, n_ctx, n_kv=4, d_head=256) == 32_768 * n_ctx
        # Giả định cũ (trạng thái hồi quy cũng 16 bit) thiếu đúng 24 MiB ở mọi độ dài ngữ cảnh
        old = predict_cache_bytes(QWEN_4B, n_ctx, recurrent_bytes_per_value=2)["total_bytes"]
        assert measured - old == 24 * 2 ** 20
    # Phần cố định: 24 lớp × (32 · 128 · 128 phần tử × 4 byte) + 24 lớp × (32 768 phần tử × 2 byte)
    assert (p["recurrent_bytes"], p["conv_bytes"]) == (24 * 524_288 * 4, 24 * 32_768 * 2) == (50_331_648, 1_572_864)
    assert p["state_bytes"] == p["recurrent_bytes"] + p["conv_bytes"] == 51_904_512


def test_recurrent_state_width_does_not_follow_model_dtype():
    # Đổi kiểu dữ liệu của mô hình (16 bit ↔ 32 bit) làm K, V và bộ đệm tích chập đổi gấp đôi,
    # còn trạng thái hồi quy thì giữ nguyên ở 4 byte mỗi phần tử
    p16, p32 = predict_cache_bytes(QWEN_4B, 1000), predict_cache_bytes(QWEN_4B, 1000, bytes_per_value=4)
    assert p32["kv_bytes"] == 2 * p16["kv_bytes"] and p32["conv_bytes"] == 2 * p16["conv_bytes"]
    assert p32["recurrent_bytes"] == p16["recurrent_bytes"]
    # Mô hình 32 bit toàn bộ (như các mô hình tí hon ở trên): hai cách tính trùng nhau, nên test trên
    # mô hình tí hon không phân biệt được hai giả định. Chỉ số đo trên mô hình 16 bit mới phân biệt.
    assert p32 == predict_cache_bytes(QWEN_4B, 1000, bytes_per_value=4, recurrent_bytes_per_value=4)
    # Mô hình không có lớp linear_attention thì tham số này không có tác dụng
    assert predict_cache_bytes(GEMMA_E2B, 1000) == predict_cache_bytes(GEMMA_E2B, 1000, recurrent_bytes_per_value=2)
    # batch nhân vào mọi phần
    p = predict_cache_bytes(QWEN_4B, 1000, batch=3)
    assert (p["kv_bytes"], p["state_bytes"]) == (3 * p16["kv_bytes"], 3 * p16["state_bytes"])


def test_predictions_for_the_three_project_models():
    """Dự đoán cho ba mô hình của nhóm ở n_ctx = 4096, mô hình 16 bit. Qwen3.5-4B đã được ĐO và khớp
    (test ở trên, tới 309 token). Qwen3.5-0.8B và Gemma 4 vẫn là số TÍNH từ cấu hình, chưa đo trên Colab."""
    p = predict_cache_bytes(QWEN_08B, 4096)
    assert p["kv_bytes"] == kv_cache_bytes(6, 4096, 2, 256) == 50_331_648
    assert (p["recurrent_bytes"], p["conv_bytes"]) == (18 * 262_144 * 4, 18 * 24_576 * 2)
    assert p["total_bytes"] == 70_090_752                             # 66,8 MiB (bản tính 16 bit: 57,8 MiB)

    p = predict_cache_bytes({"text_config": QWEN_4B}, 4096)           # cũng nhận cấu hình lồng text_config
    assert p["kv_bytes"] == kv_cache_bytes(8, 4096, 4, 256) == 134_217_728
    assert (p["recurrent_bytes"], p["conv_bytes"]) == (24 * 524_288 * 4, 24 * 32_768 * 2)
    assert p["total_bytes"] == 186_122_240                            # 177,5 MiB (bản tính 16 bit: 153,5 MiB)

    p = predict_cache_bytes(GEMMA_E2B, 4096)
    assert p["layers"] == {"full": 3, "sliding": 12, "linear": 0, "shared": 20}
    assert p["state_bytes"] == 0
    assert p["total_bytes"] == kv_cache_bytes(3, 4096, 1, 512) + kv_cache_bytes(12, 511, 1, 256) == 31_444_992
