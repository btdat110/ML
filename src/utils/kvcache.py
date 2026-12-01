"""B5/C1 – Kích thước KV cache: công thức, dự đoán từ cấu hình, và đo trên cache thật.

Công thức của đề bài (mệnh đề B5), cho mô hình mà MỌI lớp đều là attention nhìn toàn bộ ngữ cảnh:

    số byte = 2 · n_layer · n_ctx · n_kv · d_head · b

    2        hai tensor mỗi lớp: khóa (K) và giá trị (V)
    n_layer  số lớp attention
    n_ctx    số token đang nằm trong cache
    n_kv     số đầu khóa/giá trị (MHA: bằng số đầu truy vấn; GQA: ít hơn; MQA: 1)
    d_head   số chiều của mỗi đầu
    b        số byte mỗi phần tử (FP16 và BF16: 2; FP32: 4)

Ba mô hình của nhóm KHÔNG thuộc dạng đó, nên có thêm `predict_cache_bytes` đọc cấu hình:
  - Qwen3.5: cứ 4 lớp thì 3 lớp là "linear_attention" (Gated DeltaNet). Lớp này không giữ K, V theo
    từng token mà giữ một trạng thái có kích thước CỐ ĐỊNH, không tăng theo n_ctx. Trạng thái gồm
    hai phần có số byte mỗi phần tử KHÁC NHAU:
      + trạng thái hồi quy (hv, dk, dv): LUÔN là float32 (4 byte) dù mô hình chạy 16 bit. Trong
        transformers 5.24.1 (modeling_qwen3_5.py), hai hàm gated delta rule ép mọi tensor sang
        float32, chỉ đổi đầu ra của lớp về kiểu gốc còn trạng thái thì trả về nguyên ở 32 bit;
      + bộ đệm tích chập: theo kiểu dữ liệu của mô hình, như K và V.
    Đo trên Colab T4 ngày 27/11/2026 (notebook 08, Qwen3.5-4B ở FP16, INT4, INT8): dự đoán trùng số
    đo đến từng byte ở 8 độ dài ngữ cảnh. Bản trước tính cả hai phần ở 16 bit nên thiếu đúng 24 MiB.
  - Gemma 4: lớp "sliding_attention" chỉ giữ (sliding_window − 1) token gần nhất; lớp
    "full_attention" dùng số chiều đầu riêng (global_head_dim); `num_kv_shared_layers` lớp cuối
    dùng lại K, V của lớp trước nên không lưu gì.
Các quy tắc trên được rút ra bằng cách dựng mô hình tí hon với transformers 5.24.1 và xem cache
(tests/test_kvcache.py). Với mô hình thật phải ĐO bằng `measure_cache_bytes` rồi so với dự đoán.
"""

from __future__ import annotations


def kv_cache_bytes(n_layer: int, n_ctx: int, n_kv: int, d_head: int,
                   bytes_per_value: int = 2, batch: int = 1) -> int:
    """Công thức B5: 2 · n_layer · n_ctx · n_kv · d_head · b, nhân thêm kích thước lô."""
    for name, v in (("n_layer", n_layer), ("n_ctx", n_ctx), ("n_kv", n_kv), ("d_head", d_head),
                    ("bytes_per_value", bytes_per_value), ("batch", batch)):
        if v < 0:
            raise ValueError(f"{name} phải không âm")
    return 2 * n_layer * n_ctx * n_kv * d_head * bytes_per_value * batch


# --------------------------------------------------------------------------------------
# Dự đoán từ cấu hình của Hugging Face
# --------------------------------------------------------------------------------------

def _get(cfg, name, default=None):
    """Đọc một trường từ đối tượng cấu hình hoặc từ dict (tệp config.json)."""
    value = cfg.get(name, default) if isinstance(cfg, dict) else getattr(cfg, name, default)
    return default if value is None else value


def predict_cache_bytes(config, n_ctx: int, bytes_per_value: int = 2, batch: int = 1,
                        recurrent_bytes_per_value: int = 4) -> dict:
    """Dự đoán kích thước cache khi đã đọc n_ctx token, từ cấu hình phần văn bản của mô hình.

    bytes_per_value            số byte mỗi phần tử của K, V và bộ đệm tích chập (kiểu dữ liệu của mô hình)
    recurrent_bytes_per_value  số byte mỗi phần tử của trạng thái hồi quy ở lớp linear_attention.
                               Mặc định 4 vì thư viện luôn giữ trạng thái này ở float32 (xem đầu tệp).

    Trả về dict:
        kv_bytes         phần K, V (tăng theo n_ctx, trừ các lớp cửa sổ trượt đã đầy)
        recurrent_bytes  trạng thái hồi quy của các lớp linear_attention (cố định)
        conv_bytes       bộ đệm tích chập của các lớp linear_attention (cố định)
        state_bytes      recurrent_bytes + conv_bytes
        total_bytes      kv_bytes + state_bytes
        layers           số lớp theo từng loại: full, sliding, linear, shared (không lưu gì)
    """
    # Đối tượng cấu hình: lấy phần văn bản, giữ lại "cấu hình theo từng lớp" rồi đổi thành dict.
    # Phải làm vậy vì cấu hình của Gemma 4 báo lỗi khi đọc thẳng thuộc tính khác nhau giữa các lớp
    # (config.head_dim), và to_dict() của nó ghi global_head_dim = None dù lớp toàn cục dùng giá trị khác.
    per_layer = None
    if not isinstance(config, dict):
        config = getattr(config, "text_config", None) or config
        per_layer = getattr(config, "per_layer_config", None)
        config = config.to_dict()
    cfg = _get(config, "text_config", config)
    n_layers = _get(cfg, "num_hidden_layers")
    if n_layers is None:                                         # cấu hình kiểu GPT-2
        n_layers = _get(cfg, "n_layer")
    n_heads = _get(cfg, "num_attention_heads", _get(cfg, "n_head"))
    hidden = _get(cfg, "hidden_size", _get(cfg, "n_embd"))
    n_kv = _get(cfg, "num_key_value_heads", n_heads)             # không khai báo: MHA
    d_head = _get(cfg, "head_dim", hidden // n_heads)
    layer_types = _get(cfg, "layer_types", ["full_attention"] * n_layers)
    n_shared = _get(cfg, "num_kv_shared_layers", 0)              # Gemma 4: các lớp cuối dùng lại K, V
    window = _get(cfg, "sliding_window", 0)
    d_global = _get(cfg, "global_head_dim", d_head)              # Gemma 4: chiều đầu của lớp toàn cục
    # Gemma 4 còn có trường num_global_key_value_heads. Mô hình của nhóm để trống (None), và với mô
    # hình tí hon thì đặt trường này không làm đổi hình dạng cache, nên hàm này không xét tới nó.

    def head_dim_of(i: int, default: int) -> int:
        """Số chiều đầu của lớp i: ưu tiên cấu hình theo từng lớp nếu thư viện cung cấp."""
        if per_layer is None:
            return default
        return per_layer[i].to_dict().get("head_dim") or default

    counts = {"full": 0, "sliding": 0, "linear": 0, "shared": 0}
    kv_values = recurrent_values = conv_values = 0
    for i, kind in enumerate(layer_types):
        if i >= n_layers - n_shared:
            counts["shared"] += 1
        elif kind == "full_attention":
            counts["full"] += 1
            kv_values += 2 * n_ctx * n_kv * head_dim_of(i, d_global)
        elif kind == "sliding_attention":
            counts["sliding"] += 1
            kv_values += 2 * min(n_ctx, window - 1) * n_kv * head_dim_of(i, d_head)
        elif kind == "linear_attention":
            counts["linear"] += 1
            hk, dk = _get(cfg, "linear_num_key_heads"), _get(cfg, "linear_key_head_dim")
            hv, dv = _get(cfg, "linear_num_value_heads"), _get(cfg, "linear_value_head_dim")
            kernel = _get(cfg, "linear_conv_kernel_dim", 4)
            recurrent_values += hv * dk * dv                      # trạng thái hồi quy (hv, dk, dv)
            conv_values += (2 * hk * dk + hv * dv) * kernel       # bộ đệm tích chập trên (q, k, v) ghép lại, dài `kernel`
        else:
            raise ValueError(f"Không biết loại lớp: {kind}")
    kv = kv_values * bytes_per_value * batch
    recurrent = recurrent_values * recurrent_bytes_per_value * batch
    conv = conv_values * bytes_per_value * batch
    return {"kv_bytes": kv, "recurrent_bytes": recurrent, "conv_bytes": conv, "state_bytes": recurrent + conv,
            "total_bytes": kv + recurrent + conv, "layers": counts}


# --------------------------------------------------------------------------------------
# Đo trên cache thật
# --------------------------------------------------------------------------------------

def cache_tensors(cache) -> list:
    """Gom mọi tensor nằm trong một đối tượng cache bất kỳ (tuple lồng nhau, DynamicCache, ...).
    Hai tensor dùng chung vùng nhớ chỉ được tính một lần. Bỏ qua tensor vô hướng (0 chiều): đó là
    biến đếm của thư viện, ví dụ độ rộng cửa sổ trượt, mỗi cái 8 byte."""
    import torch

    found, seen_objects, seen_storage = [], set(), set()

    def walk(obj, depth: int) -> None:
        if obj is None or depth > 10 or id(obj) in seen_objects:
            return
        seen_objects.add(id(obj))
        if torch.is_tensor(obj):
            key = (obj.data_ptr(), obj.numel(), obj.element_size())
            if obj.dim() > 0 and obj.numel() and key not in seen_storage:
                seen_storage.add(key)
                found.append(obj)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v, depth + 1)
        elif isinstance(obj, dict):
            for v in obj.values():
                walk(v, depth + 1)
        elif hasattr(obj, "__dict__"):
            for v in vars(obj).values():
                walk(v, depth + 1)

    walk(cache, 0)
    return found


def measure_cache_bytes(cache) -> int:
    """Tổng số byte của mọi tensor trong cache (không gồm phần quản lý của bộ cấp phát bộ nhớ)."""
    return sum(t.numel() * t.element_size() for t in cache_tensors(cache))
