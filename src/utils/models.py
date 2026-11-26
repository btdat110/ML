"""Tải mô hình và dựng đầu vào theo chat template (dùng chung cho các phần A1–A4, D3, D4).

Cần torch và transformers, chỉ chạy trên Colab/Kaggle có GPU.
"""

from __future__ import annotations

import gc

import torch
import transformers
from transformers import AutoProcessor, BitsAndBytesConfig

# Bộ mô hình đã chốt ở Bước 0 và đã kiểm tra trên T4 (notebook 00)
MODELS = {
    "nhap": "Qwen/Qwen3.5-0.8B",
    "dich": "Qwen/Qwen3.5-4B",
    "thu_ba": "google/gemma-4-E2B-it",
}

MODES = ("fp16", "bf16", "int8", "int4")


def _model_class():
    # Model card dùng AutoModelForMultimodalLM; các lớp sau là dự phòng cho bản transformers cũ hơn
    for name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText", "AutoModelForCausalLM"):
        if hasattr(transformers, name):
            return getattr(transformers, name)
    raise RuntimeError("Không tìm thấy lớp Auto phù hợp trong transformers")


def load_model(model_id: str, mode: str = "fp16"):
    """Tải (model, processor). Toàn bộ mô hình nằm trên GPU 0 để số đo không bị lệch
    do thư viện âm thầm đẩy một phần sang CPU."""
    kw = {"device_map": {"": 0}}
    if mode == "fp16":
        kw["dtype"] = torch.float16
    elif mode == "bf16":
        kw["dtype"] = torch.bfloat16
    elif mode == "int8":
        kw["dtype"] = torch.float16
        kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
    elif mode == "int4":
        kw["dtype"] = torch.float16
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16
        )
    else:
        raise ValueError(f"Chế độ không hợp lệ: {mode}")

    processor = AutoProcessor.from_pretrained(model_id)
    cls = _model_class()
    try:
        model = cls.from_pretrained(model_id, **kw)
    except TypeError:
        # Bản transformers cũ dùng tên tham số torch_dtype thay cho dtype
        kw["torch_dtype"] = kw.pop("dtype")
        model = cls.from_pretrained(model_id, **kw)
    return model.eval(), processor


def build_inputs(processor, content: str, device, enable_thinking: bool = False, answer_prefix: str = ""):
    """Áp chat template cho một lượt hỏi của người dùng và thêm phần mở đầu lượt trả lời.

    enable_thinking=False để mô hình trả lời trực tiếp: khi chấm trắc nghiệm, token kế tiếp
    phải là chữ cái đáp án chứ không phải phần suy nghĩ nháp.

    answer_prefix: chuỗi đặt sẵn ở ĐẦU lượt trả lời của mô hình, ví dụ "Đáp án:". Mô hình đọc nó
    như thể chính mình vừa viết ra, nên token kế tiếp gần như chắc chắn là chữ cái đáp án. Cần
    đến nó vì có mô hình bỏ qua yêu cầu "chỉ trả lời bằng một chữ cái" và bắt đầu bằng lời giải.
    Các token của tiền tố được nối vào SAU phần do chat template sinh ra; phần template không đổi.
    """
    common = dict(add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt")
    try:
        messages = [{"role": "user", "content": [{"type": "text", "text": content}]}]
        inputs = processor.apply_chat_template(messages, enable_thinking=enable_thinking, **common)
    except Exception:
        # Một số template chỉ nhận content dạng chuỗi
        messages = [{"role": "user", "content": content}]
        inputs = processor.apply_chat_template(messages, enable_thinking=enable_thinking, **common)
    if answer_prefix:
        _append_tokens(inputs, processor.tokenizer.encode(answer_prefix, add_special_tokens=False))
    return inputs.to(device)


def _append_tokens(inputs, token_ids) -> None:
    """Nối thêm token vào cuối đầu vào (lô gồm một chuỗi), sửa tại chỗ.

    Mọi tensor có cùng hình dạng (1, số token) với input_ids đều được nối dài cho khớp:
    attention_mask thêm số 1 (token thật, được chú ý), các tensor khác thêm số 0
    (ví dụ token_type_ids: 0 nghĩa là token văn bản).
    """
    ids = inputs["input_ids"]
    if ids.shape[0] != 1:
        raise ValueError("Chỉ nối tiền tố cho lô gồm một chuỗi")
    if not token_ids:
        raise ValueError("Tiền tố trả lời không mã hóa ra token nào")
    shape = ids.shape
    extra = torch.tensor([list(token_ids)], dtype=ids.dtype, device=ids.device)
    for key in list(inputs.keys()):
        value = inputs[key]
        if not torch.is_tensor(value) or value.shape != shape:
            continue
        if key == "input_ids":
            tail = extra
        elif key == "attention_mask":
            tail = torch.ones_like(extra, dtype=value.dtype)
        else:
            tail = torch.zeros_like(extra, dtype=value.dtype)
        inputs[key] = torch.cat([value, tail], dim=1)


def free_model(model=None):
    """Giải phóng bộ nhớ GPU trước khi tải mô hình khác."""
    del model
    gc.collect()
    torch.cuda.empty_cache()
