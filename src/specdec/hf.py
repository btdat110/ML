"""Phiên mô hình Hugging Face cho speculative decoding (A4): đọc token từng phần, có cache.

Cần transformers. Lõi thuật toán nằm ở src/specdec/core.py và không phụ thuộc tệp này.

Vì sao không dùng model.generate(assistant_model=...) của thư viện: Qwen3.5 xen kẽ lớp
Gated DeltaNet (trạng thái hồi quy) với lớp attention thường. Cache của lớp hồi quy không cắt
ngược được, nên thư viện từ chối assisted decoding với họ mô hình này. Ở đây việc quay lui được
làm bằng cách sao chép toàn bộ cache trước lượt gọi (snapshot) và khôi phục khi cần (restore).
"""

from __future__ import annotations

import copy
import inspect

import torch


class HFCachedLM:
    """Bọc một mô hình causal LM của transformers thành phiên feed/snapshot/restore.

    use_cache=False: mỗi lượt gọi tính lại toàn bộ dãy từ đầu. Chậm, chỉ dùng làm bản tham
    chiếu để kiểm tra bản có cache cho ra cùng logits.
    """

    def __init__(self, model, use_cache: bool = True):
        self.model = model
        self.use_cache = use_cache
        self.device = next(model.parameters()).device
        # transformers đang đổi tên tham số past_key_values -> cache; dò theo chữ ký hàm forward
        params = inspect.signature(model.forward).parameters
        self._cache_kw = "cache" if "cache" in params else "past_key_values"
        self.reset()

    def reset(self) -> None:
        self.cache = None
        self.ids = []            # chỉ dùng khi use_cache=False
        self.n_calls = 0
        self.n_tokens = 0

    @torch.inference_mode()
    def feed(self, tokens: list) -> torch.Tensor:
        """Đọc thêm các token; trả logits float32 [len(tokens), V]."""
        if len(tokens) == 0:
            raise ValueError("feed cần ít nhất một token")
        self.n_calls += 1
        self.n_tokens += len(tokens)

        if not self.use_cache:
            self.ids.extend(int(t) for t in tokens)
            x = torch.tensor([self.ids], device=self.device)
            out = self.model(input_ids=x, use_cache=False)
            return out.logits[0, -len(tokens):].float()

        x = torch.tensor([list(tokens)], device=self.device)
        kw = {} if self.cache is None else {self._cache_kw: self.cache}
        out = self.model(input_ids=x, use_cache=True, **kw)
        cache = getattr(out, "cache", None)
        if cache is None:
            cache = getattr(out, "past_key_values", None)
        if cache is None:
            raise RuntimeError("Mô hình không trả về cache")
        self.cache = cache
        return out.logits[0].float()   # ép về float32 trước khi tính xác suất

    def snapshot(self):
        """Bản sao độc lập của trạng thái: các lớp hồi quy cập nhật tại chỗ nên phải sao chép sâu."""
        return list(self.ids) if not self.use_cache else copy.deepcopy(self.cache)

    def restore(self, snap) -> None:
        if not self.use_cache:
            self.ids = list(snap)
        else:
            self.cache = snap

    def sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)


def eos_token_ids(model, tokenizer=None) -> list:
    """Các id token kết thúc: lấy từ generation_config của mô hình và từ tokenizer."""
    ids = set()
    for src in (getattr(model, "generation_config", None), tokenizer):
        e = getattr(src, "eos_token_id", None)
        if e is None:
            continue
        ids.update(int(i) for i in (e if isinstance(e, (list, tuple)) else [e]))
    return sorted(ids)
