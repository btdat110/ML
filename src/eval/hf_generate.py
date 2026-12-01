"""Sinh văn bản tham lam bằng mô hình Hugging Face, cho việc tạo biến thể diễn đạt lại (D2b).

Cần torch và transformers, chỉ chạy trên Colab/Kaggle có GPU. Phần dựng lời yêu cầu, làm sạch và kiểm
biến thể nằm ở src/eval/paraphrase.py và không cần GPU.

Sinh THAM LAM (do_sample=False): cùng mô hình, cùng chế độ số học, cùng lời yêu cầu thì cho cùng văn
bản, nên bộ biến thể tái lập được mà không phụ thuộc bộ sinh số ngẫu nhiên.
"""

from __future__ import annotations

import torch

from src.utils.models import build_inputs


class HFGenerator:
    def __init__(self, model, processor, max_new_tokens: int = 256, enable_thinking: bool = False,
                 answer_prefix: str = ""):
        self.model = model
        self.processor = processor
        self.tok = processor.tokenizer
        self.max_new_tokens = max_new_tokens
        self.enable_thinking = enable_thinking
        self.answer_prefix = answer_prefix

    def _eos_ids(self) -> set:
        """Các token kết thúc mà hàm generate của mô hình dùng (một số nguyên hoặc một danh sách)."""
        eos = getattr(getattr(self.model, "generation_config", None), "eos_token_id", None)
        if eos is None:
            return set()
        return {int(eos)} if isinstance(eos, int) else {int(x) for x in eos}

    @torch.inference_mode()
    def generate(self, prompt: str) -> dict:
        """Sinh câu trả lời cho `prompt` (một lượt hỏi của người dùng, có tiền tố trả lời nếu đặt).

        Trả về dict:
          text             văn bản sinh ra, không gồm lời yêu cầu và tiền tố
          n_prompt_tokens  số token đầu vào
          n_new_tokens     số token sinh ra
          hit_limit        True nếu dừng vì chạm max_new_tokens chứ không phải vì gặp token kết thúc:
                           văn bản nhiều khả năng bị cắt cụt
        """
        inputs = build_inputs(self.processor, prompt, self.model.device, self.enable_thinking, self.answer_prefix)
        n_prompt = int(inputs["input_ids"].shape[-1])
        seq = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        new = [int(t) for t in seq[0, n_prompt:].tolist()]
        ended = bool(new) and new[-1] in self._eos_ids()
        return {"text": self.tok.decode(new, skip_special_tokens=True), "n_prompt_tokens": n_prompt,
                "n_new_tokens": len(new), "hit_limit": len(new) >= self.max_new_tokens and not ended}
