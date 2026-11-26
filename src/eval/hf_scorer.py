"""Bộ chấm trắc nghiệm cho mô hình Hugging Face: log-xác suất của token chữ cái A/B/C/D.

Cách chấm: đưa prompt qua mô hình một lượt, lấy phân phối của token KẾ TIẾP (token đầu tiên
của câu trả lời), rồi đọc log-xác suất tại các token ứng với "A", "B", "C", "D".
Chỉ cần một lượt truyền thẳng cho mỗi (câu hỏi, hoán vị), không cần sinh văn bản.

Một chữ cái có thể ứng với nhiều token (ví dụ "A" và " A" có dấu cách phía trước).
Xác suất của chữ cái là TỔNG xác suất các biến thể, tức logsumexp của các log-xác suất.

Tiền tố trả lời (`answer_prefix`, ví dụ "Đáp án:"): nếu đặt, chuỗi này được viết sẵn vào đầu lượt
trả lời của mô hình và "token kế tiếp" là token ngay sau nó. Lượt thử trên dữ liệu thật cho thấy
không có tiền tố thì một mô hình bắt đầu bằng lời giải ở khoảng 30% lượt chấm (dồn vào các môn tính
toán), khi đó tổng xác suất trên bốn chữ cái gần bằng 0 và điểm số không còn ý nghĩa. Có tiền tố
thì mọi mô hình bị đặt vào cùng một tình huống: phải trả lời ngay bằng một chữ cái.
"""

from __future__ import annotations

import numpy as np
import torch

from src.eval.mcq import LETTERS
from src.utils.models import build_inputs


class HFLetterScorer:
    def __init__(self, model, processor, enable_thinking: bool = False, answer_prefix: str = ""):
        self.model = model
        self.processor = processor
        self.tok = processor.tokenizer
        self.enable_thinking = enable_thinking
        self.answer_prefix = answer_prefix
        # letter_ids[i] = danh sách id token biểu diễn chữ cái thứ i
        self.letter_ids = [self._variant_ids(letter) for letter in LETTERS]

        # Một token không được thuộc về hai chữ cái khác nhau
        flat = [i for ids in self.letter_ids for i in ids]
        if len(flat) != len(set(flat)):
            raise ValueError("Token chữ cái bị trùng giữa các phương án")

    def _variant_ids(self, letter: str) -> list:
        """Các token đơn biểu diễn chữ cái: dạng trần ("A") và dạng có dấu cách (" A")."""
        ids = set()
        for text in (letter, " " + letter):
            enc = self.tok.encode(text, add_special_tokens=False)
            if len(enc) == 1:           # chỉ nhận biến thể mã hóa thành đúng một token
                ids.add(int(enc[0]))
        if not ids:
            raise ValueError(f"Không tìm được token đơn cho chữ cái {letter!r}")
        return sorted(ids)

    def describe(self) -> dict:
        """Thông tin để ghi vào kết quả: chữ cái nào ứng với token nào."""
        return {
            letter: [(i, self.tok.convert_ids_to_tokens(i)) for i in ids]
            for letter, ids in zip(LETTERS, self.letter_ids)
        }

    def _inputs(self, prompt: str):
        """Đầu vào của mô hình cho một prompt: chat template, rồi tiền tố trả lời (nếu có)."""
        return build_inputs(self.processor, prompt, self.model.device, self.enable_thinking,
                            self.answer_prefix)

    @torch.inference_mode()
    def next_token_logp(self, prompt: str) -> torch.Tensor:
        """Log-xác suất của token kế tiếp trên toàn bộ từ vựng."""
        inputs = self._inputs(prompt)
        logits = self.model(**inputs).logits[0, -1].float()   # ép về float32 trước khi lấy log-softmax
        return torch.log_softmax(logits, dim=-1)

    def score(self, prompt: str) -> np.ndarray:
        """Trả về 4 log-xác suất (chưa chuẩn hóa trên 4 phương án) cho A, B, C, D."""
        logp = self.next_token_logp(prompt)
        out = [torch.logsumexp(logp[ids], dim=0).item() for ids in self.letter_ids]
        return np.asarray(out, dtype=np.float64)

    @torch.inference_mode()
    def greedy_first_token(self, prompt: str, max_new_tokens: int = 4) -> str:
        """Đối chiếu với thư viện chuẩn: để hàm generate sinh tham lam vài token (nối tiếp sau
        tiền tố trả lời, nếu có), trả về văn bản sinh ra. Dùng để kiểm tra chữ cái mô hình thật sự
        viết ra có khớp với dự đoán của bộ chấm hay không."""
        inputs = self._inputs(prompt)
        n_prompt = inputs["input_ids"].shape[-1]
        seq = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return self.tok.decode(seq[0, n_prompt:], skip_special_tokens=True)

    @torch.inference_mode()
    def prompt_tail(self, prompt: str, n: int = 12) -> list:
        """n token cuối của đầu vào (dạng thô, giữ token đặc biệt), để kiểm tra chat template
        kết thúc đúng chỗ, chế độ suy nghĩ đã tắt, và tiền tố trả lời (nếu có) nằm ở cuối."""
        inputs = self._inputs(prompt)
        return self.tok.convert_ids_to_tokens(inputs["input_ids"][0, -n:].tolist())
