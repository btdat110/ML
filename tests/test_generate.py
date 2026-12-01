"""Kiểm thử lớp sinh văn bản (src/eval/hf_generate.py) bằng tokenizer và mô hình giả. Cần torch và
transformers nhưng không cần GPU, không tải mô hình.

Mô hình giả luôn "viết" một câu cố định rồi phát token kết thúc; hàm generate của nó cắt ở
max_new_tokens như thư viện thật.

Chạy:  python -m pytest tests/test_generate.py -q
"""

import types

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src.eval.hf_generate import HFGenerator            # noqa: E402
from tests.test_scorer import FakeProcessor             # noqa: E402

EOS = 7
PROMPT = "Hãy viết lại đề bài sau."
PREFIX = "Đề bài mới:"
REPLY = " Câu đã viết lại?"


class EchoModel:
    device = torch.device("cpu")

    def __init__(self, reply=REPLY, eos=(EOS,)):
        self.reply = reply
        self.generation_config = types.SimpleNamespace(eos_token_id=eos)
        self.seen = None

    def generate(self, input_ids, attention_mask=None, max_new_tokens=8, do_sample=True, **other):
        assert do_sample is False                                       # phải sinh tham lam
        assert attention_mask is not None and attention_mask.shape == input_ids.shape
        self.seen = input_ids
        new = ([ord(c) for c in self.reply] + [EOS])[:max_new_tokens]
        return torch.cat([input_ids, torch.tensor([new], dtype=input_ids.dtype)], dim=1)


class Processor(FakeProcessor):
    """Như FakeProcessor, nhưng khi giải mã thì bỏ token kết thúc (như skip_special_tokens=True)."""

    def __init__(self):
        super().__init__()
        plain = self.tokenizer.decode
        self.tokenizer.decode = lambda ids, skip_special_tokens=True: plain([i for i in ids if int(i) != EOS])


def test_returns_only_the_new_text():
    model = EchoModel()
    out = HFGenerator(model, Processor(), max_new_tokens=64, answer_prefix=PREFIX).generate(PROMPT)
    assert out["text"] == REPLY
    assert out["n_prompt_tokens"] == len("<u>" + PROMPT + "<m>" + PREFIX)
    assert out["n_new_tokens"] == len(REPLY) + 1 and out["hit_limit"] is False
    # Mô hình nhận đúng lời yêu cầu theo chat template, tiếp theo là tiền tố trả lời
    assert "".join(chr(int(i)) for i in model.seen[0]) == "<u>" + PROMPT + "<m>" + PREFIX


def test_without_prefix():
    model = EchoModel()
    out = HFGenerator(model, Processor(), max_new_tokens=64).generate(PROMPT)
    assert out["text"] == REPLY and out["n_prompt_tokens"] == len("<u>" + PROMPT + "<m>")


def test_hit_limit_when_cut_before_the_end_token():
    out = HFGenerator(EchoModel(), Processor(), max_new_tokens=5, answer_prefix=PREFIX).generate(PROMPT)
    assert out["text"] == REPLY[:5] and out["n_new_tokens"] == 5 and out["hit_limit"] is True


def test_no_hit_limit_when_the_end_token_is_the_last_allowed_one():
    out = HFGenerator(EchoModel(), Processor(), max_new_tokens=len(REPLY) + 1, answer_prefix=PREFIX).generate(PROMPT)
    assert out["text"] == REPLY and out["hit_limit"] is False


@pytest.mark.parametrize("eos", [EOS, [3, EOS], None])
def test_end_token_may_be_an_int_a_list_or_missing(eos):
    gen = HFGenerator(EchoModel(eos=eos), Processor(), max_new_tokens=len(REPLY) + 1)
    out = gen.generate(PROMPT)
    assert out["text"] == REPLY
    assert out["hit_limit"] is (eos is None)        # không biết token kết thúc thì chạm giới hạn bị coi là cắt cụt
