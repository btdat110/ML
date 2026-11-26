"""Kiểm thử bộ chấm Hugging Face (src/eval/hf_scorer.py) và tiền tố trả lời, bằng tokenizer và mô
hình giả. Không cần GPU, không tải mô hình.

Mô hình giả bắt chước đúng hiện tượng thấy ở lượt thử trên dữ liệu thật: không có tiền tố thì nó
muốn bắt đầu bằng lời giải (gần như không đặt xác suất lên chữ cái nào); có tiền tố "Đáp án:" thì nó
trả lời bằng một chữ cái.

Chạy:  python -m pytest tests/test_scorer.py -q
"""

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from src.eval.hf_scorer import HFLetterScorer          # noqa: E402
from src.eval.mcq import normalize_logp                # noqa: E402
from src.utils.models import _append_tokens, build_inputs   # noqa: E402

PREFIX = "Đáp án:"
VOCAB = 2000
SPACE_LETTER = {" A": 1001, " B": 1002, " C": 1003, " D": 1004}       # token "có dấu cách phía trước"


class FakeTokenizer:
    """Mỗi ký tự một token (id = mã Unicode); riêng ' A'..' D' là một token, như tokenizer thật."""

    def encode(self, text, add_special_tokens=False):
        return [SPACE_LETTER[text]] if text in SPACE_LETTER else [ord(c) for c in text]

    def convert_ids_to_tokens(self, ids):
        back = {v: k for k, v in SPACE_LETTER.items()}
        one = lambda i: back.get(i, chr(i))                            # noqa: E731
        return one(ids) if isinstance(ids, int) else [one(i) for i in ids]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(self.convert_ids_to_tokens([int(i) for i in ids]))


class FakeProcessor:
    """Chat template giả: "<u>" + nội dung + "<m>" (phần mở đầu lượt trả lời của mô hình)."""

    def __init__(self, with_token_types=False):
        self.tokenizer = FakeTokenizer()
        self.with_token_types = with_token_types

    def apply_chat_template(self, messages, enable_thinking=False, add_generation_prompt=True,
                            tokenize=True, return_dict=True, return_tensors="pt"):
        content = messages[0]["content"]
        text = content if isinstance(content, str) else content[0]["text"]
        ids = torch.tensor([self.tokenizer.encode("<u>" + text + "<m>")])
        data = {"input_ids": ids, "attention_mask": torch.ones_like(ids)}
        if self.with_token_types:
            data["token_type_ids"] = torch.zeros_like(ids)
        return transformers.BatchEncoding(data)


class Output:
    def __init__(self, logits):
        self.logits = logits


class FakeModel:
    """Token kế tiếp chỉ phụ thuộc token cuối của đầu vào:
    - cuối là ':' (vừa đọc xong tiền tố "Đáp án:")  -> gần như chắc chắn viết ' B';
    - ngược lại (vừa mở lượt trả lời)               -> gần như chắc chắn viết 'Đ' (bắt đầu lời giải),
      trong bốn chữ cái thì hơi nghiêng về 'A'."""

    device = torch.device("cpu")

    def _next_logits(self, last_id: int) -> torch.Tensor:
        logits = torch.zeros(VOCAB)
        if last_id == ord(":"):
            logits[SPACE_LETTER[" B"]] = 30.0
        else:
            logits[ord("Đ")] = 30.0
            logits[ord("A")] = 2.0
        return logits

    def __call__(self, input_ids, attention_mask=None, **other):
        # Mọi tensor theo từng token phải dài bằng input_ids, nếu không thì tiền tố được nối sai
        assert attention_mask is not None and attention_mask.shape == input_ids.shape
        assert bool(attention_mask.all())
        for value in other.values():
            assert value.shape == input_ids.shape
        logits = torch.zeros(1, input_ids.shape[1], VOCAB)
        logits[0, -1] = self._next_logits(int(input_ids[0, -1]))
        return Output(logits)

    def generate(self, input_ids, max_new_tokens=4, do_sample=False, **other):
        nxt = int(self._next_logits(int(input_ids[0, -1])).argmax())
        return torch.cat([input_ids, torch.tensor([[nxt, ord("\n")]])], dim=1)


PROMPT = "Câu hỏi: 1 + 1 = ?\nA. 1\nB. 2\nC. 3\nD. 4"


@pytest.mark.parametrize("with_token_types", [False, True])
def test_prefix_tokens_are_appended_after_the_template(with_token_types):
    proc = FakeProcessor(with_token_types)
    plain = build_inputs(proc, PROMPT, "cpu")
    assert proc.tokenizer.decode(plain["input_ids"][0]) == "<u>" + PROMPT + "<m>"

    pre = build_inputs(proc, PROMPT, "cpu", answer_prefix=PREFIX)
    n = plain["input_ids"].shape[1]
    assert pre["input_ids"][0, :n].tolist() == plain["input_ids"][0].tolist()     # phần template không đổi
    assert proc.tokenizer.decode(pre["input_ids"][0, n:]) == PREFIX               # tiền tố nằm ngay sau
    assert pre["attention_mask"].shape == pre["input_ids"].shape and bool(pre["attention_mask"].all())
    if with_token_types:
        assert pre["token_type_ids"].shape == pre["input_ids"].shape
        assert not bool(pre["token_type_ids"].any())
    # Không có tiền tố thì đầu vào y như trước khi có tính năng này
    assert build_inputs(proc, PROMPT, "cpu", answer_prefix="")["input_ids"].tolist() == plain["input_ids"].tolist()


def test_append_tokens_rejects_empty_prefix_and_batches():
    ids = torch.tensor([[1, 2, 3]])
    with pytest.raises(ValueError):
        _append_tokens({"input_ids": ids, "attention_mask": torch.ones_like(ids)}, [])
    two = torch.tensor([[1, 2], [3, 4]])
    with pytest.raises(ValueError):
        _append_tokens({"input_ids": two, "attention_mask": torch.ones_like(two)}, [5])


def test_without_prefix_the_model_starts_explaining_and_letter_mass_is_tiny():
    scorer = HFLetterScorer(FakeModel(), FakeProcessor())
    p, mass = normalize_logp(scorer.score(PROMPT))
    assert mass < 1e-9                                 # gần như toàn bộ xác suất nằm ngoài bốn chữ cái
    assert int(p.argmax()) == 0                        # bộ chấm vẫn báo "A", nhưng con số đó vô nghĩa
    assert scorer.greedy_first_token(PROMPT).startswith("Đ")           # generate không ra chữ cái
    assert scorer.prompt_tail(PROMPT, n=3) == ["<", "m", ">"]


def test_with_prefix_the_next_token_is_the_answer_letter():
    scorer = HFLetterScorer(FakeModel(), FakeProcessor(with_token_types=True), answer_prefix=PREFIX)
    p, mass = normalize_logp(scorer.score(PROMPT))
    assert mass == pytest.approx(1.0, abs=1e-6)        # mô hình trả lời bằng chữ cái
    assert int(p.argmax()) == 1 and p[1] > 0.999       # ' B' được cộng vào chữ B (biến thể có dấu cách)
    assert scorer.greedy_first_token(PROMPT).strip() == "B"            # khớp với generate
    assert scorer.prompt_tail(PROMPT, n=len(PREFIX)) == list(PREFIX)   # đuôi prompt là tiền tố


def test_letter_token_variants():
    scorer = HFLetterScorer(FakeModel(), FakeProcessor())
    assert scorer.letter_ids == [[ord("A"), 1001], [ord("B"), 1002], [ord("C"), 1003], [ord("D"), 1004]]
    assert scorer.describe()["B"] == [(ord("B"), "B"), (1002, " B")]
