"""Kiểm thử khung đánh giá trắc nghiệm A1 trên 10 câu mẫu.

Các test dùng "mô hình giả" có hành vi biết trước, nên chạy được trên máy không có GPU
và kết quả mong đợi tính được bằng tay. Phần chạy với mô hình thật nằm ở notebook 01.

Chạy:  python -m pytest tests/test_mcq.py -q
"""

import json
import math
from pathlib import Path

import numpy as np
import pytest

from src.eval import mcq as mcq_module
from src.eval.mcq import (
    IDENTITY, LETTERS, MCQ, chi2_sf_df3, debiased_probs, evaluate, expected_records, format_prompt,
    has_position_reference, load_jsonl, make_permutations, normalize_logp, p_original,
    read_records, summarize,
)

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "samples" / "mcq_10.jsonl"


# --------------------------------------------------------------------------------------
# Mô hình giả
# --------------------------------------------------------------------------------------

class MockScorer:
    """Mô hình giả: logit của vị trí i = strength nếu vị trí đó chứa đáp án đúng, cộng bias[i].

    - strength lớn, bias = 0  -> mô hình hiểu bài, không thiên lệch.
    - strength = 0, bias dồn vào A -> mô hình luôn chọn A bất kể nội dung.
    `mass` là tổng xác suất đặt lên 4 chữ cái (phần còn lại coi như rơi vào token khác).
    """

    def __init__(self, questions, strength=5.0, bias=(0, 0, 0, 0), mass=0.9):
        self.correct_text = {q.question: q.options[q.answer] for q in questions}
        self.strength = strength
        self.bias = np.asarray(bias, dtype=float)
        self.mass = mass
        self.n_calls = 0

    def score(self, prompt):
        self.n_calls += 1
        lines = prompt.split("\n")
        question = lines[0][len("Câu hỏi: "):]
        shown = [lines[1 + i][len("A. "):] for i in range(len(LETTERS))]
        logits = np.array([self.strength * (t == self.correct_text[question]) for t in shown]) + self.bias
        logp = logits - np.log(np.exp(logits).sum())
        return logp + math.log(self.mass)


@pytest.fixture(scope="module")
def questions():
    return load_jsonl(SAMPLES)


# --------------------------------------------------------------------------------------
# Dữ liệu, hoán vị, prompt
# --------------------------------------------------------------------------------------

def test_load_10_sample_questions(questions):
    assert len(questions) == 10
    assert len({q.id for q in questions}) == 10
    for q in questions:
        assert len(q.options) == 4 and 0 <= q.answer < 4
        assert q.shuffle_ok
    # Đáp án đúng trải trên cả 4 vị trí
    assert {q.answer for q in questions} == {0, 1, 2, 3}


def test_cyclic_permutations_are_balanced():
    perms = make_permutations("cyclic")
    assert len(perms) == 4 and perms[0] == IDENTITY
    # Mỗi phương án gốc đứng ở mỗi vị trí đúng một lần
    for pos in range(4):
        assert sorted(p[pos] for p in perms) == [0, 1, 2, 3]


def test_all_and_random_permutations():
    assert len(make_permutations("identity")) == 1
    assert len(set(make_permutations("all"))) == 24
    a = make_permutations("random", k=6, seed=1)
    b = make_permutations("random", k=6, seed=1)
    c = make_permutations("random", k=6, seed=2)
    assert a == b and a != c                      # tái lập theo seed
    assert a[0] == IDENTITY and len(set(a)) == 6  # có thứ tự gốc, không trùng
    with pytest.raises(ValueError):
        make_permutations("random")
    with pytest.raises(ValueError):
        make_permutations("khong-ton-tai")


def test_format_prompt_places_options_by_perm(questions):
    q = questions[0]
    lines = format_prompt(q, (1, 2, 3, 0)).split("\n")
    assert lines[0] == f"Câu hỏi: {q.question}"
    assert lines[1] == f"A. {q.options[1]}"
    assert lines[4] == f"D. {q.options[0]}"
    assert len(lines) == 6


# --------------------------------------------------------------------------------------
# Chuẩn hóa xác suất
# --------------------------------------------------------------------------------------

def test_normalize_logp():
    p, mass = normalize_logp(np.log([0.4, 0.2, 0.1, 0.1]))
    assert np.allclose(p, [0.5, 0.25, 0.125, 0.125])
    assert mass == pytest.approx(0.8)
    # Ổn định số học với log-xác suất rất âm
    p, mass = normalize_logp([-1000.0, -1001.0, -1002.0, -1003.0])
    assert np.isfinite(p).all() and p.sum() == pytest.approx(1.0)
    assert p[0] > p[1] > p[2] > p[3]


def test_p_original_maps_back():
    rec = {"perm": [1, 2, 3, 0], "p_pos": [0.1, 0.2, 0.3, 0.4]}
    # vị trí A chứa phương án gốc 1, ..., vị trí D chứa phương án gốc 0
    assert np.allclose(p_original(rec), [0.4, 0.1, 0.2, 0.3])


# --------------------------------------------------------------------------------------
# Ba mô hình giả với kết quả tính được bằng tay
# --------------------------------------------------------------------------------------

def test_oracle_without_bias(questions):
    recs = evaluate(questions, MockScorer(questions, strength=8.0), make_permutations("cyclic"))
    s = summarize(recs)
    assert s["n_questions"] == 10 and s["n_perms"] == 4 and s["n_records"] == 40
    assert s["acc_mean"] == 1.0 and s["acc_std"] == 0.0 and s["acc_debiased"] == 1.0
    assert s["consistency"] == 1.0
    assert s["balanced_design"]
    assert np.allclose(s["gold_pos_freq"], 0.25)
    assert np.allclose(s["pred_pos_freq"], 0.25)   # chọn đúng nội dung -> chọn đều các vị trí
    assert s["chi2"] == pytest.approx(0.0)
    assert s["mean_mass"] == pytest.approx(0.9)


def test_model_that_always_picks_A(questions):
    scorer = MockScorer(questions, strength=0.0, bias=(5, 0, 0, 0))
    s = summarize(evaluate(questions, scorer, make_permutations("cyclic")))
    # Với hoán vị vòng, đáp án đúng đứng ở A đúng 1 trong 4 lần
    assert s["acc_mean"] == pytest.approx(0.25)
    assert s["pred_pos_freq"] == [1.0, 0.0, 0.0, 0.0]
    assert s["acc_by_gold_pos"] == [1.0, 0.0, 0.0, 0.0]
    assert s["acc_gold_pos_spread"] == 1.0
    assert s["consistency"] == 0.0              # nội dung được chọn đổi theo hoán vị
    assert s["chi2"] == pytest.approx(120.0)    # (40-10)^2/10 + 3*(0-10)^2/10
    assert s["chi2_p"] < 1e-20
    assert s["mean_p_pos"][0] > 0.9


def test_averaging_over_permutations_removes_bias(questions):
    # Mô hình biết đáp án (strength 1) nhưng thiên về A mạnh hơn (bias 1,5):
    # nó chỉ đúng khi đáp án đúng tình cờ nằm ở A.
    scorer = MockScorer(questions, strength=1.0, bias=(1.5, 0, 0, 0))
    recs = evaluate(questions, scorer, make_permutations("cyclic"))
    s = summarize(recs)
    assert s["acc_mean"] == pytest.approx(0.25)
    assert s["acc_debiased"] == 1.0             # trung bình qua hoán vị khôi phục đáp án đúng
    p_bar = debiased_probs(recs)
    for q in questions:
        assert p_bar[q.id].sum() == pytest.approx(1.0)
        assert int(np.argmax(p_bar[q.id])) == q.answer
        assert p_bar[q.id][q.answer] == pytest.approx(0.4219, abs=1e-3)   # giá trị tính tay


def test_accuracy_is_measured_in_original_option_space(questions):
    # Mô hình hoàn hảo phải đúng ở MỌI hoán vị trong 24 hoán vị
    s = summarize(evaluate(questions, MockScorer(questions, strength=8.0), make_permutations("all")))
    assert s["n_perms"] == 24 and s["n_records"] == 240
    assert all(v == 1.0 for v in s["acc_per_perm"].values())


# --------------------------------------------------------------------------------------
# Lưu kết quả và chạy tiếp sau khi bị ngắt
# --------------------------------------------------------------------------------------

def test_resume_does_not_rescore(questions, tmp_path):
    out = tmp_path / "ket_qua.jsonl"
    perms = make_permutations("cyclic")

    first = MockScorer(questions)
    evaluate(questions[:5], first, perms, out_path=out)      # "phiên 1" chấm được 5 câu rồi ngắt
    assert first.n_calls == 20

    second = MockScorer(questions)
    recs = evaluate(questions, second, perms, out_path=out)  # "phiên 2" chạy lại toàn bộ
    assert second.n_calls == 20                              # chỉ chấm 5 câu còn lại
    assert len(recs) == 40 and len(read_records(out)) == 40

    third = MockScorer(questions)
    evaluate(questions, third, perms, out_path=out)
    assert third.n_calls == 0                                # đã đủ, không gọi mô hình nữa


def test_resume_survives_truncated_last_line(questions, tmp_path):
    out = tmp_path / "ket_qua.jsonl"
    perms = make_permutations("cyclic")
    evaluate(questions[:3], MockScorer(questions), perms, out_path=out)
    with open(out, "a", encoding="utf-8") as f:
        f.write('{"id": "mau-04", "perm": [0, 1')            # dòng ghi dở khi bị ngắt phiên

    scorer = MockScorer(questions)
    recs = evaluate(questions, scorer, perms, out_path=out)
    assert scorer.n_calls == 28 and len(recs) == 40
    for line in out.read_text(encoding="utf-8").splitlines():
        json.loads(line)                                     # mọi dòng đều là JSON hợp lệ


def test_resume_rewrites_file_only_when_last_line_is_broken(questions, tmp_path, monkeypatch):
    # Tệp kết quả không bao giờ bị mở ở chế độ ghi đè: tệp lành thì chỉ ghi nối, tệp có dòng ghi dở
    # thì sửa qua tệp tạm rồi đổi tên. Nhờ vậy bị ngắt phiên lúc nào cũng không mất phần đã chấm.
    out = tmp_path / "ket_qua.jsonl"
    perms = make_permutations("cyclic")
    replaced = []
    real_replace = mcq_module.os.replace
    monkeypatch.setattr(mcq_module.os, "replace", lambda a, b: (replaced.append(Path(b).name), real_replace(a, b)))

    evaluate(questions[:3], MockScorer(questions), perms, out_path=out)
    before = out.read_text(encoding="utf-8")
    evaluate(questions[:6], MockScorer(questions), perms, out_path=out)
    assert replaced == []                                    # tệp lành: không ghi lại
    assert out.read_text(encoding="utf-8").startswith(before)

    with open(out, "a", encoding="utf-8") as f:
        f.write('{"id": "mau-07", "perm": [0')                # ngắt phiên giữa chừng một dòng
    recs = evaluate(questions, MockScorer(questions), perms, out_path=out)
    assert replaced == ["ket_qua.jsonl"]                      # sửa đúng một lần, qua tệp tạm
    assert len(recs) == 40 and len(read_records(out)) == 40
    assert not (tmp_path / "ket_qua.jsonl.tmp").exists()


def test_time_budget_stops_between_questions_and_resume_finishes(questions, tmp_path, monkeypatch):
    out = tmp_path / "ket_qua.jsonl"
    perms = make_permutations("cyclic")
    assert expected_records(questions, perms) == 40

    scorer = MockScorer(questions)
    monkeypatch.setattr(mcq_module.time, "monotonic", lambda: float(scorer.n_calls))   # mỗi lượt chấm = 1 "giây"
    messages = []
    recs = evaluate(questions, scorer, perms, out_path=out, max_seconds=10, log=messages.append)
    # Hết 10 "giây" ở giữa câu thứ ba, nhưng chỉ dừng khi câu đó đã đủ 4 hoán vị
    assert scorer.n_calls == 12 and len(recs) == 12
    assert {r["id"] for r in recs} == {q.id for q in questions[:3]}
    assert any("còn 28 lượt" in m for m in messages)

    rest = MockScorer(questions)
    monkeypatch.setattr(mcq_module.time, "monotonic", lambda: 0.0)
    recs = evaluate(questions, rest, perms, out_path=out, max_seconds=None)
    assert rest.n_calls == 28 and len(recs) == expected_records(questions, perms)


def test_progress_log_reports_remaining_work(questions):
    messages = []
    evaluate(questions, MockScorer(questions), make_permutations("cyclic"), log_every=16, log=messages.append)
    assert len(messages) == 2                                 # sau lượt 16 và lượt 32
    assert "đã chấm thêm 16 lượt, còn 24" in messages[0] and "còn 8" in messages[1]


# --------------------------------------------------------------------------------------
# Câu hỏi không hoán vị được
# --------------------------------------------------------------------------------------

def test_position_reference_detection():
    assert has_position_reference(["Sắt", "Đồng", "Cả A và B đều đúng", "Nhôm"])
    assert has_position_reference(["1", "2", "3", "Tất cả các đáp án trên"])
    assert has_position_reference(["x", "y", "Phương án B sai", "z"])
    # Điểm A, B trong hình học và biến a, b không phải là nhắc tới vị trí phương án
    assert not has_position_reference(["Hai điểm A và B trùng nhau", "AB = 2", "a và b cùng dấu", "Tam giác ABC đều"])


def test_unshufflable_question_is_scored_once_and_excluded_from_bias(questions):
    extra = MCQ(id="khong-hoan-vi", question="Kim loại nào dẫn điện?",
                options=("Sắt", "Đồng", "Cả A và B đều đúng", "Gỗ"), answer=2, shuffle_ok=False)
    qs = list(questions) + [extra]
    scorer = MockScorer(qs, strength=8.0)
    recs = evaluate(qs, scorer, make_permutations("cyclic"))
    assert scorer.n_calls == 41                              # 10 câu × 4 hoán vị + 1 lượt thứ tự gốc
    assert [tuple(r["perm"]) for r in recs if r["id"] == "khong-hoan-vi"] == [IDENTITY]
    s = summarize(recs)
    assert s["n_questions"] == 11 and s["n_questions_full"] == 10
    assert s["n_excluded_from_bias"] == 1
    assert s["balanced_design"]                              # phần đo thiên lệch vẫn cân bằng
    assert s["acc_identity"] == 1.0                          # độ chính xác thứ tự gốc tính trên cả 11 câu


def test_chi2_tail_probability():
    # Giá trị tới hạn quen thuộc: khi-bình-phương 3 bậc tự do, mức 5% là 7,815
    assert chi2_sf_df3(7.815) == pytest.approx(0.05, abs=1e-4)
    assert chi2_sf_df3(0.0) == 1.0
