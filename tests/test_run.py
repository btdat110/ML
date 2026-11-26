"""Kiểm thử lượt chấm chính (src/eval/run.py) bằng mô hình giả: chạy tiếp, giới hạn thời gian,
phát hiện câu hỏi bị sửa nội dung, và tệp trạng thái.

Chạy:  python -m pytest tests/test_run.py -q
"""

import dataclasses
import json

import pytest

from src.eval import mcq as mcq_module
from src.eval.mcq import expected_records, load_jsonl, make_permutations, read_records, summarize
from src.eval.run import (assert_same_protocol, estimate_full_run, file_sha256, fixed_order, is_complete,
                          load_run_records, prompt_format_id, question_fingerprint, run_scoring)
from tests.test_mcq import SAMPLES, MockScorer

PERMS = make_permutations("cyclic")


@pytest.fixture()
def questions():
    return load_jsonl(SAMPLES)


def quiet(*_):
    pass


def test_fixed_order_depends_only_on_seed_and_ids(questions):
    a = [q.id for q in fixed_order(questions, seed=12)]
    b = [q.id for q in fixed_order(list(reversed(questions)), seed=12)]
    assert a == b and sorted(a) == sorted(q.id for q in questions)
    assert a != [q.id for q in questions]                      # thật sự đã xáo
    assert a != [q.id for q in fixed_order(questions, seed=13)]


def test_fingerprint_tracks_everything_that_affects_scoring(questions):
    q = questions[0]
    fp = question_fingerprint(q)
    assert fp == question_fingerprint(dataclasses.replace(q, subject="Môn khác", level="PH"))   # nhãn: không đổi
    assert fp != question_fingerprint(dataclasses.replace(q, question=q.question + " "))
    assert fp != question_fingerprint(dataclasses.replace(q, answer=(q.answer + 1) % 4))
    assert fp != question_fingerprint(dataclasses.replace(q, options=tuple(reversed(q.options))))
    assert fp != question_fingerprint(dataclasses.replace(q, shuffle_ok=not q.shuffle_ok))


def test_pilot_then_full_run_reuses_pilot_records(questions, tmp_path):
    order = fixed_order(questions)
    pilot = MockScorer(questions)
    recs, state = run_scoring("gia__fp16", order[:3], pilot, PERMS, tmp_path, log=quiet, meta={"mode": "fp16"})
    assert pilot.n_calls == 12 and len(recs) == 12 and state["complete"]
    assert state["sessions"][0]["meta"] == {"mode": "fp16"}

    full = MockScorer(questions)
    recs, state = run_scoring("gia__fp16", order, full, PERMS, tmp_path, log=quiet)
    assert full.n_calls == 28                                   # 3 câu chạy thử không bị chấm lại
    assert len(recs) == expected_records(order, PERMS) == 40 and state["complete"]
    assert len(state["sessions"]) == 2 and state["sessions"][1]["n_new_records"] == 28
    assert summarize(recs)["acc_identity"] == 1.0

    again = MockScorer(questions)
    recs, state = run_scoring("gia__fp16", order, again, PERMS, tmp_path, log=quiet)
    assert again.n_calls == 0 and state["sessions"][-1]["seconds_per_record"] is None
    assert estimate_full_run(state, 40) is None                 # không chấm thêm: không có số đo thời gian
    # Ba tệp, không sót tệp tạm
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "gia__fp16.jsonl", "gia__fp16__cau_hoi.json", "gia__fp16__trang_thai.json"]
    json.loads((tmp_path / "gia__fp16__trang_thai.json").read_text(encoding="utf-8"))


def test_time_budget_leaves_incomplete_state_and_estimate(questions, tmp_path, monkeypatch):
    scorer = MockScorer(questions)
    monkeypatch.setattr(mcq_module.time, "monotonic", lambda: float(scorer.n_calls))   # 1 lượt = 1 "giây"
    recs, state = run_scoring("gia", questions, scorer, PERMS, tmp_path, max_seconds=10, log=quiet)
    assert len(recs) == 12 and not state["complete"]
    assert state["n_records"] == 12 and state["n_expected"] == 40
    est = estimate_full_run(state, 40)
    assert est["records_left"] == 28 and est["seconds_per_record"] == pytest.approx(1.0)
    assert est["minutes_left"] == pytest.approx(28 / 60)

    rest = MockScorer(questions)
    monkeypatch.setattr(mcq_module.time, "monotonic", lambda: float(rest.n_calls))
    recs, state = run_scoring("gia", questions, rest, PERMS, tmp_path, log=quiet)
    assert rest.n_calls == 28 and state["complete"] and len(state["sessions"]) == 2


def test_edited_question_is_rescored_and_old_result_removed(questions, tmp_path):
    run_scoring("gia", questions, MockScorer(questions), PERMS, tmp_path, log=quiet)

    # Dựng lại dữ liệu: câu thứ ba bị sửa đề bài (cùng id), câu cuối bị loại khỏi bộ
    edited = dataclasses.replace(questions[2], question=questions[2].question + " (đã sửa)")
    rebuilt = questions[:2] + [edited] + questions[3:-1]
    messages = []
    scorer = MockScorer(rebuilt)
    recs, state = run_scoring("gia", rebuilt, scorer, PERMS, tmp_path, log=messages.append)
    assert scorer.n_calls == 4                                  # chỉ chấm lại đúng câu bị sửa
    assert state["sessions"][-1]["n_rescored_questions"] == 1 and any("nội dung thay đổi" in m for m in messages)
    assert len(recs) == 36 and state["complete"]
    assert state["n_other_records"] == 4                        # bản ghi của câu đã bị loại: không trả về

    on_disk = read_records(tmp_path / "gia.jsonl")
    keys = [(r["id"], tuple(r["perm"])) for r in on_disk]
    assert len(keys) == len(set(keys)) == 40                    # không có bản ghi trùng hay bản ghi cũ

    # Chạy lần nữa với cùng dữ liệu: không còn gì để làm
    idle = MockScorer(rebuilt)
    run_scoring("gia", rebuilt, idle, PERMS, tmp_path, log=quiet)
    assert idle.n_calls == 0


def test_rejects_duplicate_ids_and_hashes_files(questions, tmp_path):
    with pytest.raises(ValueError):
        run_scoring("gia", questions + questions[:1], MockScorer(questions), PERMS, tmp_path, log=quiet)
    p = tmp_path / "x.txt"
    p.write_bytes(b"abc")
    assert file_sha256(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_is_complete_and_reload_without_model(questions, tmp_path):
    order = fixed_order(questions)
    assert not is_complete("gia", order, PERMS, tmp_path)               # chưa chạy lần nào
    recs, _ = run_scoring("gia", order[:4], MockScorer(questions), PERMS, tmp_path, log=quiet)
    assert is_complete("gia", order[:4], PERMS, tmp_path)
    assert not is_complete("gia", order, PERMS, tmp_path)               # cả bộ thì chưa đủ
    assert load_run_records("gia", order[:4], tmp_path) == recs
    assert load_run_records("gia", order[4:], tmp_path) == []
    edited = dataclasses.replace(order[0], question=order[0].question + "?")
    assert not is_complete("gia", [edited] + order[1:4], PERMS, tmp_path)   # nội dung đổi: coi như chưa chấm


def test_protocol_change_is_refused_instead_of_mixed(questions, tmp_path):
    # Cùng tên lượt chạy mà đổi tiền tố trả lời (hay mô hình, chế độ số học...) thì phải báo lỗi,
    # không được chấm tiếp vào cùng tệp và cũng không được dùng lại kết quả cũ.
    goc = {"model_id": "gia", "mode": "fp16", "answer_prefix": "", "prompt_format": prompt_format_id()}
    run_scoring("gia", questions[:3], MockScorer(questions), PERMS, tmp_path, log=quiet, protocol=goc)
    assert_same_protocol("gia", goc, tmp_path)                           # cùng cách chấm: không sao

    doi = {**goc, "answer_prefix": "Đáp án:"}
    scorer = MockScorer(questions)
    with pytest.raises(ValueError, match="answer_prefix"):
        run_scoring("gia", questions, scorer, PERMS, tmp_path, log=quiet, protocol=doi)
    assert scorer.n_calls == 0                                           # chưa chấm lượt nào
    with pytest.raises(ValueError, match="answer_prefix"):
        assert_same_protocol("gia", doi, tmp_path)
    assert len(read_records(tmp_path / "gia.jsonl")) == 12               # tệp cũ còn nguyên

    # Đặt tên khác thì chạy được, hai tệp tách riêng
    recs, state = run_scoring("gia__dapan", questions[:3], MockScorer(questions), PERMS, tmp_path, log=quiet, protocol=doi)
    assert len(recs) == 12 and state["protocol"] == doi
    assert_same_protocol("chua_tung_chay", doi, tmp_path)                # lượt chạy mới: không có gì để so

    # Lượt chạy cũ không ghi cách chấm (notebook bản trước): phiên sau ghi bổ sung, không báo lỗi
    run_scoring("cu", questions[:2], MockScorer(questions), PERMS, tmp_path, log=quiet)
    _, state = run_scoring("cu", questions[:2], MockScorer(questions), PERMS, tmp_path, log=quiet, protocol=goc)
    assert state["protocol"] == goc


def test_prompt_format_id_tracks_the_prompt_wording(monkeypatch):
    before = prompt_format_id()
    assert before == prompt_format_id() and len(before) == 12
    real = mcq_module.format_prompt
    monkeypatch.setattr("src.eval.run.format_prompt", lambda q, perm=(0, 1, 2, 3): real(q, perm) + " Không giải thích.")
    assert prompt_format_id() != before
