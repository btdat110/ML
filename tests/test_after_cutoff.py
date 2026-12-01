"""Kiểm thử src/data/after_cutoff.py (D2c): tách câu công bố sau mốc dữ liệu thành tệp riêng.

Mọi câu hỏi ở đây là câu TỰ ĐẶT. Thư mục thô giả gồm hai câu "cũ" kiểu ViGEText (làm eval_main.jsonl gốc)
và bốn tệp gõ tay công bố ở bốn thời điểm khác nhau so với hai mốc 1/2025 và 3/2026.

Chạy:  python3 -m pytest tests/test_after_cutoff.py -q
"""

import json

import pytest

from src.data.after_cutoff import (EVAL_AFTER, EVAL_CONTROL, GROUPS, QUESTIONS_NEW, build_after_cutoff,
                                   exam_family, exam_label, format_summary, main, period_of, sorted_cutoffs)
from src.data.build import build
from src.data.schema import is_after_cutoff, is_before_cutoff
from src.data.stats import CUTOFF_KIND, MODEL_CUTOFFS
from src.eval.mcq import load_jsonl

DATES = ["2025-01", "2026-03"]


def manual_file(kind, year, published, code, stems, exam_type="thpt", organizer=None, image_at=None):
    """Một tệp gõ tay tối thiểu: mỗi đề bài trong `stems` thành một câu môn Lịch sử, đáp án B."""
    head = [f"@exam_type: {exam_type}", f"@kind: {kind}", f"@year: {year}"]
    if organizer:
        head.append(f"@organizer: {organizer}")
    head += ["@subject: Lịch sử", f"@code: {code}", f"@published: {published}",
             "@source_url: https://example.org/de.pdf",
             "@answers: " + " ".join(f"{i}B" for i in range(1, len(stems) + 1)), ""]
    body = []
    for i, stem in enumerate(stems, 1):
        body += [f"Câu {i}. {stem}", f"A. phương án sai thứ nhất của câu {i} đề {code}",
                 f"B. phương án đúng của câu {i} đề {code}", f"C. phương án sai thứ hai của câu {i} đề {code}",
                 f"D. phương án sai thứ ba của câu {i} đề {code}"]
        if image_at == i:
            body.append("@flags: image")
    return "\n".join(head + body) + "\n"


OLD_ROWS = [
    {"id": "2022_actual_mathematics_101_1", "target": "B",
     "input": "Giá trị của $1+1$ bằng\nA. $1$\nB. $2$\nC. $3$\nD. $4$"},
    {"id": "2023_sample_history_NaN_1", "target": "D",
     "input": "Sự kiện tự đặt thứ nhất diễn ra vào năm nào?\nA. 1945\nB. 1954\nC. 1975\nD. 1986"},
]


def write_old(raw, rows=OLD_ROWS):
    (raw / "vigetext").mkdir(parents=True, exist_ok=True)
    (raw / "vigetext" / "test.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")


@pytest.fixture
def dirs(tmp_path):
    """Thư mục thô, thư mục gốc (đã dựng chỉ với câu cũ), thư mục ra."""
    raw = tmp_path / "raw"
    (raw / "manual").mkdir(parents=True)
    (raw / "vnhsge").mkdir()
    write_old(raw)
    base = tmp_path / "processed"
    build(raw, base)                                             # lần dựng gốc: chưa có đề gõ tay
    files = {
        "thpt-2025-thamkhao-lichsu-x.txt": manual_file("tham_khao", 2025, "2024-10-18", "x", [
            "Câu tự đặt về triều đại thứ nhất trong đề tham khảo là gì?",
            "Câu tự đặt về cuộc khởi nghĩa thứ hai trong đề tham khảo là gì?",
            "Câu tự đặt có hình minh họa trong đề tham khảo là gì?"], image_at=3),
        "thpt-2025-chinhthuc-lichsu-0801.txt": manual_file("chinh_thuc", 2025, "2025-06-27", "0801", [
            "Câu tự đặt về hiệp định thứ nhất trong đề chính thức năm trước là gì?",
            "Câu tự đặt về chiến dịch thứ hai trong đề chính thức năm trước là gì?"]),
        "thpt-2026-chinhthuc-lichsu-0802.txt": manual_file("chinh_thuc", 2026, "2026-06-12", "0802", [
            "Câu tự đặt về phong trào thứ nhất trong đề chính thức năm nay là gì?"]),
        "dgnl-dhqghcm-2026-minhhoa-nhieumon-x.txt": manual_file("minh_hoa", 2026, "2026-01", "x", [
            "Câu tự đặt về sự kiện thứ nhất trong đề minh họa đánh giá năng lực là gì?"],
            exam_type="dgnl", organizer="dhqghcm"),
    }
    for name, text in files.items():
        (raw / "manual" / name).write_text(text, encoding="utf-8")
    return raw, base, tmp_path / "sau_moc"


def test_before_and_after_cutoff_are_both_conservative():
    assert is_before_cutoff("2024-10-18", "2025-01") and not is_after_cutoff("2024-10-18", "2025-01")
    assert is_after_cutoff("2025-06", "2025-01") and not is_before_cutoff("2025-06", "2025-01")
    # Cùng tháng với mốc: không chắc trước, không chắc sau
    assert not is_before_cutoff("2025-01-15", "2025-01") and not is_after_cutoff("2025-01-15", "2025-01")
    assert not is_before_cutoff("2025", "2025-06") and not is_after_cutoff("2025", "2025-06")
    assert is_before_cutoff("2024", "2025-01") and not is_before_cutoff("", "2025-01")


@pytest.mark.parametrize("published,expected", [
    ("2024-08-09", 0), ("2024-12", 0), ("2025-02", 1), ("2025-06-27", 1), ("2026-01", 1), ("2026-02-28", 1),
    ("2026-04", 2), ("2026-06-12", 2),
    ("2025-01", None), ("2025-01-31", None), ("2026-03-15", None), ("2025", None), ("2026", None),
])
def test_period_of(published, expected):
    assert period_of(published, DATES) == expected


def test_sorted_cutoffs_and_labels():
    cut = sorted_cutoffs()
    assert [c["cutoff"] for c in cut] == sorted(MODEL_CUTOFFS.values())
    assert {c["model"]: c["kind"] for c in cut} == CUTOFF_KIND
    assert sorted_cutoffs({"b": "2026-03", "a": "2025-01"}, {"b": "can_tren"}) == [
        {"model": "a", "cutoff": "2025-01", "kind": "cong_bo"}, {"model": "b", "cutoff": "2026-03", "kind": "can_tren"}]
    thpt = {"exam_type": "thpt", "organizer": "bgddt", "year": 2025, "exam_kind": "tham_khao"}
    dgnl = {"exam_type": "dgnl", "organizer": "dhqghcm", "year": 2026, "exam_kind": "minh_hoa"}
    assert (exam_family(thpt), exam_label(thpt)) == ("thpt", "thpt-2025-tham_khao")
    assert (exam_family(dgnl), exam_label(dgnl)) == ("dgnl-dhqghcm", "dgnl-dhqghcm-2026-minh_hoa")


def test_build_after_cutoff_end_to_end(dirs):
    raw, base, out = dirs
    before = {p.name: p.read_bytes() for p in base.iterdir()}
    stats = build_after_cutoff(raw, base, out)

    assert {p.name: p.read_bytes() for p in base.iterdir()} == before          # thư mục gốc không bị đụng tới
    after, control = load_jsonl(out / EVAL_AFTER), load_jsonl(out / EVAL_CONTROL)
    assert sorted(q.id for q in control) == ["thpt-2025-thamkhao-lichsu-x-q001", "thpt-2025-thamkhao-lichsu-x-q002"]
    assert sorted(q.id for q in after) == [
        "dgnl-dhqghcm-2026-minhhoa-lichsu-x-q001", "thpt-2025-chinhthuc-lichsu-0801-q001",
        "thpt-2025-chinhthuc-lichsu-0801-q002", "thpt-2026-chinhthuc-lichsu-0802-q001"]
    base_ids = {q.id for q in load_jsonl(base / "eval_main.jsonl")}
    assert len(base_ids) == 2 and not base_ids & {q.id for q in after + control}
    assert all(q.answer == 1 and len(q.options) == 4 for q in after + control)

    # Tệp đánh giá có đúng các trường của eval_main.jsonl
    keys = set(json.loads((base / "eval_main.jsonl").read_text(encoding="utf-8").splitlines()[0]))
    for name in (EVAL_AFTER, EVAL_CONTROL):
        assert all(set(json.loads(l)) == keys for l in (out / name).read_text(encoding="utf-8").splitlines())

    groups = json.loads((out / GROUPS).read_text(encoding="utf-8"))
    q = groups["questions"]
    assert set(q) == {x.id for x in after + control}
    assert q["thpt-2025-thamkhao-lichsu-x-q001"] == {
        "file": "doi_chung", "period": 0, "published": "2024-10-18", "family": "thpt", "exam": "thpt-2025-tham_khao",
        "exam_kind": "tham_khao", "exam_code": "x", "subject": "Lịch sử", "year": 2025, "near_dup_of": ""}
    assert {i: (v["file"], v["period"], v["family"]) for i, v in q.items() if v["period"] >= 1} == {
        "thpt-2025-chinhthuc-lichsu-0801-q001": ("sau_moc", 1, "thpt"),
        "thpt-2025-chinhthuc-lichsu-0801-q002": ("sau_moc", 1, "thpt"),
        "dgnl-dhqghcm-2026-minhhoa-lichsu-x-q001": ("sau_moc", 1, "dgnl-dhqghcm"),
        "thpt-2026-chinhthuc-lichsu-0802-q001": ("sau_moc", 2, "thpt")}
    assert groups["base"]["n"] == 2 and len(groups["base"]["sha256"]) == 64
    blob = json.dumps(groups, ensure_ascii=False)                # tệp nhóm không được chứa nội dung đề
    assert "Câu tự đặt" not in blob and "phương án" not in blob

    # Bản ghi đầy đủ: cả câu có hình, mang trường period
    full = [json.loads(l) for l in (out / QUESTIONS_NEW).read_text(encoding="utf-8").splitlines()]
    assert len(full) == 7 and sum(bool(r["has_image"]) for r in full) == 1
    assert all(r["source"] == "tu_so_hoa" and r["period"] in (0, 1, 2) for r in full)

    assert (stats["n_new_records"], stats["n_new_eval"], stats["n_after"], stats["n_control"], stats["n_near_cut"]) == (7, 6, 4, 2, 0)
    assert stats["excluded"] == {"has_image": 1, "needs_atlas": 0, "dup_of": 0}
    assert stats["by_period"] == {"0": 2, "1": 3, "2": 1}
    assert {m: d["n"] for m, d in stats["after_cutoff"].items()} == {"gemma-4-E2B": 4, "qwen3.5": 1}
    assert list(stats["by_exam"]) == ["thpt-2025-tham_khao", "dgnl-dhqghcm-2026-minh_hoa", "thpt-2025-chinh_thuc",
                                      "thpt-2026-chinh_thuc"]
    assert stats["by_exam"]["thpt-2025-chinh_thuc"] == {"period": 1, "family": "thpt", "n": 2,
                                                         "published": ["2025-06-27"], "by_subject": {"Lịch sử": 2}}
    assert stats["answer_counts"] == {"A": 0, "B": 6, "C": 0, "D": 0}
    assert json.loads((out / "stats.json").read_text(encoding="utf-8")) == stats
    text = format_summary(stats)
    assert "eval_sau_moc.jsonl): 4" in text and "cận trên của mốc" in text and "mốc công bố" in text

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["inputs"]) == 5 and set(manifest["outputs"]) == {EVAL_AFTER, EVAL_CONTROL, QUESTIONS_NEW, GROUPS}
    assert manifest["base"] == groups["base"]


def test_reproducible_bytes(dirs, tmp_path):
    raw, base, out = dirs
    build_after_cutoff(raw, base, out)
    build_after_cutoff(raw, base, tmp_path / "lan_hai")
    for name in (EVAL_AFTER, EVAL_CONTROL, QUESTIONS_NEW, GROUPS, "stats.json"):
        assert (out / name).read_bytes() == (tmp_path / "lan_hai" / name).read_bytes()


def test_refuses_when_old_questions_changed(dirs):
    raw, base, out = dirs
    rows = [dict(OLD_ROWS[0], input=OLD_ROWS[0]["input"].replace("$1+1$", "$1+2$")), OLD_ROWS[1]]
    write_old(raw, rows)                                         # một câu cũ bị sửa nội dung sau lần dựng gốc
    with pytest.raises(ValueError, match="1 câu đổi nội dung"):
        build_after_cutoff(raw, base, out)
    assert not out.exists()                                      # không ghi gì
    write_old(raw, OLD_ROWS[:1])                                 # một câu cũ biến mất
    with pytest.raises(ValueError, match="1 câu biến mất"):
        build_after_cutoff(raw, base, out)


def test_refuses_to_write_into_base(dirs):
    raw, base, _ = dirs
    with pytest.raises(ValueError, match="khác thư mục gốc"):
        build_after_cutoff(raw, base, base)


def test_near_cutoff_questions_are_left_out(dirs):
    raw, base, out = dirs
    (raw / "manual" / "thpt-2025-thamkhao-lichsu-y.txt").write_text(manual_file(
        "tham_khao", 2025, "2025-01", "y", ["Câu tự đặt công bố đúng tháng của mốc dữ liệu là gì?"]), encoding="utf-8")
    stats = build_after_cutoff(raw, base, out)
    assert stats["n_near_cut"] == 1 and stats["near_cut_ids"] == ["thpt-2025-thamkhao-lichsu-y-q001"]
    ids = {q.id for name in (EVAL_AFTER, EVAL_CONTROL) for q in load_jsonl(out / name)}
    assert "thpt-2025-thamkhao-lichsu-y-q001" not in ids and len(ids) == 6
    full = {json.loads(l)["id"]: json.loads(l) for l in (out / QUESTIONS_NEW).read_text(encoding="utf-8").splitlines()}
    assert full["thpt-2025-thamkhao-lichsu-y-q001"]["period"] is None


def test_cli(dirs, capsys):
    raw, base, out = dirs
    main(["--raw", str(raw), "--base", str(base), "--out", str(out)])
    printed = capsys.readouterr().out
    assert "eval_main.jsonl làm gốc: 2 câu, giữ nguyên" in printed and (out / EVAL_AFTER).exists()
