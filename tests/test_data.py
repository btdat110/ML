"""Kiểm thử phần dữ liệu D1: lược đồ, chuẩn hóa, bộ chuyển đổi, khử trùng lặp, robots.txt.

Mọi câu hỏi trong tệp này là câu TỰ ĐẶT, viết theo đúng định dạng của từng nguồn, để test
không phụ thuộc mạng và không chép nội dung đề thật. Luật robots.txt của moet.gov.vn bên dưới
là bản chép lại tệp thật tải ngày 26/11/2026.

Chạy:  python -m pytest tests/test_data.py -q
"""

import json
import math
import unicodedata
import urllib.robotparser
from collections import Counter
from pathlib import Path

import pytest

from src.data.adapters import from_vigetext, from_vnhsge
from src.data.build import DEFAULT_LEVEL_CUTS, assign_levels_by_position, build
from src.data.check_manual import _ranges, check_text, main as check_main, show_question
from src.data.dedup import (
    answers_agree, content_key, dedup_text, mark_exact_duplicates, mark_near_duplicates,
    resolve_provenance,
)
from src.data.fetch import RobotsRules
from src.data.levels import cohen_kappa, draw_sample, format_score, main as levels_main, score
from src.data.normalize import (
    coarse_level_by_position, detect_flags, normalize_text, parse_answer_key, parse_template,
    split_stem_options, strip_question_label, template_to_records,
)
from src.data.schema import (
    canonical_subject, coarse_level, date_bounds, eligible_for_main_eval, is_after_cutoff, make_id,
    new_record, to_mcq_dict, validate_record, within_subject_qnum,
)
from src.data.stats import format_summary, summarize_dataset
from src.eval.mcq import load_jsonl


def rec(**kw):
    """Bản ghi hợp lệ tối thiểu, ghi đè bằng tham số."""
    base = dict(
        question="Thủ đô của Việt Nam là thành phố nào?",
        options=["Huế", "Hà Nội", "Đà Nẵng", "Cần Thơ"], answer="B",
        subject="Địa lí", year=2023, exam_type="thpt", exam_kind="chinh_thuc",
        exam_code="301", qnum=1, published="2023", source="ViGEText_17to23",
    )
    base.update(kw)
    return new_record(**base)


# --------------------------------------------------------------------------------------
# Lược đồ
# --------------------------------------------------------------------------------------

def test_canonical_subject_aliases():
    assert canonical_subject("mathematics") == "Toán"
    assert canonical_subject("civic education") == "Giáo dục công dân"
    assert canonical_subject("  Vật  lý ") == "Vật lí"
    assert canonical_subject("Hoá học") == "Hóa học"
    assert canonical_subject("Chem") == "Hóa học"
    with pytest.raises(ValueError):
        canonical_subject("Thể dục")


def test_make_id():
    assert make_id("thpt", 2023, "chinh_thuc", "Toán", 7, "101") == "thpt-2023-chinhthuc-toan-101-q007"
    assert make_id("thpt", 2020, "chinh_thuc", "Vật lí", 17, "203", exam_round=1) \
        == "thpt-2020r1-chinhthuc-vatli-203-q017"
    assert make_id("thpt", 2017, "minh_hoa", "Toán", 2) == "thpt-2017-minhhoa-toan-x-q002"
    assert make_id("dgnl", 2026, "minh_hoa", "Tiếng Việt", 1, organizer="dhqghcm") \
        == "dgnl-dhqghcm-2026-minhhoa-tiengviet-x-q001"


def test_within_subject_qnum():
    # Tập đề tổ hợp: Vật lí 1–40, Hóa học 41–80, Sinh học 81–120 (tương tự Sử, Địa, GDCD)
    assert [within_subject_qnum("Vật lí", q) for q in (1, 40)] == [1, 40]
    assert [within_subject_qnum("Hóa học", q) for q in (41, 80, 5)] == [1, 40, 5]
    assert [within_subject_qnum("Sinh học", q) for q in (81, 120)] == [1, 40]
    assert [within_subject_qnum("Giáo dục công dân", q) for q in (103, 23)] == [23, 23]
    assert within_subject_qnum("Địa lí", 41) == 1 and within_subject_qnum("Lịch sử", 40) == 40
    assert within_subject_qnum("Toán", 45) == 45 and within_subject_qnum("Tiếng Anh", 50) == 50


def test_date_bounds():
    assert [d.isoformat() for d in date_bounds("2026")] == ["2026-01-01", "2026-12-31"]
    assert [d.isoformat() for d in date_bounds("2024-02")] == ["2024-02-01", "2024-02-29"]
    assert [d.isoformat() for d in date_bounds("2026-06-12")] == ["2026-06-12", "2026-06-12"]
    for bad in ("26/11/2026", "2026-6", ""):
        with pytest.raises(ValueError):
            date_bounds(bad)


@pytest.mark.parametrize("published, cutoff, expected", [
    ("2026-06-12", "2026-03", True),     # đề chính thức 2026 so với mốc của Qwen3.5
    ("2025-06-26", "2025-01", True),     # đề chính thức 2025 so với mốc của Gemma 4
    ("2024-10-18", "2025-01", False),    # đề tham khảo 2025 công bố từ 10/2024: TRƯỚC mốc
    ("2025-02", "2025-01", True),
    ("2025-01-31", "2025-01", False),    # cùng tháng với mốc: không chắc chắn nên coi là trước
    ("2026-03-15", "2026-03", False),
    ("2025", "2025-01", False),          # chỉ ghi năm: có thể là tháng 1, coi là trước
    ("2026", "2026-03", False),
    ("2023", "2025-01", False),
    ("", "2025-01", False),              # không rõ ngày: coi là mô hình có thể đã thấy
])
def test_is_after_cutoff_is_conservative(published, cutoff, expected):
    assert is_after_cutoff(published, cutoff) is expected


def test_validate_record_ok_and_errors():
    assert validate_record(rec()) == []
    assert "cần đúng 4 phương án" in validate_record(rec(options=["a", "b", "c"]))
    assert "có phương án rỗng" in validate_record(rec(options=["a", " ", "c", "d"]))
    assert "có hai phương án giống hệt nhau" in validate_record(rec(options=["a", "a", "c", "d"]))
    assert any("đáp án" in e for e in validate_record(rec(answer="E")))
    assert any("ngày" in e.lower() for e in validate_record(rec(published="26/11/2026")))
    assert any("level_source" in e for e in validate_record(rec(level="NB")))
    assert validate_record(rec(level="NB", level_source="thu_cong")) == []
    assert any("mức độ" in e for e in validate_record(rec(level="dễ", level_source="thu_cong")))
    r = rec()
    del r["published"]
    assert validate_record(r) == ["thiếu trường published"]


def test_validate_requires_month_from_2024():
    assert any("ít nhất tới tháng" in e for e in validate_record(rec(year=2026, published="2026")))
    assert validate_record(rec(year=2026, published="2026-06")) == []
    assert validate_record(rec(year=2023, published="2023")) == []


def test_empty_question_needs_context():
    opts = ["heat", "meat", "dead", "seat"]
    assert any("rỗng" in e for e in validate_record(rec(question="", options=opts)))
    assert validate_record(rec(question="", options=opts, context="Chọn từ có phần gạch chân phát âm khác.")) == []


def test_to_mcq_dict_merges_context_and_loads(tmp_path):
    r = rec(context="Đọc đoạn văn sau.", question="Ý chính là gì?")
    d = to_mcq_dict(r)
    assert d["question"] == "Đọc đoạn văn sau.\n\nÝ chính là gì?"
    assert set(d) == {"id", "question", "options", "answer", "subject", "year", "level", "shuffle_ok"}
    path = tmp_path / "q.jsonl"
    path.write_text(json.dumps(d, ensure_ascii=False) + "\n", encoding="utf-8")
    (q,) = load_jsonl(path)                      # đọc được bằng đúng hàm của A1
    assert q.id == r["id"] and q.answer == 1 and q.options[1] == "Hà Nội"


def test_eligible_for_main_eval():
    assert eligible_for_main_eval(rec())
    assert not eligible_for_main_eval(rec(has_image=True))
    assert not eligible_for_main_eval(rec(needs_atlas=True))
    assert not eligible_for_main_eval(rec(dup_of="x"))
    assert eligible_for_main_eval(rec(mentions_figure=True, near_dup_of="x"))   # chỉ là cờ mềm


# --------------------------------------------------------------------------------------
# Chuẩn hóa văn bản
# --------------------------------------------------------------------------------------

def test_normalize_text_nfc_and_whitespace():
    composed = "Tiếng Việt"
    decomposed = unicodedata.normalize("NFD", composed)
    assert composed != decomposed                          # khác byte dù nhìn giống nhau
    assert normalize_text(decomposed) == composed
    assert normalize_text("  a  b\t\tc \r\n\r\n\r\n\r\n d​ ") == "a b c\n\nd"


def test_strip_question_label():
    assert strip_question_label("Câu 12. Nội dung") == "Nội dung"
    assert strip_question_label("CÂU 3: Nội dung") == "Nội dung"
    assert strip_question_label("Question 5. What?") == "What?"
    assert strip_question_label("1) The volume") == "The volume"
    assert strip_question_label("2.5 mol khí") == "2.5 mol khí"     # không ăn nhầm số thập phân


STEM = "Thủ đô của Việt Nam là thành phố nào?"
OPTS = ["Huế", "Hà Nội", "Đà Nẵng", "Cần Thơ"]


@pytest.mark.parametrize("text", [
    f"{STEM}\nA. Huế\nB. Hà Nội\nC. Đà Nẵng\nD. Cần Thơ",                 # mỗi phương án một dòng
    f"{STEM}\nA. Huế\t\nB. Hà Nội\nC. Đà Nẵng\t\nD. Cần Thơ",             # kiểu của VNHSGE
    f"{STEM}\nA. Huế\tB. Hà Nội\tC. Đà Nẵng\tD. Cần Thơ",                 # cùng dòng, cách bằng tab
    f"{STEM}\nA. Huế    B. Hà Nội    C. Đà Nẵng    D. Cần Thơ",           # cùng dòng, nhiều dấu cách
    f"{STEM} A. Huế B. Hà Nội C. Đà Nẵng D. Cần Thơ",                     # dính liền một dòng
    f"{STEM}\nA) Huế\nB) Hà Nội\nC) Đà Nẵng\nD) Cần Thơ",                 # dùng dấu ngoặc
    f"{STEM}\r\nA.Huế\r\nB.Hà Nội\r\nC.Đà Nẵng\r\nD.Cần Thơ",             # thiếu dấu cách, CRLF
])
def test_split_layouts(text):
    assert split_stem_options(text) == (STEM, OPTS)


def test_split_option_ending_with_letter_and_period():
    # "Vitamin A." ở cuối phương án trông giống nhãn "A."
    want = ["Vitamin A.", "Vitamin C.", "Vitamin D.", "Vitamin E."]
    stem = "Thiếu vitamin nào gây bệnh quáng gà?"
    assert split_stem_options(f"{stem}\nA. Vitamin A.\nB. Vitamin C.\nC. Vitamin D.\nD. Vitamin E.") == (stem, want)
    assert split_stem_options(f"{stem}\nA. Vitamin A. B. Vitamin C. C. Vitamin D. D. Vitamin E.") == (stem, want)


def test_split_stem_mentions_point_a():
    # "… vuông tại A. Biết …" trong thân câu hỏi không phải nhãn phương án
    stem = "Cho tam giác ABC vuông tại A. Biết AB = 3, AC = 4. Độ dài BC bằng"
    assert split_stem_options(f"{stem}\nA. 5\nB. 6\nC. 7\nD. 8") == (stem, ["5", "6", "7", "8"])


def test_split_keeps_latex():
    text = "Nếu $\\int_0^1{f(x)\\,dx}=2$ thì $\\int_0^1{3f(x)\\,dx}$ bằng\nA. $6$\nB. $5$\nC. $3$\nD. $2$"
    stem, opts = split_stem_options(text)
    assert stem == "Nếu $\\int_0^1{f(x)\\,dx}=2$ thì $\\int_0^1{3f(x)\\,dx}$ bằng"
    assert opts == ["$6$", "$5$", "$3$", "$2$"]


@pytest.mark.parametrize("text", [
    "Câu hỏi không có phương án nào.",
    "Hỏi?\nA. một\nB. hai\nC. ba",                    # thiếu D
    "Hỏi?\nB. hai\nA. một\nD. bốn\nC. ba",            # sai thứ tự
    "Hỏi?\nA. một\nB.\nC. ba\nD. bốn",                # phương án rỗng
    "Hỏi?\nA. một\nB) hai\nC. ba\nD) bốn",            # lẫn hai kiểu dấu
])
def test_split_returns_none_when_not_parseable(text):
    assert split_stem_options(text) is None


def test_detect_flags():
    f = detect_flags("Căn cứ vào Atlat Địa lí Việt Nam trang 15, cho biết tỉnh nào giáp biển?")
    assert f == {"needs_atlas": True, "mentions_figure": False}
    assert detect_flags("Hình vẽ bên là đồ thị của hàm số nào?")["mentions_figure"]
    assert detect_flags("Cho bảng biến thiên như sau")["mentions_figure"]
    assert detect_flags(STEM, OPTS) == {"needs_atlas": False, "mentions_figure": False}


def test_coarse_level_by_position():
    cb, ph = DEFAULT_LEVEL_CUTS
    assert (cb, ph) == (0.60, 0.75)
    # Đề 40 câu: câu 1–24 cơ bản, 25–30 để trống, 31–40 phân hóa
    got = [coarse_level_by_position(q, 40, cb, ph) for q in (1, 24, 25, 30, 31, 40)]
    assert got == ["CB", "CB", "", "", "PH", "PH"]
    # Đề 50 câu: câu 1–30 cơ bản, 31–37 để trống, 38–50 phân hóa
    got = [coarse_level_by_position(q, 50, cb, ph) for q in (30, 31, 37, 38, 50)]
    assert got == ["CB", "", "", "PH", "PH"]
    assert [coarse_level_by_position(q, 40, 0.7, 0.7) for q in (28, 29)] == ["CB", "PH"]   # không có vùng giữa
    for bad in ((0.75, 0.6), (0.0, 0.5), (0.6, 1.0)):
        with pytest.raises(ValueError):
            coarse_level_by_position(1, 40, *bad)
    with pytest.raises(ValueError):
        coarse_level_by_position(41, 40, cb, ph)


def test_coarse_level_mapping_and_validation():
    assert [coarse_level(x) for x in ("NB", "TH", "CB", "VD", "VDC", "PH", "")] \
        == ["CB", "CB", "CB", "PH", "PH", "PH", ""]
    assert validate_record(rec(level="CB", level_source="vi_tri")) == []
    assert validate_record(rec(level="PH", level_source="thu_cong")) == []
    assert any("mức độ" in e for e in validate_record(rec(level="TB", level_source="vi_tri")))


# --------------------------------------------------------------------------------------
# Tệp đề gõ tay
# --------------------------------------------------------------------------------------

def test_parse_answer_key():
    assert parse_answer_key("1B 2C 3A") == {1: "B", 2: "C", 3: "A"}
    assert parse_answer_key("1.B, 2.C; 10-d") == {1: "B", 2: "C", 10: "D"}
    assert parse_answer_key("BCAD bd") == {1: "B", 2: "C", 3: "A", 4: "D", 5: "B", 6: "D"}


TEMPLATE = """\
ĐỀ TỰ ĐẶT ĐỂ THỬ ĐƯỜNG ỐNG (không phải đề thật)
@exam_type: dgnl
@kind: minh_hoa
@year: 2026
@organizer: dhqghcm
@published: 2026-01-20
@source_url: https://example.org/de.pdf
@answers: 1B 2A 3A 5D

@subject: Tiếng Việt
@section: Sử dụng ngôn ngữ
Câu 1. Từ nào dưới đây là từ láy?
A. học hành
B. lung linh
C. sách vở
D. bàn ghế

@subject: Tiếng Anh
@context
Read the passage and choose the best answer.
The cat sat on the mat. It was warm.
@end
Câu 2. What does "It" refer to?
A. The mat
B. The passage
C. The cat
D. The answer
Câu 3: Where did the cat sit?
A. On the mat    B. On the bed    C. On the roof    D. On the chair
@nocontext

@subject: Toán
Câu 4. Hình vẽ bên là đồ thị của hàm số nào?
A. $y = x$
B. $y = x^2$
C. $y = x^3$
D. $y = 2x$
@answer: C
@flags: image
Câu 5. Giá trị của $2 + 3$ bằng
A. $4$
B. $6$
C. $7$
D. $5$
@level: NB
Câu 6. Câu tự luận, không phải trắc nghiệm 4 phương án.
@skip
Câu 7. Xét hai mệnh đề (1) và (2). Khẳng định nào đúng?
A. Chỉ (1) đúng
B. Chỉ (2) đúng
C. Cả A và B đều sai
D. Cả (1) và (2) đều đúng
@answer: D
------ HẾT ------
Thí sinh không được sử dụng tài liệu.
"""


def test_parse_template_full():
    meta, qs, errors = parse_template(TEMPLATE)
    assert errors == []
    assert meta["exam_type"] == "dgnl" and meta["published"] == "2026-01-20"
    assert [q["qnum"] for q in qs] == [1, 2, 3, 4, 5, 7]              # câu 6 bị @skip
    assert [q["subject"] for q in qs] == ["Tiếng Việt", "Tiếng Anh", "Tiếng Anh", "Toán", "Toán", "Toán"]
    assert [q["answer"] for q in qs] == ["B", "A", "A", "C", "D", "D"]
    ctx = "Read the passage and choose the best answer.\nThe cat sat on the mat. It was warm."
    assert [q["context"] for q in qs] == ["", ctx, ctx, "", "", ""]
    assert qs[2]["options"] == ["On the mat", "On the bed", "On the roof", "On the chair"]
    assert qs[3]["flags"] == {"image"} and qs[4]["level"] == "NB"
    assert qs[5]["options"][3] == "Cả (1) và (2) đều đúng"            # dòng HẾT không dính vào D


def test_template_to_records():
    records, errors = template_to_records(TEMPLATE)
    assert errors == [] and len(records) == 6
    assert all(validate_record(r) == [] for r in records)
    by_q = {r["qnum"]: r for r in records}
    assert by_q[1]["id"] == "dgnl-dhqghcm-2026-minhhoa-tiengviet-x-q001"
    assert by_q[1]["section"] == "Sử dụng ngôn ngữ" and by_q[1]["source"] == "tu_so_hoa"
    assert by_q[4]["has_image"] and by_q[4]["mentions_figure"] and not by_q[5]["has_image"]
    assert (by_q[5]["level"], by_q[5]["level_source"]) == ("NB", "thu_cong")
    assert by_q[7]["shuffle_ok"] is False and by_q[1]["shuffle_ok"] is True   # "Cả A và B"
    assert to_mcq_dict(by_q[2])["question"].endswith('It was warm.\n\nWhat does "It" refer to?')


def test_template_errors_are_reported_not_guessed():
    text = TEMPLATE.replace("@published: 2026-01-20\n", "")
    records, errors = template_to_records(text)
    assert records == [] and "thiếu chỉ dẫn cấp đề @published" in errors

    records, errors = template_to_records(TEMPLATE.replace("@kind: minh_hoa", "@kind: minhhoa"))
    assert records == [] and any("@kind không hợp lệ" in e for e in errors)

    text = TEMPLATE.replace("D. bàn ghế\n", "").replace("@answers: 1B 2A 3A 5D", "@answers: 1B 2A 5D")
    records, errors = template_to_records(text)
    assert "câu 1: không tách được 4 phương án" in errors
    assert "câu 3: thiếu đáp án hoặc đáp án không hợp lệ" in errors
    assert sorted(r["qnum"] for r in records) == [2, 4, 5, 7]         # câu lỗi bị bỏ, không đoán

    _, _, errors = parse_template(TEMPLATE.replace("@end\n", ""))
    assert "khối @context chưa đóng bằng @end" in errors
    _, _, errors = parse_template(TEMPLATE.replace("@flags: image", "@flags: image, hinh"))
    assert any("cờ không hợp lệ" in e for e in errors)
    _, _, errors = parse_template(TEMPLATE.replace("Câu 5.", "Câu 4.").replace("5D", "4D"))
    assert errors == ["câu 4: số câu bị lặp"]
    _, qs, errors = parse_template(TEMPLATE.replace("@subject: Tiếng Việt\n", ""))
    assert "câu 1: chưa khai báo @subject" in errors and 1 not in [q["qnum"] for q in qs]


# --------------------------------------------------------------------------------------
# Bộ chuyển đổi
# --------------------------------------------------------------------------------------

VIGE_INPUT = "Giá trị của $1+1$ bằng\nA. $1$\nB. $2$\nC. $3$\nD. $4$"


def test_from_vigetext_ids_and_fields():
    r, why = from_vigetext({"id": "2022_actual_mathematics_101_1", "input": VIGE_INPUT, "target": "B"})
    assert why is None and validate_record(r) == []
    assert r["id"] == "thpt-2022-chinhthuc-toan-101-q001"
    assert (r["question"], r["options"], r["answer"]) == ("Giá trị của $1+1$ bằng", ["$1$", "$2$", "$3$", "$4$"], "B")
    assert (r["published"], r["source"], r["source_id"]) == ("2022", "ViGEText_17to23", "2022_actual_mathematics_101_1")

    r, _ = from_vigetext({"id": "2020-R1_actual_physics_203_17", "input": VIGE_INPUT, "target": "a"})
    assert r["id"] == "thpt-2020r1-chinhthuc-vatli-203-q017" and r["exam_round"] == 1 and r["answer"] == "A"
    r, _ = from_vigetext({"id": "2017_illustrated_mathematics_NaN_2", "input": VIGE_INPUT, "target": "B"})
    assert r["id"] == "thpt-2017-minhhoa-toan-x-q002" and r["exam_code"] == ""
    r, _ = from_vigetext({"id": "2017_experimental_chemistry_NaN_9", "input": VIGE_INPUT, "target": "B"})
    assert r["exam_kind"] == "thu_nghiem" and r["subject"] == "Hóa học"
    # Đề tổ hợp: nguồn đánh số theo tập đề (GDCD là câu 81–120), lược đồ dùng số thứ tự trong môn
    r, _ = from_vigetext({"id": "2017_sample_civic education_003_103", "input": VIGE_INPUT, "target": "D"})
    assert r["subject"] == "Giáo dục công dân" and r["qnum"] == 23
    assert r["id"] == "thpt-2017-thamkhao-gdcd-x-q023"            # đề không chính thức: id không chứa mã đề
    assert r["exam_code"] == "003" and r["source_id"].endswith("_103")   # giá trị gốc vẫn giữ lại
    r, _ = from_vigetext({"id": "2019_actual_chemistry_201_45", "input": VIGE_INPUT, "target": "A"})
    assert r["id"] == "thpt-2019-chinhthuc-hoahoc-201-q005"
    r, _ = from_vigetext({"id": "2020-R2_sample_physics_NaN_5", "input": VIGE_INPUT, "target": "A"})
    assert r["id"] == "thpt-2020-thamkhao-vatli-x-q005" and r["exam_round"] == 2


def test_from_vigetext_flags_and_rejects():
    atlas = "Căn cứ vào Atlat Địa lí Việt Nam trang 15, tỉnh nào giáp biển?\nA. Hà Giang\nB. Nghệ An\nC. Lào Cai\nD. Kon Tum"
    r, _ = from_vigetext({"id": "2021_actual_geography_301_41", "input": atlas, "target": "B"})
    assert r["needs_atlas"] and not eligible_for_main_eval(r)

    for row, fragment in [
        ({"id": "khong_dung_mau", "input": VIGE_INPUT, "target": "B"}, "id không đúng mẫu"),
        ({"id": "2022_practice_mathematics_101_1", "input": VIGE_INPUT, "target": "B"}, "loại đề lạ"),
        ({"id": "2022_actual_music_101_1", "input": VIGE_INPUT, "target": "B"}, "Không nhận ra tên môn"),
        ({"id": "2022_actual_mathematics_101_1", "input": "Chỉ có câu hỏi", "target": "B"}, "không tách được"),
        ({"id": "2022_actual_mathematics_101_1", "input": VIGE_INPUT, "target": "E"}, "đáp án không hợp lệ"),
    ]:
        r, why = from_vigetext(row)
        assert r is None and fragment in why


def vnhsge_item(n=1, image="", choice="D"):
    return {
        "ID": f"MET_His_IE_2023_{n}", "Image_Question": image,
        "Question": f"Câu {n}. Sự kiện thứ {n} diễn ra vào năm nào?\nA. 1945.\t\nB. 1954.\nC. 1975.\t\nD. 1986.",
        "Choice": choice, "Image_Answer": "", "Explanation": "Lời giải (không dùng).",
    }


def test_from_vnhsge():
    r, why = from_vnhsge(vnhsge_item(), "MET_His_IE_2023")
    assert why is None and validate_record(r) == []
    assert r["id"] == "thpt-2023-thamkhao-lichsu-x-q001"
    assert r["question"] == "Sự kiện thứ 1 diễn ra vào năm nào?"       # đã bỏ nhãn "Câu 1."
    assert r["options"] == ["1945.", "1954.", "1975.", "1986."] and r["answer"] == "D"
    assert "Explanation" not in r and "lời giải" not in json.dumps(r, ensure_ascii=False).lower()

    r, _ = from_vnhsge({**vnhsge_item(7), "ID": "MET_Math_OE_2019_101_7"}, "MET_Math_OE_2019_101")
    assert r["id"] == "thpt-2019-chinhthuc-toan-101-q007"
    r, _ = from_vnhsge(vnhsge_item(image="MET_His_IE_2023/image001.png"), "MET_His_IE_2023")
    assert r["has_image"] and not eligible_for_main_eval(r)
    # Tên tệp có thật trong kho: thiếu ký hiệu IE/OE nhưng có mã đề -> đề chính thức, có ghi chú
    r, why = from_vnhsge({**vnhsge_item(5), "ID": "MET_Civ_2022_301_5"}, "MET_Civ_2022_301")
    assert why is None and r["id"] == "thpt-2022-chinhthuc-gdcd-301-q005" and "IE/OE" in r["notes"]


def test_from_vnhsge_english_splits_instruction_and_passage():
    passage = ("Read the following passage and mark the letter A, B, C, or D to indicate the correct word "
               "that best fits each of the numbered blanks.\nCats are (28) _______ animals. They (29) _______ a lot.")
    def item(n, tail):
        return {**vnhsge_item(n), "ID": f"MET_Eng_OE_2021_401_{n}", "Choice": "A",
                "Question": f"{passage}\nQuestion {n}:{tail}"}
    r28, why = from_vnhsge(item(28, "\nA. quiet\nB. quite\nC. quit\nD. quietly"), "MET_Eng_OE_2021_401")
    r29, _ = from_vnhsge(item(29, "\nA. sleep\nB. sleeps\nC. slept\nD. sleeping"), "MET_Eng_OE_2021_401")
    assert why is None and validate_record(r28) == []
    assert r28["context"].endswith("They (29) _______ a lot.") and r28["question"] == "Question 28:"
    assert r28["options"] == ["quiet", "quite", "quit", "quietly"]
    assert to_mcq_dict(r28)["question"].endswith("a lot.\n\nQuestion 28:")      # mô hình vẫn thấy số chỗ trống
    r39, _ = from_vnhsge(item(39, " What is the passage mainly about?\nA. Cats\nB. Dogs\nC. Birds\nD. Fish"),
                         "MET_Eng_OE_2021_401")
    assert r39["question"] == "What is the passage mainly about?"                # có chữ thì bỏ nhãn
    # Hai câu của cùng một đoạn văn không bị coi là gần giống nhau chỉ vì chung đoạn văn
    records = [r28, r29, r39]
    assert mark_exact_duplicates(records) == 0 and mark_near_duplicates(records) == 0
    # Câu chỉ có 4 phương án, không có chỉ dẫn nào: không trả lời được, loại
    bare = {**vnhsge_item(2), "Question": "Question 2:\nA. practise\nB. include\nC. arrive\nD. accept"}
    r, why = from_vnhsge(bare, "MET_Eng_OE_2020_401")
    assert r is None and "không có câu hỏi hay chỉ dẫn" in why
    # Môn tiếng Việt: nhãn "Câu N." ở đầu, không có ngữ cảnh
    r, _ = from_vnhsge(vnhsge_item(), "MET_His_IE_2023")
    assert r["context"] == "" and r["question"] == "Sự kiện thứ 1 diễn ra vào năm nào?"


def test_from_vnhsge_rejects_practice_exams_and_bad_rows():
    for name in ("Math_12", "Bio_41", "Eng_22.1"):                     # đề luyện tập, không phải của Bộ
        r, why = from_vnhsge(vnhsge_item(), name)
        assert r is None and "không phải đề của Bộ" in why
    r, why = from_vnhsge(vnhsge_item(), "MET_Lit_OE_2019")              # Ngữ văn: tự luận
    assert r is None and "tự luận" in why
    r, why = from_vnhsge(vnhsge_item(), "MET_Civ_2022")                 # không rõ loại đề, không có mã đề
    assert r is None and "không ghi loại đề" in why
    r, why = from_vnhsge(vnhsge_item(choice=""), "MET_His_IE_2023")
    assert r is None and "đáp án không hợp lệ" in why
    # Lỗi có thật ở nguồn: chỉ dẫn của nhóm câu kế tiếp dính vào sau phương án D
    glued = {**vnhsge_item(), "Question": "Câu 1. He declined.\nA. confirmed\nB. refused\nC. criticised\n"
                                          "D. accepted\nMark the letter A, B, C, or D on your answer sheet."}
    r, why = from_vnhsge(glued, "MET_Eng_OE_2020_402")
    assert r is None and "xuống dòng" in why
    r, why = from_vigetext({"id": "2022_actual_mathematics_101_1", "target": "B",
                            "input": "Hỏi?\nA. $1$\nB. $2$\nC. $3$\nD. $4$\nD. bốn"})
    assert r is None and "xuống dòng" in why


def test_template_joins_wrapped_option_lines():
    text = TEMPLATE.replace("B. lung linh\n", "B. lung\n   linh\n")
    records, errors = template_to_records(text)
    assert errors == [] and records[0]["options"][1] == "lung linh"
    r, why = from_vnhsge({**vnhsge_item(), "Question": "Câu 1. Viết đoạn văn."}, "MET_His_IE_2023")
    assert r is None and "không tách được" in why


# --------------------------------------------------------------------------------------
# Khử trùng lặp
# --------------------------------------------------------------------------------------

def test_dedup_text():
    assert dedup_text("Hoà  bình.") == dedup_text("hòa bình") == "hoabinh"      # hai cách đặt dấu
    assert dedup_text("Đường thẳng $d$") == "duongthangd"
    assert dedup_text("$\\left( x+1 \\right)$") == dedup_text("(x+1)")
    assert dedup_text("$\\int_0^2{f(x)\\,dx}$") == dedup_text("$\\int_0^2{f(x)dx}$")
    assert dedup_text("\\leftarrow") != dedup_text("arrow")                     # không cắt nhầm lệnh khác
    assert dedup_text("x = 4") != dedup_text("x = 5")


def test_content_key_ignores_option_order_only():
    a = rec()
    b = rec(options=["Cần Thơ", "Đà Nẵng", "Hà Nội", "Huế"], answer="C", exam_code="303", qnum=9)
    c = rec(options=["Huế", "Hà Nội", "Đà Nẵng", "Hải Phòng"])
    assert content_key(a) == content_key(b) != content_key(c)
    assert content_key(rec(question="", context="x")) != content_key(rec(question="", context="y"))


def test_resolve_provenance_keeps_priority_source():
    a = rec(source="VNHSGE", question="Bản gõ kiểu thứ nhất: $8a^3$?")
    b = rec(source="ViGEText_17to23", question="Bản gõ kiểu thứ hai: 8a^3?")
    c = rec(source="tu_so_hoa", qnum=2)
    assert a["id"] == b["id"] != c["id"]
    kept, dropped, check = resolve_provenance([a, b, c])
    assert sorted(r["source"] for r in kept) == ["ViGEText_17to23", "tu_so_hoa"]
    assert [(r["source"], why) for r, why in dropped] == [("VNHSGE", "trùng nguồn gốc với bản của ViGEText_17to23")]
    assert check == {"n_shared": 1, "n_answer_conflict": 0}
    assert b["cross_checked"] is True and c["cross_checked"] is False     # b được hai nguồn xác nhận


def test_answers_agree_compares_content_not_letters():
    base = rec()                                                          # đáp án B = "Hà Nội"
    # Nguồn kia xếp phương án khác thứ tự (B và C đổi chỗ) nhưng vẫn chỉ đúng "Hà Nội"
    swapped = rec(options=["Huế.", "Đà Nẵng.", "Hà Nội.", "Cần Thơ."], answer="C", source="VNHSGE")
    assert answers_agree(base, swapped)
    # Cùng chữ cái B nhưng nội dung ở B khác nhau: mâu thuẫn dù chữ cái trùng
    assert not answers_agree(base, rec(options=["Huế", "Đà Nẵng", "Hà Nội", "Cần Thơ"], answer="B"))
    assert not answers_agree(base, rec(answer="C"))                       # cùng thứ tự, khác chữ cái
    # Công thức gõ khác kiểu, cùng vị trí: không so được nội dung nên tin theo chữ cái
    tex = rec(options=["$\\frac{15}{3}$", "$\\frac{17}{4}$", "$\\frac{7}{4}$", "$\\frac{15}{4}$"], answer="D")
    plain = rec(options=["15/3", "17/4", "7/4", "15/4"], answer="D", source="VNHSGE")
    assert answers_agree(tex, plain) and not answers_agree(tex, {**plain, "answer": "A"})


def test_resolve_provenance_drops_both_when_answers_conflict():
    a = rec(source="VNHSGE", answer="B")
    b = rec(source="ViGEText_17to23", answer="C")          # cùng câu, hai nguồn ghi đáp án khác nhau
    c = rec(source="ViGEText_17to23", qnum=2)
    kept, dropped, check = resolve_provenance([a, b, c])
    assert [r["id"] for r in kept] == [c["id"]]
    assert check == {"n_shared": 1, "n_answer_conflict": 1}
    assert {why for _, why in dropped} == {"các nguồn ghi đáp án khác nhau (ViGEText_17to23: C, VNHSGE: B)"}


def test_mark_exact_duplicates():
    a = rec(exam_code="303", qnum=9, options=["Cần Thơ", "Đà Nẵng", "Hà Nội", "Huế"], answer="C")
    b = rec(exam_code="301", qnum=1)
    c = rec(exam_kind="tham_khao", exam_code="")          # cùng nội dung, nhưng là đề tham khảo
    d = rec(question="Câu khác hẳn?", qnum=2)
    assert mark_exact_duplicates([a, b, c, d]) == 2
    assert b["dup_of"] == "" and a["dup_of"] == b["id"] == c["dup_of"]     # giữ đề chính thức, id nhỏ hơn
    assert d["dup_of"] == "" and a["content_key"] == b["content_key"] != d["content_key"]


def test_mark_near_duplicates_labels_but_keeps():
    q = "Trong các phát biểu sau về quá trình quang hợp ở thực vật bậc cao, phát biểu nào là đúng nhất?"
    opts = ["Xảy ra ở ti thể của tế bào", "Xảy ra ở lục lạp của tế bào", "Không cần ánh sáng", "Thải ra khí nitơ"]
    a = rec(subject="Sinh học", question=q, options=opts, exam_code="201", qnum=3)
    b = rec(subject="Sinh học", question=q.replace("đúng nhất", "đúng"), options=opts, exam_code="202", qnum=8)
    c = rec(subject="Sinh học", question="Bào quan nào tổng hợp prôtêin?", qnum=5,
            options=["Ribôxôm", "Lizôxôm", "Không bào", "Trung thể"])
    d = rec(subject="Vật lí", question=q.replace("đúng nhất", "hợp lí"), options=opts, qnum=3)   # khác môn: không so
    records = [a, b, c, d]
    assert mark_exact_duplicates(records) == 0
    assert mark_near_duplicates(records) == 1
    assert (a["near_dup_of"], b["near_dup_of"], c["near_dup_of"], d["near_dup_of"]) == ("", a["id"], "", "")
    assert all(eligible_for_main_eval(r) for r in records)           # gần giống không bị loại
    again = [dict(r) for r in records]
    mark_near_duplicates(again)
    assert [r["near_dup_of"] for r in again] == [r["near_dup_of"] for r in records]   # tái lập được


def test_near_duplicates_respect_threshold():
    a = rec(subject="Toán", question="Nếu $\\int_0^2 f(x)\\,dx = 4$ thì $\\int_0^2 [f(x) + 2]\\,dx$ bằng",
            options=["$6$", "$8$", "$4$", "$2$"], exam_code="101", qnum=1)
    b = rec(subject="Toán", question="Nếu $\\int_0^2 f(x)\\,dx = 5$ thì $\\int_0^2 [f(x) + 2]\\,dx$ bằng",
            options=["$7$", "$9$", "$5$", "$3$"], exam_code="102", qnum=1)
    assert content_key(a) != content_key(b)          # khác con số: là hai câu khác nhau
    assert mark_near_duplicates([a, b], threshold=0.99) == 0
    assert mark_near_duplicates([a, b], threshold=0.5) == 1


# --------------------------------------------------------------------------------------
# Thống kê
# --------------------------------------------------------------------------------------

def test_summarize_dataset():
    records, _ = template_to_records(TEMPLATE)
    records.append(rec())                                     # một câu THPT 2023
    mark_exact_duplicates(records)
    s = summarize_dataset(records)
    assert s["n_total"] == 7 and s["n_main_eval"] == 6 and s["excluded"]["has_image"] == 1
    assert s["by_subject"] == {"Tiếng Anh": 2, "Tiếng Việt": 1, "Toán": 2, "Địa lí": 1}
    assert s["by_exam_type"] == {"dgnl": 5, "thpt": 1} and s["by_year"] == {"2023": 1, "2026": 5}
    assert s["review"]["shuffle_not_ok"] == 1
    assert sum(s["answer_counts"].values()) == 6
    # Đề công bố 20/1/2026: sau mốc 1/2025 của Gemma 4, nhưng trước mốc 3/2026 của Qwen3.5
    assert s["after_cutoff"]["gemma-4-E2B"]["n"] == 5 and s["after_cutoff"]["qwen3.5"]["n"] == 0
    assert "dùng cho đánh giá chính: 6" in format_summary(s)
    assert summarize_dataset([])["n_main_eval"] == 0          # không lỗi khi chưa có dữ liệu


# --------------------------------------------------------------------------------------
# robots.txt
# --------------------------------------------------------------------------------------

MOET_ROBOTS = """\
User-agent: *
Disallow: /data/
Disallow: /lib/
Disallow: /packages/
Disallow: /publish/
Disallow: /3rdparty/
Disallow: /portals/
Disallow: /pages/
Disallow: /1/
Disallow: /content/download/
Disallow: /*.pdf$
Disallow: /*.gif$
Disallow: /*.doc$
Disallow: /*.docx$
Disallow: /*.xls$
Disallow: /*.xlsx$
Disallow: /*.PDF$
Disallow: /*.GIF$
Disallow: /*.DOC$
Disallow: /*.DOCX$
Disallow: /*.XLS$
Disallow: /*.XLSX$
Disallow: /*.txt$
Disallow: /*.TXT$
"""


def test_robots_moet_blocks_pdf_downloads():
    rules = RobotsRules(MOET_ROBOTS)
    assert rules.allowed("/tintuc/de-thi-2026/dap-an-toan.pdf") == (False, "Disallow: /*.pdf$")
    assert rules.allowed("/van-ban/DE_THI.PDF")[0] is False
    assert rules.allowed("/content/download/123/dapan")[0] is False
    assert rules.allowed("/tintuc/Pages/tin-tong-hop.aspx") == (True, "không có luật nào khớp")
    assert rules.allowed("/")[0] is True
    assert rules.allowed("/tai-lieu.pdf?x=1")[0] is True          # `$` chỉ khớp khi đường dẫn KẾT THÚC bằng .pdf


def _stdlib_parser(text):
    std = urllib.robotparser.RobotFileParser()
    std.parse(text.splitlines())
    return std


def test_robots_agrees_with_stdlib_on_wildcard_rules():
    """Đối chiếu với thư viện chuẩn trên luật có `*` và `$`.

    `urllib.robotparser` chỉ hiểu `*` và `$` ở các bản Python mới (bản 3.14.5 trên máy cá nhân
    có hỗ trợ). Bản cũ hơn so khớp theo tiền tố và sẽ trả lời "được phép" cho tệp PDF của
    moet.gov.vn. Vì vậy mã của nhóm dùng bản tự cài, cho cùng kết quả trên mọi phiên bản; test
    này tự bỏ qua khi thư viện chuẩn của máy đang chạy chưa hỗ trợ.
    """
    if _stdlib_parser("User-agent: *\nDisallow: /*.pdf$\n").can_fetch("*", "/a/b.pdf"):
        pytest.skip("urllib.robotparser của bản Python này chưa hiểu ký tự đại diện")
    std, ours = _stdlib_parser(MOET_ROBOTS), RobotsRules(MOET_ROBOTS)
    paths = [
        "/", "/tintuc/de-thi-2026/dap-an-toan.pdf", "/van-ban/DE_THI.PDF", "/a.Pdf", "/a.pdf/b",
        "/tai-lieu.pdf?x=1", "/content/download/123/dapan", "/content/downloads", "/data/x",
        "/database", "/tintuc/Pages/tin-tong-hop.aspx", "/pages/a", "/1/2", "/10", "/x.docx",
        "/x.doc", "/x.docm", "/thong-bao.txt", "/robots.txt",
    ]
    for path in paths:
        assert ours.allowed(path)[0] is std.can_fetch("*", path), path

    text = ("User-agent: *\nDisallow: /wp-admin/\nAllow: /wp-admin/admin-ajax.php\n"
            "Disallow: /*/print/\nAllow: /tin/*/print/ban-in$\n")
    std, ours = _stdlib_parser(text), RobotsRules(text)
    for path in ("/wp-admin/x", "/wp-admin/admin-ajax.php", "/a/print/", "/a/print/1", "/print/",
                 "/tin/a/print/ban-in", "/tin/a/print/ban-in-2", "/tin/print"):
        assert ours.allowed(path)[0] is std.can_fetch("*", path), path


def test_robots_agrees_with_stdlib_on_prefix_rules():
    text = "User-agent: *\nDisallow: /wp-admin/\nDisallow: /data/\nDisallow: /tim-kiem.htm\n"
    std = urllib.robotparser.RobotFileParser()
    std.parse(text.splitlines())
    ours = RobotsRules(text)
    for path in ("/", "/wp-admin/", "/wp-admin/x.php", "/data/a/b", "/database", "/tim-kiem.htm",
                 "/tim-kiem.html", "/bai-viet/data/", "/giao-duc/de-thi.htm"):
        assert ours.allowed(path)[0] is std.can_fetch("*", path), path


def test_robots_groups_precedence_and_edge_cases():
    text = (
        "﻿User-agent: *\nAllow: /\nDisallow: /wp-admin/\nAllow: /wp-admin/admin-ajax.php\n\n"
        "User-agent: Scrapy\nDisallow: /\n\n"
        "User-agent: SlowBot\nCrawl-delay: 10\n\n"
        "User-agent: OpenBot\nDisallow:\n"
    )
    rules = RobotsRules(text)
    assert rules.allowed("/wp-admin/options.php")[0] is False
    assert rules.allowed("/wp-admin/admin-ajax.php") == (True, "Allow: /wp-admin/admin-ajax.php")   # mẫu dài hơn thắng
    assert rules.allowed("/bai-viet", "edu-research-fetch/0.1")[0] is True
    assert rules.allowed("/bai-viet", "Scrapy/2.11")[0] is False       # nhóm riêng cho Scrapy
    assert rules.allowed("/wp-admin/", "SlowBot")[0] is True           # nhóm riêng không có luật cấm
    assert rules.allowed("/bat-ky", "OpenBot")[0] is True              # "Disallow:" rỗng = không cấm
    assert RobotsRules("").allowed("/x")[0] is True                    # không có robots.txt
    assert RobotsRules("<!DOCTYPE html><html>trang lỗi</html>").allowed("/x")[0] is True
    assert RobotsRules("User-agent: *\nDisallow: /a\nAllow: /a").allowed("/a")[0] is True   # bằng nhau: Allow thắng


# --------------------------------------------------------------------------------------
# Dựng bộ dữ liệu từ đầu đến cuối
# --------------------------------------------------------------------------------------

@pytest.fixture
def raw_dir(tmp_path):
    raw = tmp_path / "raw"
    (raw / "vigetext").mkdir(parents=True)
    (raw / "vnhsge" / "Dataset" / "eval" / "History").mkdir(parents=True)
    (raw / "manual").mkdir()
    rows = [
        {"id": "2022_actual_mathematics_101_1", "input": VIGE_INPUT, "target": "B"},
        # cùng đề, cùng số câu với câu 1 của tệp VNHSGE bên dưới, nhưng gõ khác
        {"id": "2023_sample_history_NaN_1", "target": "D",
         "input": "Sự kiện thứ nhất diễn ra vào năm nào?\nA. 1945\nB. 1954\nC. 1975\nD. 1986"},
        {"id": "2022_actual_mathematics_101_2", "input": "Dòng hỏng, không có phương án", "target": "A"},
    ]
    (raw / "vigetext" / "test.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    items = [vnhsge_item(1), vnhsge_item(2, image="MET_His_IE_2023/image001.png")]
    # tệp JSON của VNHSGE có thể mang BOM
    (raw / "vnhsge" / "Dataset" / "eval" / "History" / "MET_His_IE_2023.json").write_text(
        json.dumps(items, ensure_ascii=False), encoding="utf-8-sig")
    (raw / "vnhsge" / "Dataset" / "eval" / "History" / "His_3.json").write_text("[]", encoding="utf-8")
    (raw / "manual" / "dgnl_hcm_2026.txt").write_text(TEMPLATE, encoding="utf-8")
    return raw


def test_build_end_to_end(raw_dir, tmp_path):
    out = tmp_path / "processed"
    stats = build(raw_dir, out)

    questions = [json.loads(l) for l in (out / "questions.jsonl").read_text(encoding="utf-8").splitlines()]
    rejects = [json.loads(l) for l in (out / "rejects.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(questions) == 9 and len({q["id"] for q in questions}) == 9
    assert all(validate_record(q) == [] for q in questions)
    assert [q["id"] for q in questions] == sorted(q["id"] for q in questions)        # thứ tự cố định

    # Câu lịch sử 2023 có ở cả hai nguồn: giữ bản ViGEText, loại bản VNHSGE
    his = [q for q in questions if q["id"] == "thpt-2023-thamkhao-lichsu-x-q001"]
    assert len(his) == 1 and his[0]["source"] == "ViGEText_17to23" and his[0]["cross_checked"]
    assert stats["build"]["n_shared_between_sources"] == 1 == stats["build"]["n_cross_checked"]
    assert stats["build"]["n_answer_conflict_between_sources"] == 0
    assert sorted(r["reason"] for r in rejects) == [
        "không tách được 4 phương án", "trùng nguồn gốc với bản của ViGEText_17to23"]

    main = load_jsonl(out / "eval_main.jsonl")
    assert len(main) == 7 == stats["n_main_eval"]                 # 9 câu trừ 2 câu có hình
    assert stats["excluded"]["has_image"] == 2 and stats["build"]["n_rejected"] == 2
    assert stats["by_source"] == {"ViGEText_17to23": 2, "tu_so_hoa": 5}

    by_id = {q["id"]: q for q in questions}
    math = by_id["thpt-2022-chinhthuc-toan-101-q001"]
    assert (math["n_exam"], math["level"], math["level_source"]) == (50, "CB", "vi_tri")
    assert by_id["dgnl-dhqghcm-2026-minhhoa-toan-x-q005"]["level_source"] == "thu_cong"   # nhãn tay giữ nguyên
    assert by_id["dgnl-dhqghcm-2026-minhhoa-tiengviet-x-q001"]["level"] == ""            # không đoán cho ĐGNL
    assert stats["build"]["n_levels_by_position"] == {"CB": 3, "PH": 0, "giua": 0}
    assert stats["build"]["level_cuts"] == [0.6, 0.75]
    assert stats["by_level"] == {"": 4, "CB": 2, "NB": 1} and stats["by_level_source"] == {"": 4, "thu_cong": 1, "vi_tri": 2}
    assert stats["subject_level"]["Toán"] == {"CB": 2, "PH": 0, "": 1}        # nhãn tay NB được quy về CB

    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert sorted(i["path"] for i in manifest["inputs"]) == [
        "manual/dgnl_hcm_2026.txt", "vigetext/test.jsonl", "vnhsge/Dataset/eval/History/MET_His_IE_2023.json"]
    assert all(len(i["sha256"]) == 64 for i in manifest["inputs"])
    assert json.loads((out / "stats.json").read_text(encoding="utf-8"))["n_main_eval"] == 7


def test_build_is_reproducible_and_levels_optional(raw_dir, tmp_path):
    s1 = build(raw_dir, tmp_path / "a")
    s2 = build(raw_dir, tmp_path / "b")
    for name in ("questions.jsonl", "eval_main.jsonl", "rejects.jsonl"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    assert s1 == s2
    s3 = build(raw_dir, tmp_path / "c", level_cuts=None)                # tắt ước lượng mức độ
    assert s3["build"]["n_levels_by_position"] == {} and s3["by_level"] == {"": 6, "NB": 1}


def test_assign_levels_scope():
    gdcd = rec(subject="Giáo dục công dân", year=2017, exam_kind="tham_khao", qnum=103, n_exam=40)   # câu 23 của phần GDCD
    mid = rec(subject="Lịch sử", qnum=27, n_exam=40)
    hard = rec(subject="Toán", qnum=45, n_exam=50)
    eng = rec(subject="Tiếng Anh", qnum=50, n_exam=50)                  # đề Tiếng Anh không xếp theo độ khó
    new = rec(subject="Toán", year=2025, published="2025-06", qnum=12, n_exam=12)   # đề từ 2025: không gắn
    dgnl = rec(exam_type="dgnl", organizer="dhqghcm", subject="Toán", qnum=100, n_exam=120)
    manual = rec(subject="Toán", qnum=50, n_exam=50, level="TH", level_source="thu_cong")
    records = [gdcd, mid, hard, eng, new, dgnl, manual]
    assert assign_levels_by_position(records) == {"CB": 1, "PH": 1, "giua": 1}
    assert (gdcd["level"], gdcd["level_source"]) == ("CB", "vi_tri")           # 23/40 = 0,575
    assert (mid["level"], mid["level_source"]) == ("", "")                     # vùng giữa: để trống
    assert (hard["level"], hard["level_source"]) == ("PH", "vi_tri")
    assert eng["level"] == new["level"] == dgnl["level"] == ""
    assert (manual["level"], manual["level_source"]) == ("TH", "thu_cong")     # không ghi đè nhãn tay


# --------------------------------------------------------------------------------------
# Mẫu gắn nhãn tay và hệ số kappa
# --------------------------------------------------------------------------------------

def test_cohen_kappa_hand_computed():
    # Ví dụ kinh điển: 50 đối tượng; cả hai "có" 20, cả hai "không" 15, A có/B không 5, A không/B có 10.
    # p_o = 35/50 = 0,7;  p_e = 0,5*0,6 + 0,5*0,4 = 0,5;  kappa = (0,7 - 0,5)/(1 - 0,5) = 0,4
    a = ["c"] * 20 + ["k"] * 15 + ["c"] * 5 + ["k"] * 10
    b = ["c"] * 20 + ["k"] * 15 + ["k"] * 5 + ["c"] * 10
    assert cohen_kappa(a, b) == pytest.approx(0.4)
    assert cohen_kappa(a, a) == pytest.approx(1.0)
    assert cohen_kappa(["c", "k"] * 10, ["k", "c"] * 10) == pytest.approx(-1.0)     # luôn trái ngược
    assert cohen_kappa(["c", "c", "k", "k"], ["c", "k", "c", "k"]) == pytest.approx(0.0)   # độc lập
    # Một nhãn chiếm đa số: trùng 90% nhưng kappa thấp, vì gắn bừa cũng trùng nhiều
    a = ["CB"] * 18 + ["PH", "CB"]
    b = ["CB"] * 18 + ["CB", "PH"]
    assert sum(x == y for x, y in zip(a, b)) / 20 == 0.9 and cohen_kappa(a, b) == pytest.approx(-1 / 19)
    assert math.isnan(cohen_kappa(["CB"] * 5, ["CB"] * 5))            # không xác định
    with pytest.raises(ValueError):
        cohen_kappa(["CB"], ["CB", "PH"])


def level_pool():
    """60 câu có nhãn vị trí: 2 môn × (20 CB + 10 PH), cộng vài câu không được phép vào mẫu."""
    pool = []
    for subject, code in (("Lịch sử", "301"), ("Toán", "101")):
        for q in range(1, 21):
            pool.append(rec(subject=subject, exam_code=code, qnum=q, n_exam=40, question=f"Câu dễ {subject} {q}?",
                            level="CB", level_source="vi_tri"))
        for q in range(31, 41):
            pool.append(rec(subject=subject, exam_code=code, qnum=q, n_exam=40, question=f"Câu khó {subject} {q}?",
                            level="PH", level_source="vi_tri"))
    pool.append(rec(subject="Toán", exam_code="101", qnum=25, n_exam=40))                              # chưa có nhãn
    pool.append(rec(subject="Toán", exam_code="102", qnum=1, level="NB", level_source="thu_cong"))     # nhãn tay
    pool.append(rec(subject="Toán", exam_code="103", qnum=1, level="CB", level_source="vi_tri", has_image=True))
    return pool


def test_draw_sample_is_stratified_blind_and_reproducible():
    pool = level_pool()
    sheet, key = draw_sample(pool, per_cell=8, seed=12)
    assert len(sheet) == len(key) == 32                                # 2 môn × 2 mức × 8 câu
    assert Counter((k["mon"], k["proxy_level"]) for k in key) == {
        ("Lịch sử", "CB"): 8, ("Lịch sử", "PH"): 8, ("Toán", "CB"): 8, ("Toán", "PH"): 8}
    # Phiếu không lộ vị trí: không có id, năm, số câu, nhãn vị trí
    assert set(sheet[0]) == {"row", "mon", "cau_hoi", "A", "B", "C", "D", "dap_an", "level"}
    assert all(row["level"] == "" for row in sheet)
    assert [r["row"] for r in sheet] == [k["row"] for k in key] == list(range(1, 33))
    by_id = {r["id"]: r for r in pool}
    assert all(by_id[k["id"]]["question"] == s["cau_hoi"] for s, k in zip(sheet, key))
    assert all(by_id[k["id"]]["level_source"] == "vi_tri" and not by_id[k["id"]]["has_image"] for k in key)
    levels_in_order = [k["proxy_level"] for k in key]
    assert levels_in_order != sorted(levels_in_order)                  # đã xáo, không xếp theo ô
    assert draw_sample(list(reversed(pool)), 8, 12) == (sheet, key)    # không phụ thuộc thứ tự đầu vào
    assert draw_sample(pool, 8, 13)[1] != key                          # seed khác thì mẫu khác
    assert len(draw_sample(pool, per_cell=50)[0]) == 60                # ô không đủ câu thì lấy hết


def test_score_annotations():
    key = [{"row": i, "id": f"q{i}", "proxy_level": "CB" if i <= 6 else "PH", "mon": "Toán" if i % 2 else "Lịch sử"}
           for i in range(1, 11)]
    # dòng:      1     2     3     4     5     6    |  7     8      9     10
    a = ["NB", "TH", "NB", "TH", "VD", "NB",   "VD", "VDC", "TH", ""]
    b = ["NB", "NB", "TH", "VD", "VD", "nb ",  "VDC", "VDC", "VD", "VD"]
    sheet_a = [{"row": str(i + 1), "level": x} for i, x in enumerate(a)]
    sheet_b = [{"row": str(i + 1), "level": x} for i, x in enumerate(b)]
    r = score(key, sheet_a, sheet_b)
    assert (r["n_rows"], r["n_scored"], r["n_dropped"]) == (10, 9, 1)          # dòng 10: người A bỏ trống
    assert r["annotators"]["agree_4"] == {"k": 4, "n": 9}                      # dòng 1, 5, 6, 8
    assert r["annotators"]["agree_2"] == {"k": 7, "n": 9}                      # khác ở dòng 4 và 9
    # 2 mức: A = CB×6 (1,2,3,4,6,9), PH×3;  B = CB×4 (1,2,3,6), PH×5.  p_e = (6*4 + 3*5)/81 = 39/81
    assert r["annotators"]["kappa_2"] == pytest.approx((7 / 9 - 39 / 81) / (1 - 39 / 81))
    # Hai người cùng chọn ở 7 dòng: 1,2,3,6 (CB), 5,7,8 (PH). Nhãn vị trí sai ở dòng 5 (vị trí CB, người PH)
    pc = r["proxy_vs_consensus"]
    assert (pc["k"], pc["n"]) == (6, 7)
    assert pc["by_proxy_level"] == {"CB": {"k": 4, "n": 5}, "PH": {"k": 2, "n": 2}}
    assert pc["by_subject"] == {"Lịch sử": {"k": 3, "n": 3}, "Toán": {"k": 3, "n": 4}}
    assert r["proxy_vs_a"]["k"] == 7 and r["proxy_vs_b"]["k"] == 7 and r["proxy_vs_a"]["n"] == 9
    with pytest.raises(ValueError):
        score(key, [{"row": "1", "level": ""}], sheet_b)


def test_score_accepts_two_level_labels():
    key = [{"row": i, "id": f"q{i}", "proxy_level": "CB" if i <= 3 else "PH", "mon": "Toán"} for i in range(1, 7)]
    def sheet(labels):
        return [{"row": str(i + 1), "level": x} for i, x in enumerate(labels)]
    # Cả hai người gắn thẳng CB/PH: chấm được ở 2 mức, không có số liệu 4 mức
    r = score(key, sheet(["CB", "CB", "PH", "PH", "PH", "cb"]), sheet(["CB", "CB", "CB", "PH", "PH", "PH"]))
    assert r["n_scored"] == 6 and r["annotators"]["agree_4"] is None and r["annotators"]["kappa_4"] is None
    assert r["annotators"]["agree_2"] == {"k": 4, "n": 6}
    assert r["proxy_vs_consensus"]["k"] == 4 and r["proxy_vs_consensus"]["n"] == 4      # dòng 1, 2, 4, 5
    assert "4 mức" not in format_score(r) and "2 mức: trùng 4/6" in format_score(r)
    # Một người gắn 4 mức, người kia gắn 2 mức: vẫn so được ở 2 mức
    r = score(key, sheet(["NB", "TH", "VD", "VDC", "VD", "NB"]), sheet(["CB", "CB", "CB", "PH", "PH", "PH"]))
    assert r["annotators"]["agree_4"] is None and r["annotators"]["agree_2"] == {"k": 4, "n": 6}
    # Nhãn lạ thì dòng đó bị loại chứ không đoán
    r = score(key, sheet(["CB", "dễ", "PH", "PH", "PH", "PH"]), sheet(["CB"] * 3 + ["PH"] * 3))
    assert (r["n_scored"], r["n_dropped"]) == (5, 1)


def test_levels_cli_roundtrip(tmp_path, capsys):
    data = tmp_path / "questions.jsonl"
    data.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in level_pool()) + "\n", encoding="utf-8")
    out = tmp_path / "annotation"
    levels_main(["sample", "--data", str(data), "--out", str(out), "--per-cell", "5", "--seed", "12"])
    assert "Đã rút 20 câu" in capsys.readouterr().out
    import csv
    with open(out / "phieu_gan_nhan.csv", encoding="utf-8-sig", newline="") as f:
        sheet = list(csv.DictReader(f))
    with open(out / "khoa_mau.csv", encoding="utf-8-sig", newline="") as f:
        key = {k["row"]: k for k in csv.DictReader(f)}
    assert len(sheet) == 20 and "id" not in sheet[0] and "qnum" not in sheet[0]
    # Người A gắn đúng theo nhãn vị trí; người B gắn giống A trừ 2 dòng đầu
    for name, flip in (("a.csv", 0), ("b.csv", 2)):
        rows = []
        for i, row in enumerate(sheet):
            level = "NB" if key[row["row"]]["proxy_level"] == "CB" else "VD"
            if i < flip:
                level = "VD" if level == "NB" else "NB"
            rows.append({**row, "level": level})
        with open(out / name, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sheet[0]))
            w.writeheader()
            w.writerows(rows)
    result = tmp_path / "ket_qua.json"
    levels_main(["score", "--key", str(out / "khoa_mau.csv"), "--a", str(out / "a.csv"), "--b", str(out / "b.csv"),
                 "--out", str(result)])
    text = capsys.readouterr().out
    assert "Hai người gắn nhãn với nhau, 2 mức: trùng 18/20 = 90.0%" in text
    assert "Nhãn vị trí so với nhãn hai người cùng chọn: 18/18 = 100.0%" in text
    assert json.loads(result.read_text(encoding="utf-8"))["proxy_vs_a"] == {"k": 20, "n": 20, "kappa": 1.0}


# --------------------------------------------------------------------------------------
# Lệnh kiểm tra tệp gõ tay và các tệp mẫu
# --------------------------------------------------------------------------------------

TEMPLATES = Path(__file__).resolve().parents[1] / "data" / "templates"


def test_example_file_is_clean():
    """Tệp ví dụ phát cho người gõ phải đọc được, không lỗi, không cảnh báo."""
    report = check_text((TEMPLATES / "vi_du.txt").read_text(encoding="utf-8"))
    assert report["errors"] == [] and report["warnings"] == []
    s = report["summary"]
    assert s["n_questions"] == 10 and s["skipped"] == [(10, "câu trả lời ngắn")]
    assert s["by_subject"] == {"Tiếng Việt": 2, "Tiếng Anh": 3, "Toán": 2, "Vật lí": 1, "Hóa học": 2}
    assert (s["n_image"], s["n_noshuffle"], s["n_context"]) == (1, 1, 4)
    assert s["suggested_filename"] == "dgnl-dhqghcm-2026-minhhoa-nhieumon-x.txt"
    by_q = {r["qnum"]: r for r in report["records"]}
    assert by_q[4]["question"] == "Question 4:" and "(4) _______" in by_q[4]["context"]   # bài điền từ
    assert by_q[5]["question"] == "Question 5:" and by_q[5]["options"][0] == "want\\underline{ed}"
    assert by_q[6]["context"] == "" and by_q[2]["context"].startswith("Đọc câu sau")       # @nocontext
    assert by_q[8]["level"] == "TH" and by_q[11]["notes"].startswith("ví dụ về ghi chú")
    assert not by_q[11]["shuffle_ok"] and by_q[9]["question"].count("\n") == 4            # (a), (b), (c) mỗi ý một dòng
    assert "(3) _______" in show_question(report, 3) and "Question 3:" in show_question(report, 3)
    assert show_question(report, 10) == "Không có câu 10 trong các câu đọc được."


def test_blank_templates_report_errors_instead_of_crashing():
    for name in ("mau_thpt.txt", "mau_dgnl.txt"):
        report = check_text((TEMPLATES / name).read_text(encoding="utf-8"))
        assert report["summary"]["n_questions"] == 0
        assert "thiếu chỉ dẫn cấp đề @year" in report["errors"]
        assert "chỉ dẫn @subject để trống" in report["errors"]


def test_check_text_warnings():
    text = (
        "@exam_type: thpt\n@kind: chinh_thuc\n@year: 2026\n@subject: Vật lí\n@code: 0201\n"
        "@published: 2022-06\n@answers: 1A 2B 3C 5A 9D\n"
        "Câu 1. Vật có khối lượng $2,5~\\pu{kg}$ thì có trọng lượng xấp xỉ\nA. $25~\\pu{N}$\nB. $2~\\pu{N}$\nC. $5~\\pu{N}$\nD. $50~\\pu{N}$\n"
        "Câu 2. Đồ thị như hình bên biểu diễn đại lượng nào?\nA. Vận tốc.\nB. Gia tốc.\nC. Lực.\nD. Công.\n"
        "Câu 3. Đơn vị của lực là\nA. niutơn\nB. jun\nC. oát\nD. paxcan\n"
        "Câu 5. Đơn vị của công là\nA. jun\nB. niutơn\nC. oát\nD. paxcan\n"
    )
    report = check_text(text)
    assert report["errors"] == [] and report["summary"]["n_questions"] == 4
    w = "\n".join(report["warnings"])
    assert "thiếu @source_url" in w
    assert "@published (2022-06) lệch xa @year (2026)" in w
    assert "@answers có đáp án cho câu 9" in w                 # có đáp án mà không có câu
    assert "nhảy số câu: không thấy câu 4" in w
    assert "câu 2 có nhắc tới hình/bảng/biểu đồ nhưng không gắn cờ image" in w
    assert "câu 2: phương án kết thúc bằng dấu chấm" in w
    assert "câu 1: số thập phân trong công thức dùng dấu phẩy" in w
    assert report["summary"]["suggested_filename"] == "thpt-2026-chinhthuc-vatli-0201.txt"


def test_check_text_errors():
    base = "@exam_type: dgnl\n@kind: minh_hoa\n@year: 2026\n@published: 2026\n@subject: Toán\n@answers: 1A\n"
    q = "Câu 1. $1+1$ bằng\nA. $2$\nB. $3$\nC. $4$\nD. $5$\n"
    report = check_text(base + q)                              # ĐGNL mà thiếu @organizer
    assert any("@organizer bắt buộc" in e for e in report["errors"]) and report["records"] == []
    report = check_text(base + "@organizer: dhqghn\n" + q)    # ngày công bố chỉ ghi năm
    assert report["errors"] == ["câu 1: đề từ 2024 phải ghi ngày công bố ít nhất tới tháng (YYYY-MM)"]
    report = check_text(base.replace("2026\n@subject", "2026-01\n@subject") + "@organizer: dhqghn\n" + q + "@level: khó\n")
    assert any("câu 1: mức độ không hợp lệ" in e for e in report["errors"])
    assert check_text("@exam_type: thpt\n@kind: chinh_thuc\n@year: 2026\n@published: 2026-06\n")["errors"] \
        == ["tệp chưa có câu hỏi nào đọc được"]


def test_combined_paper_2024_keeps_typed_numbers_in_messages():
    # Đề tổ hợp 2024: người gõ giữ số câu như trên đề (Hóa học là câu 41–80)
    text = (
        "@exam_type: thpt\n@kind: chinh_thuc\n@year: 2024\n@subject: Hóa học\n@code: 201\n"
        "@published: 2024-06\n@source_url: https://example.org/de.pdf\n@answers: 41B 42A\n"
        "Câu 41. Kim loại nào sau đây là kim loại kiềm?\nA. $\\ce{Fe}$\nB. $\\ce{Na}$\nC. $\\ce{Cu}$\nD. $\\ce{Al}$\n"
        "Câu 42. Chất nào sau đây là axit?\nA. $\\ce{HCl}$.\nB. $\\ce{NaOH}$.\nC. $\\ce{NaCl}$.\nD. $\\ce{KOH}$.\n"
    )
    report = check_text(text)
    assert report["errors"] == [] and report["typed"] == [41, 42]
    assert [r["qnum"] for r in report["records"]] == [1, 2]                 # lưu theo thứ tự trong môn
    assert report["records"][0]["id"] == "thpt-2024-chinhthuc-hoahoc-201-q001"
    assert report["records"][0]["n_exam"] == 40
    assert report["warnings"] == ["câu 42: phương án kết thúc bằng dấu chấm (quy ước: bỏ dấu chấm cuối)"]
    assert "hoahoc-201-q002" in show_question(report, 42)


def test_ranges_and_cli(tmp_path, capsys):
    assert _ranges([1, 2, 3, 7, 9, 10]) == "1–3, 7, 9–10" and _ranges([5]) == "5" and _ranges([]) == ""
    assert check_main([str(TEMPLATES / "vi_du.txt"), "--show", "6"]) == 0
    out = capsys.readouterr().out
    assert "đọc được, không có lỗi" in out and "Câu hỏi: Đạo hàm của hàm số $y=x^3$ là" in out
    bad = tmp_path / "hong.txt"
    bad.write_text("@exam_type: thpt\nCâu 1. Hỏi?\nA. một\nB. hai\n", encoding="utf-8")
    assert check_main([str(bad), str(TEMPLATES / "vi_du.txt")]) == 1
    assert "1/2 tệp không có lỗi." in capsys.readouterr().out


def test_rem_note_and_skip_reason():
    text = TEMPLATE.replace("@skip\n", "@skip: tự luận\n@rem: ghi chú tự do, bị bỏ qua\n") \
                   .replace("@level: NB\n", "@level: NB\n@note: đề gốc in mờ\n")
    meta, qs, errors = parse_template(text)
    assert errors == [] and meta["_skipped"] == [(6, "tự luận")]
    assert meta["_answer_key"] == {1: "B", 2: "A", 3: "A", 5: "D"}
    assert [q["note"] for q in qs if q["qnum"] == 5] == ["đề gốc in mờ"]
    records, _ = template_to_records(text)
    assert [r["notes"] for r in records if r["qnum"] == 5] == ["đề gốc in mờ"]
