"""D1 – Lược đồ dữ liệu cho một câu hỏi trắc nghiệm và các hàm kiểm tra hợp lệ.

Mỗi câu hỏi là một dict, lưu thành một dòng JSONL. Các trường
`id, question, options, answer, subject, year, level, shuffle_ok` trùng tên với lớp MCQ
ở src/eval/mcq.py, nên tệp xuất cho đánh giá đọc thẳng được bằng `load_jsonl`.

Ba nhóm thông tin:
  1. Nội dung:    question, options, answer, context (đoạn văn/chỉ dẫn dùng chung).
  2. Nhãn:        subject, year, level (môn, năm, mức độ) theo yêu cầu D1.
  3. Nguồn gốc:   kỳ thi, loại đề, mã đề, số câu, ngày công bố, nguồn lấy, giấy phép.
                  Ngày công bố (`published`) là căn cứ tách tập "sau mốc" ở D2.

Tệp này chỉ dùng thư viện chuẩn.
"""

from __future__ import annotations

import calendar
import datetime as dt
import re
from typing import Optional

LETTERS = "ABCD"

# --------------------------------------------------------------------------------------
# Bảng giá trị cho phép
# --------------------------------------------------------------------------------------

# Tên môn chuẩn -> mã ngắn dùng trong id
SUBJECTS = {
    "Toán": "toan",
    "Vật lí": "vatli",
    "Hóa học": "hoahoc",
    "Sinh học": "sinhhoc",
    "Lịch sử": "lichsu",
    "Địa lí": "diali",
    "Giáo dục công dân": "gdcd",                 # chương trình 2006, đề đến 2024
    "Giáo dục kinh tế và pháp luật": "gdktpl",   # chương trình 2018, đề từ 2025
    "Tiếng Anh": "tienganh",
    "Tin học": "tinhoc",
    "Công nghệ": "congnghe",
    # Các phần riêng của bài thi đánh giá năng lực
    "Tiếng Việt": "tiengviet",
    "Tư duy logic": "logic",
    "Khoa học": "khoahoc",
}

# Cách viết khác (chữ thường) -> tên chuẩn. Gồm tên tiếng Anh trong ViGEText và
# chữ viết tắt trong tên tệp của VNHSGE.
SUBJECT_ALIASES = {
    "toán": "Toán", "toán học": "Toán", "toan": "Toán", "mathematics": "Toán", "math": "Toán",
    "vật lí": "Vật lí", "vật lý": "Vật lí", "physics": "Vật lí", "phy": "Vật lí",
    "hóa học": "Hóa học", "hoá học": "Hóa học", "hóa": "Hóa học", "chemistry": "Hóa học",
    "chem": "Hóa học", "che": "Hóa học",
    "sinh học": "Sinh học", "sinh": "Sinh học", "biology": "Sinh học", "bio": "Sinh học",
    "lịch sử": "Lịch sử", "sử": "Lịch sử", "history": "Lịch sử", "his": "Lịch sử",
    "địa lí": "Địa lí", "địa lý": "Địa lí", "địa": "Địa lí", "geography": "Địa lí", "geo": "Địa lí",
    "giáo dục công dân": "Giáo dục công dân", "gdcd": "Giáo dục công dân",
    "civic education": "Giáo dục công dân", "civiceducation": "Giáo dục công dân",
    "civ": "Giáo dục công dân",
    "giáo dục kinh tế và pháp luật": "Giáo dục kinh tế và pháp luật",
    "gdkt&pl": "Giáo dục kinh tế và pháp luật", "gdktpl": "Giáo dục kinh tế và pháp luật",
    "tiếng anh": "Tiếng Anh", "english": "Tiếng Anh", "eng": "Tiếng Anh",
    "tin học": "Tin học", "công nghệ": "Công nghệ",
    "tiếng việt": "Tiếng Việt", "tư duy logic": "Tư duy logic", "logic": "Tư duy logic",
    "khoa học": "Khoa học",
}

EXAM_TYPES = ("thpt", "dgnl")     # thi tốt nghiệp THPT; đánh giá năng lực

# Loại đề. Chỉ `chinh_thuc` là đề dùng trong kỳ thi thật; ba loại còn lại do đơn vị tổ chức
# công bố TRƯỚC kỳ thi để thí sinh làm quen (năm 2017 Bộ công bố cả ba loại).
EXAM_KINDS = {
    "chinh_thuc": "chinhthuc",
    "tham_khao": "thamkhao",
    "minh_hoa": "minhhoa",
    "thu_nghiem": "thunghiem",
}

ORGANIZERS = {
    "bgddt": "Bộ Giáo dục và Đào tạo",
    "dhqghcm": "Đại học Quốc gia TP.HCM",
    "dhqghn": "Đại học Quốc gia Hà Nội",
    "dhbkhn": "Đại học Bách khoa Hà Nội",
    "dhsphn": "Trường Đại học Sư phạm Hà Nội",
}

# Mức độ nhận thức theo cách gọi trong ma trận đề: nhận biết, thông hiểu, vận dụng, vận dụng cao.
LEVELS = ("NB", "TH", "VD", "VDC")
# Hai mức gộp, dùng khi không đủ căn cứ để chia bốn mức:
# CB = cơ bản (nhận biết + thông hiểu), PH = phân hóa (vận dụng + vận dụng cao).
COARSE_LEVELS = ("CB", "PH")
# Mức độ lấy từ đâu: "" (chưa gắn), "vi_tri" (suy từ vị trí câu trong đề, chỉ là ước lượng),
# "thu_cong" (người gắn), "nguon" (nguồn dữ liệu có sẵn nhãn).
LEVEL_SOURCES = ("", "vi_tri", "thu_cong", "nguon")

FORMATS = ("mcq4",)               # hiện chỉ nhận trắc nghiệm 4 phương án, 1 đáp án đúng

# Giá trị mặc định của các trường không bắt buộc
DEFAULTS = {
    "context": "",            # đoạn văn hoặc chỉ dẫn dùng chung cho một nhóm câu
    "level": "",
    "level_source": "",
    "shuffle_ok": True,       # False nếu phương án nhắc tới vị trí ("Cả A và B")
    "exam_code": "",          # mã đề
    "exam_round": None,       # đợt thi (năm 2020, 2021 có hai đợt)
    "organizer": "bgddt",
    "n_exam": None,           # tổng số câu của đề gốc, để tính vị trí tương đối của câu
    "section": "",            # tên phần trong đề (dùng cho đề đánh giá năng lực)
    "format": "mcq4",
    "has_image": False,       # câu cần hình/đồ thị mà văn bản không chứa
    "needs_atlas": False,     # câu Địa lí yêu cầu tra Atlat
    "mentions_figure": False, # câu có nhắc "hình vẽ", "biểu đồ"...: cờ mềm để rà lại bằng mắt
    "source_id": "",          # mã của câu trong nguồn gốc
    "source_url": "",
    "license": "",
    "content_key": "",        # mã băm nội dung đã chuẩn hóa, dùng để tìm câu trùng
    "cross_checked": False,   # True nếu hai nguồn độc lập cùng ghi một đáp án cho câu này
    "dup_of": "",             # id của câu giữ lại nếu câu này trùng nội dung
    "near_dup_of": "",        # id đại diện của cụm câu gần giống (không tự loại)
    "notes": "",
}

REQUIRED = (
    "id", "question", "options", "answer", "subject", "year",
    "exam_type", "exam_kind", "qnum", "published", "source",
)


# --------------------------------------------------------------------------------------
# Tên môn và id
# --------------------------------------------------------------------------------------

def coarse_level(level: str) -> str:
    """Quy mọi nhãn mức độ về hai mức: "CB" (cơ bản), "PH" (phân hóa), hoặc "" nếu chưa gắn."""
    if level in ("NB", "TH", "CB"):
        return "CB"
    if level in ("VD", "VDC", "PH"):
        return "PH"
    return ""


def canonical_subject(name: str) -> str:
    """Đưa tên môn về dạng chuẩn. Báo lỗi nếu không nhận ra, để không âm thầm tạo môn mới."""
    key = re.sub(r"\s+", " ", name.strip()).lower()
    if key in SUBJECT_ALIASES:
        return SUBJECT_ALIASES[key]
    for canon in SUBJECTS:
        if canon.lower() == key:
            return canon
    raise ValueError(f"Không nhận ra tên môn: {name!r}")


# Đề tổ hợp của kỳ thi THPT 2017–2024 gồm ba môn in liền trong một tập 120 câu:
# Khoa học tự nhiên = Vật lí 1–40, Hóa học 41–80, Sinh học 81–120;
# Khoa học xã hội  = Lịch sử 1–40, Địa lí 41–80, Giáo dục công dân 81–120.
COMBINED_PAPER_OFFSET = {
    "Vật lí": 0, "Hóa học": 40, "Sinh học": 80,
    "Lịch sử": 0, "Địa lí": 40, "Giáo dục công dân": 80,
}


def within_subject_qnum(subject: str, qnum: int) -> int:
    """Quy số câu trong tập đề tổ hợp (1–120) về số thứ tự trong phần môn (1–40).

    Lược đồ dùng số thứ tự trong phần môn làm `qnum`, vì có nguồn đánh số theo tập đề, có
    nguồn đánh số theo môn; không quy về một mối thì cùng một câu sẽ mang hai id khác nhau.
    """
    offset = COMBINED_PAPER_OFFSET.get(subject, 0)
    return qnum - offset if offset < qnum <= offset + 40 else qnum


# Số câu của mỗi đề thi tốt nghiệp THPT giai đoạn 2017–2024: Toán và Ngoại ngữ 50 câu,
# mỗi môn thành phần của bài thi tổ hợp 40 câu.
THPT_OLD_FORMAT_N = {"Toán": 50, "Tiếng Anh": 50}
THPT_OLD_FORMAT_DEFAULT_N = 40


def fill_default_n_exam(rec: dict) -> dict:
    """Điền `n_exam` cho đề THPT 2017–2024 nếu nguồn không ghi. Sửa tại chỗ và trả về bản ghi."""
    if rec.get("exam_type") == "thpt" and isinstance(rec.get("year"), int) and rec["year"] <= 2024 \
            and not rec.get("n_exam"):
        rec["n_exam"] = THPT_OLD_FORMAT_N.get(rec.get("subject"), THPT_OLD_FORMAT_DEFAULT_N)
    return rec


def make_id(exam_type: str, year: int, exam_kind: str, subject: str, qnum: int,
            exam_code: str = "", exam_round: Optional[int] = None, organizer: str = "bgddt") -> str:
    """Tạo id từ nguồn gốc của câu hỏi, ví dụ `thpt-2023-chinhthuc-toan-101-q007`.

    Hai bản gõ lại của CÙNG một câu trong cùng một đề (lấy từ hai nguồn khác nhau) sẽ ra
    cùng id. Nhờ vậy phát hiện được câu trùng ngay cả khi công thức được gõ khác nhau.
    """
    parts = [exam_type]
    if exam_type != "thpt":
        parts.append(organizer)
    parts.append(f"{year}r{exam_round}" if exam_round else str(year))
    parts += [EXAM_KINDS[exam_kind], SUBJECTS[subject], exam_code or "x", f"q{int(qnum):03d}"]
    return "-".join(parts)


# --------------------------------------------------------------------------------------
# Ngày công bố và mốc dữ liệu của mô hình
# --------------------------------------------------------------------------------------

_DATE = re.compile(r"^(\d{4})(?:-(\d{2}))?(?:-(\d{2}))?$")


def date_bounds(s: str) -> tuple:
    """Khoảng ngày (sớm nhất, muộn nhất) mà một chuỗi ngày chưa đủ chi tiết có thể chỉ tới.

    "2026"       -> (2026-01-01, 2026-12-31)
    "2026-06"    -> (2026-06-01, 2026-06-30)
    "2026-06-12" -> (2026-06-12, 2026-06-12)
    """
    m = _DATE.match(s.strip())
    if not m:
        raise ValueError(f"Ngày không đúng dạng YYYY[-MM[-DD]]: {s!r}")
    y, mo, d = int(m.group(1)), m.group(2), m.group(3)
    if mo is None:
        return dt.date(y, 1, 1), dt.date(y, 12, 31)
    mo = int(mo)
    if d is None:
        return dt.date(y, mo, 1), dt.date(y, mo, calendar.monthrange(y, mo)[1])
    return dt.date(y, mo, int(d)), dt.date(y, mo, int(d))


def is_after_cutoff(published: str, cutoff: str) -> bool:
    """True nếu câu hỏi CHẮC CHẮN được công bố sau mốc dữ liệu của mô hình.

    So sánh theo hướng thận trọng: lấy ngày sớm nhất có thể của `published` so với ngày
    muộn nhất có thể của `cutoff`. Nhờ vậy ngày ghi thiếu chi tiết không bao giờ làm một
    câu bị xếp nhầm vào tập "mô hình chưa từng thấy".
    """
    if not published:
        return False
    return date_bounds(published)[0] > date_bounds(cutoff)[1]


def is_before_cutoff(published: str, cutoff: str) -> bool:
    """True nếu câu hỏi CHẮC CHẮN được công bố trước mốc dữ liệu của mô hình.

    Đối xứng với `is_after_cutoff`: lấy ngày muộn nhất có thể của `published` so với ngày sớm nhất có
    thể của `cutoff`. Một câu có thể không chắc trước mà cũng không chắc sau (công bố đúng tháng của
    mốc): cả hai hàm khi đó trả về False, và câu không được xếp vào phía nào."""
    if not published:
        return False
    return date_bounds(published)[1] < date_bounds(cutoff)[0]


# --------------------------------------------------------------------------------------
# Tạo và kiểm tra bản ghi
# --------------------------------------------------------------------------------------

def new_record(**fields) -> dict:
    """Điền giá trị mặc định cho các trường còn thiếu và sinh `id` nếu chưa có."""
    rec = dict(DEFAULTS)
    rec.update(fields)
    rec["options"] = list(rec.get("options", []))
    if "id" not in rec:
        rec["id"] = make_id(rec["exam_type"], rec["year"], rec["exam_kind"], rec["subject"],
                            rec["qnum"], rec["exam_code"], rec["exam_round"], rec["organizer"])
    return rec


def validate_record(rec: dict) -> list:
    """Trả về danh sách lỗi của một bản ghi (rỗng nếu hợp lệ)."""
    errors = []
    for key in REQUIRED:
        if key not in rec or rec[key] is None:
            errors.append(f"thiếu trường {key}")
    if errors:
        return errors

    opts = rec["options"]
    if not isinstance(opts, (list, tuple)) or len(opts) != len(LETTERS):
        errors.append(f"cần đúng {len(LETTERS)} phương án")
    else:
        if any(not isinstance(o, str) or not o.strip() for o in opts):
            errors.append("có phương án rỗng")
        elif len({o.strip() for o in opts}) < len(opts):
            errors.append("có hai phương án giống hệt nhau")
    if rec["answer"] not in tuple(LETTERS):
        errors.append(f"đáp án phải là một trong {LETTERS}: {rec['answer']!r}")
    # Câu chỉ gồm 4 phương án (ví dụ câu phát âm tiếng Anh) hợp lệ nếu có chỉ dẫn ở `context`
    if not rec["question"].strip() and not rec.get("context", "").strip():
        errors.append("câu hỏi rỗng và không có ngữ cảnh")
    if rec["subject"] not in SUBJECTS:
        errors.append(f"môn không thuộc danh mục: {rec['subject']!r}")
    if not isinstance(rec["year"], int) or not 2015 <= rec["year"] <= 2100:
        errors.append(f"năm không hợp lệ: {rec['year']!r}")
    if rec["exam_type"] not in EXAM_TYPES:
        errors.append(f"exam_type không hợp lệ: {rec['exam_type']!r}")
    if rec["exam_kind"] not in EXAM_KINDS:
        errors.append(f"exam_kind không hợp lệ: {rec['exam_kind']!r}")
    if rec.get("organizer", "bgddt") not in ORGANIZERS:
        errors.append(f"organizer không hợp lệ: {rec.get('organizer')!r}")
    if not isinstance(rec["qnum"], int) or rec["qnum"] < 1:
        errors.append(f"số câu không hợp lệ: {rec['qnum']!r}")
    elif rec.get("n_exam") and rec["qnum"] > rec["n_exam"]:
        errors.append(f"số câu {rec['qnum']} vượt quá số câu của đề ({rec['n_exam']})")
    if rec.get("level", "") not in LEVELS + COARSE_LEVELS + ("",):
        errors.append(f"mức độ không hợp lệ: {rec.get('level')!r}")
    if rec.get("level_source", "") not in LEVEL_SOURCES:
        errors.append(f"level_source không hợp lệ: {rec.get('level_source')!r}")
    if rec.get("level") and not rec.get("level_source"):
        errors.append("có mức độ nhưng không ghi nguồn của nhãn (level_source)")
    if rec.get("format", "mcq4") not in FORMATS:
        errors.append(f"format không hợp lệ: {rec.get('format')!r}")
    try:
        earliest, latest = date_bounds(rec["published"])
    except ValueError as e:
        errors.append(str(e))
    else:
        # Từ 2024 trở đi ngày công bố quyết định câu thuộc tập trước hay sau mốc dữ liệu,
        # nên phải ghi ít nhất tới tháng.
        if isinstance(rec["year"], int) and rec["year"] >= 2024 and earliest.month != latest.month:
            errors.append("đề từ 2024 phải ghi ngày công bố ít nhất tới tháng (YYYY-MM)")
    return errors


def eligible_for_main_eval(rec: dict) -> bool:
    """Câu dùng được cho đánh giá chính: trắc nghiệm 4 phương án chỉ có chữ, không trùng."""
    return (
        rec.get("format", "mcq4") == "mcq4"
        and not rec.get("has_image")
        and not rec.get("needs_atlas")
        and not rec.get("dup_of")
    )


def to_mcq_dict(rec: dict) -> dict:
    """Rút gọn bản ghi về đúng các trường mà `src.eval.mcq.load_jsonl` đọc.

    Ngữ cảnh dùng chung (đoạn đọc hiểu, chỉ dẫn) được ghép vào trước câu hỏi, vì mô hình
    được hỏi từng câu độc lập.
    """
    question = rec["question"].strip()
    context = rec.get("context", "").strip()
    if context:
        question = f"{context}\n\n{question}" if question else context
    return {
        "id": rec["id"],
        "question": question,
        "options": list(rec["options"]),
        "answer": rec["answer"],
        "subject": rec["subject"],
        "year": rec["year"],
        "level": rec.get("level", ""),
        "shuffle_ok": bool(rec.get("shuffle_ok", True)),
    }
