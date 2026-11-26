"""D1 – Chuyển dữ liệu từ hai bộ đã số hóa sẵn về lược đồ chung.

Hai nguồn (đều gõ lại từ đề của Bộ GD&ĐT, đã kiểm tra định dạng ngày 26/11/2026):

  ViGEText_17to23  (Hugging Face: uitnlp/ViGEText_17to23)
      Mỗi dòng: id = "2022_actual_mathematics_101_1", input = câu hỏi kèm 4 phương án,
      target = chữ cái đáp án. Chỉ gồm câu không cần hình, công thức gõ LaTeX.
  VNHSGE           (GitHub: Xdao85/VNHSGE, thư mục "Dataset/VNHSGE-V/JSON format")
      Mỗi tệp là một đề, tên tệp = "MET_His_IE_2023" hoặc "MET_Math_OE_2019_101".
      Mỗi câu: ID, Image_Question, Question, Choice, Image_Answer, Explanation.
      Tệp không bắt đầu bằng "MET_" là đề luyện tập, KHÔNG phải đề của Bộ, nên bị từ chối.

Mỗi hàm trả về (bản ghi, None) nếu chuyển được, hoặc (None, lý do) nếu không. Không đoán
đáp án, không sửa nội dung: câu nào không khớp định dạng thì bị loại kèm lý do.
"""

from __future__ import annotations

import re

from ..eval.mcq import has_position_reference
from .normalize import detect_flags, normalize_text, split_stem_options, strip_question_label
from .schema import LETTERS, canonical_subject, make_id, new_record, within_subject_qnum

# --------------------------------------------------------------------------------------
# ViGEText_17to23
# --------------------------------------------------------------------------------------

_VIGE_ID = re.compile(
    r"^(?P<year>\d{4})(?:-R(?P<round>\d+))?_(?P<kind>[a-z]+)_(?P<subject>[a-z ]+)_"
    r"(?P<code>[^_]*)_(?P<qnum>\d+)$"
)
# Tên loại đề trong ViGEText -> loại đề của lược đồ. Đã kiểm trên dữ liệu đầy đủ: năm 2017 có
# cả bốn loại; từ 2018 chỉ có "actual" và "sample", và đề "sample" 2019–2023 trùng nội dung với
# đề IE (đề tham khảo) cùng năm của VNHSGE.
VIGE_KINDS = {
    "actual": "chinh_thuc",
    "sample": "tham_khao",
    "illustrated": "minh_hoa",
    "experimental": "thu_nghiem",
}
def _multiline_option(options) -> bool:
    """Phương án của đề thi chỉ gồm một đoạn. Phương án có xuống dòng trong hai nguồn này hầu
    hết là do chữ thừa dính vào sau phương án D (chỉ dẫn của nhóm câu kế tiếp, dòng lặp, rác
    khi sao chép). Không tự cắt được một cách chắc chắn nên loại cả câu."""
    return any("\n" in o for o in options)


MULTILINE_REASON = "phương án có xuống dòng (nghi dính chữ thừa từ nguồn)"

VIGE_URL = "https://huggingface.co/datasets/uitnlp/ViGEText_17to23"
VIGE_LICENSE = "chỉ dùng cho nghiên cứu (theo bài báo công bố bộ dữ liệu)"


def from_vigetext(row: dict):
    """Chuyển một dòng của ViGEText_17to23."""
    m = _VIGE_ID.match(str(row.get("id", "")))
    if not m:
        return None, f"id không đúng mẫu: {row.get('id')!r}"
    if m.group("kind") not in VIGE_KINDS:
        return None, f"loại đề lạ: {m.group('kind')!r}"
    try:
        subject = canonical_subject(m.group("subject"))
    except ValueError as e:
        return None, str(e)
    parsed = split_stem_options(row.get("input", ""))
    if parsed is None:
        return None, "không tách được 4 phương án"
    stem, options = parsed
    if _multiline_option(options):
        return None, MULTILINE_REASON
    answer = str(row.get("target", "")).strip().upper()
    if answer not in tuple(LETTERS):
        return None, f"đáp án không hợp lệ: {row.get('target')!r}"
    code = "" if m.group("code").lower() == "nan" else m.group("code")
    year = int(m.group("year"))
    kind = VIGE_KINDS[m.group("kind")]
    exam_round = int(m.group("round")) if m.group("round") else None
    # Nguồn đánh số theo tập đề tổ hợp (Hóa 41–80, Sinh 81–120...): quy về số thứ tự trong môn
    qnum = within_subject_qnum(subject, int(m.group("qnum")))
    # Với đề không chính thức, nguồn chỉ có MỘT đề cho mỗi (năm, loại, môn), nhưng ghi mã đề và
    # đợt không nhất quán (ví dụ đề tham khảo Toán 2020 mang "R1", Vật lí mang "R2", môn khác
    # không ghi). Vì vậy id không dùng mã đề và đợt của các đề này; giá trị gốc vẫn giữ ở bản ghi.
    official = kind == "chinh_thuc"
    rec_id = make_id("thpt", year, kind, subject, qnum,
                     code if official else "", exam_round if official else None)
    return new_record(
        id=rec_id, question=stem, options=options, answer=answer, subject=subject, year=year,
        shuffle_ok=not has_position_reference(options),
        exam_type="thpt", exam_kind=kind, exam_code=code, exam_round=exam_round, qnum=qnum,
        # Nguồn không ghi ngày công bố. Ghi năm là đủ: mọi đề ở đây đều ra trước 2024,
        # tức trước mốc dữ liệu của cả ba mô hình.
        published=str(year),
        source="ViGEText_17to23", source_id=row["id"], source_url=VIGE_URL,
        license=VIGE_LICENSE, **detect_flags(stem, options),
    ), None


# --------------------------------------------------------------------------------------
# VNHSGE
# --------------------------------------------------------------------------------------

_VNHSGE_EXAM = re.compile(
    r"^MET_(?P<subject>[A-Za-z]+)(?:_(?P<kind>IE|OE))?_(?P<year>\d{4})(?:_(?P<code>\d+))?$"
)
# IE = đề Bộ công bố trước kỳ thi (từ 2018 Bộ gọi là "đề tham khảo"); OE = đề thi chính thức.
VNHSGE_KINDS = {"IE": "tham_khao", "OE": "chinh_thuc"}
VNHSGE_URL = "https://github.com/Xdao85/VNHSGE"
# Nhãn câu hỏi nằm GIỮA văn bản, ví dụ "…(chỉ dẫn và đoạn đọc hiểu)…\nQuestion 28: …".
_INNER_LABEL = re.compile(r"(?:^|\n)[ \t]*(?:question|câu)\s+\d+\s*[:.]", re.IGNORECASE)


def split_shared_context(stem: str) -> tuple:
    """Tách phần dùng chung (chỉ dẫn, đoạn đọc hiểu) khỏi câu hỏi. Trả về (ngữ cảnh, câu hỏi).

    Đề Tiếng Anh của VNHSGE chép lại chỉ dẫn và cả đoạn văn vào từng câu, rồi mới tới nhãn
    "Question N:". Phần đứng trước nhãn CUỐI CÙNG là ngữ cảnh. Nhãn bị bỏ như ở mọi môn khác,
    trừ bài điền từ (sau nhãn không còn chữ nào): khi đó nhãn chính là câu hỏi, vì số câu cho
    biết phải điền chỗ trống nào trong đoạn văn.
    """
    matches = list(_INNER_LABEL.finditer(stem))
    if not matches or matches[-1].start() == 0:
        return "", stem
    last = matches[-1]
    rest = normalize_text(stem[last.end():])
    return normalize_text(stem[:last.start()]), rest or normalize_text(last.group(0))
VNHSGE_LICENSE = "kho mã không kèm giấy phép; chỉ dùng nội bộ cho bài tập, không phát hành lại"


def from_vnhsge(item: dict, exam_name: str):
    """Chuyển một câu của VNHSGE. `exam_name` là tên tệp JSON không kèm đuôi."""
    m = _VNHSGE_EXAM.match(exam_name)
    if not m:
        return None, f"không phải đề của Bộ (tên tệp {exam_name!r})"
    if m.group("subject").lower() == "lit":
        return None, "môn Ngữ văn thi tự luận, không phải trắc nghiệm"
    try:
        subject = canonical_subject(m.group("subject"))
    except ValueError as e:
        return None, str(e)
    kind, notes = m.group("kind"), ""
    if kind is None:
        # Kho có vài tệp như "MET_Civ_2022_301" thiếu ký hiệu IE/OE. Có mã đề thì là đề chính
        # thức (đề tham khảo không có mã đề); không có mã đề thì không đủ căn cứ, loại.
        if not m.group("code"):
            return None, f"tên tệp không ghi loại đề (IE/OE): {exam_name!r}"
        kind, notes = "OE", "tên tệp nguồn thiếu ký hiệu IE/OE; xếp là đề chính thức vì có mã đề"
    tail = re.search(r"(\d+)\s*$", str(item.get("ID", "")))
    if not tail:
        return None, f"ID không có số câu: {item.get('ID')!r}"
    parsed = split_stem_options(strip_question_label(item.get("Question", "")))
    if parsed is None:
        return None, "không tách được 4 phương án"
    stem, options = parsed
    if _multiline_option(options):
        return None, MULTILINE_REASON
    context, stem = split_shared_context(stem)
    if not context and not strip_question_label(stem):
        return None, "câu chỉ có 4 phương án, không có câu hỏi hay chỉ dẫn"
    answer = str(item.get("Choice", "")).strip().upper()
    if answer not in tuple(LETTERS):
        return None, f"đáp án không hợp lệ: {item.get('Choice')!r}"
    year = int(m.group("year"))
    return new_record(
        question=stem, context=context, options=options, answer=answer, subject=subject, year=year,
        shuffle_ok=not has_position_reference(options),
        exam_type="thpt", exam_kind=VNHSGE_KINDS[kind], notes=notes,
        exam_code=m.group("code") or "", qnum=int(tail.group(1)),
        published=str(year),              # xem ghi chú ở from_vigetext
        has_image=bool(normalize_text(str(item.get("Image_Question", "")))),
        source="VNHSGE", source_id=str(item.get("ID", "")), source_url=VNHSGE_URL,
        license=VNHSGE_LICENSE, **detect_flags(stem, options, context),
    ), None
