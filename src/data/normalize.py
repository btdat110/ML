"""D1 – Chuẩn hóa văn bản, tách thân câu hỏi và 4 phương án, đọc tệp đề gõ tay.

Ba việc chính:
  1. `normalize_text`: đưa văn bản về một dạng thống nhất (Unicode NFC, khoảng trắng).
     Tiếng Việt có hai cách mã hóa dấu (dựng sẵn và tổ hợp); hai chuỗi nhìn giống hệt nhau
     có thể khác byte, làm hỏng việc so trùng và làm tokenizer tách khác nhau. NFC gộp về một.
  2. `split_stem_options`: tách "… A. … B. … C. … D. …" thành thân câu hỏi và 4 phương án,
     chịu được các kiểu trình bày khác nhau (mỗi phương án một dòng, cách nhau bằng tab,
     hoặc cùng một dòng).
  3. `parse_template`: đọc tệp văn bản do nhóm tự gõ từ đề gốc (dùng cho đề 2024–2026 và
     đề đánh giá năng lực), có các dòng chỉ dẫn bắt đầu bằng `@`.

Ngoài thư viện chuẩn, tệp này chỉ mượn `has_position_reference` của src/eval/mcq.py để
quy tắc "câu không được hoán vị phương án" có đúng một định nghĩa trong cả dự án.
"""

from __future__ import annotations

import itertools
import re
import unicodedata

from ..eval.mcq import has_position_reference
from .schema import (
    EXAM_KINDS, EXAM_TYPES, LETTERS, ORGANIZERS, canonical_subject, new_record,
    within_subject_qnum,
)

# --------------------------------------------------------------------------------------
# Chuẩn hóa văn bản
# --------------------------------------------------------------------------------------

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿"), None)
_ODD_SPACES = dict.fromkeys(map(ord, "     　"), " ")


def clean_raw(s: str) -> str:
    """Bước làm sạch tối thiểu, GIỮ nguyên tab và xuống dòng (cần cho việc tách phương án)."""
    s = unicodedata.normalize("NFC", s)
    s = s.translate(_ZERO_WIDTH).translate(_ODD_SPACES)
    return s.replace("\r\n", "\n").replace("\r", "\n")


def normalize_text(s: str) -> str:
    """Chuẩn hóa để lưu: NFC, gộp khoảng trắng, bỏ dòng trống thừa. Không đổi nội dung."""
    s = clean_raw(s)
    s = re.sub(r"[ \t]+", " ", s)
    s = "\n".join(line.strip() for line in s.split("\n"))
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


_Q_LABEL = re.compile(r"^\s*(?:(?:câu|question|bài)\s*\d+\s*[.:)]|\d+\s*\))\s*", re.IGNORECASE)


def strip_question_label(s: str) -> str:
    """Bỏ nhãn "Câu 12.", "Question 12:", "12)" ở đầu câu hỏi."""
    return _Q_LABEL.sub("", s, count=1)


# --------------------------------------------------------------------------------------
# Tách thân câu hỏi và phương án
# --------------------------------------------------------------------------------------

_MARK = re.compile(r"([ABCD])([.)])")


def _marker_candidates(text: str) -> list:
    """Tìm mọi vị trí có thể là nhãn phương án ("A.", "B)"...), kèm độ tin cậy.

    Độ tin cậy dựa vào thứ đứng trước chữ cái:
      3 = đầu dòng hoặc sau tab (kiểu trình bày chuẩn của đề thi);
      2 = sau từ hai dấu cách trở lên;
      1 = sau đúng một dấu cách (dễ nhầm với "… tại A. Tính …" trong thân câu hỏi).
    Chữ cái dính liền ký tự trước (như "(A)" hay "CA.") không được coi là nhãn.
    """
    out = []
    for m in _MARK.finditer(text):
        i = m.start()
        j = i
        while j > 0 and text[j - 1] in " \t":
            j -= 1
        gap = text[j:i]
        if j == 0 or text[j - 1] == "\n" or "\t" in gap:
            weight = 3
        elif len(gap) >= 2:
            weight = 2
        elif len(gap) == 1:
            weight = 1
        else:
            continue
        out.append((m.group(1), m.group(2), i, m.end(), weight))
    return out


def split_stem_options(text: str, max_candidates: int = 6):
    """Tách văn bản thành (thân câu hỏi, [4 phương án]). Trả về None nếu không tách được.

    Cách làm: liệt kê các bộ bốn nhãn A < B < C < D theo vị trí, rồi chọn bộ có tổng độ tin
    cậy lớn nhất. Khi bằng nhau thì chọn bộ cho 4 phương án có độ dài cân nhau nhất, sau đó
    là bộ nằm gần cuối văn bản nhất (phương án luôn đứng sau thân câu hỏi).
    """
    text = clean_raw(text)
    cands = _marker_candidates(text)
    best, best_score = None, None
    for punct in ".)":                     # cả 4 nhãn phải dùng cùng một kiểu dấu
        per_letter = []
        for letter in LETTERS:
            c = [x for x in cands if x[0] == letter and x[1] == punct]
            per_letter.append(c[-max_candidates:])
        if any(not c for c in per_letter):
            continue
        for combo in itertools.product(*per_letter):
            starts = [x[2] for x in combo]
            if not all(starts[k] < starts[k + 1] for k in range(len(starts) - 1)):
                continue
            ends = [x[3] for x in combo]
            options = [
                normalize_text(text[ends[k]: starts[k + 1] if k + 1 < len(starts) else len(text)])
                for k in range(len(starts))
            ]
            if any(not o for o in options):
                continue
            lengths = [len(o) for o in options]
            score = (sum(x[4] for x in combo), -(max(lengths) - min(lengths)), starts[0])
            if best_score is None or score > best_score:
                best_score = score
                best = (normalize_text(text[: starts[0]]), options)
    return best


# --------------------------------------------------------------------------------------
# Cờ đánh dấu câu cần hình hoặc Atlat
# --------------------------------------------------------------------------------------

_ATLAS = re.compile(r"(?i)\b(atlat|át\s?lát)\b")
_FIGURE = re.compile(
    r"(?i)(hình\s+(vẽ|bên|dưới|sau|trên)|như\s+hình|trong\s+hình|đồ\s+thị\s+(như|ở|trong)\s+hình|"
    r"biểu\s+đồ|bảng\s+biến\s+thiên|bảng\s+số\s+liệu|sơ\s+đồ|lược\s+đồ|"
    r"(figure|graph|chart|diagram|picture)\s+(below|above)|following\s+(figure|graph|chart|diagram))"
)


def detect_flags(question: str, options=(), context: str = "") -> dict:
    """Suy ra cờ từ nội dung. `mentions_figure` chỉ là cờ mềm: câu có nhắc tới hình/bảng,
    cần người xem lại vì bảng có thể đã được gõ thành chữ."""
    blob = " ".join([context, question, *options])
    return {
        "needs_atlas": bool(_ATLAS.search(blob)),
        "mentions_figure": bool(_FIGURE.search(blob)),
    }


def coarse_level_by_position(qnum: int, n_exam: int, basic_upto: float, hard_from: float) -> str:
    """Ước lượng mức độ hai mức từ vị trí của câu trong đề (chỉ cho đề xếp từ dễ đến khó).

    Vị trí tương đối = qnum / n_exam. Trả về:
      "CB" (cơ bản)   nếu vị trí <= basic_upto;
      "PH" (phân hóa) nếu vị trí >  hard_from;
      ""              nếu nằm giữa hai ngưỡng: không đủ căn cứ, để trống chứ không đoán.
    Bộ GD&ĐT không công bố mức độ của từng câu, nên đây là ƯỚC LƯỢNG; nhãn sinh ra phải đi kèm
    `level_source = "vi_tri"` và phải được kiểm lại trên mẫu gắn nhãn tay (src/data/levels.py).
    """
    if not 0 < basic_upto <= hard_from < 1:
        raise ValueError("cần 0 < basic_upto <= hard_from < 1")
    if not 1 <= qnum <= n_exam:
        raise ValueError("qnum phải nằm trong 1..n_exam")
    eps = 1e-9                                   # tránh sai số dấu phẩy động ở đúng ngưỡng
    if qnum <= basic_upto * n_exam + eps:
        return "CB"
    if qnum > hard_from * n_exam + eps:
        return "PH"
    return ""


# --------------------------------------------------------------------------------------
# Tệp đề gõ tay
# --------------------------------------------------------------------------------------
#
# Ví dụ:
#
#   @exam_type: thpt
#   @kind: chinh_thuc
#   @year: 2026
#   @subject: Lịch sử
#   @code: 0101
#   @published: 2026-06-12
#   @source_url: https://...
#   @answers: 1B 2D 3A
#
#   Câu 1. Nội dung câu hỏi ...
#   A. ...
#   B. ...
#   C. ...
#   D. ...
#
#   Câu 2. ...
#   @flags: image
#
# Chỉ dẫn cấp đề (đặt ở bất kỳ đâu):  exam_type, kind, year, code, round, organizer, published,
#                                     source_url, source_file, license, n_exam, answers
# Chỉ dẫn trạng thái (áp cho các câu phía sau):  @subject, @section, @context … @end, @nocontext
# Chỉ dẫn cấp câu (đặt sau câu hỏi):  @answer, @flags (image, atlas, noshuffle), @level, @note,
#                                     @skip: lý do
# Ghi chú tự do, bị bỏ qua khi đọc:   @rem: ...
# Hướng dẫn đầy đủ cho người gõ: data/HUONG_DAN_GO_DE.md

_Q_START = re.compile(r"^\s*((?:câu|question|bài)\s+(\d+)\s*[.:)])\s*(.*)$", re.IGNORECASE)
_DIRECTIVE = re.compile(r"^\s*@([A-Za-z_]+)\s*(?::\s*(.*))?$")
_EXAM_KEYS = {"exam_type", "kind", "year", "code", "round", "organizer", "published",
              "source_url", "source_file", "license", "n_exam", "answers"}
_FLAGS = {"image", "atlas", "noshuffle"}
# Dòng "------ HẾT ------" cuối đề: kết thúc câu đang đọc, không thuộc phương án D
_END_OF_EXAM = re.compile(r"^[\s\-–—_.]*(hết|the end)[\s\-–—_.]*$", re.IGNORECASE)


def parse_answer_key(s: str) -> dict:
    """Đọc bảng đáp án: "1B 2C 3A", "1.B, 2.C", "1-B" hoặc chuỗi chữ cái liền "BCA" (từ câu 1)."""
    s = s.strip()
    if re.fullmatch(r"[ABCDabcd\s,;]+", s):
        letters = re.sub(r"[\s,;]+", "", s).upper()
        return {i + 1: ch for i, ch in enumerate(letters)}
    return {int(n): a.upper() for n, a in re.findall(r"(\d+)\s*[.:\-]?\s*([ABCDabcd])\b", s)}


def parse_template(text: str):
    """Đọc tệp đề gõ tay. Trả về (meta, danh sách câu hỏi, danh sách lỗi).

    Mỗi câu hỏi là dict: qnum, stem, options, answer, context, subject, section, flags, level, note.
    Câu nào không tách được hoặc thiếu đáp án thì bị bỏ và ghi vào danh sách lỗi, không đoán.
    Ngoài các chỉ dẫn cấp đề, `meta` có thêm hai mục phục vụ việc kiểm tra:
    `_skipped` = [(số câu, lý do)] của các câu @skip, và `_answer_key` = bảng đáp án từ @answers.
    """
    meta, errors, questions = {"_skipped": []}, [], []
    answers = {}
    state = {"subject": None, "section": "", "context": ""}
    cur = None                 # câu đang đọc
    ctx_lines = None           # đang ở trong khối @context … @end

    def close_question():
        nonlocal cur
        if cur is None:
            return
        q, cur = cur, None
        if q["skip"] is not None:
            meta["_skipped"].append((q["qnum"], q["skip"]))
            return
        parsed = split_stem_options("\n".join(q["lines"]))
        if parsed is None:
            errors.append(f"câu {q['qnum']}: không tách được 4 phương án")
            return
        q["stem"], q["options"] = parsed
        # Bài điền từ: câu hỏi chỉ gồm nhãn và 4 phương án. Giữ nhãn ("Question 26:") làm câu
        # hỏi, vì số câu cho biết phải điền chỗ trống nào trong đoạn văn ở ngữ cảnh.
        if not q["stem"] and q["context"]:
            q["stem"] = q["label"]
        # Người gõ có thể ngắt một phương án dài thành nhiều dòng: nối lại thành một đoạn
        q["options"] = [re.sub(r"\s*\n\s*", " ", o) for o in q["options"]]
        del q["lines"], q["skip"], q["label"]
        questions.append(q)

    for raw_line in clean_raw(text).split("\n"):
        if ctx_lines is not None:                       # trong khối ngữ cảnh
            if raw_line.strip().lower() == "@end":
                state["context"] = normalize_text("\n".join(ctx_lines))
                ctx_lines = None
            else:
                ctx_lines.append(raw_line)
            continue

        d = _DIRECTIVE.match(raw_line)
        if d:
            key, value = d.group(1).lower(), (d.group(2) or "").strip()
            if key == "context":
                close_question()
                ctx_lines = []
            elif key == "nocontext":
                close_question()
                state["context"] = ""
            elif key == "subject":
                close_question()
                if not value:
                    errors.append("chỉ dẫn @subject để trống")
                    continue
                try:
                    state["subject"] = canonical_subject(value)
                except ValueError as e:
                    errors.append(str(e))
            elif key == "section":
                close_question()
                state["section"] = value
            elif key == "rem":                      # ghi chú tự do của người gõ
                pass
            elif key == "answers":
                answers.update(parse_answer_key(value))
            elif key in _EXAM_KEYS:
                meta[key] = value
            elif cur is None:
                errors.append(f"chỉ dẫn @{key} không gắn với câu hỏi nào")
            elif key == "answer":
                cur["answer"] = value.upper()
            elif key == "flags":
                flags = {f.strip().lower() for f in re.split(r"[,\s]+", value) if f.strip()}
                unknown = flags - _FLAGS
                if unknown:
                    errors.append(f"câu {cur['qnum']}: cờ không hợp lệ {sorted(unknown)}")
                cur["flags"] |= flags & _FLAGS
            elif key == "level":
                cur["level"] = value.upper()
            elif key == "note":
                cur["note"] = value
            elif key == "skip":
                cur["skip"] = value
            else:
                errors.append(f"câu {cur['qnum']}: chỉ dẫn lạ @{key}")
            continue

        if _END_OF_EXAM.match(raw_line):
            close_question()
            continue
        m = _Q_START.match(raw_line)
        if m:
            close_question()
            cur = {
                "qnum": int(m.group(2)), "label": m.group(1).strip(), "lines": [m.group(3)],
                "answer": "", "flags": set(), "level": "", "note": "", "skip": None,
                "subject": state["subject"], "section": state["section"], "context": state["context"],
            }
        elif cur is not None:
            cur["lines"].append(raw_line)
        # Dòng nằm trước câu đầu tiên và không phải chỉ dẫn (tiêu đề đề thi) thì bỏ qua.

    if ctx_lines is not None:
        errors.append("khối @context chưa đóng bằng @end")
    close_question()

    kept = []
    for q in questions:
        q["answer"] = q["answer"] or answers.get(q["qnum"], "")
        if q["answer"] not in tuple(LETTERS):
            errors.append(f"câu {q['qnum']}: thiếu đáp án hoặc đáp án không hợp lệ")
        elif q["subject"] is None:
            errors.append(f"câu {q['qnum']}: chưa khai báo @subject")
        else:
            kept.append(q)

    seen = set()
    for q in kept:
        if q["qnum"] in seen:
            errors.append(f"câu {q['qnum']}: số câu bị lặp")
        seen.add(q["qnum"])
    for key in ("exam_type", "kind", "year", "published"):
        if not meta.get(key):
            errors.append(f"thiếu chỉ dẫn cấp đề @{key}")
    meta["_answer_key"] = answers
    return meta, kept, errors


def template_to_records(text: str, source: str = "tu_so_hoa"):
    """Chuyển một tệp đề gõ tay thành các bản ghi theo lược đồ. Trả về (bản ghi, lỗi)."""
    meta, questions, errors = parse_template(text)
    if any(e.startswith("thiếu chỉ dẫn cấp đề") for e in errors):
        return [], errors
    # Kiểm tra các giá trị cấp đề trước, vì chúng được dùng để sinh id
    if meta["exam_type"] not in EXAM_TYPES:
        errors.append(f"@exam_type không hợp lệ: {meta['exam_type']!r}")
    if meta["kind"] not in EXAM_KINDS:
        errors.append(f"@kind không hợp lệ: {meta['kind']!r}")
    if (meta.get("organizer") or "bgddt") not in ORGANIZERS:
        errors.append(f"@organizer không hợp lệ: {meta.get('organizer')!r}")
    elif meta["exam_type"] == "dgnl" and not meta.get("organizer"):
        errors.append("@organizer bắt buộc với đề đánh giá năng lực (dhqghcm, dhqghn, dhbkhn, dhsphn)")
    for key in ("year", "round", "n_exam"):
        if meta.get(key) and not meta[key].isdigit():
            errors.append(f"@{key} phải là số nguyên: {meta[key]!r}")
    if any(e.startswith("@") for e in errors):
        return [], errors
    records = []
    year = int(meta["year"])
    for q in questions:
        flags = detect_flags(q["stem"], q["options"], q["context"])
        level = q["level"]
        qnum = q["qnum"]
        if meta["exam_type"] == "thpt" and year <= 2024:
            # Đề tổ hợp in liền 120 câu: người gõ giữ số câu như trên đề (Hóa 41–80...),
            # lược đồ lưu số thứ tự trong phần môn.
            qnum = within_subject_qnum(q["subject"], qnum)
        records.append(new_record(
            question=q["stem"], options=q["options"], answer=q["answer"], context=q["context"],
            subject=q["subject"], section=q["section"], year=year, notes=q["note"],
            level=level, level_source="thu_cong" if level else "",
            shuffle_ok="noshuffle" not in q["flags"] and not has_position_reference(q["options"]),
            exam_type=meta["exam_type"], exam_kind=meta["kind"], exam_code=meta.get("code", ""),
            exam_round=int(meta["round"]) if meta.get("round") else None,
            organizer=meta.get("organizer") or "bgddt", qnum=qnum,
            n_exam=int(meta["n_exam"]) if meta.get("n_exam") else None,
            published=meta["published"], has_image="image" in q["flags"],
            needs_atlas="atlas" in q["flags"] or flags["needs_atlas"],
            mentions_figure=flags["mentions_figure"],
            source=source, source_id=meta.get("source_file", ""),
            source_url=meta.get("source_url", ""), license=meta.get("license", ""),
        ))
    return records, errors
