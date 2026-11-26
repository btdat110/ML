"""D1 – Kiểm tra tệp đề gõ tay trước khi đưa vào bộ dữ liệu.

Người gõ chạy lệnh này sau mỗi lần gõ để biết ngay tệp có đọc được không. Báo cáo gồm:
  - LỖI: phải sửa, nếu không câu đó (hoặc cả tệp) sẽ không vào bộ dữ liệu;
  - CẢNH BÁO: nên xem lại (thiếu nguồn, quên gắn cờ hình, gõ khác quy ước, nhảy số câu...);
  - tóm tắt: số câu theo môn, số câu bị bỏ, phân bố đáp án, tên tệp gợi ý.

Chạy:  python -m src.data.check_manual data/raw/manual/thpt-2026-chinhthuc-lichsu-0101.txt
       python -m src.data.check_manual data/raw/manual/*.txt
       python -m src.data.check_manual tep.txt --show 5     # in câu 5 đúng như mô hình sẽ đọc

Mã thoát bằng 1 nếu có tệp còn lỗi. Cách gõ: xem data/HUONG_DAN_GO_DE.md.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

from ..eval.mcq import MCQ, format_prompt
from .normalize import template_to_records, parse_template
from .schema import (
    EXAM_KINDS, LETTERS, SUBJECTS, date_bounds, fill_default_n_exam, to_mcq_dict, validate_record,
)

_DECIMAL_COMMA = re.compile(r"\$[^$\n]*\d,\d[^$\n]*\$")


def suggested_filename(meta: dict, records: list) -> str:
    """Tên tệp theo quy ước: kỳ thi, (đơn vị tổ chức), năm, loại đề, môn, mã đề."""
    subjects = sorted({r["subject"] for r in records})
    subject = SUBJECTS[subjects[0]] if len(subjects) == 1 else "nhieumon"
    parts = [meta.get("exam_type", "")]
    if meta.get("exam_type") != "thpt":
        parts.append(meta.get("organizer") or "bgddt")
    parts.append(meta.get("year", "") + (f"r{meta['round']}" if meta.get("round") else ""))
    parts += [EXAM_KINDS.get(meta.get("kind"), meta.get("kind", "")), subject, meta.get("code") or "x"]
    return "-".join(parts) + ".txt"


def check_text(text: str) -> dict:
    """Kiểm tra nội dung một tệp. Trả về dict: meta, records, typed, errors, warnings, summary.

    `typed[i]` là số câu NHƯ NGƯỜI GÕ GHI của `records[i]`. Với đề tổ hợp 2017–2024 nó khác
    `qnum` trong bản ghi (Hóa học gõ là câu 41, lưu là câu 1), và mọi thông báo dùng số đã gõ.
    """
    meta, questions, _ = parse_template(text)
    records, errors = template_to_records(text)
    errors = list(errors)
    warnings = []
    # template_to_records giữ nguyên thứ tự câu của parse_template nên ghép được 1–1
    typed = [q["qnum"] for q in questions] if len(records) == len(questions) else [r["qnum"] for r in records]
    num = {id(r): n for r, n in zip(records, typed)}

    for r in records:
        for e in validate_record(fill_default_n_exam(r)):
            errors.append(f"câu {num[id(r)]}: {e}")
    skipped = meta.get("_skipped", [])
    if not records and not any("thiếu chỉ dẫn" in e or e.startswith("@") for e in errors):
        errors.append("tệp chưa có câu hỏi nào đọc được")

    # ---- Nguồn gốc ----
    if not meta.get("source_url"):
        warnings.append("thiếu @source_url: không truy được đề gốc lấy từ đâu")
    if meta.get("published") and meta.get("year", "").isdigit():
        try:
            pub_year = date_bounds(meta["published"])[0].year
        except ValueError:
            pub_year = None                      # lỗi định dạng đã được báo ở phần LỖI
        if pub_year is not None and not int(meta["year"]) - 2 <= pub_year <= int(meta["year"]):
            warnings.append(f"@published ({meta['published']}) lệch xa @year ({meta['year']}): kiểm tra lại")

    # ---- Số câu và đáp án ----
    key = meta.get("_answer_key", {})
    present = {q["qnum"] for q in questions} | {n for n, _ in skipped}
    orphan = sorted(n for n in key if n not in present)
    if orphan:
        warnings.append(f"@answers có đáp án cho câu {_ranges(orphan)} nhưng tệp không có các câu này")
    if present:
        missing = sorted(set(range(min(present), max(present) + 1)) - present)
        # câu lỗi (không tách được, thiếu đáp án) đã nằm ở phần LỖI; ở đây chỉ báo câu vắng hẳn
        failed = {int(m.group(1)) for e in errors for m in [re.match(r"câu (\d+):", e)] if m}
        missing = [n for n in missing if n not in failed]
        if missing:
            warnings.append(f"nhảy số câu: không thấy câu {_ranges(missing)}")
    answers = Counter(r["answer"] for r in records)
    if len(records) >= 20 and len(answers) < len(LETTERS):
        never = ", ".join(a for a in LETTERS if a not in answers)
        warnings.append(f"không có câu nào mang đáp án {never}: kiểm tra bảng @answers có bị lệch không")

    # ---- Cờ và quy ước gõ ----
    no_flag = [num[id(r)] for r in records if r["mentions_figure"] and not r["has_image"]]
    if no_flag:
        warnings.append(f"câu {_ranges(no_flag)} có nhắc tới hình/bảng/biểu đồ nhưng không gắn cờ image: "
                        "nếu thiếu hình thì không trả lời được, hãy thêm '@flags: image'")
    dotted = [num[id(r)] for r in records if sum(o.endswith(".") for o in r["options"]) >= 3]
    if dotted:
        warnings.append(f"câu {_ranges(dotted)}: phương án kết thúc bằng dấu chấm (quy ước: bỏ dấu chấm cuối)")
    comma = [num[id(r)] for r in records
             if _DECIMAL_COMMA.search(" ".join([r["question"], *r["options"]]))]
    if comma:
        warnings.append(f"câu {_ranges(comma)}: số thập phân trong công thức dùng dấu phẩy "
                        "(quy ước: dùng dấu chấm, ví dụ $2.5$)")

    summary = {
        "n_questions": len(records),
        "by_subject": dict(Counter(r["subject"] for r in records)),
        "skipped": skipped,
        "n_image": sum(r["has_image"] for r in records),
        "n_atlas": sum(r["needs_atlas"] for r in records),
        "n_noshuffle": sum(not r["shuffle_ok"] for r in records),
        "n_context": sum(bool(r["context"]) for r in records),
        "answers": {a: answers.get(a, 0) for a in LETTERS},
        "suggested_filename": suggested_filename(meta, records) if records else "",
    }
    return {"meta": meta, "records": records, "typed": typed, "errors": errors,
            "warnings": warnings, "summary": summary}


def _ranges(numbers) -> str:
    """Viết gọn dãy số: [1, 2, 3, 7, 9, 10] -> "1–3, 7, 9–10"."""
    numbers = sorted(set(numbers))
    out, start, prev = [], None, None
    for n in numbers + [None]:
        if start is None:
            start = prev = n
        elif n is not None and n == prev + 1:
            prev = n
        else:
            out.append(str(start) if start == prev else f"{start}–{prev}")
            start = prev = n
    return ", ".join(out)


def format_report(name: str, report: dict) -> str:
    s = report["summary"]
    lines = [f"== {name}"]
    for e in report["errors"]:
        lines.append(f"  LỖI       {e}")
    for w in report["warnings"]:
        lines.append(f"  CẢNH BÁO  {w}")
    lines.append(f"  Đọc được {s['n_questions']} câu: "
                 + (", ".join(f"{k} {v}" for k, v in s["by_subject"].items()) or "(không có)"))
    if s["skipped"]:
        lines.append("  Bỏ qua (@skip): " + "; ".join(f"câu {n}" + (f" ({why})" if why else "") for n, why in s["skipped"]))
    lines.append(f"  Có hình {s['n_image']} | cần Atlat {s['n_atlas']} | không hoán vị được {s['n_noshuffle']} "
                 f"| có ngữ cảnh chung {s['n_context']}")
    lines.append("  Đáp án: " + ", ".join(f"{k} {v}" for k, v in s["answers"].items()))
    if s["suggested_filename"] and s["suggested_filename"] != name:
        lines.append(f"  Tên tệp gợi ý: {s['suggested_filename']}")
    lines.append("  KẾT QUẢ: " + ("CÒN LỖI, cần sửa" if report["errors"] else "đọc được, không có lỗi"))
    return "\n".join(lines)


def show_question(report: dict, qnum: int) -> str:
    """Trả về câu hỏi đúng như mô hình sẽ đọc (prompt của A1), kèm đáp án và các cờ."""
    for r, n in zip(report["records"], report["typed"]):
        if n == qnum:
            d = to_mcq_dict(r)
            q = MCQ(id=d["id"], question=d["question"], options=tuple(d["options"]),
                    answer=LETTERS.index(d["answer"]), subject=d["subject"], year=d["year"])
            flags = [k for k in ("has_image", "needs_atlas", "mentions_figure") if r[k]]
            flags += [] if r["shuffle_ok"] else ["không hoán vị"]
            return (f"--- {r['id']} | môn {r['subject']} | đáp án {r['answer']}"
                    + (f" | cờ: {', '.join(flags)}" if flags else "") + " ---\n" + format_prompt(q))
    return f"Không có câu {qnum} trong các câu đọc được."


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Kiểm tra tệp đề gõ tay")
    ap.add_argument("files", nargs="+", help="một hay nhiều tệp .txt")
    ap.add_argument("--show", type=int, default=None, metavar="N",
                    help="in câu N đúng như mô hình sẽ đọc")
    args = ap.parse_args(argv)
    n_bad = 0
    for path in args.files:
        report = check_text(Path(path).read_text(encoding="utf-8"))
        print(format_report(Path(path).name, report))
        if args.show is not None:
            print(show_question(report, args.show))
        n_bad += bool(report["errors"])
    if len(args.files) > 1:
        print(f"\n{len(args.files) - n_bad}/{len(args.files)} tệp không có lỗi.")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())
