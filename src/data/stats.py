"""D1 – Thống kê bộ dữ liệu sau khi chuẩn hóa.

Mọi con số đưa vào báo cáo và datasheet phải lấy từ hàm ở đây, chạy trên tệp dữ liệu thật,
không ghi tay.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import median

from ..eval.mcq import chi2_sf_df3
from .schema import LETTERS, coarse_level, eligible_for_main_eval, is_after_cutoff, to_mcq_dict

# Mốc dữ liệu dùng cho D2 (xem Mục D2(c) của báo cáo): Gemma 4 công bố mốc 1/2025; Qwen3.5 không công
# bố nên lấy tháng 3/2026 (ngay sau ngày tạo kho mô hình, 27–28/2/2026) làm cận trên.
MODEL_CUTOFFS = {"gemma-4-E2B": "2025-01", "qwen3.5": "2026-03"}
# Loại mốc: "cong_bo" = mốc do nhà phát triển công bố; "can_tren" = chỉ biết mốc không muộn hơn ngày này
# (mô hình đã có mặt trước ngày này). Với mốc "can_tren", câu công bố trước ngày đó CHƯA CHẮC nằm trước mốc thật.
CUTOFF_KIND = {"gemma-4-E2B": "cong_bo", "qwen3.5": "can_tren"}


def _count(records, key) -> dict:
    c = Counter(str(r.get(key) if r.get(key) is not None else "") for r in records)
    return dict(sorted(c.items()))


def summarize_dataset(records: list, cutoffs: dict = None) -> dict:
    """Tổng hợp số lượng theo môn, năm, loại đề, nguồn; các cờ; phân bố đáp án; tập sau mốc."""
    cutoffs = MODEL_CUTOFFS if cutoffs is None else cutoffs
    main = [r for r in records if eligible_for_main_eval(r)]

    subject_year = defaultdict(Counter)
    subject_level = defaultdict(Counter)          # mức độ quy về hai mức: CB, PH, "" (chưa gắn)
    for r in main:
        subject_year[r["subject"]][str(r["year"])] += 1
        subject_level[r["subject"]][coarse_level(r.get("level", ""))] += 1

    # Đáp án của đề thật phải phân bố gần đều trên A, B, C, D. Lệch mạnh là dấu hiệu lỗi
    # khi tách phương án hoặc khi đọc đáp án.
    answers = Counter(r["answer"] for r in main)
    n = len(main)
    chi2 = sum((answers.get(a, 0) - n / 4) ** 2 / (n / 4) for a in LETTERS) if n else 0.0

    after = {}
    for model, cutoff in cutoffs.items():
        sel = [r for r in main if is_after_cutoff(r["published"], cutoff)]
        after[model] = {"cutoff": cutoff, "n": len(sel), "by_subject": _count(sel, "subject")}

    lengths = [len(to_mcq_dict(r)["question"]) for r in main]
    return {
        "n_total": len(records),
        "n_exact_dup": sum(1 for r in records if r.get("dup_of")),
        "n_main_eval": n,
        "excluded": {
            "has_image": sum(1 for r in records if r.get("has_image")),
            "needs_atlas": sum(1 for r in records if r.get("needs_atlas")),
            "dup_of": sum(1 for r in records if r.get("dup_of")),
        },
        "review": {     # không bị loại, nhưng nên xem lại bằng mắt
            "mentions_figure": sum(1 for r in main if r.get("mentions_figure")),
            "near_dup": sum(1 for r in main if r.get("near_dup_of")),
            "shuffle_not_ok": sum(1 for r in main if not r.get("shuffle_ok", True)),
        },
        "by_subject": _count(main, "subject"),
        "by_year": _count(main, "year"),
        "by_exam_type": _count(main, "exam_type"),
        "by_exam_kind": _count(main, "exam_kind"),
        "by_source": _count(main, "source"),
        "by_level": _count(main, "level"),
        "by_level_source": _count(main, "level_source"),
        "subject_level": {s: {k: c.get(k, 0) for k in ("CB", "PH", "")}
                          for s, c in sorted(subject_level.items())},
        "subject_year": {s: dict(sorted(c.items())) for s, c in sorted(subject_year.items())},
        "answer_counts": {a: answers.get(a, 0) for a in LETTERS},
        "answer_chi2": chi2,
        "answer_chi2_p": chi2_sf_df3(chi2) if n else 1.0,
        "after_cutoff": after,
        "question_chars": {
            "median": median(lengths) if lengths else 0,
            "max": max(lengths) if lengths else 0,
        },
    }


def format_summary(stats: dict) -> str:
    """Bản tóm tắt dạng chữ để in ra màn hình hoặc dán vào nhật ký."""
    lines = [
        f"Tổng số bản ghi: {stats['n_total']}  |  dùng cho đánh giá chính: {stats['n_main_eval']}",
        f"Bị loại: có hình {stats['excluded']['has_image']}, cần Atlat "
        f"{stats['excluded']['needs_atlas']}, trùng nội dung {stats['excluded']['dup_of']}",
        f"Cần xem lại: nhắc tới hình/bảng {stats['review']['mentions_figure']}, gần giống "
        f"{stats['review']['near_dup']}, không hoán vị được {stats['review']['shuffle_not_ok']}",
        "Theo môn: " + ", ".join(f"{k} {v}" for k, v in stats["by_subject"].items()),
        "Theo năm: " + ", ".join(f"{k} {v}" for k, v in stats["by_year"].items()),
        "Theo loại đề: " + ", ".join(f"{k} {v}" for k, v in stats["by_exam_kind"].items()),
        "Theo nguồn: " + ", ".join(f"{k} {v}" for k, v in stats["by_source"].items()),
        "Theo mức độ: " + ", ".join(f"{k or 'chưa gắn'} {v}" for k, v in stats["by_level"].items()),
        "Đáp án: " + ", ".join(f"{k} {v}" for k, v in stats["answer_counts"].items())
        + f"  (khi-bình phương = {stats['answer_chi2']:.2f}, p = {stats['answer_chi2_p']:.3f})",
    ]
    for model, d in stats["after_cutoff"].items():
        lines.append(f"Sau mốc {d['cutoff']} của {model}: {d['n']} câu")
    return "\n".join(lines)
