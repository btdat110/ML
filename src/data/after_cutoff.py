"""D2(c) – Tách riêng các câu công bố SAU mốc dữ liệu của mô hình thành tệp riêng.

Vì sao không dựng lại eval_main.jsonl. Mọi kết quả D2(a), D2(b), D3, D4, D5 gắn với tệp eval_main.jsonl
đã dùng khi chấm (5 713 câu, đề 2017–2023). Thêm đề 2025–2026 rồi dựng lại vào cùng tệp thì các câu cũ
không đổi, nhưng thứ tự xáo cố định (`fixed_order`, phụ thuộc tập id) đổi theo: tập thử, tập chính và
mọi phép "N câu đầu" sẽ chọn ra câu khác, và các kết quả đã có không còn tái lập được. Vì vậy mô-đun
này chạy lại đúng quy trình của src/data/build.py TRONG BỘ NHỚ (để việc bỏ trùng và đánh dấu gần giống
vẫn xét cả câu cũ lẫn câu mới), kiểm rằng mọi dòng của eval_main.jsonl hiện có vẫn y nguyên, rồi chỉ
ghi phần câu MỚI ra một thư mục riêng.

Ba đợt công bố. Xếp các mốc dữ liệu theo thời gian (hiện có hai: 1/2025 của Gemma 4, 3/2026 của
Qwen3.5). `period` của một câu là số mốc mà câu CHẮC CHẮN đứng sau:
    0   công bố trước mọi mốc          (ví dụ đề tham khảo 2025, công bố 10/2024)
    1   sau mốc sớm nhất, chưa sau mốc muộn nhất   (đề chính thức 2025)
    2   sau mọi mốc                     (đề chính thức 2026)
Câu có ngày công bố sát một mốc (không chắc trước, không chắc sau) không được xếp vào đợt nào và không
vào tệp đánh giá nào; chúng được đếm ở `sat_moc`.

Đầu ra (thư mục `--out`, mặc định data/processed/sau_moc; có nội dung đề nên không đưa lên Git):
    eval_sau_moc.jsonl        câu đủ điều kiện, công bố sau ít nhất một mốc (period >= 1)
    eval_doi_chung.jsonl      câu đủ điều kiện, cùng các kỳ thi mới nhưng công bố TRƯỚC mọi mốc (period = 0):
                              nhóm đối chứng cùng định dạng
    questions_bo_sung.jsonl   mọi bản ghi mới, đủ trường nguồn gốc (kể cả câu có hình), thêm trường `period`
    nhom.json                 với từng câu của hai tệp eval: đợt, kỳ thi, loại đề, ngày công bố, môn (không có nội dung đề)
    stats.json                số câu theo đợt, kỳ thi, môn; số câu sau mốc của từng mô hình
    manifest.json             mã băm của tệp đầu vào, của eval_main.jsonl làm gốc, và của các tệp đầu ra
Hai tệp eval có đúng định dạng của eval_main.jsonl, đọc được bằng src.eval.mcq.load_jsonl.

Chạy:  python3 -m src.data.after_cutoff --raw data/raw --base data/processed --out data/processed/sau_moc
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import Counter
from pathlib import Path
from typing import Optional, Sequence

from ..eval.mcq import load_jsonl
from .build import DEFAULT_LEVEL_CUTS, _read_jsonl, _write_jsonl, prepare
from .fetch import sha256_file
from .schema import LETTERS, eligible_for_main_eval, is_after_cutoff, is_before_cutoff, to_mcq_dict
from .stats import CUTOFF_KIND, MODEL_CUTOFFS

EVAL_AFTER = "eval_sau_moc.jsonl"
EVAL_CONTROL = "eval_doi_chung.jsonl"
QUESTIONS_NEW = "questions_bo_sung.jsonl"
GROUPS = "nhom.json"
OUTPUTS = (EVAL_AFTER, EVAL_CONTROL, QUESTIONS_NEW, GROUPS)


def sorted_cutoffs(cutoffs: Optional[dict] = None, kinds: Optional[dict] = None) -> list:
    """Danh sách mốc xếp từ sớm đến muộn: [{"model", "cutoff", "kind"}, ...]. Vị trí trong danh sách là
    `cutoff_rank` của mô hình, dùng ở src/eval/cutoff_compare.py."""
    cutoffs = MODEL_CUTOFFS if cutoffs is None else cutoffs
    kinds = CUTOFF_KIND if kinds is None else kinds
    rows = [{"model": m, "cutoff": c, "kind": kinds.get(m, "cong_bo")} for m, c in cutoffs.items()]
    return sorted(rows, key=lambda r: (r["cutoff"], r["model"]))


def period_of(published: str, cutoff_dates: Sequence[str]) -> Optional[int]:
    """Số mốc trong `cutoff_dates` mà câu công bố ngày `published` CHẮC CHẮN đứng sau.

    Trả về None nếu có mốc mà câu không chắc đứng trước cũng không chắc đứng sau (ngày công bố ghi
    thiếu chi tiết và trùng tháng với mốc): xếp câu đó vào phía nào cũng có thể sai."""
    n_after = 0
    for c in cutoff_dates:
        if is_after_cutoff(published, c):
            n_after += 1
        elif not is_before_cutoff(published, c):
            return None
    return n_after


def exam_family(rec: dict) -> str:
    """Kỳ thi của câu: "thpt", hoặc "dgnl-<đơn vị tổ chức>" (mỗi đơn vị một định dạng đề riêng)."""
    return rec["exam_type"] if rec["exam_type"] == "thpt" else f"{rec['exam_type']}-{rec.get('organizer', '')}"


def exam_label(rec: dict) -> str:
    """Một đợt đề cụ thể: kỳ thi, năm, loại đề. Ví dụ "thpt-2025-tham_khao"."""
    return f"{exam_family(rec)}-{rec['year']}-{rec['exam_kind']}"


def _check_base_unchanged(base_rows: list, main_by_id: dict) -> None:
    """Mọi dòng của eval_main.jsonl hiện có phải xuất hiện y nguyên trong lần dựng mới."""
    missing = [r["id"] for r in base_rows if r["id"] not in main_by_id]
    changed = [r["id"] for r in base_rows if r["id"] in main_by_id and main_by_id[r["id"]] != r]
    if missing or changed:
        raise ValueError(
            f"Dữ liệu thô không còn tái tạo được eval_main.jsonl hiện có: {len(missing)} câu biến mất "
            f"(ví dụ {missing[:3]}), {len(changed)} câu đổi nội dung (ví dụ {changed[:3]}). Không ghi gì. "
            "Kết quả D2–D5 gắn với tệp hiện có: tìm xem tệp thô nào đã đổi trước khi làm tiếp.")


def build_after_cutoff(raw_dir, base_dir, out_dir, cutoffs: Optional[dict] = None, kinds: Optional[dict] = None,
                       level_cuts=DEFAULT_LEVEL_CUTS, near_threshold: float = 0.85) -> dict:
    """Dựng các tệp của tập bổ sung (câu chưa có trong `base_dir`/eval_main.jsonl). Trả về bản thống kê.

    `base_dir` chỉ được ĐỌC. Báo lỗi và không ghi gì nếu dữ liệu thô hiện tại không tái tạo được y nguyên
    từng dòng của eval_main.jsonl trong `base_dir`, hoặc nếu `out_dir` trùng `base_dir`.
    """
    raw_dir, base_dir, out_dir = Path(raw_dir), Path(base_dir), Path(out_dir)
    if out_dir.resolve() == base_dir.resolve():
        raise ValueError("Thư mục ra phải khác thư mục gốc: mô-đun này không được ghi vào chỗ của eval_main.jsonl")
    base_path = base_dir / "eval_main.jsonl"
    base_rows = _read_jsonl(base_path)
    base_ids = {r["id"] for r in base_rows}
    # "Câu mới" = bản ghi chưa có trong lần dựng gốc, kể cả phần không đủ điều kiện đánh giá (câu có hình)
    base_all_ids = {r["id"] for r in _read_jsonl(base_dir / "questions.jsonl")}
    if not base_ids <= base_all_ids:
        raise ValueError("eval_main.jsonl và questions.jsonl trong thư mục gốc không cùng một lần dựng")

    p = prepare(raw_dir, level_cuts, near_threshold)
    kept = p["kept"]
    main_by_id = {r["id"]: to_mcq_dict(r) for r in kept if eligible_for_main_eval(r)}
    _check_base_unchanged(base_rows, main_by_id)

    cut = sorted_cutoffs(cutoffs, kinds)
    dates = [c["cutoff"] for c in cut]
    new_all = [dict(r, period=period_of(r["published"], dates)) for r in kept if r["id"] not in base_all_ids]
    new_eval = [r for r in new_all if eligible_for_main_eval(r)]
    if any(r["id"] in base_ids for r in new_eval):
        raise RuntimeError("Câu mới trùng id với câu của eval_main.jsonl")          # không thể xảy ra

    after = [r for r in new_eval if r["period"] is not None and r["period"] >= 1]
    control = [r for r in new_eval if r["period"] == 0]
    near_cut = [r for r in new_eval if r["period"] is None]

    def group_row(r, file):
        return {"file": file, "period": r["period"], "published": r["published"], "family": exam_family(r),
                "exam": exam_label(r), "exam_kind": r["exam_kind"], "exam_code": r.get("exam_code", ""),
                "subject": r["subject"], "year": r["year"], "near_dup_of": r.get("near_dup_of", "")}

    groups = {
        "cutoffs": cut,
        "base": {"file": "eval_main.jsonl", "n": len(base_rows), "sha256": sha256_file(base_path)},
        "questions": {**{r["id"]: group_row(r, "sau_moc") for r in after},
                      **{r["id"]: group_row(r, "doi_chung") for r in control}},
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / EVAL_AFTER, [to_mcq_dict(r) for r in after])
    _write_jsonl(out_dir / EVAL_CONTROL, [to_mcq_dict(r) for r in control])
    _write_jsonl(out_dir / QUESTIONS_NEW, new_all)
    with open(out_dir / GROUPS, "w", encoding="utf-8") as f:
        json.dump(groups, f, ensure_ascii=False, indent=1)

    # Tự kiểm: hai tệp đánh giá đọc lại được bằng đúng hàm mà A1 dùng, rời nhau và rời eval_main
    loaded = {name: load_jsonl(out_dir / name) for name in (EVAL_AFTER, EVAL_CONTROL)}
    ids_a, ids_c = ({q.id for q in loaded[name]} for name in (EVAL_AFTER, EVAL_CONTROL))
    if len(ids_a) != len(after) or len(ids_c) != len(control) or ids_a & ids_c or (ids_a | ids_c) & base_ids:
        raise RuntimeError("Tệp câu sau mốc và tệp đối chứng đọc lại không đúng, hoặc trùng câu với nhau/với eval_main")

    stats = summarize_new(new_all, cut)
    stats["base"] = groups["base"]
    stats["near_cut_ids"] = sorted(r["id"] for r in near_cut)
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    manifest = {
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "inputs": [{"path": str(f.relative_to(raw_dir)), "sha256": sha256_file(f)} for f in p["files"]],
        "base": groups["base"],
        "outputs": {name: sha256_file(out_dir / name) for name in OUTPUTS},
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return stats


def summarize_new(new_all: list, cut: list) -> dict:
    """Thống kê tập bổ sung. `new_all`: bản ghi mới đã có trường `period`; `cut`: kết quả của `sorted_cutoffs`."""
    ev = [r for r in new_all if eligible_for_main_eval(r)]
    placed = [r for r in ev if r["period"] is not None]

    def count(rows, key):
        c = Counter(str(key(r)) for r in rows)
        return dict(sorted(c.items()))

    by_exam = {}
    for r in placed:
        d = by_exam.setdefault(exam_label(r), {"period": r["period"], "family": exam_family(r), "n": 0,
                                               "published": set(), "by_subject": Counter()})
        if d["period"] != r["period"]:
            raise ValueError(f"Đợt đề {exam_label(r)} có câu thuộc hai đợt công bố khác nhau")
        d["n"] += 1
        d["published"].add(r["published"])
        d["by_subject"][r["subject"]] += 1
    for d in by_exam.values():
        d["published"] = sorted(d["published"])
        d["by_subject"] = dict(sorted(d["by_subject"].items()))

    answers = Counter(r["answer"] for r in placed)
    return {
        "cutoffs": cut,
        "n_new_records": len(new_all),
        "n_new_eval": len(ev),
        "excluded": {"has_image": sum(1 for r in new_all if r.get("has_image")),
                     "needs_atlas": sum(1 for r in new_all if r.get("needs_atlas")),
                     "dup_of": sum(1 for r in new_all if r.get("dup_of"))},
        "n_after": sum(1 for r in placed if r["period"] >= 1),           # eval_sau_moc.jsonl
        "n_control": sum(1 for r in placed if r["period"] == 0),         # eval_doi_chung.jsonl
        "n_near_cut": len(ev) - len(placed),                             # sát mốc: không vào tệp nào
        "by_period": count(placed, lambda r: r["period"]),
        # số câu CHẮC CHẮN sau mốc của từng mô hình: mốc đứng thứ k thì cần period > k
        "after_cutoff": {c["model"]: {"cutoff": c["cutoff"], "kind": c["kind"],
                                      "n": sum(1 for r in placed if r["period"] > k)} for k, c in enumerate(cut)},
        "by_exam": dict(sorted(by_exam.items(), key=lambda kv: (kv[1]["period"], kv[0]))),
        "by_subject": {"sau_moc": count([r for r in placed if r["period"] >= 1], lambda r: r["subject"]),
                       "doi_chung": count([r for r in placed if r["period"] == 0], lambda r: r["subject"])},
        "by_source": count(ev, lambda r: r["source"]),
        "by_level": count(ev, lambda r: r.get("level", "")),
        "n_near_dup": sum(1 for r in ev if r.get("near_dup_of")),        # gần giống một câu khác (cũ hoặc mới)
        "n_shuffle_not_ok": sum(1 for r in ev if not r.get("shuffle_ok", True)),
        "answer_counts": {a: answers.get(a, 0) for a in LETTERS},
    }


def format_summary(stats: dict) -> str:
    lines = [
        f"Bản ghi mới: {stats['n_new_records']}  |  đủ điều kiện đánh giá: {stats['n_new_eval']}",
        f"Bị loại: có hình {stats['excluded']['has_image']}, cần Atlat {stats['excluded']['needs_atlas']}, "
        f"trùng nội dung {stats['excluded']['dup_of']}",
        f"Câu sau mốc (eval_sau_moc.jsonl): {stats['n_after']}  |  đối chứng trước mọi mốc "
        f"(eval_doi_chung.jsonl): {stats['n_control']}  |  sát mốc, không dùng: {stats['n_near_cut']}",
    ]
    for model, d in stats["after_cutoff"].items():
        kind = "mốc công bố" if d["kind"] == "cong_bo" else "cận trên của mốc"
        lines.append(f"Chắc chắn sau {d['cutoff']} ({kind}) của {model}: {d['n']} câu")
    for name, d in stats["by_exam"].items():
        lines.append(f"  đợt {d['period']}  {name:32s} {d['n']:4d} câu  công bố {', '.join(d['published'])}")
    lines.append(f"Gần giống một câu khác: {stats['n_near_dup']}  |  không hoán vị được: {stats['n_shuffle_not_ok']}")
    lines.append("Đáp án: " + ", ".join(f"{k} {v}" for k, v in stats["answer_counts"].items()))
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="D2(c): tách riêng câu công bố sau mốc dữ liệu, không đụng eval_main.jsonl")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--base", default="data/processed", help="thư mục có eval_main.jsonl hiện dùng (chỉ đọc)")
    ap.add_argument("--out", default="data/processed/sau_moc")
    args = ap.parse_args(argv)
    stats = build_after_cutoff(args.raw, args.base, args.out)
    print(format_summary(stats))
    print(f"eval_main.jsonl làm gốc: {stats['base']['n']} câu, giữ nguyên (SHA-256 {stats['base']['sha256'][:16]}…)")


if __name__ == "__main__":
    main()
