"""D1 – Dựng bộ dữ liệu chuẩn hóa từ dữ liệu thô.

Đầu vào (thư mục `--raw`):
    vigetext/*.jsonl            các dòng của ViGEText_17to23 (id, input, target)
    vnhsge/**/MET_*.json        các đề của Bộ trong kho VNHSGE
    manual/*.txt                đề do nhóm tự gõ theo mẫu ở src/data/normalize.py

Đầu ra (thư mục `--out`):
    questions.jsonl     mọi câu hợp lệ, đủ trường nguồn gốc (kể cả câu có hình, câu trùng)
    eval_main.jsonl     các câu dùng cho đánh giá chính, đọc được bằng src.eval.mcq.load_jsonl
    rejects.jsonl       các dòng bị loại và lý do (không tách được phương án, thiếu đáp án...)
    stats.json          thống kê theo môn, năm, loại đề, nguồn, tập sau mốc
    manifest.json       mã băm SHA-256 của từng tệp đầu vào, để tái lập và ghi vào datasheet

Các bước: chuyển về lược đồ chung -> kiểm tra hợp lệ -> bỏ bản trùng nguồn gốc -> đánh dấu
trùng nội dung và gần giống -> (tùy chọn) ước lượng mức độ theo vị trí -> ghi tệp.

Chạy:  python -m src.data.build --raw data/raw --out data/processed
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

from ..eval.mcq import load_jsonl
from .adapters import from_vigetext, from_vnhsge
from .dedup import mark_exact_duplicates, mark_near_duplicates, resolve_provenance
from .fetch import sha256_file
from .normalize import coarse_level_by_position, template_to_records
from .schema import (
    eligible_for_main_eval, fill_default_n_exam, to_mcq_dict, validate_record, within_subject_qnum,
)
from .stats import format_summary, summarize_dataset


def _read_jsonl(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _write_jsonl(path, rows) -> None:
    tmp = Path(path).with_suffix(".tmp")           # ghi tệp tạm rồi đổi tên
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)


def load_raw(raw_dir):
    """Đọc mọi nguồn thô. Trả về (bản ghi, dòng bị loại, danh sách tệp đã đọc)."""
    raw_dir = Path(raw_dir)
    records, rejects, files = [], [], []

    def reject(source, source_id, reason):
        rejects.append({"source": source, "source_id": str(source_id), "reason": reason})

    for path in sorted((raw_dir / "vigetext").glob("*.jsonl")):
        files.append(path)
        for row in _read_jsonl(path):
            rec, why = from_vigetext(row)
            if rec:
                records.append(rec)
            else:
                reject("ViGEText_17to23", row.get("id"), why)

    for path in sorted((raw_dir / "vnhsge").rglob("MET_*.json")):
        files.append(path)
        with open(path, encoding="utf-8-sig") as f:
            items = json.load(f)
        for item in items:
            rec, why = from_vnhsge(item, path.stem)
            if rec:
                records.append(rec)
            else:
                reject("VNHSGE", item.get("ID", path.stem), why)

    for path in sorted((raw_dir / "manual").glob("*.txt")):
        files.append(path)
        recs, errors = template_to_records(path.read_text(encoding="utf-8"))
        records += recs
        for e in errors:
            reject("tu_so_hoa", path.name, e)
    return records, rejects, files


# Ngưỡng vị trí cho nhãn mức độ hai mức của đề THPT 2017–2024.
# Bộ GD&ĐT không công bố mức độ từng câu, và cũng chưa từng cụ thể hóa tỉ lệ câu cơ bản/phân hóa
# (lời Cục trưởng Cục Quản lý chất lượng, 12/2018). Căn cứ chỉ là mô tả của báo chí và phân tích
# đề của giáo viên, đã mở bài gốc ngày 26/11/2026 (xem data/sources.json mục "muc_do"):
#   - đề xếp câu từ dễ đến khó (báo viết về kỳ thi 2017; giáo viên nhận xét đề tham khảo Toán 2022);
#   - phần câu cơ bản: 60% (kỳ thi 2017, thiết kế đề 2018); 70–75% (đề 2021 và đề tham khảo 2022
#     của hai môn); 80% (đề tham khảo Lịch sử 2022).
# Vì tỉ lệ khác nhau theo năm và theo môn, chỉ gắn nhãn ở hai đầu và để trống vùng giữa.
# Ngưỡng 0,60 là mức thấp nhất trong các mô tả; ngưỡng 0,75 theo phân tích của hai môn.
# Nhóm quyết định giữ 0,75 (26/11/2026) dù đề tham khảo Lịch sử 2022 được phân tích là 80%:
# với đề đó, một số câu mang nhãn PH có thể thuộc mức cơ bản. Đây là hạn chế đã biết; mẫu gắn
# tay (src/data/levels.py) cho biết sai lệch theo từng môn.
LEVEL_BASIC_UPTO = 0.60
LEVEL_HARD_FROM = 0.75
DEFAULT_LEVEL_CUTS = (LEVEL_BASIC_UPTO, LEVEL_HARD_FROM)


def _position_in_subject(rec: dict):
    """Số thứ tự của câu trong phần môn của nó. Đề tổ hợp 120 câu đánh số liền ba môn
    (1–40, 41–80, 81–120) nên phải quy về 1–40."""
    n = rec.get("n_exam")
    if not n:
        return None
    q = within_subject_qnum(rec["subject"], rec["qnum"])
    return q if 1 <= q <= n else None


def assign_levels_by_position(records: list, cuts=DEFAULT_LEVEL_CUTS) -> dict:
    """Gắn mức độ hai mức (CB, PH) theo vị trí cho đề THPT 2017–2024. Trả về số câu mỗi loại.

    Không áp dụng cho:
      - Tiếng Anh: đề xếp theo dạng bài (phát âm, điền từ, đọc hiểu), không theo độ khó;
      - đề từ 2025 và đề đánh giá năng lực: không có căn cứ rằng câu xếp từ dễ đến khó.
    Không ghi đè nhãn đã có (nhãn gắn tay hoặc nhãn của nguồn).
    """
    counts = {"CB": 0, "PH": 0, "giua": 0}
    for r in records:
        if r.get("level") or r["exam_type"] != "thpt" or r["year"] > 2024 or r["subject"] == "Tiếng Anh":
            continue
        q = _position_in_subject(r)
        if q is None:
            continue
        level = coarse_level_by_position(q, r["n_exam"], *cuts)
        if level:
            r["level"], r["level_source"] = level, "vi_tri"
        counts[level or "giua"] += 1
    return counts


def prepare(raw_dir, level_cuts=DEFAULT_LEVEL_CUTS, near_threshold: float = 0.85) -> dict:
    """Chạy quy trình tới ngay trước bước ghi tệp, KHÔNG ghi gì xuống đĩa.

    Trả về dict:
      records      mọi bản ghi chuyển được về lược đồ chung (trước khi kiểm tra hợp lệ)
      kept         bản ghi hợp lệ còn lại sau khi bỏ bản trùng nguồn gốc, đã đánh dấu trùng nội dung,
                   gần giống và mức độ theo vị trí; xếp theo id
      rejects      các dòng bị loại kèm lý do
      files        các tệp thô đã đọc
      cross_check, n_exact, n_near, n_levels   số liệu của từng bước, để ghi vào stats.json
    Dùng chung cho `build` (ghi cả bộ) và src/data/after_cutoff.py (chỉ ghi phần câu mới)."""
    records, rejects, files = load_raw(raw_dir)

    valid = []
    for r in records:
        errors = validate_record(fill_default_n_exam(r))
        if errors:
            rejects.append({"source": r.get("source", ""), "source_id": r.get("source_id", ""),
                            "reason": "; ".join(errors)})
        else:
            valid.append(r)

    kept, dropped, cross_check = resolve_provenance(valid)
    for r, why in dropped:
        rejects.append({"source": r["source"], "source_id": r["source_id"], "reason": why})
    n_exact = mark_exact_duplicates(kept)
    n_near = mark_near_duplicates(kept, threshold=near_threshold)
    n_levels = assign_levels_by_position(kept, level_cuts) if level_cuts else {}

    kept.sort(key=lambda r: r["id"])
    return {"records": records, "kept": kept, "rejects": rejects, "files": files, "cross_check": cross_check,
            "n_exact": n_exact, "n_near": n_near, "n_levels": n_levels}


def build(raw_dir, out_dir, level_cuts=DEFAULT_LEVEL_CUTS, near_threshold: float = 0.85) -> dict:
    """Chạy toàn bộ quy trình và ghi tệp. Trả về bản thống kê.
    `level_cuts=None` thì không ước lượng mức độ theo vị trí.

    LƯU Ý: lệnh này GHI ĐÈ eval_main.jsonl trong `out_dir`. Mọi kết quả D2–D5 gắn với tệp eval_main.jsonl
    đã dùng khi chấm (5 713 câu); thêm đề mới rồi dựng lại vào cùng thư mục sẽ làm đổi thứ tự xáo cố định
    (`fixed_order`), tức đổi tập thử và mọi phép "N câu đầu". Câu công bố sau mốc dữ liệu được dựng thành
    tệp riêng bằng src/data/after_cutoff.py."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    p = prepare(raw_dir, level_cuts, near_threshold)
    records, kept, rejects, files = p["records"], p["kept"], p["rejects"], p["files"]
    cross_check, n_exact, n_near, n_levels = p["cross_check"], p["n_exact"], p["n_near"], p["n_levels"]

    main = [to_mcq_dict(r) for r in kept if eligible_for_main_eval(r)]
    _write_jsonl(out_dir / "questions.jsonl", kept)
    _write_jsonl(out_dir / "eval_main.jsonl", main)
    _write_jsonl(out_dir / "rejects.jsonl", rejects)

    # Tự kiểm: tệp đánh giá phải đọc lại được bằng đúng hàm mà A1 dùng, đủ số câu
    reloaded = load_jsonl(out_dir / "eval_main.jsonl")
    if len(reloaded) != len(main):
        raise RuntimeError("eval_main.jsonl đọc lại không đủ số câu")

    stats = summarize_dataset(kept)
    stats["build"] = {
        "n_raw_converted": len(records), "n_rejected": len(rejects),
        "n_shared_between_sources": cross_check["n_shared"],
        "n_answer_conflict_between_sources": cross_check["n_answer_conflict"],
        "n_cross_checked": sum(1 for r in kept if r.get("cross_checked")),
        "n_exact_dup_marked": n_exact, "n_near_dup_clusters": n_near,
        "n_levels_by_position": n_levels, "level_cuts": list(level_cuts) if level_cuts else None,
        "near_threshold": near_threshold,
    }
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    manifest = {
        "built_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "inputs": [{"path": str(p.relative_to(raw_dir)), "sha256": sha256_file(p)} for p in files],
        "outputs": {name: sha256_file(out_dir / name)
                    for name in ("questions.jsonl", "eval_main.jsonl", "rejects.jsonl")},
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    return stats


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Dựng bộ dữ liệu chuẩn hóa cho D1")
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--level-cuts", default=",".join(str(x) for x in DEFAULT_LEVEL_CUTS),
                    help="hai ngưỡng vị trí cho nhãn mức độ: cơ bản tới đâu, phân hóa từ đâu")
    ap.add_argument("--no-levels", action="store_true", help="không ước lượng mức độ theo vị trí")
    ap.add_argument("--near-threshold", type=float, default=0.85)
    args = ap.parse_args(argv)
    cuts = None if args.no_levels else tuple(float(x) for x in args.level_cuts.split(","))
    stats = build(args.raw, args.out, cuts, args.near_threshold)
    print(format_summary(stats))
    b = stats["build"]
    print(f"Bị loại khi dựng: {b['n_rejected']} dòng (xem rejects.jsonl)")


if __name__ == "__main__":
    main()
