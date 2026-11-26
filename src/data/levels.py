"""D1 – Kiểm chứng nhãn mức độ ước lượng theo vị trí bằng một mẫu gắn nhãn tay.

Nhãn mức độ trong bộ dữ liệu (CB = cơ bản, PH = phân hóa) được suy từ vị trí của câu trong đề,
vì Bộ GD&ĐT không công bố mức độ từng câu. Một ước lượng chỉ dùng được khi đã đo xem nó khớp với
đánh giá của người đến đâu. Quy trình:

  1. `sample`: rút mẫu phân tầng theo môn × nhãn vị trí, mỗi ô `per_cell` câu, seed cố định.
     Ghi hai tệp:
       phieu_gan_nhan.csv   phiếu để người gắn nhãn điền cột `level`: CB (cơ bản) hoặc PH (phân
                            hóa). Ai muốn gắn chi tiết hơn thì điền NB, TH, VD, VDC; khi chấm,
                            NB và TH được tính là CB, VD và VDC được tính là PH.
                            Phiếu KHÔNG có năm, số câu hay nhãn vị trí: người gắn nhãn không
                            được biết câu nằm ở đâu trong đề, nếu không họ sẽ gắn theo vị trí.
       khoa_mau.csv         ánh xạ số dòng -> id và nhãn vị trí. Chỉ mở khi chấm.
  2. Hai người gắn nhãn độc lập, mỗi người điền một bản sao của phiếu.
  3. `score`: tính
       - mức đồng thuận giữa hai người: tỉ lệ trùng và hệ số kappa của Cohen ở 2 mức (và ở 4 mức
         nếu cả hai người đều gắn 4 mức). Nếu hai người còn không thống nhất với nhau thì không
         thể đòi nhãn vị trí khớp với họ;
       - mức khớp giữa nhãn vị trí và nhãn mà cả hai người cùng chọn, chung và theo từng môn.

Chạy:  python -m src.data.levels sample --data data/processed/questions.jsonl --out data/annotation
       python -m src.data.levels score --key data/annotation/khoa_mau.csv \\
              --a data/annotation/phieu_nguoi_1.csv --b data/annotation/phieu_nguoi_2.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from .schema import COARSE_LEVELS, LETTERS, LEVELS, coarse_level, eligible_for_main_eval, to_mcq_dict

SHEET_COLUMNS = ["row", "mon", "cau_hoi", "A", "B", "C", "D", "dap_an", "level"]
KEY_COLUMNS = ["row", "id", "proxy_level", "mon", "year", "qnum", "n_exam"]


# --------------------------------------------------------------------------------------
# Hệ số kappa của Cohen
# --------------------------------------------------------------------------------------

def cohen_kappa(a, b) -> float:
    """Hệ số kappa của Cohen cho hai dãy nhãn cùng độ dài.

        kappa = (p_o - p_e) / (1 - p_e)

    p_o là tỉ lệ hai người gắn trùng nhau. p_e là tỉ lệ trùng kỳ vọng nếu hai người gắn độc lập
    với đúng tần suất nhãn của từng người: p_e = tổng theo nhãn c của P_a(c) * P_b(c).
    kappa = 1 là thống nhất hoàn toàn; 0 là chỉ ngang mức trùng do ngẫu nhiên; âm là tệ hơn ngẫu nhiên.
    Cần kappa chứ không chỉ p_o vì khi một nhãn chiếm đa số, hai người gắn bừa vẫn trùng nhau nhiều.
    Trả về NaN nếu p_e = 1 (cả hai chỉ dùng đúng một nhãn giống nhau): khi đó kappa không xác định.
    """
    if len(a) != len(b) or not a:
        raise ValueError("hai dãy nhãn phải cùng độ dài và khác rỗng")
    n = len(a)
    p_o = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    p_e = sum(ca[c] * cb[c] for c in ca) / (n * n)
    if p_e >= 1.0:
        return float("nan")
    return (p_o - p_e) / (1 - p_e)


# --------------------------------------------------------------------------------------
# Rút mẫu
# --------------------------------------------------------------------------------------

def draw_sample(records: list, per_cell: int = 15, seed: int = 12):
    """Rút mẫu phân tầng theo (môn, nhãn vị trí). Trả về (các dòng của phiếu, các dòng của khóa).

    Chỉ lấy câu thuộc đánh giá chính và đang mang nhãn ước lượng theo vị trí. Mỗi ô lấy tối đa
    `per_cell` câu, nên hai mức CB và PH có cỡ mẫu ngang nhau ở mọi môn dù trong dữ liệu CB nhiều
    gấp đôi PH. Thứ tự dòng được xáo để người gắn nhãn không đoán được ô.
    """
    cells = defaultdict(list)
    for r in records:
        if eligible_for_main_eval(r) and r.get("level_source") == "vi_tri" and r.get("level") in COARSE_LEVELS:
            cells[(r["subject"], r["level"])].append(r)
    rng = random.Random(seed)
    chosen = []
    for cell in sorted(cells):
        pool = sorted(cells[cell], key=lambda r: r["id"])        # thứ tự cố định trước khi rút
        chosen += rng.sample(pool, min(per_cell, len(pool)))
    rng.shuffle(chosen)

    sheet, key = [], []
    for row, r in enumerate(chosen, start=1):
        d = to_mcq_dict(r)
        sheet.append({"row": row, "mon": r["subject"], "cau_hoi": d["question"],
                      **dict(zip(LETTERS, d["options"])), "dap_an": r["answer"], "level": ""})
        key.append({"row": row, "id": r["id"], "proxy_level": r["level"], "mon": r["subject"],
                    "year": r["year"], "qnum": r["qnum"], "n_exam": r["n_exam"]})
    return sheet, key


def _write_csv(path, columns, rows) -> None:
    # utf-8-sig để Excel và Google Sheets nhận đúng tiếng Việt
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def _read_csv(path) -> list:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# --------------------------------------------------------------------------------------
# Chấm
# --------------------------------------------------------------------------------------

def score(key_rows: list, sheet_a: list, sheet_b: list) -> dict:
    """So nhãn của hai người với nhau và với nhãn vị trí.

    Nhãn hợp lệ: CB, PH, hoặc NB, TH, VD, VDC. Dòng nào một trong hai người bỏ trống hoặc điền
    nhãn khác thì bị loại và được đếm. Mọi phép so với nhãn vị trí đều làm ở 2 mức.
    """
    proxy = {str(k["row"]): k for k in key_rows}
    la = {str(r["row"]): r.get("level", "").strip().upper() for r in sheet_a}
    lb = {str(r["row"]): r.get("level", "").strip().upper() for r in sheet_b}
    valid = LEVELS + COARSE_LEVELS
    rows = [row for row in proxy if la.get(row) in valid and lb.get(row) in valid]
    if not rows:
        raise ValueError("không có dòng nào được cả hai người gắn nhãn hợp lệ (CB, PH hoặc NB, TH, VD, VDC)")

    a4, b4 = [la[r] for r in rows], [lb[r] for r in rows]
    a2, b2 = [coarse_level(x) for x in a4], [coarse_level(x) for x in b4]
    # Đồng thuận ở 4 mức chỉ có nghĩa khi cả hai người đều gắn 4 mức ở mọi dòng
    four = all(x in LEVELS for x in a4 + b4)
    px = [proxy[r]["proxy_level"] for r in rows]

    def rate(pairs):
        pairs = list(pairs)
        return {"k": sum(x == y for x, y in pairs), "n": len(pairs)}

    # Nhãn tham chiếu = nhãn hai mức mà cả hai người cùng chọn; câu hai người khác ý thì bỏ ra
    agreed = [i for i in range(len(rows)) if a2[i] == b2[i]]
    by_subject = defaultdict(list)
    by_proxy = defaultdict(list)
    for i in agreed:
        by_subject[proxy[rows[i]]["mon"]].append((px[i], a2[i]))
        by_proxy[px[i]].append((px[i], a2[i]))
    return {
        "n_rows": len(proxy),
        "n_scored": len(rows),
        "n_dropped": len(proxy) - len(rows),
        "annotators": {
            "agree_4": rate(zip(a4, b4)) if four else None,
            "kappa_4": cohen_kappa(a4, b4) if four else None,
            "agree_2": rate(zip(a2, b2)), "kappa_2": cohen_kappa(a2, b2),
        },
        "proxy_vs_a": {**rate(zip(px, a2)), "kappa": cohen_kappa(px, a2)},
        "proxy_vs_b": {**rate(zip(px, b2)), "kappa": cohen_kappa(px, b2)},
        "proxy_vs_consensus": {
            **rate((px[i], a2[i]) for i in agreed),
            "kappa": cohen_kappa([px[i] for i in agreed], [a2[i] for i in agreed]) if agreed else float("nan"),
            "by_proxy_level": {lv: rate(by_proxy[lv]) for lv in COARSE_LEVELS},
            "by_subject": {s: rate(v) for s, v in sorted(by_subject.items())},
        },
    }


def format_score(report: dict) -> str:
    def pct(d):
        return f"{d['k']}/{d['n']}" + (f" = {100 * d['k'] / d['n']:.1f}%" if d["n"] else "")

    an, pc = report["annotators"], report["proxy_vs_consensus"]
    lines = [f"Số câu chấm được: {report['n_scored']}/{report['n_rows']} (bỏ {report['n_dropped']} dòng thiếu nhãn)"]
    if an["agree_4"] is not None:
        lines.append(f"Hai người gắn nhãn với nhau, 4 mức: trùng {pct(an['agree_4'])}, kappa = {an['kappa_4']:.3f}")
    lines += [
        f"Hai người gắn nhãn với nhau, 2 mức: trùng {pct(an['agree_2'])}, kappa = {an['kappa_2']:.3f}",
        f"Nhãn vị trí so với người thứ nhất: {pct(report['proxy_vs_a'])}, kappa = {report['proxy_vs_a']['kappa']:.3f}",
        f"Nhãn vị trí so với người thứ hai:  {pct(report['proxy_vs_b'])}, kappa = {report['proxy_vs_b']['kappa']:.3f}",
        f"Nhãn vị trí so với nhãn hai người cùng chọn: {pct(pc)}, kappa = {pc['kappa']:.3f}",
    ]
    for lv, name in (("CB", "cơ bản"), ("PH", "phân hóa")):
        lines.append(f"  trong các câu vị trí xếp là {name}: người cũng xếp {name} ở {pct(pc['by_proxy_level'][lv])}")
    for s, d in pc["by_subject"].items():
        lines.append(f"  {s}: {pct(d)}")
    return "\n".join(lines)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Mẫu gắn nhãn tay để kiểm chứng nhãn mức độ theo vị trí")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sample", help="rút mẫu và ghi phiếu gắn nhãn")
    s.add_argument("--data", default="data/processed/questions.jsonl")
    s.add_argument("--out", default="data/annotation")
    s.add_argument("--per-cell", type=int, default=15, help="số câu mỗi ô (môn × mức)")
    s.add_argument("--seed", type=int, default=12)
    c = sub.add_parser("score", help="chấm hai phiếu đã điền")
    c.add_argument("--key", required=True)
    c.add_argument("--a", required=True)
    c.add_argument("--b", required=True)
    c.add_argument("--out", default=None, help="tệp JSON để lưu kết quả")
    args = ap.parse_args(argv)

    if args.cmd == "sample":
        with open(args.data, encoding="utf-8") as f:
            records = [json.loads(line) for line in f if line.strip()]
        sheet, key = draw_sample(records, args.per_cell, args.seed)
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        _write_csv(out / "phieu_gan_nhan.csv", SHEET_COLUMNS, sheet)
        _write_csv(out / "khoa_mau.csv", KEY_COLUMNS, key)
        cells = Counter((k["mon"], k["proxy_level"]) for k in key)
        print(f"Đã rút {len(sheet)} câu (seed {args.seed}, tối đa {args.per_cell} câu mỗi ô):")
        for subject in sorted({m for m, _ in cells}):
            print(f"  {subject}: CB {cells[(subject, 'CB')]}, PH {cells[(subject, 'PH')]}")
        print(f"Phiếu: {out / 'phieu_gan_nhan.csv'}  |  Khóa (không mở khi gắn nhãn): {out / 'khoa_mau.csv'}")
    else:
        report = score(_read_csv(args.key), _read_csv(args.a), _read_csv(args.b))
        print(format_score(report))
        if args.out:
            with open(args.out, "w", encoding="utf-8") as f:
                json.dump(report, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
