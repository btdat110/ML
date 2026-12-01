"""Dò các con số ghi trong mục D1 của báo cáo (report/sections/D1_du_lieu.tex) và trong datasheet
(data/DATASHEET.md), nơi nhận bốn phần chi tiết chuyển từ mục D1 sang ngày 30/11/2026: điều khoản sử dụng và
robots.txt, các lớp kiểm của đề gõ tay, thống kê mô tả, cách tái lập.

Số ĐẾM gốc (số dòng đọc, số dòng bị loại theo lý do, số câu theo môn và năm, bảng chéo của mẫu gắn nhãn tay,
số liệu của các lớp kiểm đề gõ tay) được chép vào đây, kèm nguồn. Mọi số SUY RA (tổng, tỉ lệ, khoảng Wilson,
kappa, khi-bình phương) được tính lại ở đây rồi dò trong tệp LaTeX. Nếu máy có data/processed, data/annotation
hoặc data/raw/manual (các thư mục này không nằm trong Git) thì test cuối còn đếm lại từ chính các tệp đó.
Không cần torch. Nếu không có thư mục report (ví dụ trên Drive) thì các test tự bỏ qua.

Chạy:  python -m pytest tests/test_report_d1.py -q
"""

import json
import math
import re
from collections import Counter
from pathlib import Path

import pytest

from src.data.levels import cohen_kappa
from src.eval.analysis import wilson_interval
from tests.test_part_c import tex, vn
from tests.test_report_d2 import D2C_COUNTS, D2C_EXAMS, body, cells, family, ng, table

ROOT = Path(__file__).resolve().parents[1]
YEARS = (2017, 2018, 2019, 2020, 2021, 2022, 2023)

# ---- Bộ 2017–2023: data/processed (dựng 26/11/2026 bằng src/data/build.py; đếm lại 30/11/2026) ----
D1_ROWS = {"ViGEText_17to23": 4522, "VNHSGE": 3319}            # số dòng đọc từ dữ liệu thô
D1_REJECT = {                                                   # rejects.jsonl theo lý do (không kể trùng nguồn gốc và lệch đáp án)
    "essay": 30,              # môn Ngữ văn thi tự luận
    "cannot_split": 85,       # không tách được 4 phương án
    "extra_text": 8,          # phương án có xuống dòng (nghi dính chữ thừa)
    "no_stem": 5,             # chỉ có 4 phương án, không có câu hỏi hay chỉ dẫn
    "same_options": 11,       # có hai phương án giống hệt nhau (ViGEText 4, VNHSGE 7)
}
D1_SHARED, D1_CONFLICT = 1426, 32                               # câu có ở cả hai nguồn; trong đó hai nguồn khác đáp án
D1_EXCLUDED = dict(image=256, atlas=121, dup=166, dup_and_other=12)     # 12 câu trùng nội dung cũng cần hình hoặc Atlat
D1_MAIN = 5713
D1_BY_SOURCE = {"ViGEText_17to23": 4466, "VNHSGE": 1247}        # tập đánh giá chính theo nguồn
D1_CROSS_CHECKED = 1390                                         # câu của tập chính được hai nguồn cùng ghi một đáp án
D1_SUBJECT_YEAR = {                                             # tập chính theo môn và năm 2017..2023, thứ tự dòng của bảng
    "Toán": (172, 81, 170, 269, 274, 190, 79),
    "Vật lí": (146, 67, 74, 104, 105, 71, 73),
    "Hóa học": (151, 74, 76, 117, 120, 78, 77),
    "Sinh học": (139, 75, 67, 114, 106, 73, 68),
    "Lịch sử": (160, 80, 80, 116, 120, 153, 80),
    "Địa lí": (118, 42, 45, 60, 50, 69, 35),
    "Giáo dục công dân": (160, 80, 80, 120, 117, 145, 79),
    "Tiếng Anh": (0, 0, 50, 127, 148, 139, 50),
}
D1_LEVEL = {                                                    # (CB, PH, để trống)
    "Toán": (723, 328, 184), "Vật lí": (423, 118, 99), "Hóa học": (424, 164, 105), "Sinh học": (413, 137, 92),
    "Lịch sử": (469, 204, 116), "Địa lí": (186, 149, 84), "Giáo dục công dân": (461, 206, 114), "Tiếng Anh": (0, 0, 514),
}
D1_KIND = dict(chinh_thuc=3178, tham_khao=2015, minh_hoa=262, thu_nghiem=258)
D1_PAPERS = 163                                                 # số đề, tính riêng từng mã đề
D1_ANSWERS = (1521, 1414, 1401, 1377)                           # số câu có đáp án A, B, C, D
D1_FLAGS = dict(near_dup=142, mentions_figure=65, context=399, image_math=208, not_shufflable=0)
D1_LENGTH = dict(median=116, longest=2617)                      # số ký tự của đề bài trong eval_main.jsonl
LEVEL_CUTS = (0.60, 0.75)

# ---- Mẫu gắn nhãn mức độ: data/annotation (26/11/2026), chấm lại 30/11/2026 bằng src/data/levels.py ----
D1_LABEL_AB = {("CB", "CB"): 96, ("CB", "PH"): 20, ("PH", "CB"): 22, ("PH", "PH"): 72}        # (người 1, người 2): số câu
D1_LABEL_PROXY = {("CB", "CB"): 83, ("CB", "PH"): 4, ("PH", "CB"): 13, ("PH", "PH"): 68}      # (nhãn vị trí, nhãn hai người cùng chọn)
D1_LABEL_BY_SUBJECT = {"Lịch sử": (26, 26), "Hóa học": (23, 24), "Sinh học": (23, 24), "Toán": (21, 22), "Vật lí": (22, 25),
                       "Giáo dục công dân": (22, 26), "Địa lí": (14, 21)}                      # khớp / số câu hai người cùng chọn
D1_LABEL_GEO_PH = (6, 12)
D1_LABEL_VS_EACH = (173, 171)                                   # nhãn vị trí khớp người 1, người 2 trên cả 210 câu
D1_LABEL_DESIGN = dict(subjects=7, levels=2, per_cell=15)

# ---- Đề 2025–2026: data/raw/manual, data/processed/sau_moc và hai báo cáo soát ngày 29/11/2026 trong data/ ----
D1_NEW = dict(files=(11, 11, 11, 3), typed=1191, skipped=(16, 5, 2), records=1168, image=96,
              key_checked=(488, 488),       # đáp án 22 đề chính thức so với bảng của Bộ
              papers_compared=(31, 33), questions_compared=626, questions_not_compared=39,
              blind_first_pass=(660, 665),  # lượt giải độc lập đầu tiên trên câu THPT
              blind_after_fixes=((60, 60), (43, 43), (126, 126), (71, 71)),     # giải lại các câu vừa sửa, sau từng đợt
              papers_by_group=((11, 11), (11, 11), (9, 11)),                    # đề đã so với đề gốc: THPT 2026, tham khảo 2025, chính thức 2025
              not_compared=(24, 15),        # câu chưa so: GDKTPL mã 1037, Sinh học mã 0439
              dgnl_changed=6, dgnl_undetermined=(6, 5, 5))                      # câu gác lại: HCM 2025, HCM 2026, ĐHQGHN 2025
D1_HOSTS = {                                                    # máy chủ ghi ở @source_url của 36 tệp gõ tay: số tệp
    "cetqa.vnuhcm.edu.vn": 2, "resource.hsa.edu.vn": 1, "xaydungchinhsach.chinhphu.vn": 5, "laodong.vn": 11, "nhandan.vn": 1,
    "thuvienphapluat.vn": 1, "vietjack.com": 7, "prepmoon.com": 4, "loigiaihay.com": 2, "scribd.com": 1, "diemthi.giaphugroup.com": 1,
}
D1_ROBOTS_SNAPSHOTS, D1_FETCH_DELAY = 12, 2                     # số bản chụp robots.txt ngày 26/11/2026; giây nghỉ giữa hai yêu cầu
SHA_MAIN = "0e881523f6d2316596094e9879a7c4fff604b06ed7bb0d6604c9f31dbb3aa420"
SHA_NEW = {"eval_sau_moc.jsonl": "8feb49f3d9e1024da7bccbd488823dbe016c50268eb8f5420a09d058d5f07de3",
           "eval_doi_chung.jsonl": "b12da9c5382c3124e47acef0838cbd50fa34dc99708b0994576813c3d6255d5a"}
SHA_PREFIX = SHA_MAIN[:8]


def pct(k: int, n: int, digits: int = 1) -> str:
    return f"${vn(100 * k / n, digits)}\\%$"


def flat_d1() -> str:
    return " ".join(body(tex("D1_du_lieu.tex")).split())


def datasheet() -> str:
    """Văn bản của data/DATASHEET.md, gộp khoảng trắng. Bỏ qua test nếu máy không có tệp."""
    path = ROOT / "data" / "DATASHEET.md"
    if not path.exists():
        pytest.skip(f"Không có {path}")
    return " ".join(path.read_text(encoding="utf-8").split())


def md(n: int) -> str:
    """Số nguyên viết kiểu văn bản tiếng Việt của nhóm: 5713 -> '5 713'."""
    return f"{n:,}".replace(",", " ")


def chi2_sf_3(x: float) -> float:
    """Xác suất đuôi trên của phân phối khi-bình phương 3 bậc tự do (công thức đóng)."""
    return math.erfc(math.sqrt(x / 2)) + math.sqrt(2 * x / math.pi) * math.exp(-x / 2)


def labels(table_2x2: dict) -> tuple:
    a, b = [], []
    for (x, y), n in table_2x2.items():
        a += [x] * n
        b += [y] * n
    return a, b


def funnel() -> dict:
    """Số dòng còn lại sau từng bước lọc, tính từ các số đếm gốc."""
    read = sum(D1_ROWS.values())
    fmt = sum(v for k, v in D1_REJECT.items() if k != "essay")
    valid = read - D1_REJECT["essay"] - fmt
    dup_prov = D1_SHARED - D1_CONFLICT
    distinct = valid - dup_prov - 2 * D1_CONFLICT
    dup_left = D1_EXCLUDED["dup"] - D1_EXCLUDED["dup_and_other"]
    main = distinct - D1_EXCLUDED["image"] - D1_EXCLUDED["atlas"] - dup_left
    return dict(read=read, fmt=fmt, valid=valid, dup_prov=dup_prov, distinct=distinct, dup_left=dup_left, main=main)


# --------------------------------------------------------------------------------------
# Ba bảng
# --------------------------------------------------------------------------------------

def test_d1_funnel_table():
    f = funnel()
    assert (f["valid"], f["distinct"], f["main"]) == (7702, 6244, D1_MAIN)
    rows = {cells(l)[0]: cells(l)[1] for l in table(body(tex("D1_du_lieu.tex")), "tab:D1-loc") if l.count("&") == 1}
    expected = [
        ("Dòng đọc từ hai nguồn", f"${ng(f['read'])}$"), ("\\quad bỏ: câu tự luận", f"$-{D1_REJECT['essay']}$"),
        ("\\quad bỏ: lỗi gõ ở nguồn", f"$-{f['fmt']}$"), ("Bản ghi hợp lệ", f"${ng(f['valid'])}$"),
        ("\\quad bỏ: bản thứ hai", f"$-{ng(f['dup_prov'])}$"), ("\\quad bỏ: câu hai nguồn ghi khác đáp án", f"$-{2 * D1_CONFLICT}$"),
        ("Câu phân biệt theo nguồn gốc", f"${ng(f['distinct'])}$"), ("\\quad bỏ: câu cần hình", f"$-{D1_EXCLUDED['image']}$"),
        ("\\quad bỏ: câu Địa lí cần Atlat", f"$-{D1_EXCLUDED['atlas']}$"), ("\\quad bỏ: câu trùng nội dung", f"$-{f['dup_left']}$"),
        ("Tập đánh giá chính", f"${ng(f['main'])}$"),
    ]
    assert len(rows) == len(expected) + 1                                      # thêm dòng tiêu đề
    for start, value in expected:
        hits = [v for k, v in rows.items() if k.startswith(start)]
        assert hits == [value], (start, hits, value)
    flat = flat_d1()
    assert f"(ViGEText\\_17to23: ${ng(D1_ROWS['ViGEText_17to23'])}$; VNHSGE: ${ng(D1_ROWS['VNHSGE'])}$)" in flat
    assert f"(${D1_CONFLICT}$ câu, loại cả hai bản)" in flat
    assert f"Có ${D1_EXCLUDED['dup']}$ câu trùng nội dung; ${D1_EXCLUDED['dup_and_other']}$ câu trong đó" in flat


def test_d1_source_table_and_totals():
    by_exam = {name: k for name, _, k, _, _ in D2C_EXAMS}
    ref = by_exam["thpt-2025-tham_khao"]
    official = by_exam["thpt-2025-chinh_thuc"] + by_exam["thpt-2026-chinh_thuc"]
    dgnl = sum(k for name, k in by_exam.items() if family(name) != "thpt")
    new = sum(by_exam.values())
    assert sum(D1_BY_SOURCE.values()) == D1_MAIN and ref + official + dgnl == new == D1_NEW["records"] - D1_NEW["image"]
    rows = [cells(l) for l in table(body(tex("D1_du_lieu.tex")), "tab:D1-nguon") if l.count("&") == 4 and "Cách lấy" not in l]
    assert [r[0] for r in rows] == ["ViGEText\\_17to23", "VNHSGE", "Đề tham khảo THPT 2025", "Đề chính thức THPT 2025, 2026", "Đề ĐGNL"]
    assert [r[-1] for r in rows] == [f"${ng(n)}$" for n in (D1_BY_SOURCE["ViGEText_17to23"], D1_BY_SOURCE["VNHSGE"], ref, official, dgnl)]
    k, n = D1_NEW["key_checked"]
    assert f"khớp ${k}/{n}$ câu" in rows[3][3] and k == n
    assert rows[2][1].startswith(f"${D1_NEW['files'][0]}$ đề") and rows[3][1].startswith(f"${D1_NEW['files'][1] + D1_NEW['files'][2]}$ đề")
    flat = flat_d1()
    assert f"\\textbf{{Tập đánh giá chính}}: ${ng(D1_MAIN)}$ câu" in flat
    assert f"\\textbf{{Tập đề 2025--2026}}: ${ng(new)}$ câu, gồm ${new - dgnl}$ câu THPT và ${dgnl}$ câu ĐGNL" in flat
    assert f"Tổng cộng ${ng(D1_MAIN + new)}$ câu, vượt mức tối thiểu $3\\,000$" in flat
    assert f"Chỉ ${official}$ câu của đề chính thức 2025 và 2026 đã được so với bảng của Bộ" in flat


def test_d1_subject_year_and_level_table():
    lines = table(body(tex("D1_du_lieu.tex")), "tab:D1-mon-nam")
    rows = [cells(l) for l in lines if l.count("&") == 11 and "2017 &" not in l]
    assert [r[0] for r in rows] == list(D1_SUBJECT_YEAR) + ["Tổng"]
    for row, (subject, counts) in zip(rows, D1_SUBJECT_YEAR.items()):
        assert sum(D1_LEVEL[subject]) == sum(counts), subject
        assert row[1:] == [f"${ng(v)}$" for v in counts + (sum(counts),) + D1_LEVEL[subject]], row
    by_year = [sum(c[i] for c in D1_SUBJECT_YEAR.values()) for i in range(len(YEARS))]
    levels = [sum(v[i] for v in D1_LEVEL.values()) for i in range(3)]
    assert sum(by_year) == D1_MAIN == sum(levels)
    assert rows[-1][1:] == [f"${ng(v)}$" for v in by_year + [D1_MAIN] + levels]
    header = next(l for l in lines if "2017 &" in l)
    assert cells(header)[1:8] == [str(y) for y in YEARS]


# --------------------------------------------------------------------------------------
# Các con số trong lời văn
# --------------------------------------------------------------------------------------

def test_d1_cross_check_and_residual_error_estimate():
    flat = flat_d1()
    single = D1_MAIN - D1_CROSS_CHECKED
    assert f"Trong ${ng(D1_SHARED)}$ câu chung, ${D1_CONFLICT}$ câu ({pct(D1_CONFLICT, D1_SHARED)})" in flat
    assert f"${ng(D1_CROSS_CHECKED)}$ câu ({pct(D1_CROSS_CHECKED, D1_MAIN)}) đã qua phép đối chiếu này" in flat
    assert f"${ng(single)}$ câu còn lại ({pct(single, D1_MAIN)})" in flat
    e = D1_CONFLICT / D1_SHARED / 2                                            # hai nguồn lệch nhau với xác suất xấp xỉ 2e
    low, high = wilson_interval(D1_CONFLICT, D1_SHARED)
    assert f"Từ ${D1_CONFLICT}/{ng(D1_SHARED)}$ suy ra $e \\approx {vn(100 * e, 1)}\\%$" in flat
    assert f"là ${vn(100 * low, 1)}\\%$ đến ${vn(100 * high, 1)}\\%$, ứng với $e$ từ ${vn(50 * low, 1)}\\%$ đến ${vn(50 * high, 1)}\\%$" in flat
    assert round(e * single, -1) == 50 and f"Áp cho ${ng(single)}$ câu chỉ có ở một nguồn thì có khoảng $50$ câu" in flat
    assert 0.74 < single / D1_MAIN < 0.76 and "Ba phần tư số câu của tập chính chưa được kiểm chéo" in flat


def test_d1_level_labels():
    flat = flat_d1()
    cb, ph, blank = (sum(v[i] for v in D1_LEVEL.values()) for i in range(3))
    english = D1_LEVEL["Tiếng Anh"][2]
    assert f"${ng(cb)}$ câu CB, ${ng(ph)}$ câu PH, ${ng(blank)}$ câu để trống (${english}$ câu Tiếng Anh và ${blank - english}$ câu ở vùng giữa)" in flat
    assert f"q/n \\le {vn(LEVEL_CUTS[0], 2)}" in flat and f"q/n > {vn(LEVEL_CUTS[1], 2)}" in flat
    assert D1_LEVEL["Tiếng Anh"][:2] == (0, 0)                                 # Tiếng Anh không được gắn nhãn vị trí


def test_d1_hand_labelled_sample():
    flat = flat_d1()
    d = D1_LABEL_DESIGN
    n = d["subjects"] * d["levels"] * d["per_cell"]
    a, b = labels(D1_LABEL_AB)
    assert len(a) == n == 210
    agree = sum(x == y for x, y in zip(a, b))
    assert f"Mẫu gồm ${n}$ câu, rút phân tầng: bảy môn, hai mức, mỗi ô ${d['per_cell']}$ câu" in flat
    assert f"trùng ${agree}/{n}$ câu ({pct(agree, n)}), hệ số kappa của Cohen ${vn(cohen_kappa(a, b), 3)}$" in flat
    p, c = labels(D1_LABEL_PROXY)                                              # nhãn vị trí, nhãn hai người cùng chọn
    assert len(p) == agree and Counter(c) == Counter(x for x, y in zip(a, b) if x == y)
    match = sum(x == y for x, y in zip(p, c))
    assert f"khớp ${match}/{agree}$ câu ({pct(match, agree)}), kappa ${vn(cohen_kappa(p, c), 3)}$" in flat
    for level, word in (("CB", "Nhãn CB"), ("PH", "nhãn PH")):
        k, m = D1_LABEL_PROXY[(level, level)], sum(v for (x, _), v in D1_LABEL_PROXY.items() if x == level)
        assert f"{word} khớp ${k}/{m}$ ({pct(k, m)})" in flat
    assert sum(k for k, _ in D1_LABEL_BY_SUBJECT.values()) == match and sum(m for _, m in D1_LABEL_BY_SUBJECT.values()) == agree
    assert ", ".join(f"{s} ${k}/{m}$" for s, (k, m) in D1_LABEL_BY_SUBJECT.items()) in flat
    assert f"nhãn PH của Địa lí chỉ khớp ${D1_LABEL_GEO_PH[0]}/{D1_LABEL_GEO_PH[1]}$" in flat
    assert f"vì ${n - agree}$ câu hai người khác ý" in flat
    assert f"khớp {pct(D1_LABEL_VS_EACH[0], n)[:-1]}$ và {pct(D1_LABEL_VS_EACH[1], n)}" in flat


def test_d1_new_exam_set():
    flat, sheet = flat_d1(), datasheet()
    new = D1_NEW
    cau = {name: k for name, _, k, _, _ in D2C_EXAMS}
    thpt = sum(k for name, k in cau.items() if family(name) == "thpt")
    und, img, rep = sum(new["dgnl_undetermined"]), new["skipped"][1], new["skipped"][2]
    assert new["skipped"] == (und, img, rep)
    assert sum(new["files"]) == 36 and f"Nhóm gõ lại ${sum(new['files'])}$ tệp đề" in flat
    assert new["typed"] - sum(new["skipped"]) == new["records"] and new["records"] - new["image"] == sum(cau.values())
    assert (f"Trong ${ng(new['typed'])}$ câu đã gõ, ${sum(new['skipped'])}$ câu bị gác lại (${und}$ câu ĐGNL chưa xác định được đáp án, "
            f"${img}$ câu có phương án là hình, ${rep}$ câu lặp lại giữa hai đề ĐGNL), còn ${ng(new['records'])}$ bản ghi; "
            f"loại tiếp ${new['image']}$ câu cần hình, còn ${ng(sum(cau.values()))}$ câu") in flat
    k, n = new["key_checked"]
    assert f"ở cả ${k}/{n}$ câu" in flat and k == n
    assert new["questions_compared"] + new["questions_not_compared"] == thpt == new["blind_first_pass"][1]
    assert f"Lời đề của ${new['questions_compared']}$ trong ${thpt}$ câu THPT đã được so từng câu" in flat
    assert f"${new['questions_not_compared']}$ câu THPT chưa so được" in flat
    sizes = [row[0] for row in D2C_COUNTS.values()]
    assert f"chỉ có ${min(sizes)}$ đến ${max(sizes)}$ câu" in flat
    assert "một trợ lý AI, không thuộc ba mô hình được đánh giá" in flat          # bản rút gọn vẫn nói rõ ai giải độc lập

    # Phần chi tiết nằm ở datasheet
    assert (f"Nhóm gõ lại {sum(new['files'])} tệp đề: {new['files'][0]} đề tham khảo THPT 2025, {new['files'][1]} đề chính thức THPT 2025, "
            f"{new['files'][2]} đề chính thức THPT 2026 và {new['files'][3]} đề ĐGNL") in sheet
    assert (f"Trong {md(new['typed'])} câu đã gõ, {sum(new['skipped'])} câu bị gác lại bằng dòng `@skip`, còn {md(new['records'])} bản ghi; "
            f"loại tiếp {new['image']} câu cần hình, còn {md(sum(cau.values()))} câu") in sheet
    assert f"Cả {sum(new['files'])} tệp không còn lỗi" in sheet
    assert f"khớp {k}/{n} câu ({k // 2} câu của năm 2025 và {k // 2} câu của năm 2026" in sheet
    done = [a for a, _ in new["papers_by_group"]]
    assert (sum(done), sum(b for _, b in new["papers_by_group"])) == new["papers_compared"] == (31, sum(new["files"][:3]))
    for a, b in new["papers_by_group"]:
        assert f"| {a}/{b} |" in sheet
    assert sum(new["not_compared"]) == new["questions_not_compared"]
    assert f"mã 1037 ({new['not_compared'][0]} câu) và Sinh học mã 0439 ({new['not_compared'][1]} câu)" in sheet
    assert f"{new['questions_compared']} trong {thpt} câu THPT đã so, {new['questions_not_compared']} câu chưa" in sheet
    first = new["blind_first_pass"]
    assert f"khớp đáp án {first[0]}/{first[1]} câu THPT. Cả {first[1] - first[0]} chỗ lệch" in sheet
    assert all(a == b for a, b in new["blind_after_fixes"])
    assert "khớp " + ", ".join(f"{a}/{b}" for a, b in new["blind_after_fixes"][:-1]) + f" và {new['blind_after_fixes'][-1][0]}/{new['blind_after_fixes'][-1][1]}" in sheet
    assert f"**{new['dgnl_changed']} đáp án được đổi**" in sheet
    h25, h26, hn = new["dgnl_undetermined"]
    assert (f"**{und} câu không xác định được đáp án thì gác lại:** {h25} câu của đề ĐHQG-HCM 2025, {h26} câu của đề ĐHQG-HCM 2026, "
            f"{hn} câu của đề ĐHQGHN 2025") in sheet
    assert f"Bảy câu còn lại trong {sum(new['skipped'])} câu gác lại: {img} câu" in sheet and img + rep == 7 and f"và {rep} câu của đề ĐHQG-HCM 2026" in sheet


def test_d1_descriptive_statistics_in_the_datasheet():
    flat, sheet = flat_d1(), datasheet()
    assert sum(D1_ANSWERS) == D1_MAIN == sum(D1_KIND.values())
    assert ", ".join(f"{c} {md(n)}" for c, n in zip("ABCD", D1_ANSWERS)) in sheet
    expected = D1_MAIN / 4
    chi2 = sum((n - expected) ** 2 / expected for n in D1_ANSWERS)
    assert f"χ² = {chi2:.2f}".replace(".", ",") + " với ba bậc tự do, p = " + f"{chi2_sf_3(chi2):.3f}".replace(".", ",") in sheet
    assert chi2_sf_3(7.814727903251179) == pytest.approx(0.05, abs=1e-9)        # công thức đóng đúng ở điểm tới hạn 5%
    k = D1_KIND
    assert (f"{md(k['chinh_thuc'])} câu đề chính thức, {md(k['tham_khao'])} câu đề tham khảo, {k['minh_hoa']} câu đề minh họa, "
            f"{k['thu_nghiem']} câu đề thử nghiệm") in sheet and f"thì có {D1_PAPERS} đề" in sheet
    f = D1_FLAGS
    assert f["not_shufflable"] == 0 and f"cả {md(D1_MAIN)} câu đều hoán vị được" in sheet
    assert f"trung vị {D1_LENGTH['median']} ký tự, dài nhất {md(D1_LENGTH['longest'])} ký tự. {f['context']} câu có đoạn văn" in sheet
    assert f"**Tập đánh giá chính:** {md(D1_MAIN)} câu" in sheet
    new = sum(k for _, _, k, _, _ in D2C_EXAMS)
    dgnl = sum(k for name, _, k, _, _ in D2C_EXAMS if family(name) != "thpt")
    assert f"**Tập đề 2025–2026:** {md(new)} câu, gồm {new - dgnl} câu THPT và {dgnl} câu đánh giá năng lực" in sheet
    # Các số về bước lọc vẫn ở mục D1
    assert f"${f['near_dup']}$ câu của tập chính giống một câu khác trên $85\\%$" in flat
    assert f"(${f['image_math']}$ trong ${D1_EXCLUDED['image']}$ câu)" in flat and f"${f['mentions_figure']}$ câu của tập chính có nhắc tới hình" in flat


def test_d1_terms_and_reproduction_in_the_datasheet():
    sheet = datasheet()
    assert f"nghỉ {D1_FETCH_DELAY} giây giữa hai yêu cầu" in sheet and f"của {D1_ROBOTS_SNAPSHOTS} máy chủ, lấy ngày 26/11/2026" in sheet
    assert f"đủ {md(D1_ROWS['ViGEText_17to23'])} dòng" in sheet
    assert sum(D1_HOSTS.values()) == sum(D1_NEW["files"]) and f"Mỗi tệp trong {sum(D1_HOSTS.values())} tệp gõ tay" in sheet
    for host, n in D1_HOSTS.items():
        assert re.search(rf"\| `{re.escape(host)}` \| [^|]+ \| {n} \|", sheet), host
    organisers = sum(n for h, n in D1_HOSTS.items() if h in ("cetqa.vnuhcm.edu.vn", "resource.hsa.edu.vn"))
    assert organisers == D1_NEW["files"][3] == 3 and "Chỉ ba đề ĐGNL lấy từ trang của đơn vị tổ chức" in sheet
    assert f"`{SHA_MAIN}`" in sheet and all(f"`{h}`" in sheet for h in SHA_NEW.values())
    assert f"đúng tệp {md(D1_MAIN)} câu hiện có" in sheet
    d = D1_LABEL_DESIGN
    assert f"(mỗi ô {d['per_cell']} câu, seed 12)" in sheet


def test_d1_placeholders():
    flat, sheet = flat_d1(), datasheet()
    assert "[NHÓM ĐIỀN" not in flat and "[CHỜ" not in flat                  # nhóm trả lời 30/11/2026: hai người gắn nhãn
    assert ("Hai người gắn nhãn độc lập. Đó là hai sinh viên của nhóm, Bùi Trọng Đạt và Nguyễn Văn Nhẫn, "
            "không phải giáo viên bộ môn.") in flat
    # Nhóm trả lời 01/12/2026: không ghi ngày truy cập, chưa đọc điều khoản, chỉ dùng Claude. Datasheet hết chỗ chờ.
    assert "[NHÓM ĐIỀN" not in sheet and "[CHỜ" not in sheet and "hai chỗ chờ nhóm điền" not in sheet
    assert "Ngày truy cập từng trang không được ghi lại." in sheet
    assert "Nhóm chưa đọc điều khoản sử dụng của các trang luyện thi và trang chia sẻ tài liệu" in sheet
    assert ("Trợ lý đó là Claude của Anthropic, dùng qua Claude Code." in sheet
            and "Nhóm không dùng trợ lý AI nào khác cho việc gõ và soát đề." in sheet)
    assert "chưa viết" not in sheet and "Bản chưa đủ" not in sheet             # từ 30/11/2026 datasheet đã đủ các mục


def test_d1_datasheet_has_all_sections():
    """Sáu mục của datasheet (năm mục viết thêm ngày 30/11/2026 và mục tái lập), đúng thứ tự."""
    text = (ROOT / "data" / "DATASHEET.md").read_text(encoding="utf-8") if (ROOT / "data" / "DATASHEET.md").exists() else pytest.skip("không có datasheet")
    heads = [line for line in text.splitlines() if line.startswith("## ")]
    assert heads == ["## 1. Mục đích", "## 2. Thành phần", "## 3. Quy trình thu thập và tiền xử lý", "## 4. Phạm vi sử dụng",
                     "## 5. Phân phối và bảo trì", "## 6. Tái lập"]


def test_d1_datasheet_composition_numbers():
    """Mục 1, 2 của datasheet: tổng số câu, các tệp, bảng môn × năm, nhãn mức độ và mẫu gắn tay, đề 2025–2026."""
    sheet, f = datasheet(), funnel()
    new = sum(k for _, _, k, _, _ in D2C_EXAMS)
    assert f"tối thiểu 3 000 câu" in sheet and f"bộ này có {md(D1_MAIN + new)} câu" in sheet
    n_reject = sum(D1_REJECT.values()) + f["dup_prov"] + 2 * D1_CONFLICT            # mọi dòng của rejects.jsonl
    after = sum(k for _, p, k, _, _ in D2C_EXAMS if p > 0)
    for name, n in (("questions.jsonl", f["distinct"]), ("eval_main.jsonl", D1_MAIN), ("rejects.jsonl", n_reject),
                    ("sau_moc/questions_bo_sung.jsonl", D1_NEW["records"]), ("sau_moc/eval_sau_moc.jsonl", after),
                    ("sau_moc/eval_doi_chung.jsonl", new - after)):
        assert re.search(rf"\| `data/processed/{re.escape(name)}` \| [^|]+ \| {md(n)} \|", sheet), name
    for field in ("id", "question", "options", "answer", "subject", "year", "level", "shuffle_ok"):
        assert f"| `{field}` |" in sheet
    # bảng môn × năm × mức độ
    for subject, by_year in D1_SUBJECT_YEAR.items():
        row = [subject] + [md(n) for n in by_year] + [md(sum(by_year))] + [md(n) for n in D1_LEVEL[subject]]
        assert sum(D1_LEVEL[subject]) == sum(by_year)
        assert "| " + " | ".join(row) + " |" in sheet, subject
    totals = [sum(v[i] for v in D1_SUBJECT_YEAR.values()) for i in range(len(YEARS))]
    levels = [sum(v[i] for v in D1_LEVEL.values()) for i in range(3)]
    assert "| **Tổng** | " + " | ".join(md(n) for n in totals + [D1_MAIN] + levels) + " |" in sheet
    # nhãn mức độ
    cb, ph, blank = levels
    english = D1_LEVEL["Tiếng Anh"][2]
    assert f"q/n ≤ {LEVEL_CUTS[0]:.2f}".replace(".", ",") in sheet and f"q/n > {LEVEL_CUTS[1]:.2f}".replace(".", ",") in sheet
    assert f"{md(cb)} câu CB, {md(ph)} câu PH, {md(blank)} câu để trống ({english} câu Tiếng Anh và {blank - english} câu ở vùng giữa" in sheet
    d = D1_LABEL_DESIGN
    n = d["subjects"] * d["levels"] * d["per_cell"]
    agree = sum(v for (x, y), v in D1_LABEL_AB.items() if x == y)
    kappa_ab = cohen_kappa(*labels(D1_LABEL_AB))
    assert d["subjects"] == 7 and d["levels"] == 2
    assert f"Mẫu gồm {n} câu, rút phân tầng: bảy môn, hai mức, mỗi ô {d['per_cell']} câu." in sheet
    assert f"trên cả {n} câu, nhãn vị trí khớp" in sheet
    assert f"Cả {md(D1_MAIN)} câu là câu của đề thi tốt nghiệp THPT." in sheet
    assert f"trùng nhau {agree}/{n} câu ({100 * agree / n:.1f}%), kappa của Cohen {kappa_ab:.3f}".replace(".", ",") in sheet
    match = sum(v for (x, y), v in D1_LABEL_PROXY.items() if x == y)
    both = sum(D1_LABEL_PROXY.values())
    kappa_proxy = cohen_kappa(*labels(D1_LABEL_PROXY))
    cb_row = (D1_LABEL_PROXY[("CB", "CB")], D1_LABEL_PROXY[("CB", "CB")] + D1_LABEL_PROXY[("CB", "PH")])
    ph_row = (D1_LABEL_PROXY[("PH", "PH")], D1_LABEL_PROXY[("PH", "PH")] + D1_LABEL_PROXY[("PH", "CB")])
    assert both == agree
    assert (f"ở {match}/{both} câu ({100 * match / both:.1f}%), kappa {kappa_proxy:.3f}".replace(".", ",")
            + f": nhãn CB khớp {cb_row[0]}/{cb_row[1]}, nhãn PH khớp {ph_row[0]}/{ph_row[1]}") in sheet
    assert f"PH của Địa lí chỉ khớp {D1_LABEL_GEO_PH[0]}/{D1_LABEL_GEO_PH[1]}" in sheet
    assert ("khớp " + " và ".join(f"{100 * k / n:.1f}%" for k in D1_LABEL_VS_EACH)).replace(".", ",") in sheet
    # đề 2025–2026 theo đề
    for _, period, k, label, month in D2C_EXAMS:
        tep = "eval_doi_chung.jsonl" if period == 0 else "eval_sau_moc.jsonl"
        assert f"| {label} | {month} | {period} | {k} | `{tep}` |" in sheet, label
    sizes = [row[0] for row in D2C_COUNTS.values()]
    assert f"chỉ có {min(sizes)} đến {max(sizes)} câu" in sheet


def test_d1_datasheet_collection_numbers():
    """Mục 3, 4, 5 của datasheet: bảng nguồn, các bước lọc, đối chiếu đáp án, các con số nhắc lại ở phạm vi sử dụng."""
    sheet, f = datasheet(), funnel()
    cau = {name: k for name, _, k, _, _ in D2C_EXAMS}
    official = cau["thpt-2025-chinh_thuc"] + cau["thpt-2026-chinh_thuc"]
    dgnl = sum(k for name, k in cau.items() if family(name) != "thpt")
    for start, n in (("ViGEText_17to23", D1_BY_SOURCE["ViGEText_17to23"]), ("VNHSGE", D1_BY_SOURCE["VNHSGE"]),
                     ("Đề tham khảo THPT 2025", cau["thpt-2025-tham_khao"]), ("Đề chính thức THPT 2025, 2026", official), ("Đề ĐGNL", dgnl)):
        assert re.search(rf"\| {re.escape(start)} \|[^\n]*\| {md(n)} \|", (ROOT / "data" / "DATASHEET.md").read_text(encoding="utf-8")), start
    assert sum(D1_BY_SOURCE.values()) == D1_MAIN
    flat, files = flat_d1(), D1_NEW["files"]
    assert "$74$ đề của Bộ" in flat and "| VNHSGE | 74 đề của Bộ 2019–2023, tám môn |" in sheet           # số đề của VNHSGE: cùng số với mục D1
    assert f"| Đề tham khảo THPT 2025 | {files[0]} đề, chỉ Phần I |" in sheet
    assert f"| Đề chính thức THPT 2025, 2026 | {files[1] + files[2]} đề, chỉ Phần I |" in sheet
    from src.data.schema import COMBINED_PAPER_OFFSET
    assert f"(ba môn in liền {max(COMBINED_PAPER_OFFSET.values()) + 40} câu)" in sheet
    rows = [(f"(ViGEText_17to23: {md(D1_ROWS['ViGEText_17to23'])}; VNHSGE: {md(D1_ROWS['VNHSGE'])})", md(f["read"])),
            ("câu tự luận Ngữ văn", f"−{D1_REJECT['essay']}"), ("lỗi gõ ở nguồn", f"−{f['fmt']}"), ("Bản ghi hợp lệ", md(f["valid"])),
            ("hai nguồn cùng đáp án", f"−{md(f['dup_prov'])}"), (f"({D1_CONFLICT} câu, loại cả hai bản)", f"−{2 * D1_CONFLICT}"),
            ("Câu phân biệt theo nguồn gốc", md(f["distinct"])), ("câu cần hình", f"−{D1_EXCLUDED['image']}"),
            ("cần Atlat", f"−{D1_EXCLUDED['atlas']}"), ("trùng nội dung với một câu khác", f"−{f['dup_left']}"),
            ("Tập đánh giá chính", md(f["main"]))]
    lines = [line for line in (ROOT / "data" / "DATASHEET.md").read_text(encoding="utf-8").splitlines() if line.startswith("|")]
    for needle, value in rows:
        assert any(needle in line and line.rstrip().endswith(f"| {value} |") for line in lines), needle
    assert f["main"] == D1_MAIN
    assert f"Có {D1_EXCLUDED['dup']} câu trùng; {D1_EXCLUDED['dup_and_other']} câu trong đó" in sheet and f"nên bảng ghi {f['dup_left']}" in sheet
    fl = D1_FLAGS
    assert f"{fl['near_dup']} câu của tập chính giống một câu khác trên 85%" in sheet
    assert f"({fl['image_math']} trong {D1_EXCLUDED['image']} câu)" in sheet and f"{fl['mentions_figure']} câu của tập chính có nhắc tới hình" in sheet
    single = D1_MAIN - D1_CROSS_CHECKED
    assert f"Trong {md(D1_SHARED)} câu có ở cả hai nguồn, {D1_CONFLICT} câu ({100 * D1_CONFLICT / D1_SHARED:.1f}%)".replace(".", ",") in sheet
    share = [f"{100 * k / D1_MAIN:.1f}%".replace(".", ",") for k in (D1_CROSS_CHECKED, single)]
    assert f"{md(D1_CROSS_CHECKED)} câu ({share[0]}) đã qua phép đối chiếu này. **{md(single)} câu còn lại ({share[1]})" in sheet
    e = D1_CONFLICT / D1_SHARED / 2
    lo, hi = wilson_interval(D1_CONFLICT, D1_SHARED)
    assert (f"Từ {D1_CONFLICT}/{md(D1_SHARED)} suy ra e ≈ {100 * e:.1f}% (khoảng {100 * lo / 2:.1f}% đến {100 * hi / 2:.1f}%)".replace(".", ",")
            + f", tức khoảng 50 câu trong {md(single)} câu") in sheet
    assert round(e * single, -1) == 50
    assert f"{D1_NEW['questions_not_compared']} câu THPT chưa so được với đề gốc" in sheet
    assert "Tập đánh giá chính đã đóng băng" in sheet and "Không phát hành" in sheet
    # Mục 5, "việc còn mở": nhắc lại các số đã có ở mục khác
    assert f"nguồn thật của {sum(files)} tệp gõ tay" in sheet and f"{D1_NEW['questions_not_compared']} câu THPT và ba đề ĐGNL chưa so" in sheet
    assert sheet.count("còn 31 tệp") == 2                                         # số tệp trên Drive còn bản cũ: hai chỗ phải cùng số



# --------------------------------------------------------------------------------------
# Đếm lại từ tệp dữ liệu, nếu máy có
# --------------------------------------------------------------------------------------

def _jsonl(path: Path) -> list:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def test_d1_counts_match_built_data():
    """Các số chép ở trên phải trùng data/processed (bộ 2017–2023)."""
    base = ROOT / "data" / "processed"
    if not (base / "questions.jsonl").exists():
        pytest.skip(f"Không có {base}")
    import hashlib
    kept, main, rejects = _jsonl(base / "questions.jsonl"), _jsonl(base / "eval_main.jsonl"), _jsonl(base / "rejects.jsonl")
    assert hashlib.sha256((base / "eval_main.jsonl").read_bytes()).hexdigest() == SHA_MAIN
    f = funnel()
    assert (len(kept), len(main)) == (f["distinct"], D1_MAIN)
    reasons = Counter()
    for r in rejects:
        s = r["reason"]
        key = ("dup_prov" if s.startswith("trùng nguồn gốc") else "conflict" if s.startswith("các nguồn ghi đáp án khác nhau")
               else "essay" if "tự luận" in s else "cannot_split" if s.startswith("không tách được") else "extra_text" if "xuống dòng" in s
               else "no_stem" if "không có câu hỏi" in s else "same_options" if "giống hệt nhau" in s else s)
        reasons[key] += 1
    assert dict(reasons) == {**D1_REJECT, "dup_prov": f["dup_prov"], "conflict": 2 * D1_CONFLICT}
    assert len(kept) + len(rejects) == f["read"]                              # mỗi dòng đọc vào hoặc được giữ, hoặc bị loại
    stats = json.loads((base / "stats.json").read_text(encoding="utf-8"))
    assert (stats["build"]["n_shared_between_sources"], stats["build"]["n_answer_conflict_between_sources"]) == (D1_SHARED, D1_CONFLICT)
    assert stats["build"]["level_cuts"] == list(LEVEL_CUTS) and stats["build"]["near_threshold"] == 0.85
    img = [q for q in kept if q.get("has_image")]
    atlas = [q for q in kept if q.get("needs_atlas")]
    dup = [q for q in kept if q.get("dup_of")]
    assert (len(img), len(atlas), len(dup)) == (D1_EXCLUDED["image"], D1_EXCLUDED["atlas"], D1_EXCLUDED["dup"])
    assert sum(1 for q in dup if q.get("has_image") or q.get("needs_atlas")) == D1_EXCLUDED["dup_and_other"]
    assert not any(q.get("has_image") and q.get("needs_atlas") for q in kept)
    assert sum(q["subject"] == "Toán" for q in img) == D1_FLAGS["image_math"]
    ids = {q["id"] for q in main}
    m = [q for q in kept if q["id"] in ids]
    assert len(m) == D1_MAIN
    assert dict(Counter(q["source"] for q in m)) == D1_BY_SOURCE and sum(bool(q.get("cross_checked")) for q in m) == D1_CROSS_CHECKED
    for subject, counts in D1_SUBJECT_YEAR.items():
        assert tuple(sum(q["subject"] == subject and q["year"] == y for q in m) for y in YEARS) == counts, subject
        assert tuple(sum(q["subject"] == subject and q.get("level", "") == lv for q in m) for lv in ("CB", "PH", "")) == D1_LEVEL[subject]
    assert {q["subject"] for q in m} == set(D1_SUBJECT_YEAR) and {q["year"] for q in m} == set(YEARS)
    assert dict(Counter(q["exam_kind"] for q in m)) == D1_KIND
    assert {q["year"] for q in m if q["exam_kind"] in ("minh_hoa", "thu_nghiem")} == {2017}
    assert len({(q["year"], q.get("exam_round"), q["exam_kind"], q["subject"], q.get("exam_code")) for q in m}) == D1_PAPERS
    assert tuple(sum(q["answer"] == c for q in main) for c in "ABCD") == D1_ANSWERS
    assert sum(bool(q.get("near_dup_of")) for q in m) == D1_FLAGS["near_dup"] and sum(bool(q.get("mentions_figure")) for q in m) == D1_FLAGS["mentions_figure"]
    assert sum(bool(q.get("context", "").strip()) for q in m) == D1_FLAGS["context"]
    assert sum(not q["shuffle_ok"] for q in main) == D1_FLAGS["not_shufflable"]
    lengths = sorted(len(q["question"]) for q in main)
    assert (lengths[len(lengths) // 2], lengths[-1]) == (D1_LENGTH["median"], D1_LENGTH["longest"])


def test_d1_label_numbers_match_annotation_sheets():
    """Bảng chéo chép ở trên phải trùng hai phiếu gắn nhãn và tệp khóa."""
    folder = ROOT / "data" / "annotation"
    if not (folder / "phieu_nguoi_1.csv").exists():
        pytest.skip(f"Không có {folder}")
    from src.data.levels import _read_csv, score
    key, a, b = (_read_csv(folder / name) for name in ("khoa_mau.csv", "phieu_nguoi_1.csv", "phieu_nguoi_2.csv"))
    r = score(key, a, b)
    la, lb = ({str(x["row"]): x["level"].strip().upper() for x in sheet} for sheet in (a, b))
    assert dict(Counter((la[str(k["row"])], lb[str(k["row"])]) for k in key)) == D1_LABEL_AB
    same = [k for k in key if la[str(k["row"])] == lb[str(k["row"])]]
    assert dict(Counter((k["proxy_level"], la[str(k["row"])]) for k in same)) == D1_LABEL_PROXY
    assert {s: (v["k"], v["n"]) for s, v in r["proxy_vs_consensus"]["by_subject"].items()} == D1_LABEL_BY_SUBJECT
    geo = [k for k in same if k["mon"] == "Địa lí" and k["proxy_level"] == "PH"]
    assert (sum(la[str(k["row"])] == "PH" for k in geo), len(geo)) == D1_LABEL_GEO_PH
    assert (r["proxy_vs_a"]["k"], r["proxy_vs_b"]["k"]) == D1_LABEL_VS_EACH and r["n_dropped"] == 0
    d = D1_LABEL_DESIGN
    assert set(Counter((k["mon"], k["proxy_level"]) for k in key).values()) == {d["per_cell"]} and len(key) == d["subjects"] * d["levels"] * d["per_cell"]
    assert r == json.loads((folder / "ket_qua_cham.json").read_text(encoding="utf-8"))


def test_d1_new_set_numbers_match_typed_files():
    """Số tệp, số câu đã gõ và số câu gác lại phải trùng data/raw/manual và data/processed/sau_moc."""
    raw, built = ROOT / "data" / "raw" / "manual", ROOT / "data" / "processed" / "sau_moc"
    if not raw.exists() or not (built / "questions_bo_sung.jsonl").exists():
        pytest.skip("Không có data/raw/manual hoặc data/processed/sau_moc")
    files = sorted(raw.glob("*.txt"))
    group = lambda p: 3 if p.name.startswith("dgnl") else (1 if "2025" in p.name else 2) if "chinhthuc" in p.name else 0
    assert tuple(Counter(group(p) for p in files)[i] for i in range(4)) == D1_NEW["files"]
    typed = skipped = 0
    for p in files:
        text = p.read_text(encoding="utf-8")
        typed += len(re.findall(r"^\s*(?:câu|question)\s+\d+\s*[.:)]", text, flags=re.M | re.I))
        skipped += len(re.findall(r"^\s*@skip", text, flags=re.M))
        assert re.search(r"^\s*@source_url\s*:\s*https?://", text, flags=re.M) and re.search(r"^\s*@source_file\s*:", text, flags=re.M), p.name
    records = _jsonl(built / "questions_bo_sung.jsonl")
    assert (typed, skipped, len(records)) == (D1_NEW["typed"], sum(D1_NEW["skipped"]), D1_NEW["records"])
    assert sum(bool(q.get("has_image")) for q in records) == D1_NEW["image"] and not any(q.get("dup_of") for q in records)
    assert all(not q.get("level") for q in records)                           # tập đề 2025–2026 không có nhãn mức độ
    def site(host: str) -> str:                                               # gộp tên phụ: www.vietjack.com, img.loigiaihay.com
        return next((h for h in D1_HOSTS if host == h or host.endswith("." + h)), host)
    hosts = {p.name: site(re.search(r"^\s*@source_url\s*:\s*https?://([^/\s]+)", p.read_text(encoding="utf-8"), flags=re.M).group(1)) for p in files}
    assert dict(Counter(hosts.values())) == D1_HOSTS
    organisers = {"cetqa.vnuhcm.edu.vn", "resource.hsa.edu.vn"}
    assert {n for n, h in hosts.items() if h in organisers} == {p.name for p in files if p.name.startswith("dgnl")}
    skips = Counter()
    for p in files:
        key = 0 if "dhqghcm-2025" in p.name else 1 if "dhqghcm-2026" in p.name else 2 if "dhqghn" in p.name else 3
        skips[key] += len(re.findall(r"^\s*@skip", p.read_text(encoding="utf-8"), flags=re.M))
    assert (skips[0], skips[1] - D1_NEW["skipped"][2], skips[2], skips[3]) == D1_NEW["dgnl_undetermined"] + (D1_NEW["skipped"][1],)
    assert len(list((ROOT / "data" / "robots" / "2026-11-26").glob("*.txt"))) == D1_ROBOTS_SNAPSHOTS
    import hashlib
    for name, digest in SHA_NEW.items():
        assert hashlib.sha256((built / name).read_bytes()).hexdigest() == digest, name
