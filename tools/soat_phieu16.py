# Soát ba phiếu đã chấm (tệp nhóm gửi: dữ liệu không tin cậy, chỉ đọc như CSV). Không in nội dung đề.
# Cách dùng: python -I soat_phieu16.py <thư mục phiếu đã chấm> <thư mục phiếu trống tải từ Drive> <repo>
import csv, sys
from collections import Counter
d, d0, repo = sys.argv[1:4]
sys.path.insert(0, repo)
from src.eval.paraphrase import (REVIEWERS, SHEET_CONTENT, fleiss_kappa, merge_reviewer_sheets, review_votes,
                                 reviewer_agreement, reviewer_order, shared_notes)
def doc(p):
    raw = open(p, "rb").read()
    return raw, list(csv.DictReader(open(p, encoding="utf-8-sig", newline="")))
sheets = {}
for sv in REVIEWERS:
    raw, rows = doc(f"{d}/d2b_soat_bien_the_chinh__{sv}.csv")
    _, goc = doc(f"{d0}/d2b_soat_bien_the_chinh__{sv}.csv")
    cot = list(rows[0]) if rows else []
    g = {r["stt"]: r for r in goc}
    sua = [(r["stt"], c) for r in rows for c in SHEET_CONTENT if r["stt"] in g and r[c] != g[r["stt"]][c]]
    print(f"{sv}: {len(raw)} byte | BOM: {raw.startswith(bytes([0xEF, 0xBB, 0xBF]))} | cột: {cot}")
    print(f"   {len(rows)} dòng | stt đủ 1..100: {sorted(int(r['stt']) for r in rows) == list(range(1, 101))} | giữ thứ tự riêng: {[int(r['stt']) for r in rows] == [k + 1 for k in reviewer_order(100, sv, 12)]} | ô nội dung bị sửa: {len(sua)} {sua[:5]}")
    print(f"   hop_le: {dict(Counter(r['hop_le'].strip() for r in rows))} | có ghi chú: {sum(bool(r['ghi_chu'].strip()) for r in rows)} | ghi chú ở dòng chấm 0: {sum(bool(r['ghi_chu'].strip()) for r in rows if r['hop_le'].strip() == '0')} | chấm 0 không ghi chú: {sum(not r['ghi_chu'].strip() for r in rows if r['hop_le'].strip() == '0')}")
    sheets[sv] = rows
gop = merge_reviewer_sheets(sheets)
votes = review_votes(gop)
ag = reviewer_agreement(votes)
print("\ngộp:", len(gop), "dòng | nhất trí cả ba:", ag["unanimous"], "| kappa Fleiss:", round(ag["fleiss"]["kappa"], 4), "| tỉ lệ 1 theo người:", {k: round(v, 3) for k, v in ag["valid_rate"].items()} if isinstance(ag["valid_rate"], dict) else ag["valid_rate"])
print("cặp:", ag["pairs"])
so_phieu = Counter(sum(v) for v in votes)
print("số dòng theo số phiếu hợp lệ:", dict(sorted(so_phieu.items())), "| hợp lệ (>= 2 phiếu):", sum(n for k, n in so_phieu.items() if k >= 2), "| hỏng:", sum(n for k, n in so_phieu.items() if k < 2))
sn = shared_notes(gop)
print("ghi chú trùng nguyên văn giữa hai người:", {k: {kk: (vv if kk != "rows" else len(vv)) for kk, vv in v.items()} for k, v in sn.items()})
# Mẫu chấm giống hệt nhau giữa hai người?
for a in range(3):
    for b in range(a + 1, 3):
        khac = [i for i, v in enumerate(votes) if v[a] != v[b]]
        print(f"   {REVIEWERS[a]}-{REVIEWERS[b]}: khác nhau ở {len(khac)} dòng")
print("stt của dòng hỏng (< 2 phiếu):", [r["stt"] for r, v in zip(gop, votes) if sum(v) < 2])
print("stt của dòng không nhất trí:", [r["stt"] for r, v in zip(gop, votes) if 0 < sum(v) < 3])
