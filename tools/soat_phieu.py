# Soát phiếu đã chấm so với phiếu gốc (chỉ đọc CSV). Chạy: python -I soat_phieu.py <phiếu gốc> <phiếu đã chấm>
import csv, sys
from collections import Counter
goc = list(csv.DictReader(open(sys.argv[1], encoding="utf-8-sig", newline="")))
raw = open(sys.argv[2], "rb").read()
print("BOM:", raw[:3] == b"\xef\xbb\xbf", "| CRLF:", raw.count(b"\r\n"), "| LF:", raw.count(b"\n"))
cham = list(csv.DictReader(open(sys.argv[2], encoding="utf-8-sig", newline="")))
print("số dòng gốc/chấm:", len(goc), len(cham))
print("cột gốc :", list(goc[0].keys())); print("cột chấm:", list(cham[0].keys()))
CO_DINH = ["stt", "id", "mon", "de_bai_goc", "de_bai_moi", "A", "B", "C", "D", "dap_an"]
lech = [(g["stt"], c) for g, x in zip(goc, cham) for c in CO_DINH if g[c] != x[c]]
print("ô nội dung lệch so với phiếu gốc:", len(lech), lech[:10])
SV = ["SV1", "SV2", "SV3"]
for sv in SV:
    print(sv, "giá trị:", dict(Counter(x[f"hop_le_{sv}"] for x in cham)),
          "| ghi chú có chữ:", sum(bool(x[f"ghi_chu_{sv}"].strip()) for x in cham),
          "| 0 mà thiếu ghi chú:", sum(x[f"hop_le_{sv}"] == "0" and not x[f"ghi_chu_{sv}"].strip() for x in cham),
          "| 1 mà có ghi chú:", sum(x[f"hop_le_{sv}"] == "1" and bool(x[f"ghi_chu_{sv}"].strip()) for x in cham))
phieu_goc_da_dien = sum(bool(g[f"hop_le_{sv}"].strip()) for g in goc for sv in SV)
print("ô đã điền trong phiếu gốc:", phieu_goc_da_dien)
print("\nGhi chú trùng nguyên văn giữa hai người (chỉ tính dòng cả hai cùng có ghi chú):")
for a in range(3):
    for b in range(a + 1, 3):
        ca_hai = [x for x in cham if x[f"ghi_chu_{SV[a]}"].strip() and x[f"ghi_chu_{SV[b]}"].strip()]
        trung = [x["stt"] for x in ca_hai if x[f"ghi_chu_{SV[a]}"].strip() == x[f"ghi_chu_{SV[b]}"].strip()]
        print(f"  {SV[a]}-{SV[b]}: cả hai có ghi chú {len(ca_hai)} dòng, trùng nguyên văn {len(trung)} dòng {trung}")
print("\nKiểu chấm (SV1,SV2,SV3):", dict(Counter(tuple(x[f"hop_le_{sv}"] for sv in SV) for x in cham)))
print("dòng không nhất trí:", [(x["stt"], "".join(x[f"hop_le_{sv}"] for sv in SV)) for x in cham if len({x[f"hop_le_{sv}"] for sv in SV}) > 1])
print("dòng < 2 phiếu hợp lệ:", [x["stt"] for x in cham if sum(x[f"hop_le_{sv}"] == "1" for sv in SV) < 2])
