# Đọc d2b_chinh.json tải từ Drive (dữ liệu không tin cậy: chỉ đọc như JSON) và in phần tổng hợp, KHÔNG in nội dung đề
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print("khóa:", list(d))
print("\n== thong_tin"); print(json.dumps(d["thong_tin"], ensure_ascii=False, indent=1)[:3000])
print("\n== tien_do"); print(json.dumps(d["tien_do"], ensure_ascii=False, indent=1))
print("\n== doi_chung"); print(json.dumps(d["doi_chung"], ensure_ascii=False)[:1500])
for ten, bang in d["bang"].items():
    print(f"\n== bảng {ten} ({len(bang)} dòng)")
    for r in bang:
        print("  ", json.dumps(r, ensure_ascii=False))
print("\n== thoi_gian_tao"); print(json.dumps(d["thoi_gian_tao"], ensure_ascii=False)[:2500])
print("\n== thoi_gian_cham"); print(json.dumps(d["thoi_gian_cham"], ensure_ascii=False)[:3000])
print("\nid_dem_cham:", len(d["id_dem_cham"]), "| kiem_tung_cau:", len(d["kiem_tung_cau"]))
k = d["kiem_tung_cau"]
mau = k[0] if isinstance(k, list) else next(iter(k.items()))
print("một phần tử kiem_tung_cau:", json.dumps(mau, ensure_ascii=False)[:400])
