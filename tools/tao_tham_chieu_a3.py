# Ghi tools/tham_chieu_a3_cau_that.json: các bảng của notebook 18 (A3 trên câu hỏi thật) mà báo cáo trích số, để
# test dò số (tests/test_report_a3.py) chạy được khi không có thư mục results/.
# Tệp tham chiếu KHÔNG chứa nội dung đề và không chứa mã câu hỏi: chỉ có bảng tổng hợp.
#   - "thong_tin", "bang": chép nguyên từ a3_cau_that.json (ba bảng đã được tools/soat_nb18.py tính lại độc lập).
#   - "bo_sung": vài số script này tự tính từ tệp theo từng lớp và theo từng câu (thư viện chuẩn, không dùng src/):
#       * kiểm môi trường: phân bố độ lệch log-xác suất so với bản ghi lượt chấm chính, và khoảng cách giữa hai
#         phương án dẫn đầu ở các câu đổi lựa chọn;
#       * cận B4: lớp có tỉ số |e| / cận lớn nhất, số (lớp, cấu hình) có tỉ số trên 0,9.
# Cách dùng: python3 -I tools/tao_tham_chieu_a3.py <thư mục results/18 tải về> <thư mục bản ghi lượt chấm chính> <tệp ra>
import csv, json, sys

d, cham, ra = sys.argv[1:4]
ROLES = ("nhap", "dich", "thu_ba")
a3 = json.load(open(f"{d}/a3_cau_that.json", encoding="utf-8"))
cfg = json.load(open(f"{d}/config.json", encoding="utf-8"))
assert a3["thong_tin"]["chay_thu"] is False and all(a3["du"].values()) if isinstance(a3["du"], dict) else a3["du"]
out = {"nguon": "results/18_A3_dau_ra_cau_that/a3_cau_that.json (Colab Tesla T4, 30/11/2026)",
       "thong_tin": a3["thong_tin"], "bang": a3["bang"], "bo_sung": {}}
assert "ids" not in json.dumps(out["thong_tin"])

for r in ROLES:
    ref = json.load(open(f"{d}/ref_{r}.json", encoding="utf-8"))
    ghi = {}
    for line in open(f"{cham}/{r}__fp16__cyclic__dapan_dam.jsonl", encoding="utf-8"):
        x = json.loads(line)
        if x["perm"] == [0, 1, 2, 3]:
            ghi[x["id"]] = x
    lech, doi, dung_cu = [], [], 0
    for i, ma in enumerate(cfg["ids"]):
        cu, moi = ghi[ma]["logp_pos"], ref["logp_letters"][i]
        lech.append(max(abs(a - b) for a, b in zip(cu, moi)))
        pc, pm = cu.index(max(cu)), moi.index(max(moi))
        dung_cu += pc == cfg["gold"][i]
        if pc != pm:
            sc, sm = sorted(cu, reverse=True), sorted(moi, reverse=True)
            doi.append(max(sc[0] - sc[1], sm[0] - sm[1]))
    s = sorted(lech)
    mt = ref["so_voi_luot_cham_chinh"]
    assert abs(s[-1] - mt["lech_logp_lon_nhat"]) < 1e-12 and len(doi) == mt["n_doi_lua_chon"]
    rows = list(csv.DictReader(open(f"{d}/output_error_{r}.csv", encoding="utf-8")))
    top = max(rows, key=lambda x: float(x["bound_ratio_max"]))
    out["bo_sung"][r] = {
        "kiem_moi_truong": {"n_cau": len(lech), "lech_lon_nhat": s[-1], "lech_trung_vi": (s[249] + s[250]) / 2,
                            "n_lech_duoi_1e-5": sum(v < 1e-5 for v in lech), "n_doi_lua_chon": len(doi),
                            "khoang_cach_dan_dau_lon_nhat_o_cau_doi": max(doi) if doi else None,
                            "cau_dung_theo_luot_cham_chinh": dung_cu},
        "can_b4": {"n_dong": len(rows), "ti_so_lon_nhat": float(top["bound_ratio_max"]), "loai_lop_ti_so_lon_nhat": top["kind"],
                   "n_dong_ti_so_tren_0.9": sum(float(x["bound_ratio_max"]) > 0.9 for x in rows),
                   "n_dong_vuot_can": sum(float(x["bound_ratio_max"]) > 1 for x in rows)}}

json.dump(out, open(ra, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("đã ghi", ra); print(json.dumps(out["bo_sung"], ensure_ascii=False, indent=1))
