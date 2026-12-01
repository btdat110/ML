# So kết quả notebook 14 chạy trên Colab với bản chạy thử trên máy. Tệp tải về là dữ liệu không tin cậy: chỉ đọc JSON.
# Chạy: python3 -I so_nb14.py <d2b_chon.json Colab> <d2b_chon.json máy> <notebook Colab> <notebook gốc>
import json, sys
colab, may = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
lech = {"max": 0.0, "o": None, "n_so": 0, "n_khac_so": 0, "khac": []}
MOI_TRUONG = ("python", "numpy", "pandas", "nguon")


def so(a, b, duong):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b): lech["khac"].append((duong, f"khóa khác nhau: {sorted(set(a) ^ set(b))}"))
        for k in set(a) & set(b): so(a[k], b[k], f"{duong}/{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): lech["khac"].append((duong, f"độ dài {len(a)} so với {len(b)}"))
        for i, (x, y) in enumerate(zip(a, b)): so(x, y, f"{duong}[{i}]")
    elif isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        if a != b: lech["khac"].append((duong, f"{a!r} so với {b!r}"))
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
        lech["n_so"] += 1
        if a != a and b != b: return          # cả hai là NaN
        d = abs(a - b)
        if d > 0: lech["n_khac_so"] += 1
        if d > lech["max"] or d != d: lech["max"], lech["o"] = d, (duong, a, b)
    else:
        lech["khac"].append((duong, f"kiểu {type(a).__name__} so với {type(b).__name__}"))


print("khóa cấp một trùng nhau:", sorted(colab) == sorted(may), sorted(colab))
print("thong_tin Colab:", {k: colab["thong_tin"][k] for k in MOI_TRUONG})
print("thong_tin máy  :", {k: may["thong_tin"][k] for k in MOI_TRUONG})
so({k: v for k, v in colab["thong_tin"].items() if k not in MOI_TRUONG}, {k: v for k, v in may["thong_tin"].items() if k not in MOI_TRUONG}, "thong_tin")
for k in sorted(set(colab) | set(may)):
    if k != "thong_tin": so(colab.get(k), may.get(k), k)
print("số ô số đã so:", lech["n_so"], "| số ô lệch:", lech["n_khac_so"], "| lệch tuyệt đối lớn nhất:", lech["max"], "tại", lech["o"])
print("khác biệt không phải số:", len(lech["khac"]))
for x in lech["khac"][:30]: print("   ", x)

t = colab["thong_tin"]
print("\n--- thong_tin (Colab) ---")
for k in ("phien_ban_loi_yeu_cau", "ma_loi_yeu_cau", "data_sha256", "phieu_sha256", "n_cau_thu_du_dieu_kien", "n_dong_phieu", "nguoi_cham", "can_phieu_hop_le", "nguong_hop_le", "bien_ngang_nhau", "seed"):
    print(f"   {k}: {t[k]}")
print("--- quyet_dinh_chinh_thuc ---", colab["quyet_dinh_chinh_thuc"])
print("--- nghi_khong_doc_lap ---", colab["nghi_khong_doc_lap"])
print("--- tong_hop / hiện hành ---")
for ten, s in colab["tong_hop"]["hiện hành"].items(): print("   ", ten, {k: v for k, v in s.items() if not isinstance(v, (list, dict))})
print("--- tung_dong: khóa ---", sorted(colab["tung_dong"][0]))

nb, goc = (json.load(open(p, encoding="utf-8")) for p in sys.argv[3:5])
ma = [c for c in nb["cells"] if c["cell_type"] == "code"]; ma_goc = [c for c in goc["cells"] if c["cell_type"] == "code"]
md = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown"]; md_goc = ["".join(c["source"]) for c in goc["cells"] if c["cell_type"] == "markdown"]
print("\nnotebook Colab: ô", len(nb["cells"]), "| ô mã", len(ma), "| mã trùng bản gốc:", ["".join(c["source"]) for c in ma] == ["".join(c["source"]) for c in ma_goc], "| markdown trùng:", md == md_goc)
print("execution_count:", [c.get("execution_count") for c in ma])
print("ô có lỗi:", [i for i, c in enumerate(ma) if any(o.get("output_type") == "error" for o in c.get("outputs", []))])
print("ô không có đầu ra:", [i for i, c in enumerate(ma) if not c.get("outputs")])


def van_ban(c):
    return "".join("".join(o.get("text", [])) for o in c.get("outputs", []) if o.get("output_type") == "stream")


for i, c in enumerate(ma):
    dong = [l for l in van_ban(c).splitlines() if l.strip()]
    chon = [l for l in dong if any(k in l for k in ("passed", "failed", "KẾT LUẬN", "CẢNH BÁO", "Lưu ý", "LƯU Ý", "Đã ghi", "đã ghi", "AssertionError", "Traceback"))]
    print(f"--- ô mã {i}: {len(dong)} dòng chữ" + (" ---" if chon else " (không có dòng cần xem) ---"))
    for l in chon: print("    " + l[:300])
