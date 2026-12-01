# So kết quả notebook 12 chạy trên Colab với bản chạy thử trên máy. Tệp tải về là dữ liệu không tin cậy: chỉ đọc JSON.
# Chạy: python3 -I so_nb12.py <d2a.json Colab> <d2a.json máy> <notebook Colab> <notebook gốc>
import json, sys
colab, may = (json.load(open(p, encoding="utf-8")) for p in sys.argv[1:3])
lech = {"max": 0.0, "o": None, "n_so": 0, "khac": []}


def so(a, b, duong):
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a) != set(b): lech["khac"].append((duong, "khóa khác nhau"))
        for k in set(a) & set(b): so(a[k], b[k], f"{duong}/{k}")
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b): lech["khac"].append((duong, f"độ dài {len(a)} so với {len(b)}"))
        for i, (x, y) in enumerate(zip(a, b)): so(x, y, f"{duong}[{i}]")
    elif isinstance(a, bool) or isinstance(b, bool) or a is None or b is None or isinstance(a, str) or isinstance(b, str):
        if a != b: lech["khac"].append((duong, f"{a!r} so với {b!r}"))
    else:
        lech["n_so"] += 1
        d = abs(a - b)
        if d > lech["max"]: lech["max"], lech["o"] = d, (duong, a, b)


print("thong_tin Colab:", {k: colab["thong_tin"][k] for k in ("python", "numpy", "pandas", "data_sha256", "n_cau", "min_mass", "alpha")})
print("thong_tin máy  :", {k: may["thong_tin"][k] for k in ("python", "numpy", "pandas")})
so({k: v for k, v in colab["thong_tin"].items() if k not in ("python", "numpy", "pandas")},
   {k: v for k, v in may["thong_tin"].items() if k not in ("python", "numpy", "pandas")}, "thong_tin")
so(colab["bang"], may["bang"], "bang")
print("bảng:", sorted(colab["bang"]))
print("số ô số đã so:", lech["n_so"], "| lệch tuyệt đối lớn nhất:", lech["max"], "tại", lech["o"])
print("khác biệt không phải số:", len(lech["khac"]))
for x in lech["khac"][:20]: print("   ", x)

nb, goc = (json.load(open(p, encoding="utf-8")) for p in sys.argv[3:5])
ma = [c for c in nb["cells"] if c["cell_type"] == "code"]
ma_goc = [c for c in goc["cells"] if c["cell_type"] == "code"]
print("\nnotebook Colab: ô mã", len(ma), "| mã trùng bản gốc:", ["".join(c["source"]) for c in ma] == ["".join(c["source"]) for c in ma_goc],
      "| markdown trùng:", ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown"] == ["".join(c["source"]) for c in goc["cells"] if c["cell_type"] == "markdown"])
print("execution_count:", [c.get("execution_count") for c in ma])
print("ô có lỗi:", [i for i, c in enumerate(ma) if any(o.get("output_type") == "error" for o in c.get("outputs", []))])
for o in ma[1].get("outputs", []):
    txt = "".join(o.get("text", []))
    print("pytest:", txt.strip().splitlines()[-1] if txt.strip() else "(trống)")
for i in (0,):
    for o in ma[i].get("outputs", []):
        print("ô 0:", "".join(o.get("text", []))[-400:])
