# So bản chạy Colab của notebook 16 với bản chạy thử trên máy (tệp tải về là dữ liệu không tin cậy: chỉ đọc như JSON).
# Cách dùng: python3 -I so_nb16.py <d2b_so_sanh.json Colab> <d2b_so_sanh.json trên máy> <notebook Colab> <notebook trong repo>
import json, sys
a = json.load(open(sys.argv[1], encoding="utf-8")); b = json.load(open(sys.argv[2], encoding="utf-8"))
nb = json.load(open(sys.argv[3], encoding="utf-8")); goc = json.load(open(sys.argv[4], encoding="utf-8"))

# ---- Notebook ----
ca, cb = nb["cells"], goc["cells"]
giong = [x["cell_type"] == y["cell_type"] and "".join(x["source"]) == "".join(y["source"]) for x, y in zip(ca, cb)]
ma = [c for c in ca if c["cell_type"] == "code"]
loi = [(o.get("ename"), o.get("evalue")) for c in ma for o in c.get("outputs", []) if o.get("output_type") == "error"]
def van(c):
    out = []
    for o in c.get("outputs", []):
        if o.get("output_type") == "stream": out.append("".join(o.get("text", [])))
        elif "data" in o and "text/plain" in o["data"]: out.append("".join(o["data"]["text/plain"]))
    return "".join(out)
print(f"notebook: {len(ca)} ô (repo {len(cb)}) | mã và chữ trùng repo: {sum(giong)}/{len(cb)} | execution_count: {[c.get('execution_count') for c in ma]}")
print(f"  ô mã có đầu ra: {sum(bool(c.get('outputs')) for c in ma)}/{len(ma)} | ô báo lỗi: {loi}")
t = [van(c) for c in ma]
print("  dòng test:", [l for l in t[1].splitlines() if "passed" in l or "failed" in l or "error" in l.lower()][-1:])
print("  môi trường:", [l.strip() for l in t[0].splitlines() if l.strip().startswith(("python", "numpy", "pandas"))])
print("  các dòng cuối của ô cuối:"); print("\n".join("    " + l[:200] for l in t[-1].splitlines()[-5:]))

# ---- Số liệu ----
khac, lech, dem = [], [0.0, None], [0]
def so(x, y, duong):
    if isinstance(x, dict) and isinstance(y, dict):
        if set(x) != set(y): khac.append((duong, "khóa khác", sorted(set(x) ^ set(y))[:5]))
        for k in set(x) & set(y): so(x[k], y[k], f"{duong}/{k}")
    elif isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y): khac.append((duong, "độ dài", len(x), len(y)))
        for i, (u, v) in enumerate(zip(x, y)): so(u, v, f"{duong}[{i}]")
    elif isinstance(x, bool) or isinstance(y, bool) or isinstance(x, str) or isinstance(y, str) or x is None or y is None:
        dem[0] += 1
        if x != y: khac.append((duong, x, y))
    else:
        dem[0] += 1
        d = abs(x - y)
        if d > lech[0]: lech[0], lech[1] = d, duong
        if d > 1e-9 * max(1.0, abs(x), abs(y)): khac.append((duong, x, y))
ti = dict(a["thong_tin"]); tj = dict(b["thong_tin"])
env = {k: (ti.pop(k), tj.pop(k)) for k in ("python", "numpy", "pandas")}
so({**a, "thong_tin": ti}, {**b, "thong_tin": tj}, "")
print(f"\nsố liệu: so {dem[0]} ô | khác nhau: {len(khac)} | lệch số lớn nhất: {lech[0]:.3g} tại {lech[1]}")
for k in khac[:10]: print("   ", k)
print("môi trường (Colab, máy):", env)
print("khóa:", list(a))
for v, c in a["so_sanh"].items():
    print(f"  {v}: n={c['n']} acc gốc={c['acc_orig']:.6f} acc biến thể={c['acc_var']:.6f} Δ={c['delta']:+.6f} CI=({c['ci_low']:+.6f}, {c['ci_high']:+.6f}) mất={c['n_loss']} được={c['n_gain']} p={c['p_exact']:.6g} mde={c['mde']:.6f} | {a['cach_doc'][v]['label']} (p Bonferroni {a['cach_doc'][v]['p_adjusted']:.4g})")
print("  hỏng:", a["phieu"]["hong"], "| kappa:", round(a["phieu"]["dong_thuan"]["fleiss"]["kappa"], 6), "| nhất trí:", a["phieu"]["dong_thuan"]["unanimous"], "| nghi không độc lập:", a["phieu"]["nghi_khong_doc_lap"])
print("  phiếu sha:", {k: x[:12] for k, x in a["thong_tin"]["phieu_sha256"].items()})
print("  bảng:", {k: len(x) for k, x in a["bang"].items()})
print("  ô theo nhóm có ý nghĩa:", sum(r["có ý nghĩa"] for r in a["bang"]["so_sanh_theo_nhom"]), "/", len(a["bang"]["so_sanh_theo_nhom"]))
