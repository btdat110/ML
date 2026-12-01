# Chạy thử notebook 16 trên máy bằng TỆP THẬT (không cần GPU, không có gì giả), rồi tính lại số chính bằng một đường khác.
# Tệp tải từ Drive và phiếu nhóm gửi là dữ liệu không tin cậy: chỉ được đọc như JSON/CSV.
# Cách dùng: python -I thu_nb16.py <notebook> <thư mục gốc giả lập> <repo> <tai_ve15> <thư mục bản ghi lượt chấm chính>
#                                  <thư mục tệp trạng thái lượt chấm chính> <thư mục phiếu đã chấm>
import contextlib, io, json, math, os, shutil, sys
nb_path, base, repo, tv15, dir_cham, dir_tt, dir_phieu = (os.path.abspath(p) for p in sys.argv[1:8])      # đường dẫn tuyệt đối: script sẽ đổi thư mục làm việc
VAI = ("nhap", "dich", "thu_ba")
for d in ("data/processed", "data/annotation", "results/04_cham_chinh"):
    os.makedirs(f"{base}/{d}", exist_ok=True)
links = [(f"{base}/src", f"{repo}/src"), (f"{base}/tests", f"{repo}/tests"),
         (f"{base}/data/processed/eval_main.jsonl", f"{repo}/data/processed/eval_main.jsonl"),
         (f"{base}/data/processed/bien_the", f"{tv15}/bien_the"), (f"{base}/results/15_D2b_tao_va_cham_bien_the", f"{tv15}/ket_qua")]
for v in VAI:
    ten = f"{v}__fp16__cyclic__dapan_dam"
    links.append((f"{base}/results/04_cham_chinh/{ten}.jsonl", f"{dir_cham}/{ten}.jsonl"))
    shutil.copy(f"{dir_tt}/{ten}__trang_thai.json", f"{base}/results/04_cham_chinh/{ten}__trang_thai.json")
for dich, nguon in links:
    if not os.path.lexists(dich): os.symlink(nguon, dich)
for sv in ("SV1", "SV2", "SV3"):
    shutil.copy(f"{dir_phieu}/d2b_soat_bien_the_chinh__{sv}.csv", f"{base}/data/annotation/d2b_soat_bien_the_chinh__{sv}_da_cham.csv")
sys.path.insert(0, base)
os.chdir(base)
nb = json.load(open(nb_path, encoding="utf-8")); ns = {"__name__": "__main__"}
code = ["\n".join("" if l.startswith("!") else l for l in "".join(c["source"]).split("\n")) for c in nb["cells"] if c["cell_type"] == "code"]
for n, src in enumerate(code):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        exec(compile(src, f"<ô mã {n}>", "exec"), ns)
    print(f"\n######## ô mã {n}\n" + "\n".join(l[:300] for l in buf.getvalue().splitlines()))

# ---- Tính lại số chính bằng đường khác (không dùng src/eval/variant_compare.py, analysis.py, paired.py) ----
import numpy as np
out = f"{base}/results/16_D2b_so_goc_bien_the"
J = json.load(open(f"{out}/d2b_so_sanh.json", encoding="utf-8"))
ids = J["tung_cau"]["id"]; dap_an = {q.id: q.answer for q in ns["cau_goc"]}
def dung_sai(p):
    theo = {}
    for l in open(p, encoding="utf-8"):
        r = json.loads(l)
        if r["id"] in dap_an: theo.setdefault(r["id"], []).append(r)
    kq = []
    for i in ids:
        tong, k = np.zeros(4), 0
        for r in theo[i]:
            if r["mass"] >= 0.5:
                for pos, o in enumerate(r["perm"]): tong[o] += r["p_pos"][pos]
                k += 1
        kq.append(bool(k) and int(np.argmax(tong)) == dap_an[i])
    return np.array(kq)
for v in VAI:
    g = dung_sai(f"{dir_cham}/{v}__fp16__cyclic__dapan_dam.jsonl"); b = dung_sai(f"{tv15}/ket_qua/bt__{v}__fp16__cyclic__dapan_dam.jsonl")
    mat, duoc = int((g & ~b).sum()), int((~g & b).sum()); m = mat + duoc
    p = min(1.0, 2 * sum(math.comb(m, j) for j in range(min(mat, duoc) + 1)) / 2 ** m)
    c = J["so_sanh"][v]
    assert len(g) == c["n"] == 1892 and mat == c["n_loss"] and duoc == c["n_gain"], (v, mat, duoc, c)
    assert abs(g.mean() - c["acc_orig"]) < 1e-12 and abs(b.mean() - c["acc_var"]) < 1e-12 and abs((b.mean() - g.mean()) - c["delta"]) < 1e-12
    assert abs(p - c["p_exact"]) <= 1e-9 * max(p, 1e-300), (v, p, c["p_exact"])
    assert J["tung_cau"][v]["dung_goc"] == g.astype(int).tolist() and J["tung_cau"][v]["dung_bien_the"] == b.astype(int).tolist()
print("\nTÍNH LẠI: số câu, đúng thành sai, sai thành đúng, hai độ chính xác, Δ và p McNemar của cả ba mô hình trùng tệp tổng hợp.")
blob = "".join(open(os.path.join(out, f), encoding="utf-8").read() for f in sorted(os.listdir(out)))
lo = sum(q.question in blob for q in ns["cau_goc"]) + sum(q.question in blob for q in ns["cau_bt"])
assert lo == 0, lo
print("Thư mục kết quả không chứa đề bài gốc hay đề bài mới. Tệp:", sorted(os.listdir(out)))
