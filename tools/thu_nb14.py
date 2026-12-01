# Chạy các ô mã của notebook 14 trên máy, trong một thư mục gốc giả lập trỏ tới mã và tệp thật đã tải về.
# Cách dùng: python -I thu_nb14.py <notebook> <thư mục gốc giả lập> <repo> <thư mục biến thể tải về> <phiếu trống> <phiếu đã chấm> <bảng giải mã>
import json, os, sys
nb_path, base, repo, var_dir, blank, filled, key = (os.path.abspath(p) for p in sys.argv[1:8])      # đường dẫn tuyệt đối: script sẽ đổi thư mục làm việc
MA = "f04ae7b93d31"
for d in ("data/processed/bien_the", "data/annotation", "results/13_D2b_tao_bien_the_thu_v2"):
    os.makedirs(f"{base}/{d}", exist_ok=True)
links = [(f"{base}/src", f"{repo}/src"), (f"{base}/tests", f"{repo}/tests"),
         (f"{base}/data/processed/eval_main.jsonl", f"{repo}/data/processed/eval_main.jsonl"),
         (f"{base}/data/annotation/d2b_soat_bien_the_thu_v2.csv", blank),
         (f"{base}/data/annotation/d2b_soat_bien_the_thu_v2_da_cham.csv", filled),
         (f"{base}/results/13_D2b_tao_bien_the_thu_v2/khoa_ma_nguon.json", key)]
links += [(f"{base}/data/processed/bien_the/thu__{v}__fp16__{MA}.jsonl", f"{var_dir}/thu__{v}.jsonl") for v in ("dich", "thu_ba")]
for dich, nguon in links:
    if not os.path.lexists(dich):
        os.symlink(nguon, dich)
os.chdir(base)
nb = json.load(open(nb_path, encoding="utf-8"))
ns = {"__name__": "__main__"}
for n, c in enumerate(x for x in nb["cells"] if x["cell_type"] == "code"):
    src = "\n".join("" if line.startswith("!") else line for line in "".join(c["source"]).split("\n"))
    print(f"\n######## ô mã {n}")
    exec(compile(src, f"<ô mã {n}>", "exec"), ns)
