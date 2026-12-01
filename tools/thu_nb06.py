# Chạy các ô mã của notebook 06 trên máy, trong một thư mục gốc giả lập trỏ tới mã và dữ liệu thật.
# Cách dùng: python -I thu_nb06.py <notebook> <thư mục gốc giả lập> <repo> <nhap.jsonl> <dich.jsonl> <thu_ba.jsonl>
import json, os, sys
nb_path, base, repo = (os.path.abspath(p) for p in sys.argv[1:4])      # đường dẫn tuyệt đối: script sẽ đổi thư mục làm việc
blobs = dict(zip(("nhap", "dich", "thu_ba"), (os.path.abspath(p) for p in sys.argv[4:7])))
os.makedirs(f"{base}/data/processed", exist_ok=True)
os.makedirs(f"{base}/results/04_cham_chinh", exist_ok=True)
links = [(f"{base}/src", f"{repo}/src"), (f"{base}/tests", f"{repo}/tests"),
         (f"{base}/data/processed/eval_main.jsonl", f"{repo}/data/processed/eval_main.jsonl")]
for vai_tro, blob in blobs.items():
    ten = f"{vai_tro}__fp16__cyclic__dapan_dam"
    links.append((f"{base}/results/04_cham_chinh/{ten}.jsonl", blob))
    json.dump({"name": ten, "complete": True, "sessions": [{"meta": {
        "data_sha256": "0e881523f6d2316596094e9879a7c4fff604b06ed7bb0d6604c9f31dbb3aa420"}}]},
        open(f"{base}/results/04_cham_chinh/{ten}__trang_thai.json", "w", encoding="utf-8"))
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
