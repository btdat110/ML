# Chạy thử notebook 13 trên máy không có GPU: torch, transformers và mô hình sinh là GIẢ; numpy, pandas, src/ là thật.
# Mô hình sinh giả viết lại bằng vài quy tắc máy móc và cố ý mắc lỗi ở một số câu, để mọi nhánh của notebook được chạy.
# Mục đích: kiểm MÃ của notebook (lưu dần, chạy lại, phiếu soát không bị ghi đè), KHÔNG dự đoán chất lượng mô hình thật.
# Cách dùng: python -I thu_nb13.py <notebook> <thư mục gốc giả lập> <repo>
import contextlib, io, json, os, sys, types, zlib
nb_path, base, repo = (os.path.abspath(p) for p in sys.argv[1:4])      # đường dẫn tuyệt đối: script sẽ đổi thư mục làm việc
os.makedirs(f"{base}/data/processed", exist_ok=True)
for dich, nguon in [(f"{base}/src", f"{repo}/src"), (f"{base}/tests", f"{repo}/tests"),
                    (f"{base}/data/processed/eval_main.jsonl", f"{repo}/data/processed/eval_main.jsonl")]:
    if not os.path.lexists(dich): os.symlink(nguon, dich)

torch = types.ModuleType("torch"); torch.__version__ = "giả"; torch.manual_seed = lambda s: None
torch.cuda = types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda i: "GPU giả")
tf = types.ModuleType("transformers"); tf.__version__ = "giả"
sys.modules.update({"torch": torch, "transformers": tf})
DEM = {"tai": [], "sinh": 0}


class FakeGenerator:
    def __init__(self, model, processor, max_new_tokens=256, enable_thinking=False, answer_prefix=""):
        assert answer_prefix == "Đề bài mới:" and max_new_tokens == 256 and not enable_thinking
        self.ten = model
    def generate(self, prompt):
        DEM["sinh"] += 1
        de = prompt.split("Đề bài cũ: ", 1)[1].split("\n", 1)[0]
        k = zlib.crc32((self.ten + de).encode()) % 10
        dau, _, duoi = de.partition(", ")
        if duoi and k < 6: moi = f" {duoi.rstrip('?')}, {dau[0].lower() + dau[1:]}?"          # đảo hai vế
        elif k < 6: moi = " Hãy xác định theo kiến thức đã học: " + de                        # thêm lời dẫn
        elif k == 6: moi = " " + de                                                           # không đổi
        elif k == 7: moi = " " + de + "\nGiải thích: giữ nguyên ý."                           # nhiều dòng
        elif k == 8: moi = " **" + de.replace("1", "7") + "**"                                # sửa con số
        else: moi = " Câu này hỏi gì?"                                                        # mất hết nội dung
        return {"text": moi, "n_prompt_tokens": len(prompt) // 3, "n_new_tokens": len(moi) // 3, "hit_limit": k == 9}


hf = types.ModuleType("src.eval.hf_generate"); hf.HFGenerator = FakeGenerator
mods = types.ModuleType("src.utils.models"); mods.MODELS = {"dich": "Qwen/Qwen3.5-4B", "thu_ba": "google/gemma-4-E2B-it"}
mods.load_model = lambda model_id, mode="fp16": (DEM["tai"].append(model_id) or model_id, object())
mods.free_model = lambda model=None: None
sys.modules.update({"src.eval.hf_generate": hf, "src.utils.models": mods})

os.chdir(base)
nb = json.load(open(nb_path, encoding="utf-8")); ns = {"__name__": "__main__"}
code = ["\n".join("" if l.startswith("!") else l for l in "".join(c["source"]).split("\n")) for c in nb["cells"] if c["cell_type"] == "code"]


def chay(n, hien=True):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        exec(compile(code[n], f"<ô mã {n}>", "exec"), ns)
    out = buf.getvalue()
    if hien: print(f"\n######## ô mã {n}\n" + "\n".join(l[:260] for l in out.splitlines()))
    return out


for n in range(len(code)): chay(n)
n_thu = len(ns["cau_thu"])
assert DEM["tai"] == ["Qwen/Qwen3.5-4B", "google/gemma-4-E2B-it"] and DEM["sinh"] == 2 * n_thu + 2, DEM   # +2 lượt làm nóng
phieu = f"{base}/data/annotation/d2b_soat_bien_the_thu.csv"
truoc = open(phieu, "rb").read()
assert truoc.startswith(b"\xef\xbb\xbf") and os.path.exists(f"{base}/results/13_D2b_tao_bien_the_thu/khoa_ma_nguon.json")
d = json.load(open(f"{base}/results/13_D2b_tao_bien_the_thu/d2b_thu.json", encoding="utf-8"))
assert d["thong_tin"]["du"] and set(d["kiem_tung_cau"]) == {"dich", "thu_ba"} and all(len(v) == n_thu for v in d["kiem_tung_cau"].values())
blob = json.dumps(d, ensure_ascii=False)
assert not any(q.question in blob for q in ns["cau_thu"]), "d2b_thu.json có chứa nội dung đề"

# Chạy lại các ô 4..7: không tải mô hình, không sinh thêm, phiếu không bị ghi đè
# (giả lập nhóm đã điền một ô trong phiếu)
da_dien = truoc.replace(b",,,,,,\r\n", b",1,,,,,\r\n", 1) if b",,,,,,\r\n" in truoc else truoc.replace(b",,,,,,\n", b",1,,,,,\n", 1)
assert da_dien != truoc
open(phieu, "wb").write(da_dien)
dem = dict(tai=list(DEM["tai"]), sinh=DEM["sinh"])
ra = "".join(chay(n, hien=False) for n in range(3, len(code)))
assert DEM == dem and ra.count("không tải mô hình") == 2 and "KHÔNG ghi đè" in ra and "trùng nội dung với phiếu vừa dựng: True" in ra
assert open(phieu, "rb").read() == da_dien
print(f"\nĐẠT: {n_thu} câu thử, hai mô hình sinh giả, chạy lại không tải mô hình và không ghi đè phiếu đã chấm.")
