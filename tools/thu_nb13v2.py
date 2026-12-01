# Chạy thử notebook 13 v2 trên máy không có GPU: torch, transformers và mô hình sinh là GIẢ; numpy, pandas, src/ là thật.
# Hai tệp câu trả lời của lượt đầu (v1, tải từ Drive: dữ liệu không tin cậy, chỉ được đọc như JSON) được đặt vào thư mục
# biến thể để thử phần so sánh v1 với v2. Mô hình sinh giả cố ý mắc lỗi ở một số câu.
# Mục đích: kiểm MÃ của notebook, KHÔNG dự đoán chất lượng mô hình thật.
# Cách dùng: python -I thu_nb13v2.py <notebook> <thư mục gốc giả lập> <repo> <v1 dich .jsonl> <v1 thu_ba .jsonl>
import contextlib, io, json, os, shutil, sys, types, zlib
nb_path, base, repo, v1_dich, v1_thu_ba = (os.path.abspath(p) for p in sys.argv[1:6])      # đường dẫn tuyệt đối: script sẽ đổi thư mục làm việc
os.makedirs(f"{base}/data/processed/bien_the", exist_ok=True)
for dich, nguon in [(f"{base}/src", f"{repo}/src"), (f"{base}/tests", f"{repo}/tests"),
                    (f"{base}/data/processed/eval_main.jsonl", f"{repo}/data/processed/eval_main.jsonl")]:
    if not os.path.lexists(dich): os.symlink(nguon, dich)
shutil.copy(v1_dich, f"{base}/data/processed/bien_the/thu__dich__fp16__9f3e4acb6b65.jsonl")
shutil.copy(v1_thu_ba, f"{base}/data/processed/bien_the/thu__thu_ba__fp16__9f3e4acb6b65.jsonl")

torch = types.ModuleType("torch"); torch.__version__ = "giả"; torch.manual_seed = lambda s: None
torch.cuda = types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda i: "GPU giả")
tf = types.ModuleType("transformers"); tf.__version__ = "giả"
sys.modules.update({"torch": torch, "transformers": tf})
DEM = {"tai": [], "sinh": 0, "loi_yeu_cau": set()}


class FakeGenerator:
    def __init__(self, model, processor, max_new_tokens=256, enable_thinking=False, answer_prefix=""):
        assert answer_prefix == "Đề bài mới:" and max_new_tokens == 256 and not enable_thinking
        self.ten = model
    def generate(self, prompt):
        DEM["sinh"] += 1
        assert "\nA. " not in prompt.rsplit("Bây giờ đến lượt bạn.", 1)[1], "lời yêu cầu v2 không được chứa phương án"
        de = prompt.rsplit("Đề bài cũ: ", 1)[1].split("\n", 1)[0]
        k = zlib.crc32((self.ten + de).encode()) % 10
        hoi = de.endswith("?"); than = de.rstrip("?")
        dau, _, duoi = than.partition(", ")
        if duoi and k < 6: moi = f" {duoi[0].upper() + duoi[1:]}, {dau[0].lower() + dau[1:]}" + ("?" if hoi else "")   # đảo hai vế
        elif k < 4: moi = " Dựa vào kiến thức đã học ở chương trình phổ thông và hiểu biết thực tế, hãy cho biết: " + de   # thêm lời dẫn
        elif k < 6: moi = " " + than + (" là" if hoi else " là gì?")                          # đổi dạng câu
        elif k == 6: moi = " " + de                                                           # không đổi
        elif k == 7: moi = " " + de + "\nVí dụ 5\nĐề bài cũ: …"                               # viết tiếp ví dụ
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
    if hien: print(f"\n######## ô mã {n}\n" + "\n".join(l[:250] for l in out.splitlines()))
    return out


for n in range(len(code)): chay(n)
n_thu = len(ns["cau_thu"]); ma = ns["PROMPT_ID"]
assert ma == "f04ae7b93d31" and ns["PROMPT_ID_V1"] == "9f3e4acb6b65"
assert DEM["tai"] == ["Qwen/Qwen3.5-4B", "google/gemma-4-E2B-it"] and DEM["sinh"] == 2 * n_thu + 2, DEM   # +2 lượt làm nóng
for v in ("dich", "thu_ba"):                                             # tệp v2 mới, tệp v1 còn nguyên
    assert os.path.exists(f"{base}/data/processed/bien_the/thu__{v}__fp16__{ma}.jsonl")
assert open(f"{base}/data/processed/bien_the/thu__dich__fp16__9f3e4acb6b65.jsonl", "rb").read() == open(v1_dich, "rb").read()
phieu = f"{base}/data/annotation/d2b_soat_bien_the_thu_v2.csv"
truoc = open(phieu, "rb").read()
dau = truoc.decode("utf-8-sig").split("\n", 1)[0]
assert truoc.startswith(b"\xef\xbb\xbf") and "nguon" not in dau and dau.startswith("stt,id,mon,de_bai_goc,de_bai_moi,A,B,C,D,dap_an,hop_le_SV1"), dau
out_dir = f"{base}/results/13_D2b_tao_bien_the_thu_v2"
khoa = json.load(open(f"{out_dir}/khoa_ma_nguon.json", encoding="utf-8"))
d = json.load(open(f"{out_dir}/d2b_thu.json", encoding="utf-8"))
n_dat = sum(c["ok"] for v in d["kiem_tung_cau"].values() for c in v.values())
assert khoa["n_dong"] == len(khoa["nguon_theo_stt"]) == n_dat == d["thong_tin"]["n_dong_phieu"] and set(khoa["nguon_theo_stt"].values()) <= {"dich", "thu_ba"}
assert d["thong_tin"]["du"] and all(len(v) == n_thu for v in d["kiem_tung_cau"].values()) and all(len(v) == n_thu for v in d["kiem_tung_cau_v1"].values())
hang = {(r["lời yêu cầu"], r["mô hình sinh"]): r for r in d["bang"]["kiem_tu_dong"]}
assert set(hang) == {("v1", "Qwen3.5-4B"), ("v1", "Gemma 4 E2B"), ("v2", "Qwen3.5-4B"), ("v2", "Gemma 4 E2B")}
assert hang[("v1", "Qwen3.5-4B")]["đạt kiểm tự động"] == 41 and hang[("v1", "Gemma 4 E2B")]["đạt kiểm tự động"] == 31   # số thật của lượt đầu theo phép kiểm mới
blob = json.dumps(d, ensure_ascii=False) + json.dumps(khoa, ensure_ascii=False)
assert not any(q.question in blob for q in ns["cau_thu"]), "tệp kết quả có chứa nội dung đề"

# Chạy lại các ô từ Mục 3: không tải mô hình, không sinh thêm, phiếu đã chấm không bị ghi đè
da_dien = truoc.replace(b",,,,,,\r\n", b",1,,,,,\r\n", 1) if b",,,,,,\r\n" in truoc else truoc.replace(b",,,,,,\n", b",1,,,,,\n", 1)
assert da_dien != truoc
open(phieu, "wb").write(da_dien)
dem = (list(DEM["tai"]), DEM["sinh"])
ra = "".join(chay(n, hien=False) for n in range(3, len(code)))
assert (DEM["tai"], DEM["sinh"]) == dem and ra.count("không tải mô hình") == 2 and "KHÔNG ghi đè" in ra and "trùng nội dung với phiếu vừa dựng: True" in ra
assert open(phieu, "rb").read() == da_dien
print(f"\nĐẠT: {n_thu} câu thử, lời yêu cầu {ma}, phiếu {khoa['n_dong']} dòng không có cột nguồn, chạy lại không tải mô hình và không ghi đè phiếu.")
