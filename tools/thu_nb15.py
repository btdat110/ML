# Chạy thử notebook 15 trên máy không có GPU: torch, transformers, mô hình sinh và bộ chấm là GIẢ; numpy, pandas, src/ là thật.
# Bộ chấm giả PHÁT LẠI log-xác suất đã lưu của lượt chấm chính cho prompt của câu gốc (nên đối chứng lệch đúng 0), và cho
# prompt của biến thể thì trả số tất định theo mã băm của prompt. Mục đích: kiểm MÃ của notebook, KHÔNG dự đoán kết quả thật.
# Tệp tải từ Drive (bản ghi lượt chấm chính, tệp trạng thái, d2b_chon.json) là dữ liệu không tin cậy: chỉ được đọc như JSON.
# Cách dùng: python -I thu_nb15.py <notebook> <thư mục gốc giả lập> <repo> <thư mục bản ghi lượt chấm chính>
#                                  <thư mục tệp trạng thái lượt chấm chính> <d2b_chon.json> <kịch bản>
# Kịch bản: "ca_bo" | "thu_roi_ca_bo" | "lech" | "het_gio" | "mat_tep" (bấm dừng giữa đợt, rồi mất tệp biến thể, còn bản sao)
import contextlib, io, json, math, os, shutil, sys, types, zlib
nb_path, base, repo, dir_cham, dir_tt, chon_path = (os.path.abspath(p) for p in sys.argv[1:7])      # đường dẫn tuyệt đối: script sẽ đổi thư mục làm việc
kich_ban = sys.argv[7]
sys.argv[8:] = [os.path.abspath(p) for p in sys.argv[8:]]
VAI_TRO = {"nhap": "Qwen/Qwen3.5-0.8B", "dich": "Qwen/Qwen3.5-4B", "thu_ba": "google/gemma-4-E2B-it"}
os.makedirs(f"{base}/data/processed", exist_ok=True)
os.makedirs(f"{base}/results/04_cham_chinh", exist_ok=True)
os.makedirs(f"{base}/results/14_D2b_chon_mo_hinh_sinh", exist_ok=True)
links = [(f"{base}/src", f"{repo}/src"), (f"{base}/tests", f"{repo}/tests"),
         (f"{base}/data/processed/eval_main.jsonl", f"{repo}/data/processed/eval_main.jsonl")]
for v in VAI_TRO:
    ten = f"{v}__fp16__cyclic__dapan_dam"
    links.append((f"{base}/results/04_cham_chinh/{ten}.jsonl", f"{dir_cham}/{ten}.jsonl"))
    shutil.copy(f"{dir_tt}/{ten}__trang_thai.json", f"{base}/results/04_cham_chinh/{ten}__trang_thai.json")
for dich, nguon in links:
    if not os.path.lexists(dich): os.symlink(nguon, dich)
shutil.copy(chon_path, f"{base}/results/14_D2b_chon_mo_hinh_sinh/d2b_chon.json")

torch = types.ModuleType("torch"); torch.__version__ = "giả"; torch.manual_seed = lambda s: None
torch.cuda = types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda i: "GPU giả")
tf = types.ModuleType("transformers"); tf.__version__ = "giả"
sys.modules.update({"torch": torch, "transformers": tf})
sys.path.insert(0, base)
DEM = {"tai": [], "sinh": 0, "cham": 0, "generate": 0, "giai_phong": 0}
LECH = kich_ban == "lech"
NGAT = {"sau": None}      # số lần gọi mô hình sinh giả, đủ rồi thì ném KeyboardInterrupt (người dùng bấm dừng)


class FakeGenerator:
    def __init__(self, model, processor, max_new_tokens=256, enable_thinking=False, answer_prefix=""):
        assert answer_prefix == "Đề bài mới:" and max_new_tokens == 256 and not enable_thinking
        assert model == "Qwen/Qwen3.5-4B", f"mô hình sinh phải là Qwen3.5-4B, không phải {model}"
        self.ten = model
    def generate(self, prompt):
        if NGAT["sau"] is not None and DEM["sinh"] >= NGAT["sau"]:
            raise KeyboardInterrupt
        DEM["sinh"] += 1
        assert "\nA. " not in prompt.rsplit("Bây giờ đến lượt bạn.", 1)[1], "lời yêu cầu v2 không được chứa phương án"
        de = prompt.rsplit("Đề bài cũ: ", 1)[1].split("\n", 1)[0]
        k = zlib.crc32((self.ten + de).encode()) % 10
        hoi = de.endswith("?"); than = de.rstrip("?")
        dau, _, duoi = than.partition(", ")
        if duoi and hoi and k < 7: moi = f" {duoi[0].upper() + duoi[1:]}, {dau[0].lower() + dau[1:]}?"                 # đảo hai vế
        elif duoi and not hoi and k < 7 and " " in duoi:                                      # câu bỏ lửng: đảo hai vế, giữ từ cuối
            giua, cuoi = duoi.rsplit(" ", 1)
            moi = f" {giua[0].upper() + giua[1:]}, {dau[0].lower() + dau[1:]}, {cuoi}"
        elif k < 4: moi = " Dựa vào kiến thức đã học ở chương trình phổ thông và hiểu biết thực tế, hãy cho biết: " + de
        elif k < 6: moi = " " + than + (" là" if hoi else " là gì?")                          # đổi dạng câu
        elif k == 6: moi = " " + de                                                           # không đổi
        elif k == 7: moi = " " + de + "\nVí dụ 5\nĐề bài cũ: …"                               # viết tiếp ví dụ
        elif k == 8: moi = " **" + de.replace("1", "7") + "**"                                # sửa con số
        else: moi = " Câu này hỏi gì?"                                                        # mất hết nội dung
        return {"text": moi, "n_prompt_tokens": len(prompt) // 3, "n_new_tokens": len(moi) // 3, "hit_limit": k == 9}


PHAT_LAI = {}          # mô hình -> {prompt của câu gốc: logp đã lưu}


def nap_phat_lai(model_id):
    if model_id not in PHAT_LAI:
        from src.eval.mcq import format_prompt, load_jsonl
        v = next(k for k, m in VAI_TRO.items() if m == model_id)
        cau = {q.id: q for q in load_jsonl(f"{base}/data/processed/eval_main.jsonl")}
        bang = {}
        with open(f"{dir_cham}/{v}__fp16__cyclic__dapan_dam.jsonl", encoding="utf-8") as f:
            for dong in f:
                r = json.loads(dong)
                bang[format_prompt(cau[r["id"]], r["perm"])] = r["logp_pos"]
        PHAT_LAI[model_id] = bang
    return PHAT_LAI[model_id]


class FakeScorer:
    def __init__(self, model, processor, enable_thinking=False, answer_prefix=""):
        assert answer_prefix == "Đáp án: **" and not enable_thinking
        self.ten = model; self.bang = nap_phat_lai(model)
    def describe(self):
        return {L: [(32 + i, L), (350 + i, "Ġ" + L)] for i, L in enumerate("ABCD")}
    def prompt_tail(self, prompt, n=12):
        return ["<|im_start|>", "assistant", "\n", "Đáp", " án", ":", " **"]
    def score(self, prompt):
        DEM["cham"] += 1
        h = zlib.crc32((self.ten + prompt).encode())
        if prompt in self.bang:
            logp = list(self.bang[prompt])
            if LECH and h % 20 == 0:                                   # 5% số lượt: đổi chỗ hai giá trị lớn nhất
                thu_tu = sorted(range(4), key=lambda i: -logp[i])
                logp[thu_tu[0]], logp[thu_tu[1]] = logp[thu_tu[1]], logp[thu_tu[0]]
            return logp
        khoi = 0.02 if h % 97 == 0 else 0.9                             # vài lượt khối xác suất thấp
        p = [0.1 + ((h >> (8 * i)) % 251) / 251 for i in range(4)]
        return [math.log(khoi * x / sum(p)) for x in p]
    def greedy_first_token(self, prompt, max_new_tokens=4):
        DEM["generate"] += 1
        logp = self.score(prompt); DEM["cham"] -= 1
        return "ABCD"[max(range(4), key=lambda i: logp[i])] + "**"


hf = types.ModuleType("src.eval.hf_generate"); hf.HFGenerator = FakeGenerator
sc = types.ModuleType("src.eval.hf_scorer"); sc.HFLetterScorer = FakeScorer
mods = types.ModuleType("src.utils.models"); mods.MODELS = dict(VAI_TRO)
mods.load_model = lambda model_id, mode="fp16": (DEM["tai"].append(model_id) or model_id, object())
mods.free_model = lambda model=None: DEM.__setitem__("giai_phong", DEM["giai_phong"] + 1)
sys.modules.update({"src.eval.hf_generate": hf, "src.eval.hf_scorer": sc, "src.utils.models": mods})

os.chdir(base)
nb = json.load(open(nb_path, encoding="utf-8")); ns = {"__name__": "__main__"}
code = ["\n".join("" if l.startswith("!") else l for l in "".join(c["source"]).split("\n")) for c in nb["cells"] if c["cell_type"] == "code"]
O_CAU_HINH = next(n for n, c in enumerate(code) if "\nN_CAU = None" in c)


def chay(n, hien=True, thay=()):
    src = code[n]
    for cu, moi in thay:
        assert src.count(cu) == 1, cu
        src = src.replace(cu, moi)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        exec(compile(src, f"<ô mã {n}>", "exec"), ns)
    out = buf.getvalue()
    if hien: print(f"\n######## ô mã {n}\n" + "\n".join(l[:260] for l in out.splitlines()))
    return out


def chay_het(hien=True, tu=0, **cau_hinh):
    thay = [(f"\n{k} = {cu}", f"\n{k} = {moi}") for k, (cu, moi) in cau_hinh.items()]
    return "".join(chay(n, hien, thay if n == O_CAU_HINH else ()) for n in range(tu, len(code)))


def doc(p):
    return json.load(open(p, encoding="utf-8"))


def dong(p):
    return sum(1 for l in open(p, encoding="utf-8") if l.strip())


out_dir = f"{base}/results/15_D2b_tao_va_cham_bien_the"
var_path = f"{base}/data/processed/bien_the/chinh__dich__fp16__f04ae7b93d31.jsonl"
phieu = {sv: f"{base}/data/annotation/d2b_soat_bien_the_chinh__{sv}.csv" for sv in ("SV1", "SV2", "SV3")}


def khong_lo_de(thu_muc):
    # Không tệp nào trong thư mục kết quả được chứa nội dung đề (gốc hay biến thể)
    blob = "".join(open(os.path.join(thu_muc, f), encoding="utf-8").read() for f in sorted(os.listdir(thu_muc)))
    for q in ns["cau_lam"][:400]:
        assert q.question not in blob, f"tệp kết quả chứa đề bài gốc của {q.id}"
    for q in ns["cau_bt"][:400]:
        assert q.question not in blob, f"tệp kết quả chứa đề bài mới của {q.id}"


if kich_ban == "het_gio":
    ra = chay_het(N_CAU=("None ", "20 "), MAX_MINUTES=("None ", "1 "))
    assert DEM["tai"] == [] and DEM["sinh"] == 0 and DEM["cham"] == 0, DEM
    d = doc(f"{out_dir}/d2b_chinh_thu_20.json")
    assert d["tien_do"]["xong"] is False and d["tien_do"]["doi_chung_dat"] is None and d["tien_do"]["phia_goc_cho_buoc_3"] is None
    assert "ĐỐI CHỨNG CHƯA XONG" in ra and "CHƯA XONG BƯỚC 2" in ra and not os.path.exists(phieu["SV1"])
    print("\nĐẠT (hết giờ): không tải mô hình, không lỗi, tệp tổng hợp ghi rõ chưa xong.")
    sys.exit(0)

if kich_ban == "lech":
    ra = chay_het(N_CAU=("None ", "60 "), N_DOI_CHUNG=("200 ", "25 "))
    d = doc(f"{out_dir}/d2b_chinh_thu_60.json")
    n_bt = len(ns["cau_bt"]); n_goc = len(ns["cau_goc_cham_lai"])
    assert d["tien_do"]["doi_chung_dat"] is False and d["tien_do"]["can_cham_lai_goc"] is True and d["tien_do"]["phia_goc_cho_buoc_3"] == "cham_lai"
    assert all(x["n_pred_changed"] > 0 for x in d["doi_chung"].values()), d["doi_chung"]
    assert "ĐỐI CHỨNG KHÔNG ĐẠT" in ra and d["tien_do"]["du_cham_goc"] and d["tien_do"]["du_cham_bien_the"]
    assert n_goc == len({q.id for q in ns["cau_doi_chung"]} | {q.id for q in ns["cau_bt"]}) and 25 <= n_goc <= 60
    for v in VAI_TRO:
        assert dong(f"{out_dir}/goc__{v}__fp16__cyclic__dapan_dam.jsonl") == 4 * n_goc
        assert dong(f"{out_dir}/bt__{v}__fp16__cyclic__dapan_dam.jsonl") == 4 * n_bt
    assert DEM["tai"] == list(VAI_TRO.values()) + ["Qwen/Qwen3.5-4B"] + list(VAI_TRO.values()), DEM["tai"]
    assert d["tien_do"]["xong"] is False and not os.path.exists(phieu["SV1"])           # lượt thử: không xuất phiếu
    # Ép CHAM_LAI_GOC = False: không chấm thêm, phía gốc là lượt chấm chính dù đối chứng không đạt
    dem = dict(DEM, tai=list(DEM["tai"]))
    ra = chay_het(hien=False, tu=O_CAU_HINH, N_CAU=("None ", "60 "), N_DOI_CHUNG=("200 ", "25 "), CHAM_LAI_GOC=('"tu_dong" ', "False "))
    assert DEM["tai"] == dem["tai"] and doc(f"{out_dir}/d2b_chinh_thu_60.json")["tien_do"]["phia_goc_cho_buoc_3"] == "luot_cham_chinh"
    khong_lo_de(out_dir)
    print(f"\nĐẠT (lệch): đối chứng không đạt, câu gốc của {n_goc} câu được chấm lại cùng {n_bt} biến thể; ép CHAM_LAI_GOC=False thì dùng lượt chấm chính.")
    sys.exit(0)

if kich_ban == "mat_tep":
    ban_sao = var_path.replace(".jsonl", "__ban_sao.jsonl")
    NGAT["sau"] = 451                                  # lượt làm nóng + 450 câu: dừng giữa đợt thứ ba
    try:
        chay_het(hien=False)
        raise AssertionError("lẽ ra phải bị ngắt")
    except KeyboardInterrupt:
        pass
    assert dong(var_path) == 450 and open(ban_sao, "rb").read() == open(var_path, "rb").read()
    print("phiên 1: bấm dừng sau 450 câu; tệp biến thể và bản sao cùng có 450 dòng")
    # Máy ảo mất trước khi tệp chính lên Drive; bản sao trên Drive là của đợt đóng gần nhất (400 câu)
    dau = open(var_path, encoding="utf-8").readlines()[:400]
    os.remove(var_path)
    open(ban_sao, "w", encoding="utf-8").writelines(dau)
    NGAT["sau"] = None; ns.clear(); ns["__name__"] = "__main__"
    ra = chay_het(hien=False)
    n = len(ns["cau_lam"])
    assert "đã lấy lại 400 bản ghi từ bản sao" in ra, [l for l in ra.splitlines() if "bản sao" in l]
    assert n == 4474 and dong(var_path) == n and open(ban_sao, "rb").read() == open(var_path, "rb").read()
    assert DEM["sinh"] == 451 + 1 + (n - 400), DEM          # phiên 1: làm nóng + 450; phiên 2: làm nóng + phần còn thiếu
    d = doc(f"{out_dir}/d2b_chinh.json")
    assert d["tien_do"]["xong"] and d["tien_do"]["du_sinh"] and d["tien_do"]["n_bien_the"] == n
    if len(sys.argv) > 8:                                   # so với tệp biến thể của một lượt chạy liền mạch (cùng mô hình giả)
        a = [json.loads(l) for l in open(var_path, encoding="utf-8")]
        b = [json.loads(l) for l in open(sys.argv[8], encoding="utf-8")]
        assert [(r["id"], r["fingerprint"], r["raw"], r["text"]) for r in a] == [(r["id"], r["fingerprint"], r["raw"], r["text"]) for r in b]
        print("tệp biến thể sau khi lấy lại và làm tiếp trùng với lượt chạy liền mạch (id, dấu vân tay, raw, text)")
    khong_lo_de(out_dir)
    print([l for l in ra.splitlines() if "bản sao" in l or "XONG BƯỚC 2" in l])
    print("\nĐẠT (mất tệp): lấy lại 400 câu từ bản sao, chỉ tạo thêm phần còn thiếu, kết quả như lượt chạy liền mạch.")
    sys.exit(0)

if kich_ban == "thu_roi_ca_bo":
    ra = chay_het(hien=False, N_CAU=("None ", "20 "))
    assert DEM["sinh"] == 21 and dong(var_path) == 20 and os.path.exists(f"{out_dir}/d2b_chinh_thu_20.json")
    assert os.path.exists(f"{out_dir}/kiem_tu_dong_thu_20.csv") and not os.path.exists(f"{out_dir}/kiem_tu_dong.csv")
    assert not os.path.exists(phieu["SV1"]) and "LƯỢT THỬ ĐƯỜNG ỐNG" in ra and "CHƯA XONG BƯỚC 2" in ra
    n_bt_thu = len(ns["cau_bt"]); cham_thu = DEM["cham"]
    assert cham_thu == 3 * (4 * 20 + 1) + 3 * (4 * n_bt_thu + 1), (cham_thu, n_bt_thu)   # đối chứng 20 câu + biến thể, mỗi mô hình 1 lượt làm nóng
    print(f"lượt thử 20 câu: {n_bt_thu} biến thể đạt, {cham_thu} lượt chấm, tải {len(DEM['tai'])} lần")

ra = chay_het(hien=kich_ban == "ca_bo")
n = len(ns["cau_lam"]); n_bt = len(ns["cau_bt"])
assert n == 4474 and ns["PROMPT_ID"] == "f04ae7b93d31" and len(ns["cau_thu"]) == 75
assert dong(var_path) == n and DEM["sinh"] == n + (2 if kich_ban == "thu_roi_ca_bo" else 1), DEM   # mỗi phiên một lượt làm nóng
d = doc(f"{out_dir}/d2b_chinh.json")
td = d["tien_do"]
assert td["xong"] and td["du_sinh"] and td["doi_chung_dat"] is True and td["can_cham_lai_goc"] is False and td["phia_goc_cho_buoc_3"] == "luot_cham_chinh"
assert td["n_bien_the"] == n and td["n_dat_kiem_tu_dong"] == n_bt == len(d["id_dem_cham"]) and len(d["kiem_tung_cau"]) == n
for v, x in d["doi_chung"].items():                          # phát lại bản ghi cũ: chỉ còn sai số làm tròn của exp giữa hai máy
    assert x["n"] == 800 and x["n_missing"] == 0 and x["max_abs_p"] < 1e-12 and x["n_pred_changed"] == 0 and x["complete"], (v, x)
for v in VAI_TRO:
    assert dong(f"{out_dir}/bt__{v}__fp16__cyclic__dapan_dam.jsonl") == 4 * n_bt
    assert dong(f"{out_dir}/goc__{v}__fp16__cyclic__dapan_dam.jsonl") == 800
    tt = doc(f"{out_dir}/bt__{v}__fp16__cyclic__dapan_dam__trang_thai.json")
    assert tt["complete"] and tt["protocol"]["variants"] == "chinh__dich__fp16__f04ae7b93d31" and tt["protocol"]["answer_prefix"] == "Đáp án: **"
    assert len(doc(f"{out_dir}/bt__{v}__fp16__cyclic__dapan_dam__doi_chieu_generate.json")) == 20
    # Dấu vân tay của câu đã chấm là của BIẾN THỂ, khác câu gốc
    from src.eval.run import question_fingerprint
    van_tay = doc(f"{out_dir}/bt__{v}__fp16__cyclic__dapan_dam__cau_hoi.json")
    goc = {q.id: q for q in ns["cau_lam"]}
    assert all(van_tay[q.id] == question_fingerprint(q) != question_fingerprint(goc[q.id]) for q in ns["cau_bt"])
if kich_ban == "ca_bo":
    assert DEM["tai"] == list(VAI_TRO.values()) + ["Qwen/Qwen3.5-4B"] + list(VAI_TRO.values()), DEM["tai"]
    assert DEM["cham"] == 3 * (800 + 1) + 3 * (4 * n_bt + 1), DEM
assert DEM["giai_phong"] == len(DEM["tai"])
bang = d["bang"]
assert {"moi_truong", "doi_chung", "kiem_tu_dong", "kiem_theo_mon", "kiem_theo_nam", "kiem_theo_dang_cau", "suc_khoe_luot_cham"} <= set(bang)
assert bang["kiem_tu_dong"][0]["đạt kiểm tự động"] == 34 and bang["kiem_tu_dong"][0]["số câu đủ điều kiện"] == 75      # số thật của tập thử
assert bang["kiem_tu_dong"][1]["đạt kiểm tự động"] == n_bt and sum(r["đạt kiểm tự động"] for r in bang["kiem_theo_mon"]) == n_bt
assert sum(r["số câu đủ điều kiện"] for r in bang["kiem_theo_mon"]) == n and len(bang["suc_khoe_luot_cham"]) == 9
assert all(r["đủ"] for r in bang["suc_khoe_luot_cham"])
assert not any(r["khác phiên này"] is False for r in bang["moi_truong"] if r["thành phần"] == "torch")   # torch giả khác torch thật

# Phiếu soát: ba tệp, cùng 100 dòng, thứ tự khác nhau, không có ô chấm sẵn
import csv
mau = doc(f"{out_dir}/mau_soat.json")
doc_phieu = {sv: list(csv.DictReader(open(p, encoding="utf-8-sig", newline=""))) for sv, p in phieu.items()}
for sv, p in phieu.items():
    assert open(p, "rb").read().startswith(b"\xef\xbb\xbf")
    assert list(doc_phieu[sv][0]) == ["stt", "id", "mon", "de_bai_goc", "de_bai_moi", "A", "B", "C", "D", "dap_an", "hop_le", "ghi_chu"]
    assert len(doc_phieu[sv]) == 100 and all(r["hop_le"] == "" and r["ghi_chu"] == "" for r in doc_phieu[sv])
    assert {r["stt"]: r["id"] for r in doc_phieu[sv]} == mau["id_theo_stt"]
thu_tu = [[r["stt"] for r in doc_phieu[sv]] for sv in phieu]
assert thu_tu[0] != thu_tu[1] != thu_tu[2] != thu_tu[0] and mau["n"] == 100 and mau["n_bien_the_dat"] == n_bt
bt = {q.id: q for q in ns["cau_bt"]}
assert set(mau["id_theo_stt"].values()) <= set(bt) and all(r["de_bai_moi"] == bt[r["id"]].question for r in doc_phieu["SV1"])
from src.eval.paraphrase import merge_reviewer_sheets, review_votes
da_cham = {sv: [dict(r, hop_le="0" if int(r["stt"]) % (7 + j) == 0 else "1") for r in rows] for j, (sv, rows) in enumerate(doc_phieu.items())}
gop = merge_reviewer_sheets(da_cham)
assert len(gop) == 100 and len(review_votes(gop)) == 100 and [r["stt"] for r in gop] == [str(i) for i in range(1, 101)]
khong_lo_de(out_dir)

# Chạy lại cả notebook: không tải mô hình, không sinh, không chấm thêm; phiếu đã chấm không bị ghi đè
goc_phieu = open(phieu["SV2"], "rb").read()
dong_dau = goc_phieu.split(b"\n")[1]
da_dien = goc_phieu.replace(dong_dau, dong_dau.rstrip(b"\r").rsplit(b",", 2)[0] + b",1,ghi chu thu" + (b"\r" if dong_dau.endswith(b"\r") else b""), 1)
assert da_dien != goc_phieu
open(phieu["SV2"], "wb").write(da_dien)
dem = dict(DEM, tai=list(DEM["tai"]))
ra2 = chay_het(hien=False)
assert DEM == dem, (DEM, dem)
assert ra2.count("không tải mô hình") == 7 and ra2.count("KHÔNG ghi đè") == 3 and "trùng mẫu vừa rút: False" not in ra2 and "XONG BƯỚC 2" in ra2
assert open(phieu["SV2"], "rb").read() == da_dien
assert doc(f"{out_dir}/d2b_chinh.json")["tien_do"] == td
print(f"\nĐẠT ({kich_ban}): {n} câu chính, {n_bt} biến thể đạt kiểm và được chấm đủ bằng ba mô hình ({DEM['cham']} lượt chấm giả), "
      f"đối chứng lệch 0 trên 800 lượt mỗi mô hình, ba phiếu 100 dòng thứ tự khác nhau, chạy lại không làm gì thêm và không ghi đè phiếu.")
