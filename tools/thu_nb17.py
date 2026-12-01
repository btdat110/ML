# Chạy thử notebook 17 trên máy không có GPU: torch, transformers và bộ chấm là GIẢ; numpy, pandas, src/ và dữ liệu là thật.
# Bộ chấm giả PHÁT LẠI log-xác suất đã lưu của lượt chấm chính cho prompt của câu cũ (nên kiểm môi trường lệch đúng 0), còn
# với câu mới thì "làm đúng" với một xác suất cho trước, tất định theo mã băm của (mô hình, id câu). Mục đích: kiểm MÃ của
# notebook và kiểm rằng các phép so bắt được hiệu ứng CÀI SẴN. MỌI CON SỐ Ở ĐÂY LÀ SỐ GIẢ, không dùng ở đâu.
# Tệp tải từ Drive (bản ghi lượt chấm chính, tệp trạng thái) là dữ liệu không tin cậy: chỉ được đọc như JSON.
# Cách dùng: python3 -I thu_nb17.py <notebook> <thư mục gốc giả lập> <repo> <thư mục bản ghi lượt chấm chính>
#                                   <thư mục tệp trạng thái lượt chấm chính> <kịch bản>
# Kịch bản: "ca_bo" (không cài gì) | "cai" (Qwen3.5-4B "thuộc" đề đợt 0 và 1) | "lech" (môi trường lệch)
#           | "het_gio" | "thu_roi_ca_bo"
import contextlib, io, json, math, os, shutil, sys, types, zlib
nb_path, base, repo, dir_cham, dir_tt = (os.path.abspath(p) for p in sys.argv[1:6])      # đường dẫn tuyệt đối: script sẽ đổi thư mục làm việc
kich_ban = sys.argv[6]
VAI_TRO = {"nhap": "Qwen/Qwen3.5-0.8B", "dich": "Qwen/Qwen3.5-4B", "thu_ba": "google/gemma-4-E2B-it"}
os.makedirs(f"{base}/data/processed", exist_ok=True)
os.makedirs(f"{base}/results/04_cham_chinh", exist_ok=True)
links = [(f"{base}/src", f"{repo}/src"), (f"{base}/tests", f"{repo}/tests"),
         (f"{base}/data/processed/eval_main.jsonl", f"{repo}/data/processed/eval_main.jsonl"),
         (f"{base}/data/processed/sau_moc", f"{repo}/data/processed/sau_moc")]
for v in VAI_TRO:
    ten = f"{v}__fp16__cyclic__dapan_dam"
    links.append((f"{base}/results/04_cham_chinh/{ten}.jsonl", f"{dir_cham}/{ten}.jsonl"))
    shutil.copy(f"{dir_tt}/{ten}__trang_thai.json", f"{base}/results/04_cham_chinh/{ten}__trang_thai.json")
for dich, nguon in links:
    if not os.path.lexists(dich): os.symlink(nguon, dich)

torch = types.ModuleType("torch"); torch.__version__ = "giả"; torch.manual_seed = lambda s: None
torch.cuda = types.SimpleNamespace(is_available=lambda: True, get_device_name=lambda i: "GPU giả")
tf = types.ModuleType("transformers"); tf.__version__ = "giả"
sys.modules.update({"torch": torch, "transformers": tf})
sys.path.insert(0, base)
DEM = {"tai": [], "cham": 0, "generate": 0, "giai_phong": 0}
LECH = kich_ban == "lech"

# Xác suất "làm đúng" của mô hình giả trên câu mới, theo đợt công bố (0, 1, 2)
XS_DUNG = {"Qwen/Qwen3.5-0.8B": (0.50, 0.50, 0.50), "Qwen/Qwen3.5-4B": (0.75, 0.75, 0.75), "google/gemma-4-E2B-it": (0.60, 0.60, 0.60)}
if kich_ban == "cai":                      # Qwen3.5-4B "đã gặp" đề của đợt 0 và đợt 1, chưa gặp đợt 2
    XS_DUNG["Qwen/Qwen3.5-4B"] = (0.85, 0.85, 0.50)

PHAT_LAI, CAU_MOI = {}, {}     # mô hình -> {prompt câu cũ: logp đã lưu};  prompt câu mới -> (id, đáp án, hoán vị, đợt)


def nap(model_id):
    from src.eval.mcq import format_prompt, load_jsonl, make_permutations
    if not CAU_MOI:
        nhom = json.load(open(f"{base}/data/processed/sau_moc/nhom.json", encoding="utf-8"))["questions"]
        for ten in ("eval_sau_moc.jsonl", "eval_doi_chung.jsonl"):
            for q in load_jsonl(f"{base}/data/processed/sau_moc/{ten}"):
                for perm in make_permutations("cyclic"):
                    CAU_MOI[format_prompt(q, perm)] = (q.id, q.answer, tuple(perm), nhom[q.id]["period"])
    if model_id not in PHAT_LAI:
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
        self.ten = model; self.bang = nap(model)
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
        qid, dap_an, perm, dot = CAU_MOI[prompt]                        # câu mới: phải là prompt mà notebook được phép hỏi
        g = zlib.crc32((self.ten + "|" + qid).encode())
        chon = dap_an if (g % 10007) / 10007 < XS_DUNG[self.ten][dot] else (dap_an + 1 + (g >> 16) % 3) % 4
        khoi = 0.02 if g % 211 == 0 else 0.97                           # vài câu khối xác suất thấp ở MỌI hoán vị: không trả lời
        vi_tri = perm.index(chon)                                       # phương án gốc `chon` đang hiển thị ở vị trí nào
        p = [0.85 if i == vi_tri else 0.05 for i in range(4)]
        return [math.log(khoi * x) for x in p]
    def greedy_first_token(self, prompt, max_new_tokens=4):
        DEM["generate"] += 1
        logp = self.score(prompt); DEM["cham"] -= 1
        return "ABCD"[max(range(4), key=lambda i: logp[i])] + "**"


sc = types.ModuleType("src.eval.hf_scorer"); sc.HFLetterScorer = FakeScorer
mods = types.ModuleType("src.utils.models"); mods.MODELS = dict(VAI_TRO)
mods.load_model = lambda model_id, mode="fp16": (DEM["tai"].append(model_id) or model_id, object())
mods.free_model = lambda model=None: DEM.__setitem__("giai_phong", DEM["giai_phong"] + 1)
sys.modules.update({"src.eval.hf_scorer": sc, "src.utils.models": mods})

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
    if hien: print(f"\n######## ô mã {n}\n" + "\n".join(l[:300] for l in out.splitlines()))
    return out


def chay_het(hien=True, tu=0, **cau_hinh):
    thay = [(f"\n{k} = {cu}", f"\n{k} = {moi}") for k, (cu, moi) in cau_hinh.items()]
    return "".join(chay(n, hien, thay if n == O_CAU_HINH else ()) for n in range(tu, len(code)))


def doc(p):
    return json.load(open(p, encoding="utf-8"))


def dong(p):
    return sum(1 for l in open(p, encoding="utf-8") if l.strip())


out_dir = f"{base}/results/17_D2c_cau_sau_moc"


def khong_lo_de(thu_muc):
    # Không tệp nào trong thư mục kết quả được chứa nội dung đề (cũ hay mới)
    blob = "".join(open(os.path.join(thu_muc, f), encoding="utf-8").read() for f in sorted(os.listdir(thu_muc)))
    for q in ns["cau_moi"][:400] + ns["cau_cham_lai"]:
        assert q.question not in blob and json.dumps(q.question, ensure_ascii=False)[1:-1] not in blob, f"tệp kết quả chứa đề bài của {q.id}"


if kich_ban == "het_gio":
    ra = chay_het(N_CAU=("None ", "20 "), MAX_MINUTES=("None ", "1 "))
    assert DEM["tai"] == [] and DEM["cham"] == 0, DEM
    d = doc(f"{out_dir}/d2c_thu_20.json")
    assert d["tien_do"] == {"du_cham_moi": False, "du_cham_lai": False, "moi_truong_khong_lech": None, "xong": False}
    assert d["ket_qua"] is None and "KIỂM MÔI TRƯỜNG CHƯA XONG" in ra and "CHƯA XONG D2c" in ra
    print("\nĐẠT (hết giờ): không tải mô hình, không lỗi, tệp tổng hợp ghi rõ chưa xong.")
    sys.exit(0)

if kich_ban == "thu_roi_ca_bo":
    ra = chay_het(hien=False, N_CAU=("None ", "20 "))
    assert os.path.exists(f"{out_dir}/d2c_thu_20.json") and not os.path.exists(f"{out_dir}/d2c.json")
    assert os.path.exists(f"{out_dir}/suc_khoe_luot_cham_thu_20.csv") and "LƯỢT THỬ ĐƯỜNG ỐNG" in ra and "CHƯA tính các phép so" in ra
    assert DEM["cham"] == 3 * (1 + 800 + 80), DEM                      # mỗi mô hình: 1 lượt làm nóng, 200 câu cũ, 20 câu mới
    assert doc(f"{out_dir}/d2c_thu_20.json")["ket_qua"] is None
    for v in VAI_TRO:
        assert dong(f"{out_dir}/moi__{v}__fp16__cyclic__dapan_dam.jsonl") == 80
    print(f"lượt thử 20 câu: {DEM['cham']} lượt chấm giả, tải {len(DEM['tai'])} lần")

ra = chay_het(hien=kich_ban in ("ca_bo", "cai"))
n = len(ns["cau_moi"])
d = doc(f"{out_dir}/d2c.json")
td, tt, kq = d["tien_do"], d["thong_tin"], d["ket_qua"]
assert n == 1072 and tt["n_sau_moc"] == 562 and tt["n_doi_chung"] == 510 and tt["n_cau_cu"] == 5713
assert td["du_cham_moi"] and td["du_cham_lai"] and td["xong"] and td["moi_truong_khong_lech"] is (not LECH)
assert tt["trang_thai_theo_dot"] == {"nhap": {"0": "truoc", "1": "khong_ro", "2": "sau"}, "dich": {"0": "truoc", "1": "khong_ro", "2": "sau"},
                                     "thu_ba": {"0": "truoc", "1": "sau", "2": "sau"}}
for v in VAI_TRO:
    assert dong(f"{out_dir}/moi__{v}__fp16__cyclic__dapan_dam.jsonl") == 4 * n
    assert dong(f"{out_dir}/goc__{v}__fp16__cyclic__dapan_dam.jsonl") == 800
    assert doc(f"{out_dir}/moi__{v}__fp16__cyclic__dapan_dam__trang_thai.json")["complete"]
    assert len(doc(f"{out_dir}/moi__{v}__fp16__cyclic__dapan_dam__doi_chieu_generate.json")) == 20
    x = d["kiem_moi_truong"][v]
    assert x["n"] == 800 and x["n_missing"] == 0 and x["complete"]
    if LECH: assert x["n_pred_changed"] > 4, x                    # hơn 0,5% của 800 lượt
    else: assert x["max_abs_p"] < 1e-12 and x["n_pred_changed"] == 0, x      # phát lại bản ghi cũ: chỉ còn sai số làm tròn của exp
assert DEM["tai"] == list(VAI_TRO.values()) * (2 if kich_ban == "thu_roi_ca_bo" else 1), DEM["tai"]     # mỗi mô hình tải một lần mỗi phiên
assert DEM["giai_phong"] == len(DEM["tai"])
if kich_ban != "thu_roi_ca_bo":
    assert DEM["cham"] == 3 * (1 + 800 + 4 * n), DEM
bang = d["bang"]
assert set(bang) == {"du_lieu_theo_de", "moi_truong", "kiem_moi_truong", "suc_khoe_luot_cham", "khoi_xac_suat_theo_de",
                     "do_chinh_xac_theo_de", "phep_so_A", "phep_so_A_theo_tang", "phep_so_A_p_dap_an_dung", "phep_so_chung",
                     "phep_so_B", "thpt_theo_mon_va_dot"}, sorted(bang)
assert [r["số câu"] for r in bang["du_lieu_theo_de"]] == [113, 186, 211, 108, 228, 226] and len(bang["suc_khoe_luot_cham"]) == 9
assert all(r["đủ"] for r in bang["suc_khoe_luot_cham"]) and len(bang["do_chinh_xac_theo_de"]) == 3 * 7
for ten in bang:
    assert os.path.exists(f"{out_dir}/{ten}.csv"), ten

# ---- Tính lại độc lập, không dùng mã của src: đúng/sai theo câu, độ chính xác theo đề, phép so A (Δ và z) ----
nhom = doc(f"{base}/data/processed/sau_moc/nhom.json")["questions"]
dap_an = {}
for ten in ("eval_sau_moc.jsonl", "eval_doi_chung.jsonl"):
    for l in open(f"{base}/data/processed/sau_moc/{ten}", encoding="utf-8"):
        q = json.loads(l); dap_an[q["id"]] = ("ABCD".index(q["answer"]), q["subject"])
KY_THI = {"thpt": "THPT", "dgnl-dhqghcm": "ĐGNL ĐHQG-HCM", "dgnl-dhqghn": "ĐGNL ĐHQGHN (HSA)"}
TRANG_THAI = {"nhap": ("truoc", "khong_ro", "sau"), "dich": ("truoc", "khong_ro", "sau"), "thu_ba": ("truoc", "sau", "sau")}
TEN = {"nhap": "Qwen3.5-0.8B", "dich": "Qwen3.5-4B", "thu_ba": "Gemma 4 E2B"}
dung_lai = {}
for v in VAI_TRO:
    tong = {}
    for l in open(f"{out_dir}/moi__{v}__fp16__cyclic__dapan_dam.jsonl", encoding="utf-8"):
        r = json.loads(l)
        if r["mass"] < 0.5: tong.setdefault(r["id"], []); continue
        p = [0.0] * 4
        for vi_tri, goc in enumerate(r["perm"]): p[goc] = r["p_pos"][vi_tri]
        tong.setdefault(r["id"], []).append(p)
    dung = {}
    for i, ps in tong.items():
        if not ps: dung[i] = 0; continue
        tb = [sum(p[k] for p in ps) / len(ps) for k in range(4)]
        dung[i] = int(max(range(4), key=lambda k: tb[k]) == dap_an[i][0])
    dung_lai[v] = dung
    assert len(dung) == n
    # theo câu trong tệp tổng hợp
    assert {c["id"]: int(c[f"dung_{v}"]) for c in kq["theo_cau"]} == dung
    # độ chính xác theo đề
    for r in bang["do_chinh_xac_theo_de"]:
        if r["mô hình"] != TEN[v] or r["đợt"] == "cũ": continue
        ids = [i for i in dung if f"{KY_THI[nhom[i]['family']]} {nhom[i]['year']}" in r["đề"] and nhom[i]["period"] == r["đợt"]]
        assert len(ids) == r["số câu"] and sum(dung[i] for i in ids) == r["số câu đúng"], (v, r["đề"])
    # phép so A: Δ có trọng số Mantel–Haenszel và z của Cochran–Mantel–Haenszel, tính từ bảng đếm
    tang = {}
    for i, c in dung.items():
        st = TRANG_THAI[v][nhom[i]["period"]]
        if st == "khong_ro": continue
        o = tang.setdefault(f"{KY_THI[nhom[i]['family']]} | {dap_an[i][1]}", {"sau": [0, 0], "truoc": [0, 0]})
        o[st][0] += c; o[st][1] += 1
    tu = mau = h_tong = phuong_sai = 0.0; n_sau = n_truoc = 0
    for o in tang.values():
        (a, n1), (b, n0) = o["sau"], o["truoc"]
        if n1 < 2 or n0 < 2: continue
        N = n1 + n0; h = n1 * n0 / N; m1 = a + b
        tu += h * (a / n1 - b / n0); h_tong += h; n_sau += n1; n_truoc += n0
        mau += a - n1 * m1 / N; phuong_sai += n1 * n0 * m1 * (N - m1) / (N * N * (N - 1))
    r = kq["phep_so_A"][v]
    assert (r["n_a"], r["n_b"]) == (n_sau, n_truoc), (v, r["n_a"], r["n_b"], n_sau, n_truoc)
    z_lai = math.copysign(max(abs(mau) - 0.5, 0.0), mau) / math.sqrt(phuong_sai)          # có hiệu chỉnh liên tục
    assert abs(r["delta"] - tu / h_tong) < 1e-12 and abs(r["z"] - z_lai) < 1e-9, (v, r["delta"], tu / h_tong, r["z"], z_lai)
    assert abs(r["z_raw"] - mau / math.sqrt(phuong_sai)) < 1e-9 and r["continuity"] == 0.5
    assert abs(r["p"] - math.erfc(abs(z_lai) / math.sqrt(2))) < 1e-12 and abs(r["p_perm"] - r["p"]) < 0.02, (v, r["p"], r["p_perm"])
    assert r["p_used"] == max(r["p"], r["p_perm"]) and abs(r["p_adjusted"] - min(1.0, 3 * r["p_used"])) < 1e-15
assert (kq["phep_so_A"]["thu_ba"]["n_b"], kq["phep_so_A"]["thu_ba"]["n_a"]) == (324, 562)          # tham khảo THPT + minh họa HCM 2025 | mọi câu sau mốc
assert (kq["phep_so_A"]["dich"]["n_b"], kq["phep_so_A"]["dich"]["n_a"], kq["phep_so_A"]["dich"]["n_unknown"]) == (211, 226, 336)
assert kq["phep_so_A"]["thu_ba"]["n_strata"] == 15 and kq["phep_so_A"]["dich"]["n_strata"] == 10
for v in ("nhap", "dich"):                                # với Qwen3.5, phép so chung trùng phép so A
    assert abs(kq["phep_so_chung"][v]["delta"] - kq["phep_so_A"][v]["delta"]) < 1e-12
for cap in ("nhap__thu_ba", "dich__thu_ba"):               # phép so B: đề chính thức THPT 2025 (X) so với 2026 (Y)
    r = kq["phep_so_B"][cap]; a = cap.split("__")[0]
    assert (r["n_a"], r["n_b"], r["n_strata"]) == (228, 226, 10) and sum(x["n_a"] for x in r["dropped"]) == 108
    assert r["continuity"] == 0.5 and abs(r["p_perm"] - r["p"]) < 0.02 and r["n_perm"] == 100000, (cap, r["p"], r["p_perm"])
    X = [i for i in dung_lai[a] if nhom[i]["period"] == 1 and nhom[i]["family"] == "thpt"]
    Y = [i for i in dung_lai[a] if nhom[i]["period"] == 2]
    for khoa, v, tap in (("acc_a_x", a, X), ("acc_b_x", "thu_ba", X), ("acc_a_y", a, Y), ("acc_b_y", "thu_ba", Y)):
        assert abs(r[khoa] - sum(dung_lai[v][i] for i in tap) / len(tap)) < 1e-12, (cap, khoa)

A = {v: kq["phep_so_A"][v] for v in VAI_TRO}
if kich_ban == "cai":
    # Hiệu ứng cài sẵn: Qwen3.5-4B đúng 85% ở đợt 0 và 1, 50% ở đợt 2
    # p dùng để đọc là số lớn hơn trong hai p, mà p xáo nhãn không thể nhỏ hơn 2/(100 000 + 1)
    assert A["dich"]["label"] == "tụt sau mốc" and A["dich"]["delta"] < -0.2 and A["dich"]["p_adjusted"] < 1e-3, A["dich"]["p_adjusted"]
    assert A["dich"]["p"] < 1e-9 and A["dich"]["p_perm"] < 1e-4
    assert A["nhap"]["label"] == "không khác có ý nghĩa" and A["thu_ba"]["label"] == "không khác có ý nghĩa"
    b = kq["phep_so_B"]["dich__thu_ba"]
    assert b["delta"] > 0.2 and b["p_adjusted"] < 1e-3, b["p_adjusted"]   # lợi thế trên đề 2025 lớn hơn trên đề 2026
    assert kq["phep_so_B"]["nhap__thu_ba"]["p_adjusted"] > 0.05
    assert "tụt sau mốc" in ra
elif LECH:
    assert "MÔI TRƯỜNG LỆCH" in ra and "LƯU Ý: kiểm môi trường không đạt" in ra
    assert all(A[v]["label"] == "không khác có ý nghĩa" for v in VAI_TRO)
else:
    assert "MÔI TRƯỜNG KHÔNG LỆCH" in ra and "LƯU Ý: kiểm môi trường không đạt" not in ra
    assert all(A[v]["label"] == "không khác có ý nghĩa" for v in VAI_TRO), {v: (A[v]["delta"], A[v]["p"]) for v in VAI_TRO}
assert all(0.05 < A[v]["mde"] < 0.25 for v in VAI_TRO)
khong_lo_de(out_dir)

# Chạy lại cả notebook: không tải mô hình, không chấm thêm, kết quả như cũ
dem = dict(DEM, tai=list(DEM["tai"]))
ra2 = chay_het(hien=False)
assert DEM == dem, (DEM, dem)
assert ra2.count("không tải mô hình") == 3 and "XONG D2c" in ra2
d2 = doc(f"{out_dir}/d2c.json")
assert d2["ket_qua"] == kq and d2["tien_do"] == td and d2["bang"] == bang
print(f"\nĐẠT ({kich_ban}): {n} câu mới chấm đủ bằng ba mô hình ({DEM['cham']} lượt chấm giả), kiểm môi trường "
      + ("LỆCH như đã cài" if LECH else "lệch 0 trên 800 lượt mỗi mô hình")
      + "; đúng/sai theo câu, độ chính xác theo đề, Δ và z của phép so A, bốn độ chính xác của phép so B đã tính lại độc lập và trùng; "
      + ("hiệu ứng cài sẵn ở Qwen3.5-4B được bắt ở cả phép so A và B; " if kich_ban == "cai" else "")
      + "chạy lại không làm gì thêm.")
print("Phép so A (SỐ GIẢ):", {v: (round(A[v]["delta"], 4), round(A[v]["p_adjusted"], 4), round(A[v]["mde"], 4)) for v in VAI_TRO})
