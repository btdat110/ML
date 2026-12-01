# Soát độc lập kết quả notebook 17 (D2c) tải từ Drive. Tệp tải về là dữ liệu không tin cậy: chỉ đọc như JSON.
# Mọi con số được tính lại từ bản ghi thô (.jsonl) bằng mã viết riêng ở đây, KHÔNG gọi mã của src;
# p của phép xáo nhãn được tính ĐÚNG (tích chập phân phối siêu bội), không lấy mẫu.
# Cách dùng: python -I tools/soat_nb17.py <thư mục tải về> <repo> <thư mục bản ghi lượt chấm chính> <notebook trong repo>
#   <thư mục tải về> chứa: 17_D2c_cau_sau_moc.ipynb (bản đã chạy), d2c.json, moi__<vai trò>__fp16__cyclic__dapan_dam.jsonl,
#   goc__<vai trò>__fp16__cyclic__dapan_dam.jsonl
import hashlib, json, math, random, sys
from collections import Counter
from statistics import NormalDist

d, repo, dir04, nb_repo = sys.argv[1:5]
LOI = []
def kiem(dk, ten):
    print(("  ĐẠT   " if dk else "  HỎNG  ") + ten)
    if not dk: LOI.append(ten)
def doc(p): return json.load(open(p, encoding="utf-8"))
def bam(p): return hashlib.sha256(open(p, "rb").read()).hexdigest()
def gan(a, b, sai=5e-11): return abs(a - b) <= sai          # bảng trong tệp tổng hợp làm tròn 10 chữ số

VAI = {"nhap": "Qwen3.5-0.8B", "dich": "Qwen3.5-4B", "thu_ba": "Gemma 4 E2B"}
TRANG_THAI = {"nhap": ("truoc", "khong_ro", "sau"), "dich": ("truoc", "khong_ro", "sau"), "thu_ba": ("truoc", "sau", "sau")}
KY_THI = {"thpt": "THPT", "dgnl-dhqghcm": "ĐGNL ĐHQG-HCM", "dgnl-dhqghn": "ĐGNL ĐHQGHN (HSA)"}
XOAY = [[0, 1, 2, 3], [1, 2, 3, 0], [2, 3, 0, 1], [3, 0, 1, 2]]
MIN_MASS, ALPHA, POWER, SEED = 0.5, 0.05, 0.8, 12
ND = NormalDist()
J = doc(f"{d}/d2c.json")
kq, bang, tt = J["ket_qua"], J["bang"], J["thong_tin"]

def thu_tu(ids, seed=SEED):                                   # thứ tự xáo cố định: xếp theo id rồi xáo bằng seed
    o = sorted(ids); random.Random(seed).shuffle(o); return o

print("== A. Notebook đã chạy (bản đang lưu trên Drive)")
a, b = doc(f"{d}/17_D2c_cau_sau_moc.ipynb"), doc(nb_repo)
ca, cb = a["cells"], b["cells"]
MOC = "**Kết quả sau khi chạy"                                 # đoạn này chỉ được điền ở bản trong repo, sau khi đã soát
def chu(c, cuoi): s = "".join(c["source"]); return s.split(MOC)[0] if cuoi else s
giong = [x["cell_type"] == y["cell_type"] and chu(x, n == len(cb) - 1) == chu(y, n == len(cb) - 1) for n, (x, y) in enumerate(zip(ca, cb))]
kiem(len(ca) == len(cb) and all(giong) and MOC in "".join(ca[-1]["source"]) and MOC in "".join(cb[-1]["source"]),
     f"mã và chữ trùng bản trong repo: {sum(giong)}/{len(cb)} ô (ô cuối: so phần đứng trước đoạn 'Kết quả sau khi chạy')")
ma = [c for c in ca if c["cell_type"] == "code"]
print("  execution_count các ô mã:", [c.get("execution_count") for c in ma])
kiem(all(c.get("outputs") or i == 0 for i, c in enumerate(ma)), "mọi ô mã (trừ ô cài đặt) có đầu ra")
kiem(not any(o.get("output_type") == "error" for c in ma for o in c.get("outputs", [])), "không ô nào báo lỗi")
van = ["".join("".join(o.get("text", [])) for o in c.get("outputs", []) if o.get("output_type") == "stream") for c in ma]
kiem(any("51 passed" in t for t in van), "ô test: 51 passed")
kiem("XONG D2c" in van[-1] and "CHƯA XONG" not in van[-1], "ô cuối in 'XONG D2c'")
kiem(any("N_CAU = None" in "".join(c["source"]) for c in ma) and tt["ca_bo"] and tt["n_cau_lan_chay_nay"] == 1072,
     "lượt chạy này là lượt đủ: N_CAU = None, 1 072 câu mới")
td = J["tien_do"]
kiem(td == {"du_cham_moi": True, "du_cham_lai": True, "moi_truong_khong_lech": True, "xong": True}, f"tiến độ trong d2c.json: {td}")

print("\n== B. Dữ liệu và tệp bản ghi")
sm = f"{repo}/data/processed/sau_moc"
kiem(bam(f"{repo}/data/processed/eval_main.jsonl") == tt["data_sha256"], "eval_main.jsonl trên máy trùng mã băm ghi trong d2c.json")
kiem(all(bam(f"{sm}/{t}") == h for t, h in tt["sau_moc_sha256"].items()) and len(tt["sau_moc_sha256"]) == 3,
     "ba tệp của tập câu mới trên máy trùng mã băm ghi trong d2c.json")
nhom = doc(f"{sm}/nhom.json")["questions"]
cau = {}
for t in ("eval_sau_moc.jsonl", "eval_doi_chung.jsonl"):
    for l in open(f"{sm}/{t}", encoding="utf-8"):
        q = json.loads(l); cau[q["id"]] = ("ABCD".index(q["answer"]), q["subject"])
kiem(len(cau) == 1072 and set(cau) == set(nhom), "1 072 câu mới, id trùng nhom.json")
THU_TU_MOI = thu_tu(cau)

def doc_ban_ghi(p):
    raw = open(p, "rb").read()
    return raw, [json.loads(l) for l in raw.decode("utf-8").splitlines()]

BG = {}
for v in VAI:
    raw, recs = doc_ban_ghi(f"{d}/moi__{v}__fp16__cyclic__dapan_dam.jsonl")
    BG[v] = recs
    theo_id = {}
    for r in recs: theo_id.setdefault(r["id"], []).append(r)
    ok_dang = len(recs) == 4288 and raw.endswith(b"\n") and list(theo_id) == THU_TU_MOI
    ok_xoay = all([r["perm"] for r in rs] == XOAY for rs in theo_id.values())
    ok_nhan = all(r["gold_orig"] == cau[r["id"]][0] and r["subject"] == cau[r["id"]][1] and r["perm"][r["gold_pos"]] == r["gold_orig"]
                  for r in recs)
    ok_so = all(all(math.isfinite(x) for x in r["logp_pos"]) and abs(sum(math.exp(x) for x in r["logp_pos"]) - r["mass"]) < 1e-12
                and max(abs(math.exp(x) / r["mass"] - y) for x, y in zip(r["logp_pos"], r["p_pos"])) < 1e-12
                and r["pred_orig"] == r["perm"][max(range(4), key=lambda k: r["logp_pos"][k])] and r["correct"] == (r["pred_orig"] == r["gold_orig"])
                for r in recs)
    kiem(ok_dang, f"{VAI[v]}: 4 288 dòng, kết thúc sạch, 1 072 câu đúng thứ tự xáo cố định (seed 12)")
    kiem(ok_xoay and ok_nhan, f"{VAI[v]}: mỗi câu đủ 4 lượt xoay vòng; đáp án và môn trùng tệp dữ liệu")
    kiem(ok_so, f"{VAI[v]}: khối xác suất = tổng exp(logp), p = exp(logp) / khối xác suất, lựa chọn của từng lượt = chữ cái có logp lớn nhất")
    kiem(tt["cach_cham"][v]["answer_prefix"] == "Đáp án: **" and tt["cach_cham"][v]["perm_scheme"] == "cyclic"
         and tt["cach_cham"][v]["mode"] == "fp16", f"{VAI[v]}: cách chấm ghi trong d2c.json là FP16, xoay vòng, tiền tố 'Đáp án: **'")

print("\n== C. Tính lại từ bản ghi thô")
def cham(recs):
    """Đúng/sai, có trả lời hay không, xác suất đặt lên đáp án đúng: trung bình các lượt có khối xác suất >= 0.5,
    sau khi đưa xác suất của từng vị trí về phương án gốc. p_pos trong bản ghi đã chuẩn hóa trên bốn chữ cái."""
    gom = {}
    for r in recs:
        ps = gom.setdefault(r["id"], [])
        if r["mass"] < MIN_MASS: continue
        p = [0.0] * 4
        for vi_tri, goc in enumerate(r["perm"]): p[goc] = r["p_pos"][vi_tri]
        ps.append(p)
    ra = {}
    for i, ps in gom.items():
        if not ps: ra[i] = (0, False, 0.0); continue
        tb = [sum(p[k] for p in ps) / len(ps) for k in range(4)]
        g = recs_gold[i]
        ra[i] = (int(max(range(4), key=lambda k: tb[k]) == g), True, tb[g])
    return ra

recs_gold = {i: c[0] for i, c in cau.items()}
KQ_CAU = {v: cham(BG[v]) for v in VAI}
tc = {c["id"]: c for c in kq["theo_cau"]}
for v in VAI:
    dung = {i: x[0] for i, x in KQ_CAU[v].items()}
    kiem(len(tc) == 1072 and {i: int(c[f"dung_{v}"]) for i, c in tc.items()} == dung
         and all(tc[i][f"tra_loi_{v}"] == KQ_CAU[v][i][1] for i in tc), f"{VAI[v]}: đúng/sai và có-trả-lời của 1 072 câu trùng d2c.json")
    lech = max(abs(tc[i][f"p_dap_an_dung_{v}"] - KQ_CAU[v][i][2]) for i in tc)
    kiem(lech < 1e-12, f"{VAI[v]}: xác suất đặt lên đáp án đúng trùng d2c.json (lệch lớn nhất {lech:.1e})")
kiem(all(c["dot"] == nhom[i]["period"] and c["de"] == nhom[i]["exam"] and c["mon"] == cau[i][1] for i, c in tc.items()),
     "đợt, đề, môn của từng câu trong d2c.json trùng nhom.json")

def wilson(k, n, tin_cay=0.95):
    z = ND.inv_cdf(0.5 + tin_cay / 2); p = k / n; m = 1 + z * z / n
    tam, nua = (p + z * z / (2 * n)) / m, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / m
    return tam - nua, tam + nua

# C1. Độ chính xác theo đề (và dòng đề cũ, tính lại từ bản ghi lượt chấm chính)
print("  -- độ chính xác theo đề")
CHINH = {}
ok = True
for v in VAI:
    for r in bang["do_chinh_xac_theo_de"]:
        if r["mô hình"] != VAI[v]: continue
        if r["đợt"] == "cũ":
            _, recs = doc_ban_ghi(f"{dir04}/{v}__fp16__cyclic__dapan_dam.jsonl")
            CHINH[v] = recs
            recs_gold.update({x["id"]: x["gold_orig"] for x in recs})
            c = cham(recs); k, n, kt = sum(x[0] for x in c.values()), len(c), sum(not x[1] for x in c.values())
        else:
            ids = [i for i in cau if f"{KY_THI[nhom[i]['family']]} {nhom[i]['year']}" in r["đề"] and nhom[i]["period"] == r["đợt"]]
            k, n, kt = sum(KQ_CAU[v][i][0] for i in ids), len(ids), sum(not KQ_CAU[v][i][1] for i in ids)
        lo, hi = wilson(k, n)
        dung_dong = (r["số câu"], r["số câu đúng"], r["không trả lời"]) == (n, k, kt) and gan(r["độ chính xác"], k / n) \
            and gan(r["CI thấp"], lo) and gan(r["CI cao"], hi)
        ok = ok and dung_dong
        print(f"     {VAI[v]:<13} {r['đề']:<38} {k:>4}/{n:<4} = {k / n:.4f}  [{lo:.4f}; {hi:.4f}]  không trả lời {kt}" + ("" if dung_dong else "   <-- KHÁC"))
kiem(ok and len(bang["do_chinh_xac_theo_de"]) == 21, "21 dòng độ chính xác theo đề (số đúng, số câu, khoảng Wilson, không trả lời) trùng")

# C2. Phép so có phân tầng, viết lại từ công thức
def phan_tang(gia_tri, nhom_a, tang, lien_tuc):
    """gia_tri, nhom_a (True = nhóm a), tang: ba dãy cùng độ dài. Trả về các đại lượng của phép so có phân tầng."""
    khoi = {}
    for x, g, s in zip(gia_tri, nhom_a, tang): khoi.setdefault(s, ([], []))[0 if g else 1].append(x)
    dung, bo = {}, {}
    for s, (xa, xb) in khoi.items(): (dung if len(xa) >= 2 and len(xb) >= 2 else bo)[s] = (xa, xb)
    def tb(x): return sum(x) / len(x)
    def ps(x): m = tb(x); return sum((y - m) ** 2 for y in x) / (len(x) - 1)
    H = {s: len(xa) * len(xb) / (len(xa) + len(xb)) for s, (xa, xb) in dung.items()}
    hs = sum(H.values())
    delta = sum(H[s] * (tb(xa) - tb(xb)) for s, (xa, xb) in dung.items()) / hs
    se = math.sqrt(sum((H[s] / hs) ** 2 * (ps(xa) / len(xa) + ps(xb) / len(xb)) for s, (xa, xb) in dung.items()))
    T = sum(sum(xa) - len(xa) * tb(xa + xb) for xa, xb in dung.values())
    V = sum(H[s] * ps(xa + xb) for s, (xa, xb) in dung.items())
    z_tho = T / math.sqrt(V); z = math.copysign(max(abs(T) - lien_tuc, 0.0), T) / math.sqrt(V)
    na, nb = sum(len(xa) for xa, _ in dung.values()), sum(len(xb) for _, xb in dung.values())
    q = ND.inv_cdf(0.975)
    return {"n_a": na, "n_b": nb, "mean_a": sum(sum(xa) for xa, _ in dung.values()) / na, "mean_b": sum(sum(xb) for _, xb in dung.values()) / nb,
            "delta": delta, "se": se, "ci_low": delta - q * se, "ci_high": delta + q * se, "z_raw": z_tho, "z": z,
            "p": math.erfc(abs(z) / math.sqrt(2)), "T": T, "V": V, "n_strata": len(dung), "n_bo": len(bo), "cau_bo": sum(len(xa) + len(xb) for xa, xb in bo.values()),
            "khoi": dung}

def tich_chap(p, q):
    r = [0.0] * (len(p) + len(q) - 1)
    for i, x in enumerate(p):
        if x:
            for j, y in enumerate(q): r[i + j] += x * y
    return r

def p_xao_dung(khoi):
    """p ĐÚNG của phép xáo nhãn trong từng tầng, hai phía = gấp đôi đuôi nhỏ hơn. Giá trị nguyên trong {-1, 0, 1}:
    tổng của nhóm a trong một tầng = (số +1 rơi vào a) − (số −1 rơi vào a), phân phối siêu bội nhiều chiều."""
    pmf, lech, quan_sat = [1.0], 0, 0
    for xa, xb in khoi.values():
        ca_hai = xa + xb; N, na = len(ca_hai), len(xa)
        duong, am = sum(x == 1 for x in ca_hai), sum(x == -1 for x in ca_hai); khong = N - duong - am
        assert all(x in (-1, 0, 1) for x in ca_hai)
        mau = math.comb(N, na); f = [0.0] * (duong + am + 1)                     # chỉ số = tổng + am
        for kd in range(min(duong, na) + 1):
            for ka in range(min(am, na - kd) + 1):
                if na - kd - ka <= khong:
                    f[kd - ka + am] += math.comb(duong, kd) * math.comb(am, ka) * math.comb(khong, na - kd - ka) / mau
        assert abs(sum(f) - 1) < 1e-9
        pmf = tich_chap(pmf, f); lech += am; quan_sat += sum(xa)
    k = quan_sat + lech
    tren, duoi = sum(pmf[k:]), sum(pmf[:k + 1])
    return min(1.0, 2 * min(tren, duoi)), min(tren, duoi)

def so_voi(r, lai, ten, lien_tuc, n_test):
    p_dung, duoi = p_xao_dung(lai["khoi"]) if lien_tuc else (None, None)
    ok = all(r[k] == lai[k] for k in ("n_a", "n_b", "n_strata")) and all(abs(r[k] - lai[k]) < 1e-12 for k in
             ("mean_a", "mean_b", "delta", "se", "ci_low", "ci_high", "z_raw", "z", "p")) and r["continuity"] == lien_tuc \
        and len(r["dropped"]) == lai["n_bo"] and sum(x["n_a"] + x["n_b"] for x in r["dropped"]) == lai["cau_bo"]
    dong = (f"     {ten:<28} n = {lai['n_b']} trước/Y, {lai['n_a']} sau/X | Δ = {lai['delta']:+.4f}  SE {lai['se']:.4f}  "
            f"CI [{lai['ci_low']:+.4f}; {lai['ci_high']:+.4f}]  z = {lai['z']:+.3f}  p = {lai['p']:.4f}")
    if lien_tuc:
        sai_mc = 2 * math.sqrt(duoi * (1 - duoi) / r["n_perm"])                 # sai số chuẩn của p Monte Carlo
        ok = ok and r["n_perm"] == 100000 and abs(r["p_perm"] - p_dung) <= 5 * sai_mc + 4 / r["n_perm"]
        p_dung_doc = max(r["p"], r["p_perm"])
        mde = (ND.inv_cdf(1 - ALPHA / n_test / 2) + ND.inv_cdf(POWER)) * lai["se"] if n_test else None
        if n_test:
            ok = ok and r["p_used"] == p_dung_doc and abs(r["p_adjusted"] - min(1.0, n_test * p_dung_doc)) < 1e-15 and abs(r["mde"] - mde) < 1e-12
        dong += f" | p xáo nhãn: Monte Carlo {r['p_perm']:.4f}, đúng {p_dung:.4f}" + (f" | MDE {mde:.4f}" if n_test else "")
    print(dong + ("" if ok else "   <-- KHÁC"))
    return ok, p_dung

print("  -- phép so A (Δ = sau − trước, tầng = kỳ thi | môn)")
ids = THU_TU_MOI
TANG = [f"{KY_THI[nhom[i]['family']]} | {cau[i][1]}" for i in ids]
P_DUNG, LAI_A = {}, {}
ok_a = ok_ap = True
for v in VAI:
    st = [TRANG_THAI[v][nhom[i]["period"]] for i in ids]
    giu = [n for n, s in enumerate(st) if s != "khong_ro"]
    lai = phan_tang([KQ_CAU[v][ids[n]][0] for n in giu], [st[n] == "sau" for n in giu], [TANG[n] for n in giu], 0.5)
    r = kq["phep_so_A"][v]; LAI_A[v] = lai
    o, P_DUNG[("A", v)] = so_voi(r, lai, VAI[v], 0.5, 3)
    nhan = "không khác có ý nghĩa" if min(1.0, 3 * r["p_used"]) >= ALPHA else ("tụt sau mốc" if lai["delta"] < 0 else "tăng sau mốc")
    ok_a = ok_a and o and r["n_unknown"] == len(ids) - len(giu) and r["label"] == nhan and r["significant"] == (nhan != "không khác có ý nghĩa")
    lai_p = phan_tang([KQ_CAU[v][ids[n]][2] for n in giu], [st[n] == "sau" for n in giu], [TANG[n] for n in giu], 0.0)
    ok_ap = so_voi(kq["phep_so_A_p_dap_an_dung"][v], lai_p, VAI[v] + " (p đáp án đúng)", 0.0, 0)[0] and ok_ap
kiem(ok_a, "phép so A: cỡ mẫu, Δ, SE, CI, z, p CMH, p Bonferroni, MDE, cách đọc trùng; p Monte Carlo khớp p đúng trong sai số lấy mẫu")
kiem(ok_ap, "phép so A trên xác suất đặt lên đáp án đúng trùng")
kiem((kq["phep_so_A"]["thu_ba"]["n_b"], kq["phep_so_A"]["thu_ba"]["n_a"]) == (324, 562)
     and (kq["phep_so_A"]["dich"]["n_b"], kq["phep_so_A"]["dich"]["n_a"], kq["phep_so_A"]["dich"]["n_unknown"]) == (211, 226, 336),
     "cỡ mẫu đúng như đã đăng ký: Gemma 324 trước / 562 sau; Qwen 211 trước / 226 sau, bỏ 336 câu 'không rõ'")

# CMH của statsmodels (thư viện ngoài) trên cùng bảng đếm, nếu có cài
try:
    import numpy as np
    from statsmodels.stats.contingency_tables import StratifiedTable
    ok = True
    for v in VAI:
        st = [TRANG_THAI[v][nhom[i]["period"]] for i in ids]
        dem = {}
        for n, i in enumerate(ids):
            if st[n] == "khong_ro": continue
            o = dem.setdefault(TANG[n], [[0, 0], [0, 0]])                       # hàng: sau / trước; cột: đúng / sai
            o[0 if st[n] == "sau" else 1][1 - KQ_CAU[v][i][0]] += 1
        bang_dem = [np.array(o) for o in dem.values() if sum(o[0]) >= 2 and sum(o[1]) >= 2]
        t = StratifiedTable(bang_dem).test_null_odds(correction=True)
        T, V = LAI_A[v]["T"], LAI_A[v]["V"]
        # statsmodels tính (|T| − 1/2)² / V kể cả khi |T| < 1/2; mã của nhóm đặt z = 0 trong trường hợp đó (không cho hiệu chỉnh đổi dấu)
        ok = ok and len(bang_dem) == LAI_A[v]["n_strata"] and abs(t.statistic - (abs(T) - 0.5) ** 2 / V) < 1e-9
        if abs(T) >= 0.5:
            ok = ok and abs(t.pvalue - kq["phep_so_A"][v]["p"]) < 1e-9 and abs(t.statistic - kq["phep_so_A"][v]["z"] ** 2) < 1e-9
        print(f"     {VAI[v]:<13} T = {T:+.3f}, V = {V:.3f} | statsmodels: χ² = {t.statistic:.4f}, p = {t.pvalue:.4f} | d2c.json: z² = {kq['phep_so_A'][v]['z'] ** 2:.4f}, p = {kq['phep_so_A'][v]['p']:.4f}")
    kiem(ok, "thống kê CMH có hiệu chỉnh liên tục trùng statsmodels.StratifiedTable.test_null_odds (p trùng ở mô hình có |T| >= 1/2)")
except ImportError:
    print("  (bỏ qua đối chiếu statsmodels: môi trường này không cài)")

print("  -- phép so chung (THPT: đề tham khảo 2025 so với đề chính thức 2026, tầng = môn)")
ok = True
for v in VAI:
    giu = [n for n, i in enumerate(ids) if nhom[i]["family"] == "thpt" and nhom[i]["period"] in (0, 2)]
    lai = phan_tang([KQ_CAU[v][ids[n]][0] for n in giu], [nhom[ids[n]]["period"] == 2 for n in giu], [cau[ids[n]][1] for n in giu], 0.5)
    o, P_DUNG[("chung", v)] = so_voi(kq["phep_so_chung"][v], lai, VAI[v], 0.5, 0)
    ok = ok and o and (lai["n_b"], lai["n_a"]) == (211, 226)
kiem(ok, "phép so chung trùng (211 câu trước, 226 câu sau ở cả ba mô hình)")

print("  -- phép so B (X = đề chính thức THPT 2025, Y = đề chính thức THPT 2026; giá trị = đúng của a − đúng của b)")
ok = True
for cap, r in kq["phep_so_B"].items():
    a_, b_ = cap.split("__")
    X = [n for n, i in enumerate(ids) if nhom[i]["period"] == 1]
    Y = [n for n, i in enumerate(ids) if nhom[i]["period"] == 2]
    giu = X + Y
    g = [KQ_CAU[a_][ids[n]][0] - KQ_CAU[b_][ids[n]][0] for n in giu]
    lai = phan_tang(g, [True] * len(X) + [False] * len(Y), [TANG[n] for n in giu], 0.5)
    o, P_DUNG[("B", cap)] = so_voi(r, lai, f"{VAI[a_]} − {VAI[b_]}", 0.5, 2)
    Xt = [ids[n] for n in X if nhom[ids[n]]["family"] == "thpt"]; Yt = [ids[n] for n in Y]
    acc = lambda vv, tap: sum(KQ_CAU[vv][i][0] for i in tap) / len(tap)
    ok = ok and o and (lai["n_a"], lai["n_b"], lai["cau_bo"]) == (228, 226, 108) and all(abs(r[k] - x) < 1e-12 for k, x in
         (("acc_a_x", acc(a_, Xt)), ("acc_b_x", acc(b_, Xt)), ("acc_a_y", acc(a_, Yt)), ("acc_b_y", acc(b_, Yt))))
kiem(ok, "phép so B trùng (228 câu X, 226 câu Y; 108 câu ĐGNL ĐHQG-HCM 2026 không có đề cùng kỳ ở Y nên bị bỏ)")

print("  -- bảng tóm tắt trong d2c.json so với kết quả đầy đủ")
ok = all(gan(row["Δ (phân tầng)"], kq["phep_so_A"][v]["delta"]) and gan(row["p Bonferroni"], kq["phep_so_A"][v]["p_adjusted"])
         and gan(row["hiệu nhỏ nhất phát hiện được"], kq["phep_so_A"][v]["mde"]) and row["cách đọc"] == kq["phep_so_A"][v]["label"]
         for v, row in zip(VAI, bang["phep_so_A"]))
ok = ok and all(gan(row["Δ_B (phân tầng)"], kq["phep_so_B"][c]["delta"]) and gan(row["p Bonferroni"], kq["phep_so_B"][c]["p_adjusted"])
                for c, row in zip(kq["phep_so_B"], bang["phep_so_B"]))
dem_mon = 0
for row in bang["thpt_theo_mon_va_dot"]:
    v = next(k for k, t in VAI.items() if t == row["mô hình"])
    for dot in (0, 1, 2):
        tap = [i for i in ids if nhom[i]["family"] == "thpt" and nhom[i]["period"] == dot and cau[i][1] == row["môn"]]
        ok = ok and row[f"số câu, đợt {dot}"] == len(tap) and gan(row[f"acc, đợt {dot}"], sum(KQ_CAU[v][i][0] for i in tap) / len(tap))
        dem_mon += 1
kiem(ok, f"bảng phép so A, phép so B và {dem_mon} ô THPT theo môn × đợt trùng số tính lại")

print("\n== D. Kiểm môi trường: 200 câu cũ chấm lại so với lượt chấm chính")
goc_ids = [json.loads(l)["id"] for l in open(f"{repo}/data/processed/eval_main.jsonl", encoding="utf-8")]
MAU = thu_tu(goc_ids)[:200]
for v in VAI:
    raw, lai = doc_ban_ghi(f"{d}/goc__{v}__fp16__cyclic__dapan_dam.jsonl")
    cu = {(r["id"], tuple(r["perm"])): r for r in CHINH[v]}
    ok_dang = len(lai) == 800 and raw.endswith(b"\n") and list(dict.fromkeys(r["id"] for r in lai)) == MAU
    cap = [(r, cu[(r["id"], tuple(r["perm"]))]) for r in lai]
    trung_bit = sum(x["logp_pos"] == y["logp_pos"] for x, y in cap)
    lech_p = max(abs(p - q) for x, y in cap for p, q in zip(x["p_pos"], y["p_pos"]))
    doi = sum(x["pred_orig"] != y["pred_orig"] for x, y in cap)
    r = J["kiem_moi_truong"][v]
    kiem(ok_dang, f"{VAI[v]}: 800 dòng, đúng 200 câu đầu của thứ tự xáo cố định trên eval_main.jsonl")
    kiem((r["n"], r["n_missing"], r["n_pred_changed"]) == (800, 0, doi) and abs(r["max_abs_p"] - lech_p) < 1e-15 and doi <= 0.005 * 800,
         f"{VAI[v]}: lượt đổi lựa chọn {doi}/800, lệch p lớn nhất {lech_p:.1e}, log-xác suất trùng từng bit ở {trung_bit}/800 lượt")

print("\n== E. Sức khỏe của lượt chấm câu mới")
for v in VAI:
    thap = [r for r in BG[v] if r["mass"] < MIN_MASS]
    kt = sum(not x[1] for x in KQ_CAU[v].values())
    tbm = sum(r["mass"] for r in BG[v]) / len(BG[v])
    print(f"  {VAI[v]:<13} khối xác suất TB {tbm:.4f}, nhỏ nhất {min(r['mass'] for r in BG[v]):.4f} | lượt dưới 0.5: {len(thap)} | câu không trả lời: {kt}"
          + (f" | các lượt thấp: {[(r['id'], r['perm'][0], round(r['mass'], 4)) for r in thap]}" if thap else ""))
    hang = next(r for r in bang["suc_khoe_luot_cham"] if r["mô hình"] == VAI[v] and r["lượt chấm"].startswith("câu mới"))
    kiem(hang["lượt khối XS < 0.5"] == len(thap) and hang["câu không còn lượt nào dùng được"] == kt and gan(hang["khối XS TB"], tbm),
         f"{VAI[v]}: dòng sức khỏe trong d2c.json trùng")
tg = J["thoi_gian_cham"]
tong = sum(s["seconds"] for ss in tg.values() for s in ss)
dau, cuoi = min(s["started_at"] for ss in tg.values() for s in ss), max(s["ended_at"] for ss in tg.values() for s in ss)
print(f"  thời gian chấm (không kể tải mô hình): {tong / 60:.1f} phút GPU, từ {dau} đến {cuoi} (UTC)")

print("\n" + ("KHÔNG LỖI: mọi con số tính lại trùng d2c.json." if not LOI else f"CÓ {len(LOI)} CHỖ KHÔNG ĐẠT:\n  " + "\n  ".join(LOI)))
sys.exit(1 if LOI else 0)
