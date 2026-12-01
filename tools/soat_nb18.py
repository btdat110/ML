# Soát độc lập kết quả notebook 18 (A3: sai số đầu ra từng lớp và mức cả mô hình, trên câu hỏi thật).
# Tệp tải từ Drive là dữ liệu không tin cậy: chỉ đọc như JSON/CSV. Mọi con số tổng hợp được tính lại bằng mã viết
# riêng ở đây (chỉ dùng thư viện chuẩn, KHÔNG import gì của dự án) từ các tệp THEO TỪNG LỚP và THEO TỪNG CÂU:
#   A. config.json: bộ câu đúng là vị trí 101..(100+n) của thứ tự xáo cố định (seed 12) của eval_main.jsonl, đáp
#      án và môn chép đúng; mã băm của eval_main.jsonl.
#   B. ref_<vai trò>.json: lựa chọn và khối xác suất tính lại từ log-xác suất bốn chữ cái; nếu có bản ghi của lượt
#      chấm chính thì tính lại phép kiểm môi trường (độ lệch log-xác suất, số câu đổi lựa chọn).
#   C. output_error_<vai trò>.csv: tính lại bảng sai số đầu ra (trung vị, lớn nhất, cận B4) theo tháp; mọi dòng
#      phải có bound_ratio_max ≤ 1 (dung sai 1e-4 của float32); tỉ số so với sai số trọng số của notebook 02 nếu có.
#   D. e2e_<vai trò>_<cấu hình>.json: tính lại KL trung bình/trung vị/lớn nhất, tỉ lệ cùng token đầu, cùng chữ cái,
#      độ chính xác, khoảng Wilson, bảng 2×2 so với FP16 và giá trị p chính xác của McNemar (số nguyên lớn).
#   E. So mọi ô của ba bảng trong a3_cau_that.json với số tính lại.
# Cách dùng: python3 -I tools/soat_nb18.py <thư mục results/18_A3_dau_ra_cau_that> <eval_main.jsonl>
#            [thư mục bản ghi lượt chấm chính | -] [thư mục results/02_A3_luong_tu_hoa | -] [hậu tố, ví dụ _thu_20]
import csv, hashlib, json, math, os, random, sys
from fractions import Fraction
from statistics import NormalDist, median

d18, tep_cau = sys.argv[1:3]
dir04 = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None
dir02 = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None
HAU_TO = sys.argv[5] if len(sys.argv) > 5 else ""
LOI = []
VAI = {"nhap": "Qwen3.5-0.8B", "dich": "Qwen3.5-4B", "thu_ba": "Gemma 4 E2B"}
CAU_HINH = ["int8-sym-g64", "int8-asym-g64", "int4-sym-g64", "int4-asym-g64", "bnb-int8", "bnb-int4"]
SEED, N_SKIP = 12, 100


def kiem(dk, ten):
    print(("  ĐẠT   " if dk else "  HỎNG  ") + ten)
    if not dk:
        LOI.append(ten)


def gan(a, b, sai=1e-9):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= sai * max(1.0, abs(b))


def doc(ten):
    return json.load(open(os.path.join(d18, ten), encoding="utf-8"))


def co(ten):
    return os.path.exists(os.path.join(d18, ten))


def wilson(k, n, tin_cay=0.95):
    z = NormalDist().inv_cdf(0.5 + tin_cay / 2); p = k / n; m = 1 + z * z / n
    tam, nua = (p + z * z / (2 * n)) / m, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / m
    return tam - nua, tam + nua


def p_mcnemar(n10, n01):
    m, k = n10 + n01, min(n10, n01)
    return 1.0 if m == 0 else float(min(Fraction(1), Fraction(2 * sum(math.comb(m, i) for i in range(k + 1)), 2 ** m)))


def logsumexp(xs):
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


def argmax(xs):
    return max(range(len(xs)), key=lambda i: (xs[i], -i))          # hòa thì lấy chỉ số nhỏ nhất, như numpy


def thap(ten):
    low = ten.lower()
    if "language_model" in low or "text_model" in low: return "language"
    if "visual" in low or "vision" in low: return "vision"
    if "audio" in low: return "audio"
    return "other"


# ---------------------------------------------------------------- A. Bộ câu
print("== A. Bộ câu và cấu hình")
cfg = doc(f"config{HAU_TO}.json")
cau = [json.loads(l) for l in open(tep_cau, encoding="utf-8") if l.strip()]
kiem(hashlib.sha256(open(tep_cau, "rb").read()).hexdigest() == cfg["data_sha256"], "mã băm của eval_main.jsonl trùng config")
thu_tu = sorted(cau, key=lambda q: q["id"]); random.Random(SEED).shuffle(thu_tu)
n = cfg["n_e2e"]
chon = thu_tu[N_SKIP:N_SKIP + n]
IDS = [q["id"] for q in chon]
GOLD = [q["answer"] if isinstance(q["answer"], int) else "ABCD".index(q["answer"]) for q in chon]
kiem(cfg["ids"] == IDS, f"{n} câu đúng là vị trí {N_SKIP + 1}–{N_SKIP + n} của thứ tự xáo cố định (seed {SEED})")
kiem(cfg["gold"] == GOLD and cfg["subject"] == [q["subject"] for q in chon], "đáp án và môn trong config trùng eval_main.jsonl")
kiem(cfg["answer_prefix"] == "Đáp án: **" and cfg["perm"] == [0, 1, 2, 3] and cfg["n_skip"] == N_SKIP and cfg["seed"] == SEED,
     "cách hỏi đúng như đã chốt: tiền tố 'Đáp án: **', thứ tự phương án gốc, bỏ 100 câu thử, seed 12")
kiem(cfg["chay_thu"] == bool(HAU_TO), "cờ chạy thử khớp hậu tố tệp")
kiem(cfg["main_configs"] == CAU_HINH[:4] and cfg["bnb_modes"] == ["int8", "int4"], "bốn cấu hình chính và hai chế độ bitsandbytes")
print("   môi trường:", {k: v for k, v in cfg["moi_truong"].items()})
ROLES = cfg["roles"]

# ---------------------------------------------------------------- B. Chuẩn tham chiếu
print("\n== B. Chuẩn tham chiếu FP16 và kiểm môi trường")
REF, bang_tc = {}, []
for role in ROLES:
    if not co(f"ref_{role}{HAU_TO}.json"):
        kiem(False, f"{role}: thiếu ref_{role}{HAU_TO}.json"); continue
    r = doc(f"ref_{role}{HAU_TO}.json"); REF[role] = r
    ok = r["ids"] == IDS and len(r["logp_letters"]) == n and len(r["top1"]) == n
    pred = [argmax(x) for x in r["logp_letters"]]
    mass = [math.exp(logsumexp(x)) for x in r["logp_letters"]]
    ok = ok and pred == r["pred"] and all(gan(a, b) for a, b in zip(mass, r["mass"]))
    kiem(ok, f"{role}: {n} câu đúng bộ; lựa chọn và khối xác suất tính lại từ log-xác suất bốn chữ cái")
    dung = sum(p == g for p, g in zip(pred, GOLD))
    lo, hi = wilson(dung, n)
    dong = {"mo_hinh": VAI[role], "so_cau": n, "cau_dung_fp16": dung, "acc_fp16": dung / n, "wilson_duoi": lo, "wilson_tren": hi,
            "khoi_xs_nho_nhat": min(mass)}
    mt = r["so_voi_luot_cham_chinh"]
    tep = dir04 and os.path.join(dir04, f"{role}__fp16__cyclic__dapan_dam.jsonl")
    if tep and os.path.exists(tep):
        ghi = {}
        for l in open(tep, encoding="utf-8"):
            x = json.loads(l)
            if x["perm"] == [0, 1, 2, 3]: ghi[x["id"]] = x
        lech = max(max(abs(a - b) for a, b in zip(ghi[i]["logp_pos"], c)) for i, c in zip(IDS, r["logp_letters"]) if i in ghi)
        doi = sum(argmax(ghi[i]["logp_pos"]) != argmax(c) for i, c in zip(IDS, r["logp_letters"]) if i in ghi)
        n_so = sum(i in ghi for i in IDS)
        kiem(mt["co_ban_ghi"] and mt["n_cau_so"] == n_so and gan(mt["lech_logp_lon_nhat"], lech, 1e-12) and mt["n_doi_lua_chon"] == doi,
             f"{role}: kiểm môi trường tính lại trùng tệp: so {n_so} câu, lệch log-xác suất lớn nhất {lech:.3e}, {doi} câu đổi lựa chọn")
        kiem(all(ghi[i]["gold_orig"] == g for i, g in zip(IDS, GOLD) if i in ghi), f"{role}: đáp án trùng bản ghi lượt chấm chính")
    else:
        print(f"  (bỏ qua) {role}: không có bản ghi lượt chấm chính để tính lại phép kiểm môi trường; tệp ghi: {mt}")
    dong.update({"co_ban_ghi_luot_chinh": mt["co_ban_ghi"], "n_cau_so": mt.get("n_cau_so"),
                 "lech_logp_lon_nhat": mt.get("lech_logp_lon_nhat"), "n_doi_lua_chon": mt.get("n_doi_lua_chon")})
    bang_tc.append(dong)
    print(f"     {VAI[role]}: FP16 đúng {dung}/{n} = {dung / n:.4f} (chỉ thứ tự gốc), Wilson [{lo:.4f}; {hi:.4f}], khối nhỏ nhất {min(mass):.4f}")

# ---------------------------------------------------------------- C. Sai số đầu ra
print("\n== C. Sai số trên đầu ra của từng lớp và cận B4 (Mục 7)")
bang_dr = []
for role in ROLES:
    ten = f"output_error_{role}{HAU_TO}.csv"
    if not co(ten):
        kiem(False, f"{role}: thiếu {ten}"); continue
    rows = list(csv.DictReader(open(os.path.join(d18, ten), encoding="utf-8")))
    for r in rows:
        for k in ("out_rel_err", "bound_ratio_max", "bound_tightness", "x_peak_over_rms"):
            r[k] = float(r[k])
        r["thap"] = thap(r["layer"])
    lop = {r["layer"] for r in rows}
    kiem(len(rows) == 4 * len(lop) and {r["config"] for r in rows} == set(CAU_HINH[:4]),
         f"{role}: {len(lop)} lớp được gọi × 4 cấu hình = {len(rows)} dòng")
    kiem({int(r["n_prompts"]) for r in rows} == {cfg["n_probe"]}, f"{role}: đo trên {cfg['n_probe']} câu")
    vuot = [r for r in rows if r["bound_ratio_max"] > 1 + 1e-4]
    kiem(not vuot, f"{role}: cận B4 đúng ở mọi (lớp, cấu hình); bound_ratio_max lớn nhất {max(r['bound_ratio_max'] for r in rows):.6f}")
    kiem(all(0 < r["bound_tightness"] <= 1 + 1e-4 and r["out_rel_err"] >= 0 for r in rows), f"{role}: bound_tightness trong (0, 1], sai số không âm")
    w = {}
    tep_w = dir02 and os.path.join(dir02, f"weight_error_{role}.csv")
    if tep_w and os.path.exists(tep_w):
        for x in csv.DictReader(open(tep_w, encoding="utf-8")):
            w[(x["layer"], x["config"])] = float(x["rel_fro"])
    for c in CAU_HINH[:4]:
        g = [r for r in rows if r["config"] == c]
        for t, h in (("language", [r for r in g if r["thap"] == "language"]), ("moi_thap", g)):
            if not h: continue
            dong = {"mo_hinh": VAI[role], "cau_hinh": c, "thap": t, "so_lop": len(h), "so_cau": cfg["n_probe"],
                    "out_rel_err_trung_vi": median(r["out_rel_err"] for r in h), "out_rel_err_max": max(r["out_rel_err"] for r in h),
                    "bound_ratio_max": max(r["bound_ratio_max"] for r in h),
                    "so_lop_vuot_can": sum(r["bound_ratio_max"] > 1 + 1e-4 for r in h),
                    "bound_tightness_trung_vi": median(r["bound_tightness"] for r in h),
                    "x_peak_over_rms_trung_vi": median(r["x_peak_over_rms"] for r in h)}
            if w:
                m = [r["out_rel_err"] / w[(r["layer"], c)] for r in h if (r["layer"], c) in w]
                dong["so_lop_co_sai_so_trong_so"] = len(m)
                dong["ti_so_dau_ra_tren_trong_so"] = median(m) if m else None
            bang_dr.append(dong)
            if t == "language":
                print(f"     {VAI[role]:13s} {c:14s} {len(h):4d} lớp: sai số đầu ra trung vị {dong['out_rel_err_trung_vi']:.4%}, lớn nhất "
                      f"{dong['out_rel_err_max']:.4%}; cận chặt trung vị {dong['bound_tightness_trung_vi']:.4f}"
                      + (f"; đầu ra/trọng số {dong['ti_so_dau_ra_tren_trong_so']:.3f}" if dong.get("ti_so_dau_ra_tren_trong_so") else ""))

# ---------------------------------------------------------------- D. Cả mô hình
print("\n== D. Mức cả mô hình (Mục 8)")
bang_cm = []
for role in ROLES:
    if role not in REF: continue
    pred_fp, top_fp = REF[role]["pred"], REF[role]["top1"]
    for tag in CAU_HINH:
        ten = f"e2e_{role}_{tag}{HAU_TO}.json"
        if not co(ten):
            kiem(False, f"thiếu {ten}"); continue
        r = doc(ten)
        ok = r["ids"] == IDS and all(len(r[k]) == n for k in ("kl", "logp_letters", "top1", "pred"))
        pred = [argmax(x) for x in r["logp_letters"]]
        ok = ok and pred == r["pred"] and min(r["kl"]) > -1e-6 and all(math.isfinite(x) for x in r["kl"])
        ok = ok and r["kind"] == ("bitsandbytes" if tag.startswith("bnb") else "tu_cai_mo_phong")
        kiem(ok, f"{role} | {tag}: đủ {n} câu đúng bộ, lựa chọn tính lại từ log-xác suất, KL hữu hạn và không âm")
        dung = [p == g for p, g in zip(pred, GOLD)]; dung_fp = [p == g for p, g in zip(pred_fp, GOLD)]
        n10 = sum(a and not b for a, b in zip(dung_fp, dung)); n01 = sum(b and not a for a, b in zip(dung_fp, dung))
        lo, hi = wilson(sum(dung), n)
        bang_cm.append({"mo_hinh": VAI[role], "cau_hinh": tag, "loai": r["kind"], "bits_per_weight": r.get("bits_per_weight"), "so_cau": n,
                        "kl_trung_binh": math.fsum(r["kl"]) / n, "kl_trung_vi": median(r["kl"]), "kl_max": max(r["kl"]),
                        "cung_token_dau": sum(a == b for a, b in zip(r["top1"], top_fp)) / n,
                        "cung_chu_cai": sum(a == b for a, b in zip(pred, pred_fp)) / n,
                        "cau_dung": sum(dung), "acc": sum(dung) / n, "wilson_duoi": lo, "wilson_tren": hi,
                        "acc_fp16": sum(dung_fp) / n, "hieu_acc": sum(dung) / n - sum(dung_fp) / n,
                        "fp16_dung_ban_nay_sai": n10, "fp16_sai_ban_nay_dung": n01, "p_mcnemar": p_mcnemar(n10, n01),
                        "param_gb": r.get("param_gb"), "giay_cham": r.get("giay_cham")})
        d = bang_cm[-1]
        print(f"     {VAI[role]:13s} {tag:14s} KL TB {d['kl_trung_binh']:.3e} (max {d['kl_max']:.3e}); cùng chữ cái {d['cung_chu_cai']:.4f}; "
              f"đúng {d['cau_dung']}/{n} (FP16 {sum(dung_fp)}), n10={n10}, n01={n01}, p={d['p_mcnemar']:.4f}")

# ---------------------------------------------------------------- E. So với tệp tổng hợp
print("\n== E. So với a3_cau_that.json")
if co(f"a3_cau_that{HAU_TO}.json"):
    J = doc(f"a3_cau_that{HAU_TO}.json")

    def so_bang(ten, tinh):
        ghi = J["bang"][ten]
        lech, n_o = [], 0
        if len(ghi) != len(tinh):
            kiem(False, f"bảng {ten}: {len(ghi)} dòng trong tệp, tính lại {len(tinh)}"); return
        for a, b in zip(ghi, tinh):
            for k, v in b.items():
                n_o += 1
                x = a.get(k)
                if isinstance(v, bool) or isinstance(v, str) or v is None or isinstance(x, str):
                    if x != v: lech.append((k, x, v))
                elif not gan(float(x), float(v)):
                    lech.append((k, x, v))
        kiem(not lech, f"bảng {ten}: {len(tinh)} dòng, {n_o} ô trùng số tính lại" + (f"; LỆCH: {lech[:4]}" if lech else ""))

    so_bang("tham_chieu", bang_tc); so_bang("sai_so_dau_ra", bang_dr); so_bang("ca_mo_hinh", bang_cm)
    kiem(J["thong_tin"]["data_sha256"] == cfg["data_sha256"] and J["thong_tin"]["n_e2e"] == n, "phần thông tin của tệp tổng hợp trùng config")
    kiem(all(J["du"].values()) == (len(bang_cm) == 6 * len(ROLES) and len(REF) == len(ROLES)), "cờ 'đủ' của tệp tổng hợp đúng với số tệp có mặt")
else:
    kiem(False, f"thiếu a3_cau_that{HAU_TO}.json")

print(f"\n{'KHÔNG CÓ PHÉP KIỂM NÀO HỎNG' if not LOI else str(len(LOI)) + ' PHÉP KIỂM HỎNG: ' + '; '.join(LOI)}")
sys.exit(1 if LOI else 0)
