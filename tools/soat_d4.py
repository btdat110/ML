# Soát độc lập kết quả D4 (notebook 07, 08, 09, 10) tải từ Drive. Tệp tải về là dữ liệu không tin cậy: chỉ đọc như JSON.
# Tính lại từ SỐ ĐO THÔ bằng mã viết riêng ở đây, không import gì của dự án:
#   A. ba tệp bản ghi chấm của Qwen3.5-4B (FP16, INT4, INT8): xác suất khử thiên lệch, độ chính xác, khoảng Wilson,
#      ECE, độ tự tin, tỉ lệ đổi dự đoán và TV so với FP16, bảng McNemar với giá trị p chính xác (số nguyên lớn);
#   B. phân tích bổ sung của notebook 08: phân loại câu đổi dự đoán, tỉ lệ đổi theo độ tự tin của FP16, hiệu ECE với
#      bootstrap ghép cặp (cùng bộ sinh số ngẫu nhiên của numpy và cùng thứ tự câu, ECE tự viết), hiệu của (độ chính
#      xác − độ tự tin);
#   C. bốn tệp số đo độ trễ và bộ nhớ của notebook 08: một lượt chấm, TTFT, ms/token, tỉ số so với FP16, độ trôi,
#      bộ nhớ, kích thước cache so với công thức 32 768·n_ctx + 51 904 512 byte;
#   D. ba tệp số đo speculative decoding của notebook 09: chọn gamma, ms/token từng lượt, tăng tốc ghép cặp, tỉ lệ
#      chấp nhận, số token mỗi vòng, chi phí mỗi vòng, phân bố số token được nhận, dãy token trùng giải mã thường;
#   E. bốn tệp số đo của notebook 10: số vị trí đổi token khi đổi cách chia lượt gọi, mức xê dịch, TV, cột ngoại lai.
# Mỗi phần so số tính lại với tệp tổng hợp (d4_cham.json, d4_bo_sung.json, d4_do.json, d4_specdec.json,
# d4_cach_chia.json); bảng trong các tệp đó làm tròn 10 chữ số nên so với dung sai 5e-10.
# Cách dùng: python -I tools/soat_d4.py <thư mục tải về có nb07, nb08, nb09, nb10, cham> <thư mục có bản ghi FP16
#            của lượt chấm chính> [tệp .json để ghi các số đã tính lại]
# Cần numpy (chỉ cho bộ sinh số ngẫu nhiên của bootstrap và phân vị của nó).
import json, math, sys
from fractions import Fraction
from statistics import NormalDist, median

import numpy as np

d4, dir04 = sys.argv[1:3]
tep_ra = sys.argv[3] if len(sys.argv) > 3 else None
ND = NormalDist()
LOI, RA = [], {}


def kiem(dk, ten):
    print(("  ĐẠT   " if dk else "  HỎNG  ") + ten)
    if not dk:
        LOI.append(ten)


def gan(a, b, sai=5e-10):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= sai * max(1.0, abs(b))


def doc_json(duong):
    return json.load(open(duong, encoding="utf-8"))


def tb_dlc(x):
    m = sum(x) / len(x)
    return m, (math.sqrt(sum((y - m) ** 2 for y in x) / (len(x) - 1)) if len(x) > 1 else None)


def phan_vi(x, q):
    """Phân vị nội suy tuyến tính (cùng quy ước mặc định của numpy.quantile), viết riêng."""
    s = sorted(x)
    vt = q * (len(s) - 1)
    lo, hi = math.floor(vt), math.ceil(vt)
    return s[lo] + (s[hi] - s[lo]) * (vt - lo)


def wilson(k, n, tin_cay=0.95):
    z = ND.inv_cdf(0.5 + tin_cay / 2); p = k / n; m = 1 + z * z / n
    tam, nua = (p + z * z / (2 * n)) / m, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / m
    return tam - nua, tam + nua


def p_hai_phia(n10, n01):
    """Giá trị p chính xác hai phía của McNemar: n10 ~ Bin(n10 + n01, 1/2). Tính bằng số nguyên."""
    m, k = n10 + n01, min(n10, n01)
    return float(min(Fraction(1), Fraction(2 * sum(math.comb(m, i) for i in range(k + 1)), 2 ** m)))


TEN = {"fp16": "FP16", "int4": "INT4 (NF4)", "int8": "INT8", "fp16_cuoi": "FP16 (cuối phiên)", "int8_tat": "INT8, tắt cột ngoại lai"}
CHE_DO = ["fp16", "int4", "int8"]

# ======================================================================================================
print("== A. Bản ghi chấm của Qwen3.5-4B ở FP16, INT4, INT8 (notebook 07)")
CHAM = doc_json(f"{d4}/nb07/d4_cham.json")
MIN_MASS, N_BINS = CHAM["thong_tin"]["min_mass"], CHAM["thong_tin"]["n_bins"]
REC = {"fp16": f"{dir04}/dich__fp16__cyclic__dapan_dam.jsonl", "int4": f"{d4}/cham/dich__int4__cyclic__dapan_dam.jsonl",
       "int8": f"{d4}/cham/dich__int8__cyclic__dapan_dam.jsonl"}
REC = {m: [json.loads(l) for l in open(p, encoding="utf-8")] for m, p in REC.items()}
ids = sorted({r["id"] for r in REC["fp16"]})
vi_tri = {i: n for n, i in enumerate(ids)}
N = len(ids)
nhan = [None] * N
mon = [None] * N
for r in REC["fp16"]:
    nhan[vi_tri[r["id"]]] = r["gold_orig"]; mon[vi_tri[r["id"]]] = r["subject"]
khoa0 = {(r["id"], tuple(r["perm"])) for r in REC["fp16"]}
for m in CHE_DO:
    khoa = {(r["id"], tuple(r["perm"])) for r in REC[m]}
    kiem(len(REC[m]) == len(khoa) == 4 * N and khoa == khoa0 and all(r["gold_orig"] == nhan[vi_tri[r["id"]]] for r in REC[m]),
         f"{TEN[m]}: {len(REC[m])} lượt, không trùng, cùng bộ (câu, hoán vị) với FP16, đáp án khớp")
kiem(N == CHAM["thong_tin"]["n_cau_so_sanh"] == 5713 and CHAM["thong_tin"]["du"] is True, f"{N} câu, lượt chấm đủ")


def bang_theo_cau(recs):
    """Xác suất khử thiên lệch = trung bình các lượt đạt ngưỡng khối, trong không gian phương án gốc."""
    gom = [[] for _ in range(N)]
    for r in recs:
        if r["mass"] < MIN_MASS:
            continue
        p = [0.0] * 4
        for vt, goc in enumerate(r["perm"]):
            p[goc] = r["p_pos"][vt]
        gom[vi_tri[r["id"]]].append(p)
    probs, pred, dung = [], [], []
    for n, ps in enumerate(gom):
        if not ps:
            probs.append([0.25] * 4); pred.append(-1); dung.append(0); continue
        tb = [sum(p[k] for p in ps) / len(ps) for k in range(4)]
        y = max(range(4), key=lambda k: tb[k])
        probs.append(tb); pred.append(y); dung.append(int(y == nhan[n]))
    return probs, pred, dung


def khoang(c, moc):
    """Chỉ số khoảng (moc[m], moc[m+1]] chứa c; khoảng đầu gồm cả mốc trái."""
    return sum(1 for e in moc[1:-1] if c > e)


MOC_ECE = [k / N_BINS for k in range(N_BINS + 1)]


def ece_mce(conf, dung):
    tong = [0.0] * N_BINS; dem = [0] * N_BINS
    for c, d in zip(conf, dung):
        b = khoang(c, MOC_ECE); tong[b] += d - c; dem[b] += 1
    return sum(abs(t) for t in tong) / len(conf), max(abs(t) / k for t, k in zip(tong, dem) if k)


T = {}
for m in CHE_DO:
    probs, pred, dung = bang_theo_cau(REC[m])
    T[m] = {"probs": probs, "pred": pred, "dung": dung, "conf": [max(p) for p in probs]}
RA["cham"] = {}
for m in CHE_DO:
    t, g = T[m], T["fp16"]
    k = sum(t["dung"]); lo, hi = wilson(k, N)
    ece, mce = ece_mce(t["conf"], t["dung"])
    tt = sum(t["conf"]) / N
    doi = sum(a != b for a, b in zip(t["pred"], g["pred"])) / N
    tv = sum(0.5 * sum(abs(x - y) for x, y in zip(p, q)) for p, q in zip(t["probs"], g["probs"])) / N
    khoi = sum(r["mass"] for r in REC[m]) / len(REC[m])
    thap = sum(r["mass"] < MIN_MASS for r in REC[m])
    h = next(r for r in CHAM["so_sanh"] if r["chế độ"] == TEN[m])
    khop = (h["số câu"], h["số câu đúng"], h["lượt bị loại"], h["câu không trả lời"]) == (N, k, thap, t["pred"].count(-1)) \
        and all(gan(h[c], v) for c, v in (("acc", k / N), ("KTC dưới", lo), ("KTC trên", hi), ("ECE", ece), ("MCE", mce), ("tự tin TB", tt),
                                           ("acc − tự tin", k / N - tt), ("đổi dự đoán so với FP16", doi), ("TV so với FP16", tv), ("khối TB", khoi)))
    kiem(khop, f"{TEN[m]}: {k}/{N} = {k / N:.4f} [{lo:.4f}; {hi:.4f}], ECE {ece:.4f}, MCE {mce:.4f}, tự tin TB {tt:.4f}, "
               f"đổi dự đoán {doi:.4f}, TV {tv:.4f}, {thap} lượt khối thấp")
    RA["cham"][m] = dict(k=k, acc=k / N, lo=lo, hi=hi, ece=ece, mce=mce, conf=tt, gap=k / N - tt, flip=doi, tv=tv, khoi=khoi,
                         thap=thap, khong_tra_loi=t["pred"].count(-1), giay_luot=h["giây/lượt"])
# khoảng tin cậy theo từng khoảng tự tin (bảng hieu_chuan_theo_khoang)
ok = True
for h in CHAM["hieu_chuan_theo_khoang"]:
    m = next(k for k, v in TEN.items() if v == h["chế độ"]); t = T[m]
    b = round(h["từ"] * N_BINS)
    chon = [n for n in range(N) if khoang(t["conf"][n], MOC_ECE) == b]
    if not chon:
        ok = ok and h["số câu"] == 0 and h["acc"] is None
    else:
        a, c = sum(t["dung"][n] for n in chon) / len(chon), sum(t["conf"][n] for n in chon) / len(chon)
        ok = ok and h["số câu"] == len(chon) and gan(h["acc"], a) and gan(h["tự tin TB"], c) and gan(h["acc − tự tin"], a - c)
kiem(ok and len(CHAM["hieu_chuan_theo_khoang"]) == 3 * N_BINS, "30 ô của bảng hiệu chuẩn theo khoảng tự tin trùng")

print("\n== A2. McNemar giữa ba chế độ")
ten_che_do = {v: k for k, v in TEN.items()}
RA["mcnemar"] = {}
for r in CHAM["mcnemar"]:
    ma, mb = ten_che_do[r["A"]], ten_che_do[r["B"]]
    a, b = T[ma]["dung"], T[mb]["dung"]
    n11 = sum(x and y for x, y in zip(a, b)); n10 = sum(x and not y for x, y in zip(a, b))
    n01 = sum(y and not x for x, y in zip(a, b)); n00 = N - n11 - n10 - n01
    p = p_hai_phia(n10, n01); hieu = (n10 - n01) / N
    se = math.sqrt((n10 + n01) - (n10 - n01) ** 2 / N) / N
    z = ND.inv_cdf(1 - 0.05 / 3 / 2)
    khop = (r["n11"], r["n10"], r["n01"], r["n00"]) == (n11, n10, n01, n00) and gan(r["hiệu A − B"], hieu) \
        and math.isclose(r["p chính xác"], p, rel_tol=1e-6) and math.isclose(r["p Bonferroni"], min(1.0, 3 * p), rel_tol=1e-6) \
        and gan(r["KTC dưới (Bonferroni)"], hieu - z * se) and gan(r["KTC trên (Bonferroni)"], hieu + z * se) \
        and r["có ý nghĩa"] == (min(1.0, 3 * p) < 0.05)
    kiem(khop, f"{r['A']} − {r['B']}: n10 = {n10}, n01 = {n01}, hiệu {hieu:+.4f} [{hieu - z * se:+.4f}; {hieu + z * se:+.4f}], "
               f"p = {p:.3e}, p Bonferroni = {min(1.0, 3 * p):.4f}")
    RA["mcnemar"][f"{ma}-{mb}"] = dict(n11=n11, n10=n10, n01=n01, n00=n00, hieu=hieu, lo=hieu - z * se, hi=hieu + z * se, se=se,
                                       p=p, p_bonf=min(1.0, 3 * p))

# ======================================================================================================
print("\n== B. Phân tích bổ sung của notebook 08")
BS = doc_json(f"{d4}/nb08/d4_bo_sung.json")
N_BOOT, MOC_TT, SEED = BS["thong_tin"]["n_boot"], BS["thong_tin"]["moc_tu_tin"], BS["thong_tin"]["seed"]
g = T["fp16"]
THU_TU = [vi_tri[i] for i in dict.fromkeys(r["id"] for r in REC["fp16"])]      # thứ tự chấm = fixed_order(seed 12)
RA["doi"] = {}
for m in ("int4", "int8"):
    t = T[m]
    doi = [a != b for a, b in zip(t["pred"], g["pred"])]
    rw = sum(d and x and not y for d, x, y in zip(doi, g["dung"], t["dung"]))
    wr = sum(d and y and not x for d, x, y in zip(doi, g["dung"], t["dung"]))
    ww = sum(d and not x and not y for d, x, y in zip(doi, g["dung"], t["dung"]))
    n_doi = sum(doi)
    thap = sum(d and c <= 0.5 for d, c in zip(doi, g["conf"])) / n_doi
    tv_doi = median([c for d, c in zip(doi, g["conf"]) if d]); tv_khong = median([c for d, c in zip(doi, g["conf"]) if not d])
    h = next(r for r in BS["doi_du_doan"] if r["chế độ"] == TEN[m])
    kiem((h["câu đổi dự đoán"], h["đúng → sai"], h["sai → đúng"], h["sai → sai khác"], h["hiệu số câu đúng"]) == (n_doi, rw, wr, ww, wr - rw)
         and rw + wr + ww == n_doi and gan(h["tỉ lệ đổi"], n_doi / N) and gan(h["tỉ lệ câu đổi có tự tin FP16 ≤ 0,5"], thap)
         and gan(h["trung vị tự tin FP16 ở câu đổi"], tv_doi) and gan(h["trung vị tự tin FP16 ở câu không đổi"], tv_khong)
         and (rw, wr) == (RA["mcnemar"][f"fp16-{m}"]["n10"], RA["mcnemar"][f"fp16-{m}"]["n01"]),
         f"{TEN[m]}: {n_doi} câu đổi dự đoán ({rw} đúng→sai, {wr} sai→đúng, {ww} sai→sai khác); {100 * thap:.1f}% có tự tin FP16 ≤ 0,5; "
         f"trung vị tự tin {tv_doi:.3f} (đổi) so với {tv_khong:.3f} (không đổi)")
    theo_tt = []
    for b in range(len(MOC_TT) - 1):
        chon = [n for n in range(N) if khoang(g["conf"][n], MOC_TT) == b]
        theo_tt.append((MOC_TT[b], MOC_TT[b + 1], len(chon), sum(doi[n] for n in chon)))
    hang = [r for r in BS["doi_theo_tu_tin"] if r["chế độ"] == TEN[m]]
    kiem(len(hang) == len(theo_tt) and all((r["tự tin FP16 trên"], r["đến"], r["số câu"], r["câu đổi"]) == x and gan(r["tỉ lệ đổi"], x[3] / x[2])
                                            for r, x in zip(hang, theo_tt)),
         f"{TEN[m]}: tỉ lệ đổi theo khoảng tự tin của FP16: " + ", ".join(f"({lo:g}; {hi:g}] {k}/{n}" for lo, hi, n, k in theo_tt))
    # hiệu ECE: bootstrap ghép cặp, cùng bộ chỉ số cho hai chế độ
    # Bootstrap rút chỉ số theo THỨ TỰ CÂU của notebook (thứ tự xáo cố định = thứ tự câu xuất hiện trong tệp bản ghi);
    # xếp câu theo thứ tự khác thì cùng một seed cho bộ mẫu khác, khoảng tin cậy lệch cỡ 0,0005.
    conf_r, dung_r = np.array(g["conf"])[THU_TU], np.array(g["dung"], dtype=float)[THU_TU]
    conf_n, dung_n = np.array(t["conf"])[THU_TU], np.array(t["dung"], dtype=float)[THU_TU]

    def ece_np(c, d):
        b = np.minimum(np.ceil(c * N_BINS).astype(int) - 1, N_BINS - 1).clip(min=0)      # (k/10, (k+1)/10]
        return sum(abs(float((d[b == j] - c[b == j]).sum())) for j in range(N_BINS)) / c.size

    e_r, e_n = ece_mce(g["conf"], g["dung"])[0], ece_mce(t["conf"], t["dung"])[0]
    kiem(gan(ece_np(conf_r, dung_r), e_r) and gan(ece_np(conf_n, dung_n), e_n), f"{TEN[m]}: hai cách viết ECE cho cùng một số")
    rng = np.random.default_rng(SEED)
    hieu = np.empty(N_BOOT)
    for i in range(N_BOOT):
        ix = rng.integers(0, N, N)
        hieu[i] = ece_np(conf_n[ix], dung_n[ix]) - ece_np(conf_r[ix], dung_r[ix])
    lo, hi = (float(v) for v in np.quantile(hieu, [0.025, 0.975]))
    x_r = [d - c for d, c in zip(g["dung"], g["conf"])]; x_n = [d - c for d, c in zip(t["dung"], t["conf"])]
    dd = [b - a for a, b in zip(x_r, x_n)]
    md, sd = tb_dlc(dd); se = sd / math.sqrt(N); z = ND.inv_cdf(0.975)
    h = next(r for r in BS["hieu_chuan_so_voi_fp16"] if r["chế độ"] == TEN[m])
    kiem(gan(h["ECE FP16"], e_r) and gan(h["ECE"], e_n) and gan(h["hiệu ECE"], e_n - e_r) and gan(h["hiệu ECE: KTC dưới"], lo, 5e-9)
         and gan(h["hiệu ECE: KTC trên"], hi, 5e-9) and gan(h["hiệu ECE: trung bình bootstrap"], float(hieu.mean()), 5e-9)
         and h["hiệu ECE khác 0"] == (lo > 0 or hi < 0) and gan(h["hiệu (acc − tự tin)"], md)
         and gan(h["hiệu (acc − tự tin): KTC dưới"], md - z * se) and gan(h["hiệu (acc − tự tin): KTC trên"], md + z * se),
         f"{TEN[m]}: hiệu ECE {e_n - e_r:+.4f} [{lo:+.4f}; {hi:+.4f}] (bootstrap {N_BOOT} lần, seed {SEED}); "
         f"hiệu (acc − tự tin) {md:+.4f} [{md - z * se:+.4f}; {md + z * se:+.4f}]")
    RA["doi"][m] = dict(n_doi=n_doi, rw=rw, wr=wr, ww=ww, thap=thap, tv_doi=tv_doi, tv_khong=tv_khong, theo_tt=theo_tt,
                        d_ece=e_n - e_r, d_ece_lo=lo, d_ece_hi=hi, d_gap=md, d_gap_lo=md - z * se, d_gap_hi=md + z * se)
ok, RA["theo_mon"] = True, {}
for h in BS["theo_mon"]:
    chon = [n for n in range(N) if mon[n] == h["môn"]]
    acc = {m: sum(T[m]["dung"][n] for n in chon) / len(chon) for m in CHE_DO}
    ok = ok and h["số câu"] == len(chon) and all(gan(h[f"acc {TEN[m]}"], acc[m]) for m in CHE_DO) \
        and gan(h["INT4 (NF4) − FP16"], acc["int4"] - acc["fp16"]) and gan(h["INT8 − FP16"], acc["int8"] - acc["fp16"])
    RA["theo_mon"][h["môn"]] = dict(n=len(chon), k={m: sum(T[m]["dung"][n] for n in chon) for m in CHE_DO})
kiem(ok and len(BS["theo_mon"]) == 8, "8 dòng độ chính xác theo môn trùng: " + ", ".join(
    f"{s} {v['k']['int4'] - v['k']['fp16']:+d}/{v['k']['int8'] - v['k']['fp16']:+d}" for s, v in RA["theo_mon"].items()))

# ======================================================================================================
print("\n== C. Độ trễ và bộ nhớ (notebook 08)")
DO = doc_json(f"{d4}/nb08/d4_do.json")
PH8 = DO["thong_tin"]["phien"]
KQ8 = {n: doc_json(f"{d4}/nb08/do__{PH8}__{n}.json") for n in ("fp16", "int4", "int8", "fp16_cuoi")}
kiem(all(k["phien"] == PH8 and k["gpu"] == "Tesla T4" and "loi" not in k and k["cau_hinh"] == DO["thong_tin"]["cau_hinh"] for k in KQ8.values()),
     f"bốn tệp số đo cùng phiên {PH8}, cùng cấu hình, Tesla T4")
GIB, MIB = 2 ** 30, 2 ** 20
TK, RA["do"] = {}, {}
for n, kq in KQ8.items():
    c = kq["cham"]; s = kq["sinh"]
    cham = [1000 * sum(gl) / len(gl) for gl in c["giay_theo_luot"]]
    ttft = [1000 * sum(p) / len(p) for p in s["prefill_s"]]
    buoc = [1000 * sum(sum(x) for x in luot) / sum(len(x) for x in luot) for luot in s["step_s"]]
    gop = [1000 * (sum(p) + sum(sum(x) for x in luot)) / sum(len(x) + 1 for x in luot) for p, luot in zip(s["prefill_s"], s["step_s"])]
    tv = kq["generate_thu_vien"]
    TK[n] = dict(cham=tb_dlc(cham), ttft=tb_dlc(ttft), buoc=tb_dlc(buoc), gop=tb_dlc(gop), n=len(cham),
                 thu_vien=1000 * sum(t["giay"] for t in tv) / sum(t["n_token"] for t in tv))
    kiem(all(len(x) == kq["cau_hinh"]["n_cau_cham"] for x in c["giay_theo_luot"]) and len(cham) == len(buoc) == kq["cau_hinh"]["n_lap"]
         and all(len(x) == kq["cau_hinh"]["max_new_tokens"] - 1 for luot in s["step_s"] for x in luot)
         and c["lech_logp_lon_nhat"] == 0.0 and c["so_cau_cung_du_doan"] == kq["cau_hinh"]["n_cau_cham"] and s["moi_luot_cung_token"] is True
         and all(t["trung_token"] for t in tv),
         f"{TEN[n]}: {len(cham)} lượt × {len(c['giay_theo_luot'][0])} câu chấm, {len(s['step_s'][0])} câu × {len(s['step_s'][0][0])} bước sinh; "
         f"log-xác suất trùng lượt chấm chính, mọi lượt cùng token, trùng generate")


def ti_so(a, b, na, nb):
    r = a[0] / b[0]
    return r, r * math.sqrt(a[1] ** 2 / (na * a[0] ** 2) + b[1] ** 2 / (nb * b[0] ** 2))


g8 = TK["fp16"]
for n, kq in KQ8.items():
    t = TK[n]; h = next(r for r in DO["toc_do"] if r["chế độ"] == TEN[n]); hb = next(r for r in DO["bo_nho"] if r["chế độ"] == TEN[n])
    rc, rs = ti_so(t["cham"], g8["cham"], t["n"], g8["n"]), ti_so(t["buoc"], g8["buoc"], t["n"], g8["n"])
    tok = sum(kq["cham"]["n_token_prompt"]) / len(kq["cham"]["n_token_prompt"])
    khop = h["số lượt đo"] == t["n"] and all(gan(h[c], v, 5e-9) for c, v in (
        ("một lượt chấm (ms)", t["cham"][0]), ("± (chấm)", t["cham"][1]), ("TTFT (ms)", t["ttft"][0]), ("± (TTFT)", t["ttft"][1]),
        ("ms/token", t["buoc"][0]), ("± (ms/token)", t["buoc"][1]), ("token/giây", 1000 / t["buoc"][0]),
        ("chấm: so với FP16", rc[0]), ("SE (chấm)", rc[1]), ("sinh: so với FP16", rs[0]), ("SE (sinh)", rs[1]),
        ("gộp cả TTFT (ms/token)", t["gop"][0]), ("generate thư viện (ms/token)", t["thu_vien"]), ("token/prompt chấm", tok)))
    kiem(khop, f"{TEN[n]}: chấm {t['cham'][0]:.1f} ± {t['cham'][1]:.1f} ms ({rc[0]:.3f} ± {rc[1]:.3f} lần FP16); TTFT {t['ttft'][0]:.1f} ± {t['ttft'][1]:.1f} ms; "
               f"{t['buoc'][0]:.1f} ± {t['buoc'][1]:.1f} ms/token ({rs[0]:.3f} ± {rs[1]:.3f} lần); generate thư viện {t['thu_vien']:.1f} ms/token")
    s = kq["sinh"]
    bn = dict(sau_tai=kq["bo_nho_sau_tai"], dau_chan=kq["dau_chan_mo_hinh"], dinh_cham=kq["dinh_bo_nho_cham"], dinh_sinh=kq["dinh_bo_nho_sinh"])
    khop = all(gan(hb[c], round(v, 3), 1e-12) for c, v in (
        ("sau khi tải (GiB)", bn["sau_tai"] / GIB), ("dấu chân mô hình (GiB)", bn["dau_chan"] / GIB),
        ("đỉnh khi chấm (GiB)", bn["dinh_cham"] / GIB), ("đỉnh khi sinh (GiB)", bn["dinh_sinh"] / GIB))) \
        and gan(hb["so với FP16"], bn["sau_tai"] / KQ8["fp16"]["bo_nho_sau_tai"]) \
        and gan(hb["cache đo được (MiB)"], round(s["cache_byte_cuoi"][0] / MIB, 2), 1e-12) and hb["ngữ cảnh cuối (token)"] == s["n_ctx_cuoi"][0]
    kiem(khop, f"{TEN[n]}: sau khi tải {bn['sau_tai'] / GIB:.3f} GiB ({bn['sau_tai'] / KQ8['fp16']['bo_nho_sau_tai']:.3f} lần FP16), dấu chân "
               f"{bn['dau_chan'] / GIB:.3f}, đỉnh khi chấm {bn['dinh_cham'] / GIB:.3f}, đỉnh khi sinh {bn['dinh_sinh'] / GIB:.3f} GiB")
    # cache: 8 điểm đo (sau khi đọc prompt và sau khi sinh, 4 câu), công thức 32 768·n + 51 904 512 byte
    diem = list(zip(s["n_token_prompt"], s["cache_byte_sau_prompt"])) + list(zip(s["n_ctx_cuoi"], s["cache_byte_cuoi"]))
    kiem(all(b == 32768 * nc + 51904512 for nc, b in diem) and len(diem) == 8 and s["kieu_du_lieu_cache"] == ["torch.float16", "torch.float32"],
         f"{TEN[n]}: cache = 32 768·n_ctx + 51 904 512 byte ở cả 8 điểm (n_ctx từ {min(d[0] for d in diem)} đến {max(d[0] for d in diem)}); "
         f"cột 'cache dự đoán' của tệp là số cũ ({hb['cache dự đoán (MiB)']} MiB, đúng là {hb['cache đo được (MiB)']} MiB)")
    RA["do"][n] = dict(cham=t["cham"], ttft=t["ttft"], buoc=t["buoc"], gop=t["gop"], thu_vien=t["thu_vien"], r_cham=rc, r_buoc=rs, token_prompt=tok,
                       giay_tai=kq["giay_tai"], so_tensor=kq["so_tensor_tham_so_theo_kieu"], n_token_sinh=s["n_token_prompt"], **bn)
troi = {"một lượt chấm": TK["fp16_cuoi"]["cham"][0] / g8["cham"][0] - 1, "ms/token": TK["fp16_cuoi"]["buoc"][0] / g8["buoc"][0] - 1,
        "TTFT": TK["fp16_cuoi"]["ttft"][0] / g8["ttft"][0] - 1}
kiem(all(gan(DO["do_troi"][k], v) for k, v in troi.items()), "độ trôi của máy (FP16 cuối so với đầu phiên): " + ", ".join(f"{k} {100 * v:+.1f}%" for k, v in troi.items()))
RA["troi"] = troi
ok = all(gan(h[c], v, 5e-9) for h in DO["bang_D4"] for n in [ten_che_do[h["chế độ"]]] for c, v in (
    ("acc", RA["cham"][n]["acc"]), ("ECE", RA["cham"][n]["ece"]), ("một lượt chấm (ms)", TK[n]["cham"][0]), ("ms/token", TK[n]["buoc"][0])))
kiem(ok, "bảng D4 gộp của notebook 08 ghép đúng độ chính xác, ECE (notebook 07) với độ trễ của phiên này")

# ======================================================================================================
print("\n== D. Speculative decoding (notebook 09)")
SD = doc_json(f"{d4}/nb09/d4_specdec.json")
PH9 = SD["phien"]
KQ9 = {m: doc_json(f"{d4}/nb09/do__{PH9}__{m}.json") for m in CHE_DO}
DEM = ("n_new", "rounds", "target_calls", "draft_calls", "n_drafted", "n_evaluated", "n_accepted")
GIO = ("time_draft", "time_target", "time_snapshot", "time_verify", "time_total")


def gop(runs):
    o = {k: sum(r[k] for r in runs) for k in DEM + GIO}
    o["ms_token"] = 1000 * o["time_total"] / o["n_new"]
    o["alpha"] = o["n_accepted"] / o["n_evaluated"] if o["n_evaluated"] else None
    o["token_vong"] = o["n_new"] / o["rounds"]
    o["ms_vong"] = 1000 * o["time_total"] / o["rounds"]
    o["ms_nhap"] = 1000 * o["time_draft"] / o["draft_calls"] if o["draft_calls"] else None
    o["ms_dich"] = 1000 * o["time_target"] / o["target_calls"]
    return o


def token_ly_thuyet(a, g):
    return (1 - a ** (g + 1)) / (1 - a)


kiem(all(k["phien"] == PH9 and k["gpu"] == "Tesla T4" and k["cau_hinh"] == SD["cau_hinh"] for k in KQ9.values())
     and SD["cau_hinh"]["nhiet_do"] == 0.0 and not set(SD["cau_hinh"]["id_val"]) & set(SD["cau_hinh"]["id_test"]),
     f"ba tệp số đo cùng phiên {PH9}, cùng cấu hình; nhiệt độ 0; tập validation ({len(SD['cau_hinh']['id_val'])} câu) và kiểm tra "
     f"({len(SD['cau_hinh']['id_test'])} câu) không có câu chung")
RA["spec"] = {}
for m in CHE_DO:
    kq = KQ9[m]; val = kq["validation"]; te = kq["test"]; g = te["gamma"]
    ms_val = {gg: gop([r for l in val["luot"] if l["gamma"] == gg for r in l["runs"]])["ms_token"] for gg in [0] + SD["cau_hinh"]["gamma_thu"]}
    chon = min((gg for gg in ms_val if gg >= 1), key=lambda gg: (ms_val[gg], gg))
    hang = [r for r in SD["chon_gamma"] if r["đích"] == TEN[m]]
    kiem(chon == g and all(gan(r["ms/token (validation)"], ms_val[r["gamma"]]) and (r["được chọn"] == "←") == (r["gamma"] == g) for r in hang)
         and len(hang) == len(ms_val) and val["chon"]["helps"] == (ms_val[0] / ms_val[g] > 1),
         f"{TEN[m]}: validation chọn gamma = {g} ({ms_val[g]:.1f} so với {ms_val[0]:.1f} ms/token của giải mã thường, tăng tốc {ms_val[0] / ms_val[g]:.3f}); "
         + ", ".join(f"γ={gg}: {ms_val[0] / v:.3f}" for gg, v in ms_val.items() if gg))
    theo_lap = {gg: [gop(l["runs"])["ms_token"] for l in sorted((l for l in te["luot"] if l["gamma"] == gg), key=lambda l: l["lap"])] for gg in (0, g)}
    ti = [b / s for b, s in zip(theo_lap[0], theo_lap[g])]
    tb, sd = tb_dlc(ti); tb_b, sd_b = tb_dlc(theo_lap[0]); tb_s, sd_s = tb_dlc(theo_lap[g])
    h = next(r for r in SD["tang_toc"] if r["đích"] == TEN[m])
    kiem(h["gamma"] == g and h["số lượt đo"] == len(ti) == SD["cau_hinh"]["n_lap"] and gan(h["tăng tốc (trung bình)"], tb) and gan(h["tăng tốc (độ lệch chuẩn)"], sd)
         and gan(h["thường: trung bình"], tb_b) and gan(h["thường: độ lệch chuẩn"], sd_b) and gan(h["speculative: trung bình"], tb_s)
         and gan(h["speculative: độ lệch chuẩn"], sd_s) and gan(h["tăng tốc nhỏ nhất"], min(ti)) and gan(h["tăng tốc lớn nhất"], max(ti))
         and [l["gamma"] for l in te["luot"]] == [x for lap in range(len(ti)) for x in ((0, g) if lap % 2 == 0 else (g, 0))],
         f"{TEN[m]}: γ = {g}; thường {tb_b:.1f} ± {sd_b:.1f}, speculative {tb_s:.1f} ± {sd_s:.1f} ms/token; tăng tốc ghép cặp {tb:.3f} ± {sd:.3f} "
         f"(từ {min(ti):.3f} đến {max(ti):.3f}); thứ tự đo đảo qua từng lượt")
    B = gop([r for l in te["luot"] if l["gamma"] == 0 for r in l["runs"]]); S = gop([r for l in te["luot"] if l["gamma"] == g for r in l["runs"]])
    c = S["ms_nhap"] / B["ms_token"]; cp = S["ms_vong"] / B["ms_token"]
    c_dich = (S["ms_vong"] - 1000 * S["time_draft"] / S["rounds"]) / B["ms_token"]
    lt = token_ly_thuyet(S["alpha"], g)
    h = next(r for r in SD["ly_thuyet"] if r["đích"] == TEN[m]); ht = next(r for r in SD["thanh_phan_thoi_gian"] if r["đích"] == TEN[m])
    kiem(all(gan(h[k], v) for k, v in (("tỉ lệ chấp nhận", S["alpha"]), ("token mỗi vòng: đo", S["token_vong"]), ("token mỗi vòng: lý thuyết", lt),
                                        ("c (nháp / một token thường)", c), ("chi phí mỗi vòng: đo", cp), ("chi phí mỗi vòng: lý thuyết", g * c + 1),
                                        ("chi phí vòng ngoài nháp: đo", c_dich), ("tăng tốc: đo", B["ms_token"] / S["ms_token"]),
                                        ("tăng tốc: lý thuyết", lt / (g * c + 1)), ("tăng tốc: lý thuyết, chi phí đo được", lt / (g * c + c_dich))))
         and all(gan(ht[k], v) for k, v in (("ms mỗi lượt nháp", S["ms_nhap"]), ("ms mỗi lượt đích", S["ms_dich"]), ("thường: ms mỗi lượt đích", B["ms_dich"]),
                                             ("phần mô hình nháp", S["time_draft"] / S["time_total"]), ("phần mô hình đích", S["time_target"] / S["time_total"]),
                                             ("trong đó sao chép trạng thái", S["time_snapshot"] / S["time_total"]))),
         f"{TEN[m]}: â = {S['alpha']:.4f} ({S['n_accepted']}/{S['n_evaluated']}); token mỗi vòng {S['token_vong']:.3f} (lý thuyết {lt:.3f}); c = {c:.3f}; "
         f"chi phí mỗi vòng {cp:.3f} (lý thuyết {g * c + 1:.3f}); tăng tốc gộp {B['ms_token'] / S['ms_token']:.3f} (lý thuyết {lt / (g * c + 1):.3f}); "
         f"nháp chiếm {100 * S['time_draft'] / S['time_total']:.1f}% thời gian")
    # phân bố số token nháp được nhận trong các vòng nháp đủ gamma token (lượt đo đầu)
    nhan_v = [a for v in te["vong"] for a, dr in zip(v["accepted"], v["drafted"]) if dr == g]
    xet = sum(a + (1 if a < g else 0) for a in nhan_v); a_v = sum(nhan_v) / xet
    hang = sorted((r for r in SD["phan_bo_token_nhan"] if r["đích"] == TEN[m]), key=lambda r: r["số token được nhận"])
    kiem(len(hang) == g + 1 and all(r["số vòng"] == nhan_v.count(k) and gan(r["tỉ lệ đo được"], nhan_v.count(k) / len(nhan_v))
                                    and gan(r["tỉ lệ nếu chấp nhận độc lập"], a_v ** k * (1 - a_v) if k < g else a_v ** g) for k, r in enumerate(hang)),
         f"{TEN[m]}: {len(nhan_v)} vòng nháp đủ {g} token; nhận hết {nhan_v.count(g)} vòng = {100 * nhan_v.count(g) / len(nhan_v):.1f}% "
         f"(chấp nhận độc lập: {100 * a_v ** g:.1f}%); nhận 0: {100 * nhan_v.count(0) / len(nhan_v):.1f}% (độc lập: {100 * (1 - a_v):.1f}%)")
    # tính đúng ở nhiệt độ 0: dãy token của speculative so với giải mã thường
    trung = [a == b for a, b in zip(te["token_thuong"], te["token_suy_doan"])]
    tien_to = []
    for a, b in zip(te["token_thuong"], te["token_suy_doan"]):
        k = 0
        while k < min(len(a), len(b)) and a[k] == b[k]:
            k += 1
        tien_to.append(k)
    h = next(r for r in SD["kiem_tra"] if r["đích"] == TEN[m])
    kiem(h["trùng giải mã thường (câu, lượt đầu)"] == f"{sum(trung)}/{len(trung)}" and te["tien_to_chung"] == tien_to and h["tiền tố chung nhỏ nhất (token)"] == min(tien_to)
         and te["moi_luot_cung_token"] is True and all(l == trung for l in te["trung_thuong_theo_luot"]) and not any(te["dung_som"])
         and all(len(a) == SD["cau_hinh"]["max_new_test"] for a in te["token_thuong"] + te["token_suy_doan"]) and all(t["trung_token"] for t in kq["generate_thu_vien"]),
         f"{TEN[m]}: speculative trùng giải mã thường ở {sum(trung)}/{len(trung)} câu; tiền tố chung {tien_to}; mọi lượt cùng dãy token; "
         f"không câu nào tự dừng trước {SD['cau_hinh']['max_new_test']} token; giải mã thường trùng generate của thư viện")
    # theo môn (mỗi môn 2 câu): gộp mọi lượt đo của các câu thuộc môn đó
    theo_mon = {}
    for ten_mon in dict.fromkeys(SD["cau_hinh"]["mon_test"]):
        chi_so = {i for i, x in enumerate(SD["cau_hinh"]["mon_test"]) if x == ten_mon}
        Bm = gop([r for l in te["luot"] if l["gamma"] == 0 for i, r in enumerate(l["runs"]) if i in chi_so])
        Sm = gop([r for l in te["luot"] if l["gamma"] == g for i, r in enumerate(l["runs"]) if i in chi_so])
        theo_mon[ten_mon] = (Sm["alpha"], Bm["ms_token"] / Sm["ms_token"])
    hang = [r for r in SD["theo_mon"] if r["đích"] == TEN[m]]
    kiem(len(hang) == len(theo_mon) == 3 and all(r["số câu"] == 2 and gan(r["tỉ lệ chấp nhận"], theo_mon[r["môn"]][0]) and gan(r["tăng tốc"], theo_mon[r["môn"]][1]) for r in hang),
         f"{TEN[m]}: theo môn (tỉ lệ chấp nhận, tăng tốc): " + ", ".join(f"{k} {a:.3f}, {t:.3f}" for k, (a, t) in theo_mon.items()))
    RA["spec"][m] = dict(theo_mon=theo_mon, gamma=g, ms_val=ms_val, tang_toc=(tb, sd), thuong=(tb_b, sd_b), spec=(tb_s, sd_s), ti=ti, alpha=S["alpha"], n_acc=S["n_accepted"],
                         n_eval=S["n_evaluated"], token_vong=S["token_vong"], token_lt=lt, c=c, chi_phi=cp, chi_phi_lt=g * c + 1, c_dich=c_dich,
                         tang_toc_gop=B["ms_token"] / S["ms_token"], tang_toc_lt=lt / (g * c + 1), phan_nhap=S["time_draft"] / S["time_total"],
                         ms_nhap=S["ms_nhap"], ms_dich=S["ms_dich"], ms_dich_thuong=B["ms_dich"], trung=sum(trung), tien_to=tien_to,
                         n_vong_du=len(nhan_v), nhan_het=nhan_v.count(g), n_token_prompt=te["n_token_prompt"],
                         bo_nho_chi_nhap=kq["bo_nho_chi_nhap"], bo_nho_ca_hai=kq["bo_nho_ca_hai"], dinh=kq["dinh_bo_nho"])
fp, i8, i4 = (RA["spec"][m] for m in ("fp16", "int8", "int4"))
kiem(i8["spec"][0] > fp["thuong"][0] and i8["spec"][0] > i4["thuong"][0],
     f"INT8 có speculative ({i8['spec'][0]:.1f} ms/token) vẫn chậm hơn giải mã thường của FP16 ({fp['thuong'][0]:.1f}) và INT4 ({i4['thuong'][0]:.1f})")

# ======================================================================================================
print("\n== E. Logit phụ thuộc cách chia lượt gọi (notebook 10)")
CC = doc_json(f"{d4}/nb10/d4_cach_chia.json")
PH10 = CC["phien"]
KQ10 = {n: doc_json(f"{d4}/nb10/do__{PH10}__{n}.json") for n in ("fp16", "int4", "int8", "int8_tat")}
kiem(CC["cau_hinh"]["id_test"] == SD["cau_hinh"]["id_test"] and set(CC["cau_hinh"]["phien_nb09"].values()) == {PH9} and CC["cau_hinh"]["kich_thuoc_nhom"] == 4,
     f"notebook 10 dùng đúng 6 câu kiểm tra và dãy token của notebook 09 (phiên {PH9}); cách B đọc từng nhóm 4 token")
RA["chia"] = {}
for n, kq in KQ10.items():
    cau = kq["cau"]
    flip = [f for c in cau for f in c["flip"]]
    tv = [x for c in cau for x in c["tv"]]
    dich = [abs(b - a) for c in cau for a, b in zip(c["margin_a"], c["margin_b"])]
    kc = [a for c in cau for a in c["margin_a"]]
    kc_doi = [a for c in cau for a, f in zip(c["margin_a"], c["flip"]) if f]
    dau = [next((i for i, f in enumerate(c["flip"]) if f), None) for c in cau]
    trung_a = sum(sum(c["forced_is_top1_a"]) for c in cau)
    nguon = kq["che_do_nguon"]
    # cách A phải tái lập dãy token của giải mã thường ở notebook 09 (cùng chế độ nguồn)
    dung_day = all(c["n_new"] == len(t) and c["n_prompt"] == p for c, t, p in zip(cau, KQ9[nguon]["test"]["token_thuong"], KQ9[nguon]["test"]["n_token_prompt"]))
    tom = CC["tom_tat"][n]; h = next(r for r in CC["kiem_tra"] if r["cấu hình"] == TEN[n])
    kiem((tom["n"], tom["flips"], tom["first_flip"]) == (len(flip), sum(flip), dau) and dung_day and h["cách A trùng dãy đã lưu (vị trí)"] == f"{trung_a}/{len(flip)}"
         and all(gan(tom[k], v) for k, v in (("tv_median", phan_vi(tv, 0.5)), ("tv_p90", phan_vi(tv, 0.9)), ("tv_max", max(tv)), ("shift_median", phan_vi(dich, 0.5)),
                                              ("shift_p90", phan_vi(dich, 0.9)), ("shift_max", max(dich)), ("margin_median", phan_vi(kc, 0.5)),
                                              ("margin_p10", phan_vi(kc, 0.1)), ("flip_margin_max", max(kc_doi) if kc_doi else None)))
         and all(sum(x != y for x, y in zip(c["top1_a"], c["top1_b"])) == sum(c["flip"]) for c in cau),
         f"{TEN[n]}: cách A trùng dãy đã lưu {trung_a}/{len(flip)} vị trí; cách B đổi token ở {sum(flip)}/{len(flip)} vị trí (theo câu: {[sum(c['flip']) for c in cau]}); "
         f"xê dịch trung vị {phan_vi(dich, 0.5):.3f}, phân vị 90 {phan_vi(dich, 0.9):.3f}, lớn nhất {max(dich):.3f}; TV phân vị 90 {phan_vi(tv, 0.9):.4f}; "
         f"khoảng cách hai token đầu: trung vị {phan_vi(kc, 0.5):.2f}" + (f"; khoảng cách lớn nhất ở vị trí đổi {max(kc_doi):.3f}" if kc_doi else ""))
    RA["chia"][n] = dict(n=len(flip), flips=sum(flip), theo_cau=[sum(c["flip"]) for c in cau], dau=dau, trung_a=trung_a, dich_tv=phan_vi(dich, 0.5),
                         dich_p90=phan_vi(dich, 0.9), dich_max=max(dich), tv_p90=phan_vi(tv, 0.9), tv_max=max(tv), kc_tv=phan_vi(kc, 0.5),
                         kc_doi_max=max(kc_doi) if kc_doi else None, so_lop_int8=kq["so_lop_int8"], nguong=kq["nguong_cot_ngoai_lai"])
kq = KQ10["int8"]
cot = {k: sum(c["cot_ngoai_lai"][k] for c in kq["cau"]) / len(kq["cau"]) for k in ("doc_prompt", "mot_token", "nhom")}
h = CC["cot_ngoai_lai"][0]
kiem(gan(h["lượt đọc cả prompt"], cot["doc_prompt"]) and gan(h["lượt đọc 1 token"], cot["mot_token"]) and gan(h["lượt đọc 4 token"], cot["nhom"]),
     f"INT8: tỉ lệ cột ngoại lai trung bình: lượt đọc prompt {100 * cot['doc_prompt']:.2f}%, lượt 1 token {100 * cot['mot_token']:.3f}%, lượt 4 token {100 * cot['nhom']:.3f}%")
RA["cot"] = cot
# các vị trí lệch của notebook 09, nhìn lại bằng hai cách chia
lech = []
for n in ("int4", "int8"):
    for i, c in enumerate(KQ10[n]["cau"]):
        l = c.get("lech_nb09")
        if l:
            lech.append((n, i + 1, l["vi_tri"], l["margin_a"], l["margin_b"]))
            kiem(l["vi_tri"] == RA["spec"][n]["tien_to"][i] and l["top1_a"] == l["token_thuong"] and l["margin_a"] >= 0,
                 f"{TEN[n]}, câu {i + 1}: vị trí lệch {l['vi_tri']} của notebook 09; logit(thường) − logit(speculative) = {l['margin_a']:+.4f} theo cách A, "
                 f"{l['margin_b']:+.4f} theo cách B" + (" (cách B chọn token của speculative)" if l["top1_b"] == l["token_suy_doan"] else ""))
kiem(len(lech) == len(CC["lech_nb09"]) == 7 and all(r["vị trí"] == x[2] and gan(r["A: logit(thường) − logit(speculative)"], x[3])
                                                   and gan(r["B: logit(thường) − logit(speculative)"], x[4]) for r, x in zip(CC["lech_nb09"], lech)),
     "7 vị trí lệch của notebook 09 (1 của INT4, 6 của INT8) trùng bảng lech_nb09")
RA["lech"] = lech

print(f"\n{'KHÔNG CÓ PHÉP KIỂM NÀO HỎNG' if not LOI else str(len(LOI)) + ' PHÉP KIỂM HỎNG: ' + '; '.join(LOI)}")
if tep_ra:
    json.dump(RA, open(tep_ra, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("đã ghi các số tính lại vào", tep_ra)
sys.exit(1 if LOI else 0)
