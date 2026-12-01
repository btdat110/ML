# Soát độc lập kết quả notebook 06 (D3) tải từ Drive. Tệp tải về là dữ liệu không tin cậy: chỉ đọc như JSON.
# Tính lại từ ba tệp bản ghi của lượt chấm chính bằng mã viết riêng ở đây: xác suất khử thiên lệch, đúng/sai,
# khoảng Wilson, bảng McNemar và giá trị p chính xác (số nguyên lớn, không làm tròn), tập dự đoán LAC của từng
# lần chia, độ phủ theo môn, hai bảng độ nhạy. Chỉ mượn của src đúng một thứ: split_indices, để có cùng các
# cách chia hiệu chuẩn/kiểm tra. APS có bước ngẫu nhiên hóa nên KHÔNG tính lại ở đây.
# Cách dùng: python -I tools/soat_nb06.py <d3.json> <repo> <thư mục bản ghi lượt chấm chính>
import json, math, random, sys
from fractions import Fraction
from statistics import NormalDist

d3, repo, dir04 = sys.argv[1:4]
sys.path.insert(0, repo)
from src.eval.analysis import split_indices                    # chỉ để lấy đúng các cách chia (cần numpy)

LOI = []
def kiem(dk, ten):
    print(("  ĐẠT   " if dk else "  HỎNG  ") + ten)
    if not dk: LOI.append(ten)
def gan(a, b, sai=5e-11): return abs(a - b) <= sai             # bảng trong d3.json làm tròn 10 chữ số

J = json.load(open(d3, encoding="utf-8"))
B, TT = J["bang"], J["thong_tin"]
VAI = TT["mo_hinh"]                                             # vai trò -> tên trong bảng
MIN_MASS, SEED, N_THU = TT["min_mass"], TT["seed"], TT["n_thu"]
ND = NormalDist()

cau = sorted((json.loads(l) for l in open(f"{repo}/data/processed/eval_main.jsonl", encoding="utf-8")), key=lambda q: q["id"])
ids = [q["id"] for q in cau]
vi_tri = {i: n for n, i in enumerate(ids)}
nhan = ["ABCD".index(q["answer"]) for q in cau]
mon = [q["subject"] for q in cau]
muc = [q["level"] or "(để trống)" for q in cau]
N = len(cau)
print(f"{N} câu; ngưỡng khối xác suất {MIN_MASS}")

def bang_theo_cau(recs, nguong):
    """Xác suất khử thiên lệch (trung bình các lượt đạt ngưỡng, trong không gian phương án gốc), dự đoán, đúng/sai.
    Câu không còn lượt nào: phân phối đều, coi là không trả lời và tính sai."""
    gom = [[] for _ in range(N)]
    for r in recs:
        if r["mass"] < nguong: continue
        p = [0.0] * 4
        for vt, goc in enumerate(r["perm"]): p[goc] = r["p_pos"][vt]
        gom[vi_tri[r["id"]]].append(p)
    probs, pred, dung, tra_loi = [], [], [], []
    for n, ps in enumerate(gom):
        if not ps:
            probs.append([0.25] * 4); pred.append(-1); dung.append(0); tra_loi.append(False); continue
        tb = [sum(p[k] for p in ps) / len(ps) for k in range(4)]
        y = max(range(4), key=lambda k: tb[k])
        probs.append(tb); pred.append(y); dung.append(int(y == nhan[n])); tra_loi.append(True)
    return probs, pred, dung, tra_loi

def wilson(k, n, tin_cay=0.95):
    z = ND.inv_cdf(0.5 + tin_cay / 2); p = k / n; m = 1 + z * z / n
    tam, nua = (p + z * z / (2 * n)) / m, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / m
    return tam - nua, tam + nua

REC, T = {}, {}
print("\n== A. Bản ghi và độ chính xác")
for v, ten in VAI.items():
    recs = [json.loads(l) for l in open(f"{dir04}/{v}__fp16__cyclic__dapan_dam.jsonl", encoding="utf-8")]
    REC[v] = recs
    khoa = {(r["id"], tuple(r["perm"])) for r in recs}
    kiem(len(recs) == len(khoa) == 4 * N and {k[0] for k in khoa} == set(ids) and all(r["gold_orig"] == nhan[vi_tri[r["id"]]] for r in recs),
         f"{ten}: {len(recs)} lượt, không trùng, đủ 4 lượt mỗi câu, đáp án khớp eval_main.jsonl")
    T[v] = bang_theo_cau(recs, MIN_MASS)
    probs, pred, dung, tra_loi = T[v]
    k = sum(dung); lo, hi = wilson(k, N)
    hang = next(r for r in B["do_chinh_xac"] if r["mô hình"] == ten)
    goc = [r for r in recs if r["perm"] == [0, 1, 2, 3]]
    acc_goc = sum(r["correct"] for r in goc) / len(goc)
    acc_luot = sum(r["correct"] for r in recs) / len(recs)
    kiem((hang["số câu"], hang["số câu đúng"]) == (N, k) and gan(hang["acc khử thiên lệch"], k / N) and gan(hang["KTC dưới"], lo) and gan(hang["KTC trên"], hi)
         and gan(hang["acc thứ tự gốc"], acc_goc) and gan(hang["acc TB 4 hoán vị"], acc_luot),
         f"{ten}: {k}/{N} = {k / N:.4f} [{lo:.4f}; {hi:.4f}]; thứ tự gốc {acc_goc:.4f}, trung bình 4 hoán vị {acc_luot:.4f}")
    thap = sum(r["mass"] < MIN_MASS for r in recs)
    so_luot = [0] * N
    for r in recs:
        if r["mass"] >= MIN_MASS: so_luot[vi_tri[r["id"]]] += 1
    hk = next(r for r in B["khoi_thap"] if r["mô hình"] == ten)
    kiem((hk["lượt bị loại"], hk["câu không trả lời"], hk["câu bị bỏ bớt lượt"]) == (thap, tra_loi.count(False), sum(0 < x < 4 for x in so_luot)),
         f"{ten}: {thap} lượt khối thấp, {sum(0 < x < 4 for x in so_luot)} câu bị bỏ bớt lượt, {tra_loi.count(False)} câu không trả lời")

ok = True
for v, ten in VAI.items():
    dung = T[v][2]
    for r in B["do_chinh_xac_theo_mon"]:
        if r["mô hình"] != ten: continue
        chon = [n for n in range(N) if mon[n] == r["môn"]]
        k = sum(dung[n] for n in chon); lo, hi = wilson(k, len(chon))
        ok = ok and r["số câu"] == len(chon) and gan(r["acc"], k / len(chon)) and gan(r["KTC dưới"], lo) and gan(r["KTC trên"], hi)
    for r in B["do_chinh_xac_theo_muc_do"]:
        if r["mô hình"] != ten: continue
        chon = [n for n in range(N) if muc[n] == r["mức độ"] and (r["phạm vi"] == "cả bộ" or mon[n] != "Địa lí")]
        k = sum(dung[n] for n in chon); lo, hi = wilson(k, len(chon))
        ok = ok and r["số câu"] == len(chon) and gan(r["acc"], k / len(chon)) and gan(r["KTC dưới"], lo) and gan(r["KTC trên"], hi)
kiem(ok and len(B["do_chinh_xac_theo_mon"]) == 24 and len(B["do_chinh_xac_theo_muc_do"]) == 18, "24 ô theo môn và 18 ô theo mức độ (có và không có Địa lí) trùng")

print("\n== B. McNemar")
def p_hai_phia(n10, n01):
    """Giá trị p chính xác hai phía: n10 ~ Bin(n10 + n01, 1/2). Tính bằng số nguyên, không tràn số."""
    m, k = n10 + n01, min(n10, n01)
    return float(min(Fraction(1), Fraction(2 * sum(math.comb(m, i) for i in range(k + 1)), 2 ** m)))
ten_vai = {t: v for v, t in VAI.items()}
for r in B["mcnemar"]:
    a, b = T[ten_vai[r["A"]]][2], T[ten_vai[r["B"]]][2]
    n11 = sum(x and y for x, y in zip(a, b)); n10 = sum(x and not y for x, y in zip(a, b))
    n01 = sum(y and not x for x, y in zip(a, b)); n00 = N - n11 - n10 - n01
    p = p_hai_phia(n10, n01); hieu = (n10 - n01) / N
    se = math.sqrt((n10 + n01) - (n10 - n01) ** 2 / N) / N
    z = ND.inv_cdf(1 - 0.05 / 3 / 2)                          # khoảng tin cậy ở mức 1 − 0,05/3
    pa, pb = (n11 + n10) / N, (n11 + n01) / N
    se_dl = math.sqrt(pa * (1 - pa) / N + pb * (1 - pb) / N)
    khop = (r["n11"], r["n10"], r["n01"], r["n00"]) == (n11, n10, n01, n00) and gan(r["hiệu A − B"], hieu) \
        and math.isclose(r["p chính xác"], p, rel_tol=1e-8) and math.isclose(r["p Bonferroni"], min(1.0, 3 * p), rel_tol=1e-8) \
        and gan(r["KTC dưới (Bonferroni)"], hieu - z * se) and gan(r["KTC trên (Bonferroni)"], hieu + z * se) and gan(r["SE ghép cặp"], se)
    kiem(khop, f"{r['A']} − {r['B']}: n10 = {n10}, n01 = {n01}, hiệu {hieu:+.4f} [{hieu - z * se:+.4f}; {hieu + z * se:+.4f}], p = {p:.3e}, "
               f"SE ghép cặp {se:.4f}, SE nếu coi là độc lập {se_dl:.4f}")
    print(f"         SE độc lập trong d3.json: {r['SE nếu coi là độc lập']:.4f} (công thức gộp của kiểm định z; công thức không gộp cho {se_dl:.4f})")

print("\n== C. Conformal, hàm điểm LAC: tính lại từng lần chia")
chia = split_indices(N, TT["n_splits"], TT["cal_fraction"], SEED)
def tb_dlc(x):
    m = sum(x) / len(x); return m, math.sqrt(sum((y - m) ** 2 for y in x) / (len(x) - 1))
for v, ten in VAI.items():
    probs = T[v][0]
    for alpha in TT["alphas"]:
        lan, theo_mon = [], {}
        for s, (cal, test) in enumerate(chia):
            cal, test = [int(i) for i in cal], [int(i) for i in test]
            diem = sorted(1 - probs[i][nhan[i]] for i in cal)
            k = math.ceil((len(cal) + 1) * (1 - alpha))
            q = diem[k - 1] if k <= len(cal) else float("inf")
            tap = {i: [y for y in range(4) if 1 - probs[i][y] <= q] for i in test}
            phu = sum(nhan[i] in tap[i] for i in test) / len(test)
            cỡ = [len(tap[i]) for i in test]
            lan.append((q, phu, sum(cỡ) / len(cỡ), [cỡ.count(j) / len(cỡ) for j in range(5)]))
            for m in set(mon):
                chon = [i for i in test if mon[i] == m]
                theo_mon.setdefault(m, []).append((len(chon), sum(nhan[i] in tap[i] for i in chon) / len(chon), sum(len(tap[i]) for i in chon) / len(chon)))
        luu = J["conformal_tung_lan_chia"][f"{v}|{alpha}|lac"]["trials"]
        ok1 = all(abs(t["qhat"] - l[0]) < 1e-12 and abs(t["coverage"] - l[1]) < 1e-12 and abs(t["mean_size"] - l[2]) < 1e-12
                  and max(abs(x - y) for x, y in zip(t["size_dist"], l[3])) < 1e-12 and (t["n_cal"], t["n_test"]) == (len(chia[0][0]), len(chia[0][1]))
                  for t, l in zip(luu, lan))
        hang = next(r for r in B["conformal"] if r["mô hình"] == ten and r["alpha"] == alpha and r["phương pháp"] == "lac")
        (pm, ps), (cm, cs) = tb_dlc([l[1] for l in lan]), tb_dlc([l[2] for l in lan])
        n_cal, n_test = len(chia[0][0]), len(chia[0][1])
        k = math.ceil((n_cal + 1) * (1 - alpha)); a_, b_ = k, n_cal + 1 - k
        ky_vong = a_ / (a_ + b_); var_beta = a_ * b_ / ((a_ + b_) ** 2 * (a_ + b_ + 1))
        dlc_lt = math.sqrt(var_beta + (ky_vong * (1 - ky_vong) - var_beta) / n_test)
        ok2 = gan(hang["độ phủ TB"], pm) and gan(hang["độ phủ std"], ps) and gan(hang["kích thước TB"], cm) and gan(hang["kích thước std"], cs) \
            and gan(hang["độ phủ lý thuyết"], ky_vong) and gan(hang["độ lệch chuẩn lý thuyết"], dlc_lt) \
            and all(gan(hang[f"tập {j} phương án"], sum(l[3][j] for l in lan) / len(lan)) for j in range(5))
        ok3, thieu = True, []
        for r in B["conformal_theo_mon"]:
            if r["mô hình"] != ten or r["alpha"] != alpha or r["phương pháp"] != "lac": continue
            x = theo_mon[r["môn"]]; n_tb = sum(t[0] for t in x) / len(x); (m_, s_) = tb_dlc([t[1] for t in x])
            se = math.sqrt(alpha * (1 - alpha) / n_tb); co = m_ < 1 - alpha - 2 * se
            ok3 = ok3 and gan(r["số câu kiểm tra TB"], n_tb) and gan(r["độ phủ TB"], m_) and gan(r["độ phủ std"], s_) \
                and gan(r["kích thước TB"], sum(t[2] for t in x) / len(x)) and r["phủ thiếu rõ"] == co
            if co: thieu.append(r["môn"])
        kiem(ok1 and ok2 and ok3, f"{ten}, α = {alpha}: độ phủ {pm:.4f} ± {ps:.4f} (lý thuyết {ky_vong:.4f}, độ lệch chuẩn {dlc_lt:.4f}), "
                                  f"kích thước {cm:.3f} ± {cs:.3f}; phủ thiếu rõ: {sorted(thieu) or 'không môn nào'}")
print(f"  mỗi lần chia: {len(chia[0][0])} câu hiệu chuẩn, {len(chia[0][1])} câu kiểm tra; {len(chia)} lần chia")
aps_thieu = [(r["mô hình"], r["alpha"], r["môn"]) for r in B["conformal_theo_mon"] if r["phương pháp"] == "aps" and r["phủ thiếu rõ"]]
print(f"  APS (không tính lại): {len(aps_thieu)} ô bị đánh dấu phủ thiếu rõ trong d3.json: {aps_thieu}")

print("\n== D. Độ nhạy")
thu_tu = sorted(ids); random.Random(SEED).shuffle(thu_tu)
la_thu = set(thu_tu[:N_THU])
for v, ten in VAI.items():
    dung = T[v][2]
    con = [n for n in range(N) if ids[n] not in la_thu]; thu = [n for n in range(N) if ids[n] in la_thu]
    hang = next(r for r in B["do_nhay_cau_thu"] if r["mô hình"] == ten)
    kiem(hang["số câu còn lại"] == len(con) and gan(hang["acc bỏ 100 câu thử"], sum(dung[n] for n in con) / len(con))
         and gan(hang["acc riêng 100 câu thử"], sum(dung[n] for n in thu) / len(thu)),
         f"{ten}: bỏ {len(thu)} câu thử còn {sum(dung[n] for n in con) / len(con):.4f} (cả bộ {sum(dung) / N:.4f}); riêng câu thử {sum(dung[n] for n in thu) / len(thu):.2f}")
    goc = bang_theo_cau(REC[v], 0.0)[1]
    for r in B["do_nhay_nguong"]:
        if r["mô hình"] != ten: continue
        _, pred, dung2, tl = bang_theo_cau(REC[v], r["ngưỡng"])
        co = [n for n in range(N) if tl[n]]
        khop = (r["lượt bị loại"], r["câu không trả lời"]) == (sum(x["mass"] < r["ngưỡng"] for x in REC[v]), tl.count(False)) \
            and gan(r["acc (không trả lời = sai)"], sum(dung2) / N) and gan(r["acc (bỏ câu không trả lời)"], sum(dung2[n] for n in co) / len(co)) \
            and r["số câu đổi dự đoán so với không lọc"] == sum(x != y for x, y in zip(pred, goc))
        if not khop: kiem(False, f"{ten}: ngưỡng {r['ngưỡng']}")
kiem(len(B["do_nhay_nguong"]) == 12, "12 dòng độ nhạy theo ngưỡng khối xác suất đã tính lại (dòng lệch, nếu có, in ở trên)")

print("\n" + ("KHÔNG LỖI: mọi con số tính lại trùng d3.json." if not LOI else f"CÓ {len(LOI)} CHỖ KHÔNG ĐẠT:\n  " + "\n  ".join(LOI)))
sys.exit(1 if LOI else 0)
