# Soát độc lập kết quả D5 (notebook 11) tải từ Drive. Tệp tải về là dữ liệu không tin cậy: chỉ đọc như JSON.
# Tính lại từ ba tệp bản ghi của lượt chấm chính và eval_main.jsonl bằng mã viết riêng ở đây, không import gì của
# dự án: xác suất khử thiên lệch, cách chia hiệu chuẩn/kiểm tra, ngưỡng conformal, tập dự đoán LAC, quy tắc từ
# chối (trả lời khi tập có từ 1 đến k phương án), mốc "chọn theo độ tự tin", các thước đo theo nhóm (môn, mức độ,
# dạng phương án, môn × mức độ), tương quan hạng, tám ô bất định nhất, đường đánh đổi theo alpha, hiệu chuẩn
# riêng từng môn và hai phép thử độ nhạy. So với mọi dòng LAC của các bảng trong d5.json (làm tròn 10 chữ số).
# APS có bước ngẫu nhiên hóa nên KHÔNG tính lại ở đây.
# Cách dùng: python -I tools/soat_nb11.py <d5.json> <eval_main.jsonl> <thư mục bản ghi lượt chấm chính>
#            [tệp .json để ghi các số đã tính lại]
# Cần numpy (mảng, và bộ sinh số ngẫu nhiên để có đúng các cách chia của notebook).
import json, math, random, re, sys

import numpy as np

d5, tep_cau, dir04 = sys.argv[1:4]
tep_ra = sys.argv[4] if len(sys.argv) > 4 else None
LOI, RA = [], {}


def kiem(dk, ten):
    print(("  ĐẠT   " if dk else "  HỎNG  ") + ten)
    if not dk:
        LOI.append(ten)


def gan(a, b, sai=5e-10):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= sai * max(1.0, abs(b))


J = json.load(open(d5, encoding="utf-8"))
B, TT = J["bang"], J["thong_tin"]
VAI = TT["mo_hinh"]
SEED, MIN_MASS, N_SPLITS, CAL, N_THU, N_TOI_THIEU = TT["seed"], TT["min_mass"], TT["n_splits"], TT["cal_fraction"], TT["n_thu"], TT["n_toi_thieu"]
ALPHA = TT["alpha_chinh"]

# ---- Câu hỏi, xếp theo id như notebook 06 và 11 ----
cau = sorted((json.loads(l) for l in open(tep_cau, encoding="utf-8")), key=lambda q: q["id"])
ids = [q["id"] for q in cau]
vi_tri = {i: n for n, i in enumerate(ids)}
N = len(cau)
y = np.array(["ABCD".index(q["answer"]) for q in cau])
mon = np.array([q["subject"] for q in cau])
muc = np.array([q["level"] or "(để trống)" for q in cau])
MOT_SO = re.compile(r"^\$?\s*\d\s*\$?\.?$")                       # bốn phương án đều là một chữ số
SO = re.compile(r"^\$?\s*[-+−]?\d+(?:[.,]\d+)?\s*\$?\.?$")        # bốn phương án đều là số nguyên hay số thập phân


def dang_phuong_an(opts):
    opts = [str(o).strip() for o in opts]
    if all(MOT_SO.match(o) for o in opts): return "một chữ số"
    if all(SO.match(o) for o in opts): return "số khác"
    return "không phải số"


dang = np.array([dang_phuong_an(q["options"]) for q in cau])
NHOM = {"môn": mon, "mức độ": muc, "mức độ, tách riêng Địa lí": np.where(mon == "Địa lí", "(Địa lí)", muc), "dạng phương án": dang,
        "môn × mức độ": np.array([f"{m} | {l}" for m, l in zip(mon, muc)])}
print(f"{N} câu; theo dạng phương án: " + ", ".join(f"{k} {int((dang == k).sum())}" for k in ("một chữ số", "số khác", "không phải số"))
      + "; theo mức độ: " + ", ".join(f"{k} {int((muc == k).sum())}" for k in ("CB", "PH", "(để trống)")))
kiem(N == TT["n_cau"] and list(NHOM) == TT["cach_chia_nhom"], "số câu và năm cách chia nhóm như d5.json")


def bang_theo_cau(recs, nguong):
    gom = [[] for _ in range(N)]
    for r in recs:
        if r["mass"] < nguong: continue
        p = [0.0] * 4
        for vt, goc in enumerate(r["perm"]): p[goc] = r["p_pos"][vt]
        gom[vi_tri[r["id"]]].append(p)
    P = np.array([np.mean(ps, axis=0) if ps else [0.25] * 4 for ps in gom])
    tra_loi = np.array([bool(ps) for ps in gom])
    return P, tra_loi & (P.argmax(1) == y), tra_loi


CHIA = []
for s in range(N_SPLITS):                                         # cách chia chỉ phụ thuộc (N, seed, số thứ tự lần chia)
    hv = np.random.default_rng([SEED, s]).permutation(N)
    CHIA.append((hv[: int(round(N * CAL))], hv[int(round(N * CAL)):]))


def nguong_conformal(diem, alpha):
    n = len(diem); k = math.ceil((n + 1) * (1 - alpha) - 1e-9)
    return math.inf if k > n else float(np.sort(diem)[k - 1])


def tb_dlc(x):
    v = [t for t in x if t is not None]
    if not v: return None, None
    m = sum(v) / len(v)
    return m, (math.sqrt(sum((t - m) ** 2 for t in v) / (len(v) - 1)) if len(v) > 1 else 0.0)


def thuoc_do(tl, d):
    """Thước đo của quy tắc từ chối trên một tập câu: tl = được trả lời, d = dự đoán đúng."""
    n, m = len(d), int(tl.sum())
    return {"tl": m / n, "acc_tl": float(d[tl].mean()) if m else None, "sai": int((tl & ~d).sum()) / n,
            "tranh": int((~tl & ~d).sum()) / int((~d).sum()) if (~d).any() else None,
            "mat": int((~tl & d).sum()) / int(d.sum()) if d.any() else None}


def moc_tu_tin(tu_tin, d, m):
    """Độ chính xác nếu trả lời m câu có độ tự tin cao nhất; các câu bằng nhau ở ranh giới tính theo kỳ vọng."""
    if m == 0: return None
    cat = np.sort(tu_tin)[::-1][m - 1]
    tren, hoa = tu_tin > cat, tu_tin == cat
    return float((d[tren].sum() + (m - int(tren.sum())) * d[hoa].mean()) / m)


def chay(P, dung, alpha, k_max=1, tang=None, nhom=None, chia=CHIA, nhan=y):
    """Quy tắc 'trả lời khi tập LAC có từ 1 đến k_max phương án', qua các lần chia. tang: nhãn tầng để hiệu chuẩn riêng."""
    S = 1.0 - P
    lan, theo_nhom = [], {ten: {} for ten in (nhom or {})}
    for cal, test in chia:
        if tang is None:
            q = nguong_conformal(S[cal, nhan[cal]], alpha)
            tap = S[test] <= q
        else:
            tap, q = np.zeros((len(test), 4), bool), None
            for g in set(tang[test].tolist()):
                trong = tang[cal] == g
                tap[tang[test] == g] = S[test][tang[test] == g] <= nguong_conformal(S[cal][trong, nhan[cal][trong]], alpha)
        kt = tap.sum(1); tl = (kt >= 1) & (kt <= k_max); d = dung[test]; phu = tap[np.arange(len(test)), nhan[test]]
        t = {"phu": float(phu.mean()), "kt": float(kt.mean()), "acc": float(d.mean()), "q": q, **thuoc_do(tl, d),
             "moc": moc_tu_tin(P[test].max(1), d, int(tl.sum())), "n_test": len(test)}
        lan.append(t)
        for ten, g_all in (nhom or {}).items():
            g_test = g_all[test]
            for g in sorted(set(g_test.tolist())):
                m = g_test == g
                theo_nhom[ten].setdefault(g, []).append({"n": int(m.sum()), "acc": float(d[m].mean()), "phu": float(phu[m].mean()), "kt": float(kt[m].mean()),
                                                         "mot": float((kt[m] == 1).mean()), "bon": float((kt[m] == 4).mean()), **thuoc_do(tl[m], d[m])})
    ra = {k: tb_dlc([t[k] for t in lan]) for k in ("phu", "kt", "acc", "tl", "acc_tl", "sai", "tranh", "mat", "moc")}
    ra["c"] = 1 - sum(t["q"] for t in lan) / len(lan) if tang is None and all(t["q"] is not None and not math.isinf(t["q"]) for t in lan) else None
    ra["n_test"] = lan[0]["n_test"]; ra["so_lan_co_tra_loi"] = sum(t["acc_tl"] is not None for t in lan)
    ra["nhom"] = {ten: {g: {**{k: tb_dlc([r[k] for r in rows]) for k in ("acc", "phu", "kt", "mot", "bon", "tl", "acc_tl", "sai")},
                            "n_test": sum(r["n"] for r in rows) / len(rows), "so_lan_co_tra_loi": sum(r["acc_tl"] is not None for r in rows)}
                        for g, rows in bang.items()} for ten, bang in theo_nhom.items()}
    return ra


def entropy(P):
    with np.errstate(divide="ignore", invalid="ignore"):
        return -np.where(P > 0, P * np.log2(P), 0.0).sum(1)


def hang_tb(x):
    """Hạng (bằng nhau lấy hạng trung bình), để tính tương quan Spearman."""
    x = list(x); thu_tu = sorted(range(len(x)), key=lambda i: x[i]); h = [0.0] * len(x); i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[thu_tu[j + 1]] == x[thu_tu[i]]: j += 1
        for k in range(i, j + 1): h[thu_tu[k]] = (i + j) / 2 + 1
        i = j + 1
    return h


def spearman(a, b):
    return float(np.corrcoef(hang_tb(a), hang_tb(b))[0, 1])


print("\n== A. Bản ghi, độ bất định theo nhóm (LAC), tương quan hạng, ô bất định nhất")
REC, T, KQ = {}, {}, {}
RA["nhom"], RA["tuong_quan"], RA["o"] = {}, {}, {}
for v, ten in VAI.items():
    REC[v] = [json.loads(l) for l in open(f"{dir04}/{v}__fp16__cyclic__dapan_dam.jsonl", encoding="utf-8")]
    khoa = {(r["id"], tuple(r["perm"])) for r in REC[v]}
    P, dung, tra_loi = bang_theo_cau(REC[v], MIN_MASS)
    T[v] = (P, dung, tra_loi)
    kiem(len(REC[v]) == len(khoa) == 4 * N and {k[0] for k in khoa} == set(ids) and all(r["gold_orig"] == y[vi_tri[r["id"]]] for r in REC[v]),
         f"{ten}: {len(REC[v])} lượt, đủ 4 lượt mỗi câu, đáp án khớp eval_main.jsonl; {int(dung.sum())} câu đúng, {int((~tra_loi).sum())} câu không trả lời")
    H = entropy(P)
    ok, n_dong = True, 0
    for alpha in TT["alphas"]:
        KQ[(v, alpha)] = chay(P, dung, alpha, nhom=NHOM)
        for r in B["bat_dinh_theo_nhom"]:
            if r["mô hình"] != ten or r["alpha"] != alpha or r["phương pháp"] != "lac": continue
            e = KQ[(v, alpha)]["nhom"][r["cách chia nhóm"]][r["nhóm"]]; chon = NHOM[r["cách chia nhóm"]] == r["nhóm"]; n_dong += 1
            ok = ok and r["số câu"] == int(chon.sum()) and gan(r["acc"], float(dung[chon].mean())) and gan(r["entropy TB (bit)"], float(H[chon].mean())) \
                and gan(r["số câu kiểm tra TB"], e["n_test"]) and gan(r["kích thước TB"], e["kt"][0]) and gan(r["kích thước std"], e["kt"][1]) \
                and gan(r["tập 1 phương án"], e["mot"][0]) and gan(r["tập 4 phương án"], e["bon"][0]) and gan(r["độ phủ TB"], e["phu"][0]) and gan(r["độ phủ std"], e["phu"][1])
    kiem(ok and n_dong == 80, f"{ten}: {n_dong} dòng LAC của bảng độ bất định theo nhóm trùng (hai mức alpha, năm cách chia nhóm)")
    chinh = KQ[(v, ALPHA)]["nhom"]
    cac_mon = sorted(chinh["môn"])
    kt = [chinh["môn"][g]["kt"][0] for g in cac_mon]
    tq = (spearman(kt, [float(dung[mon == g].mean()) for g in cac_mon]), spearman(kt, [float(H[mon == g].mean()) for g in cac_mon]),
          spearman(kt, [chinh["môn"][g]["phu"][0] for g in cac_mon]))
    h = next(r for r in B["tuong_quan_theo_mon"] if r["mô hình"] == ten)
    kiem(gan(h["Spearman(kích thước tập, acc)"], tq[0]) and gan(h["Spearman(kích thước tập, entropy)"], tq[1]) and gan(h["Spearman(kích thước tập, độ phủ)"], tq[2]),
         f"{ten}: Spearman giữa 8 môn: kích thước tập với độ chính xác {tq[0]:+.3f}, với entropy {tq[1]:+.3f}, với độ phủ {tq[2]:+.3f}")
    o = sorted(((g, e) for g, e in chinh["môn × mức độ"].items() if e["n_test"] >= N_TOI_THIEU), key=lambda x: -x[1]["kt"][0])[:8]
    hang = sorted((r for r in B["o_bat_dinh_nhat"] if r["mô hình"] == ten), key=lambda r: r["hạng"])
    kiem(len(hang) == 8 and all(r["môn | mức độ"] == g and gan(r["kích thước TB"], e["kt"][0]) and gan(r["tập 4 phương án"], e["bon"][0]) and gan(r["tập 1 phương án"], e["mot"][0])
                                and r["số câu"] == int((NHOM["môn × mức độ"] == g).sum()) and gan(r["acc"], float(dung[NHOM["môn × mức độ"] == g].mean())) for r, (g, e) in zip(hang, o)),
         f"{ten}: ba ô môn × mức độ bất định nhất: " + "; ".join(f"{g} (tập {e['kt'][0]:.2f}, {100 * e['bon'][0]:.1f}% tập đủ bốn)" for g, e in o[:3]))
    RA["nhom"][v] = {cach: {g: dict(n=int((NHOM[cach] == g).sum()), k=int(dung[NHOM[cach] == g].sum()), H=float(H[NHOM[cach] == g].mean()), kt=e["kt"][0], mot=e["mot"][0],
                                    bon=e["bon"][0], phu=e["phu"][0], n_test=e["n_test"]) for g, e in chinh[cach].items()} for cach in ("môn", "mức độ", "dạng phương án")}
    RA["tuong_quan"][v] = tq
    RA["o"][v] = [(g, int((NHOM["môn × mức độ"] == g).sum()), int(dung[NHOM["môn × mức độ"] == g].sum()), e["kt"][0], e["bon"][0]) for g, e in o]

print("\n== B. Quy tắc từ chối (LAC): hai mức alpha, k = 1 và k = 2; đường đánh đổi theo alpha")


def khop_dong(r, res, alpha, k):
    se = math.sqrt(alpha * (1 - alpha) / res["n_test"])
    return gan(r["ngưỡng c = 1 − q̂ (TB)"], res["c"]) and gan(r["tỉ lệ trả lời"], res["tl"][0]) and gan(r["tỉ lệ trả lời std"], res["tl"][1]) \
        and gan(r["acc trong câu trả lời"], res["acc_tl"][0]) and gan(r["acc trong câu trả lời std"], res["acc_tl"][1]) and gan(r["acc nếu chọn theo độ tự tin"], res["moc"][0]) \
        and gan(r["acc không từ chối"], res["acc"][0]) and gan(r["trả lời sai / tổng số câu"], res["sai"][0]) and gan(r["trả lời sai / tổng std"], res["sai"][1]) \
        and gan(r["lỗi tránh được"], res["tranh"][0]) and gan(r["câu đúng bị từ chối"], res["mat"][0]) and r["số lần chia có trả lời"] == res["so_lan_co_tra_loi"] \
        and (r["vượt alpha rõ"] == (res["sai"][0] > alpha + 2 * se) and gan(r["cận alpha / tỉ lệ trả lời"], alpha / res["tl"][0]) if k == 1
             else r["vượt alpha rõ"] is None and r["cận alpha / tỉ lệ trả lời"] is None)


RA["quy_tac"], RA["duong"] = {}, {}
for v, ten in VAI.items():
    P, dung, _ = T[v]
    for alpha in TT["alphas"]:
        for k in TT["kich_thuoc_toi_da"]:
            res = KQ[(v, alpha)] if k == 1 else chay(P, dung, alpha, k_max=k)
            r = next(x for x in B["quy_tac"] if x["mô hình"] == ten and x["alpha"] == alpha and x["phương pháp"] == "lac" and x["trả lời khi tập ≤"] == k)
            kiem(khop_dong(r, res, alpha, k),
                 f"{ten}, α = {alpha}, k = {k}: trả lời {res['tl'][0]:.4f} ± {res['tl'][1]:.4f}; độ chính xác trong câu trả lời {res['acc_tl'][0]:.4f} ± {res['acc_tl'][1]:.4f} "
                 f"(mốc theo độ tự tin {res['moc'][0]:.4f}; không từ chối {res['acc'][0]:.4f}); trả lời sai/tổng {res['sai'][0]:.4f}; "
                 f"lỗi tránh được {res['tranh'][0]:.4f}; câu đúng bị từ chối {res['mat'][0]:.4f}" + (f"; c = {res['c']:.4f}" if k == 1 else ""))
            RA["quy_tac"][f"{v}|{alpha}|{k}"] = {kk: res[kk] for kk in ("phu", "kt", "acc", "tl", "acc_tl", "sai", "tranh", "mat", "moc", "c", "n_test")}
    ok, dong = True, []
    for alpha in TT["alpha_luoi"]:
        res = KQ.get((v, alpha)) or chay(P, dung, alpha)
        r = next(x for x in B["duong_danh_doi"] if x["mô hình"] == ten and x["alpha"] == alpha)
        ok = ok and khop_dong(r, res, alpha, 1) and r["phương pháp"] == "lac" and r["trả lời khi tập ≤"] == 1
        dong.append((alpha, res["tl"][0], res["acc_tl"][0], res["sai"][0], res["moc"][0]))
    kiem(ok, f"{ten}: 7 dòng đường đánh đổi trùng; (α, trả lời, chính xác trong câu trả lời, sai/tổng): " + "; ".join(f"({a:g}, {t:.3f}, {c:.3f}, {s:.4f})" for a, t, c, s, _ in dong))
    RA["duong"][v] = dong
k1 = [x for x in B["duong_danh_doi"]] + [x for x in B["quy_tac"] if x["trả lời khi tập ≤"] == 1 and x["phương pháp"] == "lac"]
kiem(not any(x["vượt alpha rõ"] for x in k1) and all(x["trả lời sai / tổng số câu"] < x["alpha"] for x in k1),
     f"quy tắc tập một phương án (LAC): {len(k1)} dòng, không dòng nào có 'trả lời sai / tổng số câu' vượt alpha; "
     f"sát alpha nhất: {max(x['trả lời sai / tổng số câu'] / x['alpha'] for x in k1):.3f} lần alpha")
kem = [x["acc nếu chọn theo độ tự tin"] - x["acc trong câu trả lời"] for x in k1]
print(f"         mốc chọn theo độ tự tin so với quy tắc (cùng số câu trả lời): hơn nhiều nhất {max(kem):+.4f}, kém nhiều nhất {min(kem):+.4f}")
RA["moc_hon"] = (max(kem), min(kem))

print("\n== C. Quy tắc theo nhóm; ngưỡng chung so với ngưỡng riêng từng môn (α chính, LAC, tập một phương án)")
RA["theo_mon"], RA["ca_bo"], RA["theo_nhom"] = {}, {}, {}
dem = {"ngưỡng chung": [0, 0], "ngưỡng riêng từng môn": [0, 0]}
for v, ten in VAI.items():
    P, dung, _ = T[v]
    chung = KQ[(v, ALPHA)]
    ok, n_dong = True, 0
    for r in B["quy_tac_theo_nhom"]:
        if r["mô hình"] != ten: continue
        e = chung["nhom"][r["cách chia nhóm"]][r["nhóm"]]; n_dong += 1
        ok = ok and gan(r["số câu kiểm tra TB"], e["n_test"]) and gan(r["acc không từ chối"], e["acc"][0]) and gan(r["tỉ lệ trả lời"], e["tl"][0]) \
            and gan(r["tỉ lệ trả lời std"], e["tl"][1]) and gan(r["acc trong câu trả lời"], e["acc_tl"][0]) and gan(r["trả lời sai / số câu của nhóm"], e["sai"][0]) \
            and r["số lần chia có trả lời"] == e["so_lan_co_tra_loi"]
    kiem(ok and n_dong == 18, f"{ten}: {n_dong} dòng quy tắc theo nhóm (môn, mức độ, dạng phương án) trùng")
    RA["theo_nhom"][v] = {cach: {g: dict(tl=e["tl"][0], acc_tl=e["acc_tl"][0], sai=e["sai"][0], n_test=e["n_test"]) for g, e in chung["nhom"][cach].items()}
                          for cach in ("mức độ", "dạng phương án")}
    rieng = chay(P, dung, ALPHA, tang=mon, nhom={"môn": mon})
    RA["theo_mon"][v], RA["ca_bo"][v] = {}, {}
    for ten_cach, res in (("ngưỡng chung", chung), ("ngưỡng riêng từng môn", rieng)):
        r = next(x for x in B["hieu_chuan_ca_bo"] if x["mô hình"] == ten and x["hiệu chuẩn"] == ten_cach)
        ok = gan(r["độ phủ TB"], res["phu"][0]) and gan(r["kích thước TB"], res["kt"][0]) and gan(r["tỉ lệ trả lời"], res["tl"][0]) \
            and gan(r["acc trong câu trả lời"], res["acc_tl"][0]) and gan(r["trả lời sai / tổng số câu"], res["sai"][0])
        danh_dau = []
        for g, e in res["nhom"]["môn"].items():
            rr = next(x for x in B["hieu_chuan_theo_mon"] if x["mô hình"] == ten and x["hiệu chuẩn"] == ten_cach and x["môn"] == g)
            se = math.sqrt(ALPHA * (1 - ALPHA) / e["n_test"]); thieu, vuot = e["phu"][0] < 1 - ALPHA - 2 * se, e["sai"][0] > ALPHA + 2 * se
            ok = ok and gan(rr["số câu kiểm tra TB"], e["n_test"]) and gan(rr["độ phủ TB"], e["phu"][0]) and gan(rr["độ phủ std"], e["phu"][1]) and gan(rr["kích thước TB"], e["kt"][0]) \
                and gan(rr["tỉ lệ trả lời"], e["tl"][0]) and gan(rr["acc trong câu trả lời"], e["acc_tl"][0]) and gan(rr["trả lời sai / số câu của môn"], e["sai"][0]) \
                and rr["phủ thiếu rõ"] == thieu and rr["vượt alpha rõ"] == vuot
            dem[ten_cach][0] += thieu; dem[ten_cach][1] += vuot
            if thieu or vuot: danh_dau.append(g)
        sai_mon = {g: e["sai"][0] for g, e in res["nhom"]["môn"].items()}
        kiem(ok, f"{ten}, {ten_cach}: cả bộ phủ {res['phu'][0]:.4f}, trả lời {res['tl'][0]:.4f}, chính xác trong câu trả lời {res['acc_tl'][0]:.4f}, sai/tổng {res['sai'][0]:.4f}; "
                 f"môn có 'sai / số câu của môn' lớn nhất: {max(sai_mon, key=sai_mon.get)} {max(sai_mon.values()):.4f}; ô bị đánh dấu: {sorted(danh_dau) or 'không'}")
        RA["ca_bo"][v][ten_cach] = dict(phu=res["phu"][0], kt=res["kt"][0], tl=res["tl"][0], acc_tl=res["acc_tl"][0], sai=res["sai"][0])
        RA["theo_mon"][v][ten_cach] = {g: dict(n_test=e["n_test"], phu=e["phu"][0], kt=e["kt"][0], tl=e["tl"][0], acc_tl=e["acc_tl"][0], sai=e["sai"][0]) for g, e in res["nhom"]["môn"].items()}
kiem(len(B["hieu_chuan_theo_mon"]) == 48, f"số ô (mô hình, môn) bị đánh dấu trên 24 ô mỗi cách: ngưỡng chung: phủ thiếu rõ {dem['ngưỡng chung'][0]}, vượt alpha rõ {dem['ngưỡng chung'][1]}; "
     f"ngưỡng riêng: phủ thiếu rõ {dem['ngưỡng riêng từng môn'][0]}, vượt alpha rõ {dem['ngưỡng riêng từng môn'][1]}")
RA["danh_dau"] = dem
cal_mon = {g: [int((mon[cal] == g).sum()) for cal, _ in CHIA] for g in sorted(set(mon.tolist()))}
print("         số câu hiệu chuẩn theo môn (nhỏ nhất đến lớn nhất qua 5 lần chia): " + ", ".join(f"{g} {min(c)}–{max(c)}" for g, c in cal_mon.items()))
RA["cal_mon"] = cal_mon

print("\n== D. Độ nhạy")
thu_tu = sorted(ids); random.Random(SEED).shuffle(thu_tu)
giu = np.array([i not in set(thu_tu[:N_THU]) for i in ids])
RA["do_nhay"] = {}
for v, ten in VAI.items():
    P, dung, _ = T[v]
    n_giu = int(giu.sum())
    chia_giu = []
    for s in range(N_SPLITS):
        hv = np.random.default_rng([SEED, s]).permutation(n_giu)
        chia_giu.append((hv[: int(round(n_giu * CAL))], hv[int(round(n_giu * CAL)):]))
    P0, dung0, _ = bang_theo_cau(REC[v], 0.0)
    cac_cach = {"cách chính": KQ[(v, ALPHA)], f"bỏ {N_THU} câu thử": chay(P[giu], dung[giu], ALPHA, chia=chia_giu, nhan=y[giu]),
                "không lọc lượt khối thấp": chay(P0, dung0, ALPHA)}
    ok = True
    for ten_cach, res in cac_cach.items():
        r = next(x for x in B["do_nhay"] if x["mô hình"] == ten and x["cách tính"] == ten_cach)
        ok = ok and r["số câu kiểm tra"] == res["n_test"] and gan(r["tỉ lệ trả lời"], res["tl"][0]) and gan(r["acc trong câu trả lời"], res["acc_tl"][0]) \
            and gan(r["trả lời sai / tổng số câu"], res["sai"][0]) and gan(r["độ phủ TB"], res["phu"][0]) and gan(r["kích thước TB"], res["kt"][0])
        RA["do_nhay"].setdefault(v, {})[ten_cach] = dict(tl=res["tl"][0], acc_tl=res["acc_tl"][0], sai=res["sai"][0], phu=res["phu"][0], n_test=res["n_test"])
    kiem(ok, f"{ten}: ba cách tính trùng; tỉ lệ trả lời " + " / ".join(f"{res['tl'][0]:.4f}" for res in cac_cach.values())
         + "; sai/tổng " + " / ".join(f"{res['sai'][0]:.4f}" for res in cac_cach.values()) + " (cách chính / bỏ câu thử / không lọc)")

aps = [x for x in B["quy_tac"] if x["phương pháp"] == "aps" and x["trả lời khi tập ≤"] == 1 and x["alpha"] == ALPHA]
print("\n  APS (không tính lại, chỉ chép từ d5.json): tỉ lệ trả lời " + " / ".join(f"{x['tỉ lệ trả lời']:.4f}" for x in aps)
      + "; chính xác trong câu trả lời " + " / ".join(f"{x['acc trong câu trả lời']:.4f}" for x in aps))
print("  d5.json ghi: " + json.dumps(J["doi_chieu"], ensure_ascii=False))
print("\n" + ("KHÔNG LỖI: mọi con số tính lại trùng d5.json." if not LOI else f"CÓ {len(LOI)} CHỖ KHÔNG ĐẠT:\n  " + "\n  ".join(LOI)))
if tep_ra:
    json.dump(RA, open(tep_ra, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("đã ghi các số tính lại vào", tep_ra)
sys.exit(1 if LOI else 0)
