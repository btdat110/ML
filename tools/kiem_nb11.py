# Tính lại ĐỘC LẬP các con số chính của notebook 11 (không import gì của dự án), rồi so với CSV của notebook.
# Tệp chấm tải về là dữ liệu không tin cậy: chỉ đọc JSON. Chạy: python -I kiem_nb11.py <thư mục kết quả> nhap dich thu_ba
import csv, json, math, sys
from collections import defaultdict
import numpy as np

out_dir = sys.argv[1]
TEN = {"nhap": "Qwen3.5-0.8B", "dich": "Qwen3.5-4B", "thu_ba": "Gemma 4 E2B"}
SEED, N_SPLITS = 12, 5


def doc(path):
    lan = defaultdict(list); gold = {}; mon = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line: continue
        r = json.loads(line)
        if r["mass"] >= 0.5:                              # quy tắc lượt khối xác suất thấp
            p = [0.0] * 4
            for pos, orig in enumerate(r["perm"]): p[orig] = r["p_pos"][pos]
            lan[r["id"]].append(p)
        else:
            lan[r["id"]]                                  # vẫn ghi nhận câu
        gold[r["id"]] = r["gold_orig"]; mon[r["id"]] = r["subject"]
    ids = sorted(gold)
    P = np.array([np.mean(lan[i], axis=0) if lan[i] else [0.25] * 4 for i in ids])
    tra_loi = np.array([bool(lan[i]) for i in ids])
    y = np.array([gold[i] for i in ids])
    dung = tra_loi & (P.argmax(1) == y)
    return P, y, dung, np.array([mon[i] for i in ids])


def nguong(diem, alpha):
    n = len(diem); k = math.ceil((n + 1) * (1 - alpha) - 1e-9)
    return math.inf if k > n else float(np.sort(diem)[k - 1])


def mot_cau_hinh(P, y, dung, mon, alpha, theo_mon):
    n = len(y); kq = defaultdict(list); kq_mon = defaultdict(lambda: defaultdict(list))
    for s in range(N_SPLITS):
        perm = np.random.default_rng([SEED, s]).permutation(n); n_cal = int(round(n * 0.5))
        cal, test = perm[:n_cal], perm[n_cal:]
        S = 1.0 - P                                       # điểm LAC của mọi phương án
        tap = np.zeros((len(test), 4), bool)
        if theo_mon:
            for g in set(mon[test].tolist()):
                q = nguong(S[cal][mon[cal] == g, :][np.arange((mon[cal] == g).sum()), y[cal][mon[cal] == g]], alpha)
                tap[mon[test] == g] = S[test][mon[test] == g] <= q
        else:
            q = nguong(S[cal, y[cal]], alpha)
            tap = S[test] <= q
        kt = tap.sum(1); tl = kt == 1; d = dung[test]; phu = tap[np.arange(len(test)), y[test]]
        kq["phu"].append(phu.mean()); kq["kt"].append(kt.mean()); kq["tl"].append(tl.mean())
        kq["acc_tl"].append(d[tl].mean()); kq["sai"].append((tl & ~d).mean())
        # mốc: cùng số câu, chọn theo max p (ở đây không có hòa ở ranh giới thì bằng trung bình của top-m)
        thu_tu = np.argsort(-P[test].max(1), kind="stable")[: tl.sum()]
        kq["moc"].append(d[thu_tu].mean())
        for g in sorted(set(mon[test].tolist())):
            m = mon[test] == g
            kq_mon[g]["phu"].append(phu[m].mean()); kq_mon[g]["tl"].append(tl[m].mean()); kq_mon[g]["sai"].append((tl[m] & ~d[m]).mean())
            kq_mon[g]["kt"].append(kt[m].mean())
    return {k: float(np.mean(v)) for k, v in kq.items()}, {g: {k: float(np.mean(v)) for k, v in e.items()} for g, e in kq_mon.items()}


def bang(ten):
    return list(csv.DictReader(open(f"{out_dir}/{ten}.csv", encoding="utf-8")))


quy_tac, theo_mon_csv, ca_bo = bang("quy_tac"), bang("hieu_chuan_theo_mon"), bang("hieu_chuan_ca_bo")
lech = 0.0
for vai, path in zip(("nhap", "dich", "thu_ba"), sys.argv[2:5]):
    P, y, dung, mon = doc(path)
    for alpha in (0.05, 0.1):
        a, _ = mot_cau_hinh(P, y, dung, mon, alpha, False)
        r = next(x for x in quy_tac if x["mô hình"] == TEN[vai] and float(x["alpha"]) == alpha and x["phương pháp"] == "lac" and x["trả lời khi tập ≤"] == "1")
        cap = [(a["tl"], r["tỉ lệ trả lời"]), (a["acc_tl"], r["acc trong câu trả lời"]), (a["sai"], r["trả lời sai / tổng số câu"]),
               (a["moc"], r["acc nếu chọn theo độ tự tin"])]
        d = max(abs(u - float(v)) for u, v in cap[:3]); lech = max(lech, d)
        print(f"{TEN[vai]:13s} alpha {alpha}: trả lời {a['tl']:.4f} | acc trong câu trả lời {a['acc_tl']:.4f} | trả lời sai/tổng {a['sai']:.4f}"
              f" | độ phủ {a['phu']:.4f} | kích thước {a['kt']:.4f} | mốc {a['moc']:.4f} (notebook {float(r['acc nếu chọn theo độ tự tin']):.4f}) | lệch notebook {d:.1e}")
    for ten_cach, tm in (("ngưỡng chung", False), ("ngưỡng riêng từng môn", True)):
        a, am = mot_cau_hinh(P, y, dung, mon, 0.1, tm)
        r = next(x for x in ca_bo if x["mô hình"] == TEN[vai] and x["hiệu chuẩn"] == ten_cach)
        d = max(abs(a["phu"] - float(r["độ phủ TB"])), abs(a["tl"] - float(r["tỉ lệ trả lời"])), abs(a["sai"] - float(r["trả lời sai / tổng số câu"])),
                abs(a["kt"] - float(r["kích thước TB"])))
        for g, e in am.items():
            rr = next(x for x in theo_mon_csv if x["mô hình"] == TEN[vai] and x["hiệu chuẩn"] == ten_cach and x["môn"] == g)
            d = max(d, abs(e["phu"] - float(rr["độ phủ TB"])), abs(e["tl"] - float(rr["tỉ lệ trả lời"])),
                    abs(e["sai"] - float(rr["trả lời sai / số câu của môn"])), abs(e["kt"] - float(rr["kích thước TB"])))
        lech = max(lech, d)
        print(f"   {ten_cach:22s}: độ phủ {a['phu']:.4f} | trả lời {a['tl']:.4f} | trả lời sai/tổng {a['sai']:.4f} | lệch notebook (cả bộ và 8 môn) {d:.1e}")
print("lệch lớn nhất giữa tính lại và notebook:", f"{lech:.1e}")
