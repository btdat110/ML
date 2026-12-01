# Tính lại ĐỘC LẬP các con số chính của notebook 12 (không import gì của dự án, viết bằng vòng lặp thuần),
# rồi so với CSV của notebook. Tệp chấm tải về là dữ liệu không tin cậy: chỉ đọc JSON.
# Chạy: python -I kiem_nb12.py <thư mục kết quả> <nhap.jsonl> <dich.jsonl> <thu_ba.jsonl>
import csv, json, math, sys
from collections import defaultdict

out_dir = sys.argv[1]
TEN = ["Qwen3.5-0.8B", "Qwen3.5-4B", "Gemma 4 E2B"]


def tb(v): return sum(v) / len(v)
def ps(v): m = tb(v); return sum((x - m) ** 2 for x in v) / (len(v) - 1)


def theo_tang(d_theo_tang):
    est = tb([tb(v) for v in d_theo_tang.values()])
    se = math.sqrt(sum(ps(v) / len(v) for v in d_theo_tang.values())) / 4
    return est, se


def tinh(path):
    cau = defaultdict(dict)
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line: continue
        r = json.loads(line)
        s = r["perm"][0]                                   # phép dịch vòng: perm[i] = (i + s) mod 4
        assert r["perm"] == [(i + s) % 4 for i in range(4)]
        cau[r["id"]][s] = r
    dC, dP, dB = defaultdict(list), defaultdict(list), defaultdict(list)
    for qid, rs in cau.items():
        assert len(rs) == 4
        if min(rs[s]["mass"] for s in range(4)) < 0.5: continue       # loại cả câu
        a = rs[0]["gold_orig"]
        c = [1.0 if rs[s]["pred_orig"] == a else 0.0 for s in range(4)]
        p = [rs[s]["p_pos"][(a - s) % 4] for s in range(4)]             # đáp án đúng đứng ở vị trí (a − s) mod 4
        dC[a].append(c[0] - (c[1] + c[2] + c[3]) / 3)
        dP[a].append(p[0] - (p[1] + p[2] + p[3]) / 3)
        # bám chữ cái: ở lượt s, chọn VỊ TRÍ a (pred_pos == a) nghĩa là chọn phương án gốc (a + s) mod 4
        b = 0.0
        for s in (1, 2, 3):
            o = (a + s) % 4
            x = 1.0 if rs[s]["pred_pos"] == a else 0.0
            y = tb([1.0 if rs[t]["pred_orig"] == o else 0.0 for t in (1, 2, 3) if t != s])
            b += (x - y) / 3
        dB[a].append(b)
    return theo_tang(dC), theo_tang(dP), theo_tang(dB), sum(len(v) for v in dC.values())


def doc_csv(ten):
    return list(csv.DictReader(open(f"{out_dir}/{ten}.csv", encoding="utf-8")))


loi_the, bam = doc_csv("loi_the_thu_tu_goc"), doc_csv("bam_chu_cai_goc")
lech = 0.0
for ten, path in zip(TEN, sys.argv[2:5]):
    (c, c_se), (p, p_se), (b, b_se), n = tinh(path)
    nb = {r["đại lượng"]: r for r in loi_the if r["mô hình"] == ten and r["độ dịch"] == "0"}
    nb_b = [r for r in bam if r["mô hình"] == ten and r["tính trên"] == "lựa chọn"][0]
    cap = [(c, nb["đúng/sai"]["hiệu theo tầng"]), (c_se, nb["đúng/sai"]["SE"]),
           (p, nb["xác suất đáp án đúng"]["hiệu theo tầng"]), (p_se, nb["xác suất đáp án đúng"]["SE"]),
           (b, nb_b["mức bám chữ cái gốc"]), (b_se, nb_b["SE"])]
    lech = max(lech, max(abs(x - float(y)) for x, y in cap))
    assert n == int(nb["đúng/sai"]["số câu"])
    print(f"{ten:13s} n={n} | D đúng/sai {c:+.5f} ± {c_se:.5f} | D xác suất {p:+.5f} ± {p_se:.5f} | bám chữ cái {b:+.5f} ± {b_se:.5f}")
print("lệch lớn nhất so với CSV của notebook:", lech)
assert lech < 1e-12
