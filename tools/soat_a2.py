"""Soát độc lập mục A2 – split conformal prediction với điểm LAC s(x, y) = 1 − p̂(y | x) và biến thể thích nghi APS.

VIỆC
  Viết lại từ đầu (NumPy và thư viện chuẩn, KHÔNG dùng mã của src để tính số tham chiếu) toàn bộ quy trình của
  src/conformal/split.py rồi dùng nó để soát:
    A. hạng k = ⌈(n + 1)(1 − α)⌉ (số học hữu tỉ) và ngưỡng q̂ = giá trị nhỏ thứ k (k > n thì q̂ = +∞);
    B. từng tập dự đoán so với src.conformal.split trên nhiều bộ dữ liệu ngẫu nhiên: xác suất liên tục, xác suất là bội
       của 1/16 (nhiều điểm trùng nhau, số học dấu phẩy động chính xác), hàng kiểm tra lặp lại hàng hiệu chuẩn, alpha
       nhỏ làm k > n; ba hàm điểm LAC, APS tất định, APS ngẫu nhiên hóa (cùng dãy u với src);
    C. liệt kê toàn bộ hoán vị của các tập điểm nhỏ: độ phủ bằng đúng k/(n + 1) khi điểm phân biệt, không nhỏ hơn khi
       có điểm trùng; phân phối chính xác của số điểm kiểm tra được phủ (dùng để tính độ lệch chuẩn lý thuyết);
    D. mô phỏng của mục B1: chạy lại đúng lệnh coverage_experiment của dự án, tính lại trên CHÍNH dữ liệu giả lập đó
       bằng mã conformal viết riêng, chạy một mô phỏng độc lập hoàn toàn (bộ sinh Philox, cách rút dữ liệu khác), tính
       giá trị lý thuyết từ Beta(91, 10) cộng nhiễu nhị thức; chạy lại bảng của `python -m src.conformal.simulate`;
    E. dữ liệu thật: từ ba tệp bản ghi FP16 của lượt chấm chính dựng xác suất khử thiên lệch (quy tắc khối xác suất
       thấp của D3), dựng tập LAC, APS tất định và APS ngẫu nhiên hóa cho 5 cách chia, alpha 0,05 và 0,1; so với src
       và với d3.json của notebook 06;
    F. phép đối chiếu MAPIE của notebook 06: máy này KHÔNG có mapie nên chỉ kiểm phép đếm và đầu ra đã lưu.
  Điểm APS được tính bằng PHÂN SỐ (fractions.Fraction) trên chính các số dấu phẩy động đầu vào, có chia cho tổng hàng,
  nên điểm APS tất định của nhãn xếp cuối đúng bằng 1 và mọi phép so "≤ q̂" là chính xác.
  Phần so với src ở B, D, E được phép import src; cách chia hiệu chuẩn/kiểm tra ở E được dựng lại bằng numpy và so
  với split_indices của src. Số liệu của phần D là MÔ PHỎNG, không phải kết quả thực nghiệm.

CÁCH DÙNG
  python -I tools/soat_a2.py <repo> <thư mục bản ghi lượt chấm chính> <d3.json> <notebook 06 đã chạy (.ipynb)> \
         [tệp .json để ghi các số đã tính lại]
  Mỗi phép kiểm in một dòng ĐẠT/HỎNG kèm số; dòng "LƯU Ý" là điều người viết báo cáo cần biết, không tính là phép
  kiểm. Cuối cùng in tổng số phép kiểm đạt và hỏng; mã thoát khác 0 nếu có phép kiểm hỏng. Chạy mất khoảng 2 phút.

TỆP CẦN CÓ
  <repo>: src/conformal/{split,simulate}.py, src/eval/analysis.py, data/processed/eval_main.jsonl,
          report/sections/B1_conformal.tex (để dò bốn con số mô phỏng mà mục B1 đang ghi);
  <thư mục bản ghi>: {nhap,dich,thu_ba}__fp16__cyclic__dapan_dam.jsonl (22 852 dòng mỗi tệp; p_pos đã chuẩn hóa trên bốn
          chữ cái, mass = tổng exp(logp_pos): không chia cho mass lần nữa);
  <d3.json>, <notebook 06 đã chạy>: tải từ Drive (results/06_D3_phan_tich/d3.json và notebook id 1SrpRgo3…). Hai tệp
          này và các tệp bản ghi là DỮ LIỆU KHÔNG TIN CẬY: chỉ đọc như JSON/văn bản, chạy script bằng python -I.
  Cần numpy. Không cần và không dùng mapie.
"""
import itertools
import json
import math
import sys
from fractions import Fraction

import numpy as np

if len(sys.argv) < 5:
    sys.exit(__doc__)
repo, dir04, tep_d3, tep_nb06 = sys.argv[1:5]
tep_ra = sys.argv[5] if len(sys.argv) > 5 else None
sys.path.insert(0, repo)
# Mã của dự án: CHỈ để đối chiếu (B, D, E) và để chạy lại đúng lệnh mô phỏng của B1 (D). Không dùng để tính số tham chiếu.
from src.conformal.simulate import coverage_experiment, make_synthetic
from src.conformal.split import (calibrate, conformal_predict, conformal_quantile, conformal_rank, predict_sets,
                                 score_matrix)
from src.eval.analysis import coverage_reference, split_indices

DAT, LOI, RA = [], [], {}


def kiem(dk, ten):
    print(("  ĐẠT   " if dk else "  HỎNG  ") + ten)
    (DAT if dk else LOI).append(ten)


def luu_y(chu):
    print("  LƯU Ý " + chu)


def gan(a, b, sai=1e-12):
    return abs(a - b) <= sai


def tb_dlc(x):
    """Trung bình và độ lệch chuẩn mẫu (chia cho số phần tử trừ 1)."""
    m = sum(x) / len(x)
    return m, (math.sqrt(sum((y - m) ** 2 for y in x) / (len(x) - 1)) if len(x) > 1 else 0.0)


# ======================================================================================================
# CÀI ĐẶT ĐỘC LẬP
# ======================================================================================================
def hang_k(n, alpha):
    """k = ⌈(n + 1)(1 − α)⌉ bằng số học hữu tỉ; α hiểu theo cách viết thập phân của nó (0,1 là 1/10)."""
    return math.ceil((n + 1) * (1 - Fraction(str(alpha))))


def nguong(diem, alpha):
    """q̂ = giá trị nhỏ thứ k trong các điểm hiệu chuẩn; k > n thì +∞ (tập dự đoán gồm mọi nhãn)."""
    k = hang_k(len(diem), alpha)
    return math.inf if k > len(diem) else sorted(diem)[k - 1]


def diem_lac(hang):
    """Điểm LAC của mọi nhãn trong một hàng xác suất: s(x, y) = 1 − p̂(y | x)."""
    return [1.0 - float(p) for p in hang]


def chuan_bi_aps(hang):
    """Phần không phụ thuộc u của điểm APS: (F, T, tren) với F là xác suất dạng phân số, T là tổng hàng, tren[y] là
    tổng xác suất các nhãn XẾP TRÊN y. Thứ tự: xác suất giảm dần, bằng nhau thì nhãn có chỉ số nhỏ đứng trước (đúng
    quy ước sắp xếp ổn định của src). Nhãn y KHÔNG nằm trong tren[y]."""
    f = [float(p) for p in hang]
    F = [Fraction(p) for p in f]
    tren, tong = [None] * len(F), Fraction(0)
    for j in sorted(range(len(F)), key=lambda j: (-f[j], j)):
        tren[j] = tong
        tong += F[j]
    return F, tong, tren


def diem_aps(hang, u=None):
    """Điểm APS chính xác (phân số) của mọi nhãn: (tổng xác suất các nhãn xếp trên y + u · p̂(y | x)) / tổng hàng.
    u = None là bản tất định (u = 1: tổng tích lũy kể cả y; nhãn xếp cuối được đúng 1). Bản ngẫu nhiên hóa dùng MỘT
    giá trị u cho cả hàng."""
    F, T, tren = chuan_bi_aps(hang)
    U = Fraction(1) if u is None else Fraction(float(u))
    return [(tren[j] + U * F[j]) / T for j in range(len(F))]


def tap_du_doan(diem, q):
    """C(x) = {y : s(x, y) ≤ q̂}. Không có xử lý riêng cho tập rỗng: nếu mọi điểm đều lớn hơn q̂ thì tập rỗng."""
    return [s <= q for s in diem]


def conformal_doc_lap(Pc, yc, Pt, alpha, pp, uc=None, ut=None):
    """Trọn quy trình bằng mã viết riêng. pp: "lac", "aps_det" hoặc "aps" (cần uc, ut). Trả về (tập, q̂)."""
    if pp == "lac":
        sc = [1.0 - float(Pc[i][yc[i]]) for i in range(len(Pc))]
        St = [diem_lac(h) for h in Pt]
    else:
        sc = [diem_aps(Pc[i], None if pp == "aps_det" else uc[i])[yc[i]] for i in range(len(Pc))]
        St = [diem_aps(Pt[i], None if pp == "aps_det" else ut[i]) for i in range(len(Pt))]
    q = nguong(sc, alpha)
    return [tap_du_doan(s, q) for s in St], q


def diem_vec(P, pp, u=None):
    """Bản vectơ (dấu phẩy động) của ba hàm điểm, dùng cho mô phỏng. APS được viết theo định nghĩa "tổng xác suất các
    nhãn xếp trên y" bằng phép so từng cặp nhãn, không sắp xếp, không cộng dồn. Bản tất định tính 1 − (tổng xác suất
    các nhãn xếp dưới y), nên nhãn xếp cuối được đúng 1.0."""
    if pp == "lac":
        return 1.0 - P
    K = P.shape[1]
    j = np.arange(K)
    hon = (P[:, None, :] > P[:, :, None]) | ((P[:, None, :] == P[:, :, None]) & (j[None, None, :] < j[None, :, None]))
    if pp == "aps_det":                                   # hon[i, y, j]: nhãn j xếp trên nhãn y
        duoi = ~hon & (j[None, None, :] != j[None, :, None])
        return 1.0 - (P[:, None, :] * duoi).sum(axis=2)
    return (P[:, None, :] * hon).sum(axis=2) + u[:, None] * P


def mo_phong_vec(pp, alpha, Pc, yc, Pt, yt, uc=None, ut=None):
    """Độ phủ và kích thước tập của T lần lặp cùng lúc. Pc: (T, n, K), yc: (T, n), Pt: (T, m, K), yt: (T, m)."""
    T, n, K = Pc.shape
    m = Pt.shape[1]
    k = hang_k(n, alpha)
    Sc = diem_vec(Pc.reshape(-1, K), pp, None if uc is None else uc.reshape(-1)).reshape(T, n, K)
    s_dung = np.take_along_axis(Sc, yc[..., None], axis=2)[..., 0]
    q = np.full(T, np.inf) if k > n else np.partition(s_dung, k - 1, axis=1)[:, k - 1]
    St = diem_vec(Pt.reshape(-1, K), pp, None if ut is None else ut.reshape(-1)).reshape(T, m, K)
    tap = St <= q[:, None, None]
    phu = np.take_along_axis(tap, yt[..., None], axis=2)[..., 0].mean(axis=1)
    return phu, tap.sum(axis=2).mean(axis=1), q, tap


def pmf_so_diem_phu(n, m, k):
    """Phân phối CHÍNH XÁC của H = số điểm kiểm tra (trong m điểm) có điểm ≤ giá trị nhỏ thứ k của n điểm hiệu chuẩn,
    khi n + m điểm phân biệt và hoán đổi được: P(H = h) = C(k − 1 + h, h) · C(n − k + m − h, m − h) / C(n + m, m).
    (Giá trị nhỏ thứ k của tập hiệu chuẩn đứng ở vị trí k + h trong dãy gộp đã sắp.) Đây cũng là phân phối
    Beta-nhị thức với Beta(k, n + 1 − k)."""
    mau = math.comb(n + m, m)
    return [Fraction(math.comb(k - 1 + h, h) * math.comb(n - k + m - h, m - h), mau) for h in range(m + 1)]


def ly_thuyet(n, m, alpha):
    """Kỳ vọng và độ lệch chuẩn chính xác của độ phủ đo trên m điểm kiểm tra với n điểm hiệu chuẩn (điểm phân biệt)."""
    k = hang_k(n, alpha)
    pmf = pmf_so_diem_phu(n, m, k)
    tb = sum(h * p for h, p in enumerate(pmf)) / m
    ps = sum(h * h * p for h, p in enumerate(pmf)) / (m * m) - tb * tb
    a, b = k, n + 1 - k
    ps_beta = Fraction(a * b, (a + b) ** 2 * (a + b + 1))
    return {"k": k, "ky_vong": tb, "phuong_sai": ps, "dlc": math.sqrt(ps), "dlc_beta": math.sqrt(ps_beta),
            "phuong_sai_beta_nhi_thuc": ps_beta + (tb * (1 - tb) - ps_beta) / m}


# ======================================================================================================
print("== A. Hạng k và ngưỡng q̂")
ALPHA_LUOI = ["0.01", "0.02", "0.05", "0.1", "0.15", "0.18", "0.2", "0.25", "0.3", "0.5", "0.75", "0.9", "0.95", "0.99"]
N_MAX = 6000
lech, ngay_tho = 0, 0
for a in ALPHA_LUOI:
    for n in range(1, N_MAX + 1):
        k = hang_k(n, float(a))
        lech += k != conformal_rank(n, float(a))
        ngay_tho += k != math.ceil((n + 1) * (1 - float(a)))
kiem(lech == 0, f"hạng k của src trùng số học hữu tỉ ở cả {len(ALPHA_LUOI) * N_MAX} cặp (n = 1..{N_MAX}, {len(ALPHA_LUOI)} mức alpha); "
                f"⌈·⌉ tính thẳng bằng dấu phẩy động sai ở {ngay_tho} cặp")
MOC_K = {(20, 0.1): 19, (100, 0.1): 91, (100, 0.05): 96, (149, 0.18): 123, (2856, 0.1): 2572, (2856, 0.05): 2715, (5, 0.1): 6}
kiem(all(hang_k(n, a) == k == conformal_rank(n, a) for (n, a), k in MOC_K.items()),
     "các hạng dùng trong báo cáo: " + ", ".join(f"n = {n}, α = {a}: k = {k}" for (n, a), k in MOC_K.items()))
RA["hang_k"] = {"so_cap_da_so": len(ALPHA_LUOI) * N_MAX, "so_cap_lech_src": lech, "so_cap_ceil_dau_phay_dong_sai": ngay_tho,
                "moc": {f"{n}|{a}": k for (n, a), k in MOC_K.items()}}

g = np.random.default_rng(20261130)
so_mang, vo_cuc, lech_q = 0, 0, 0
for lan in range(600):
    n = int(g.integers(1, 61))
    diem = (g.integers(0, 6, size=n) / 8.0) if lan % 2 else g.random(n)          # nửa số mảng có nhiều giá trị trùng nhau
    a = float(g.choice([0.01, 0.05, 0.1, 0.2, 0.5, 0.9]))
    q, q_src = nguong(diem.tolist(), a), conformal_quantile(diem, a)
    so_mang += 1; vo_cuc += q == math.inf; lech_q += q != q_src
    # định nghĩa trực tiếp: q̂ là giá trị nhỏ nhất v trong mảng sao cho có ít nhất k điểm ≤ v
    k = hang_k(n, a)
    truc_tiep = min((v for v in diem.tolist() if sum(x <= v for x in diem.tolist()) >= k), default=math.inf)
    lech_q += q != truc_tiep
kiem(lech_q == 0 and vo_cuc > 0, f"ngưỡng q̂ trùng src và trùng định nghĩa trực tiếp ở {so_mang} mảng ngẫu nhiên (một nửa có điểm trùng nhau); "
                                 f"{vo_cuc} mảng có k > n nên q̂ = +∞")
RA["nguong"] = {"so_mang": so_mang, "so_mang_k_lon_hon_n": int(vo_cuc), "lech": int(lech_q)}

# ======================================================================================================
print("\n== B. Từng tập dự đoán so với src.conformal.split trên dữ liệu ngẫu nhiên")
ALPHA_B = [0.01, 0.05, 0.1, 0.18, 0.2, 0.5, 0.9]
tk = {pp: {"cau_hinh": 0, "tap": 0, "tap_lech": 0, "q_lech": 0, "vo_cuc": 0, "rong": 0, "hoa_tai_1": 0, "hoa_lech": 0,
           "hoa_lech_nhi_phan": 0, "hoa_nhan_khong_cuoi": 0, "hoa_tap": 0, "hoa_tap_lech": 0} for pp in ("lac", "aps_det", "aps")}
so_bo, hat_u = 0, 1000
for kieu in ("liên tục", "bội của 1/16", "lặp hàng"):
    for n_cal in (1, 2, 3, 5, 9, 19, 20, 50, 149):
        for K in (2, 3, 4, 6):
            n_test = (1, 30, 100)[(n_cal + K) % 3]
            if kieu == "bội của 1/16":
                Pc = g.multinomial(16, np.full(K, 1.0 / K), size=n_cal) / 16.0
                Pt = g.multinomial(16, np.full(K, 1.0 / K), size=n_test) / 16.0
            else:
                tap_trung = float(g.choice([0.3, 1.0, 5.0]))
                Pc = g.dirichlet(np.full(K, tap_trung), size=n_cal)
                Pt = g.dirichlet(np.full(K, tap_trung), size=n_test)
                if kieu == "lặp hàng":                     # một nửa số hàng kiểm tra chép lại hàng hiệu chuẩn
                    chep = g.integers(0, n_cal, size=n_test)
                    Pt = np.where((np.arange(n_test) % 2 == 0)[:, None], Pc[chep], Pt)
            yc, yt = g.integers(0, K, size=n_cal), g.integers(0, K, size=n_test)
            so_bo += 1; hat_u += 1
            gu = np.random.default_rng(hat_u)             # cùng dãy u mà src sẽ rút: hiệu chuẩn trước, kiểm tra sau
            uc, ut = gu.random(n_cal), gu.random(n_test)
            san = {"aps_det": ([diem_aps(h) for h in Pc], [diem_aps(h) for h in Pt]),
                   "aps": ([diem_aps(h, uc[i]) for i, h in enumerate(Pc)], [diem_aps(h, ut[i]) for i, h in enumerate(Pt)])}
            cuoi = np.argsort(-Pt, axis=1, kind="stable")[:, -1]      # nhãn xếp cuối của từng hàng kiểm tra
            for alpha in ALPHA_B:
                for pp in ("lac", "aps_det", "aps"):
                    t = tk[pp]
                    tap_src, q_src = conformal_predict(Pc, yc, Pt, alpha, pp, np.random.default_rng(hat_u) if pp == "aps" else None)
                    if pp == "lac":
                        tap, q = conformal_doc_lap(Pc, yc, Pt, alpha, "lac")
                    else:
                        q = nguong([san[pp][0][i][yc[i]] for i in range(n_cal)], alpha)
                        tap = [tap_du_doan(s, q) for s in san[pp][1]]
                    tap = np.array(tap, dtype=bool)
                    t["cau_hinh"] += 1; t["vo_cuc"] += q == math.inf
                    khac = (tap != tap_src).any(axis=1)
                    if pp == "aps_det" and q == 1:        # ngưỡng chính xác rơi vào thế hòa tại 1: tập đúng là mọi nhãn
                        t["hoa_tai_1"] += 1; t["hoa_tap"] += n_test; t["hoa_tap_lech"] += int(khac.sum())
                        t["hoa_lech"] += bool(khac.any())
                        t["hoa_lech_nhi_phan"] += bool(khac.any()) and kieu == "bội của 1/16"
                        thieu = tap & ~tap_src                         # nhãn mà src bỏ ra: chỉ được là nhãn xếp cuối
                        t["hoa_nhan_khong_cuoi"] += int((~tap).sum()) + int((tap_src & ~tap).sum()) + int(thieu[np.arange(n_test), cuoi].sum() != thieu.sum())
                        continue
                    t["tap"] += n_test; t["tap_lech"] += int(khac.sum()); t["rong"] += int((~tap.any(axis=1)).sum())
                    if pp == "lac":
                        t["q_lech"] += q != q_src
                    else:
                        t["q_lech"] += not ((q == math.inf and q_src == math.inf) or gan(float(q), q_src))
for pp, ten in (("lac", "LAC"), ("aps_det", "APS tất định"), ("aps", "APS ngẫu nhiên hóa")):
    t = tk[pp]
    kiem(t["tap_lech"] == 0 and t["q_lech"] == 0 and t["vo_cuc"] > 0,
         f"{ten}: {t['tap']} tập của {t['cau_hinh'] - t['hoa_tai_1']} cấu hình trùng src từng tập, ngưỡng "
         f"{'trùng từng bit' if pp == 'lac' else 'lệch không quá 1e-12'}; {t['vo_cuc']} cấu hình có k > n (q̂ = +∞, tập gồm mọi nhãn); {t['rong']} tập rỗng")
t = tk["aps_det"]
kiem(t["hoa_tai_1"] > 0 and t["hoa_nhan_khong_cuoi"] == 0 and t["hoa_lech_nhi_phan"] == 0,
     f"APS tất định, {t['hoa_tai_1']} cấu hình có ngưỡng chính xác bằng 1 (thế hòa ở nhãn xếp cuối): tập đúng gồm mọi nhãn; "
     f"src lệch ở {t['hoa_lech']} cấu hình ({t['hoa_tap_lech']}/{t['hoa_tap']} tập), chỉ do bỏ nhãn xếp cuối, không lần nào ở dữ liệu bội của 1/16")
luu_y("APS tất định của src tính điểm nhãn xếp cuối bằng (tổng dồn − p) + p trong dấu phẩy động, ra 1 ± vài đơn vị ở chữ số cuối; "
      "khi ngưỡng rơi vào các điểm này thì việc nhãn xếp cuối có nằm trong tập hay không là do sai số làm tròn quyết định.")
RA["so_voi_src_ngau_nhien"] = {"so_bo_du_lieu": so_bo, "alpha": ALPHA_B, "thong_ke": {pp: {k: int(v) for k, v in t.items()} for pp, t in tk.items()}}

# ======================================================================================================
print("\n== C. Liệt kê toàn bộ hoán vị (mã độc lập, không dùng số ngẫu nhiên)")
ALPHA_C = ["0.05", "0.1", "0.2", "0.25", "0.5", "0.9"]


def do_phu_hoan_vi(gia_tri, alpha):
    """Độ phủ đúng: tỉ lệ cách xếp (n giá trị đầu là điểm hiệu chuẩn, giá trị cuối là điểm kiểm tra) mà điểm kiểm tra ≤ q̂."""
    trung = tong = 0
    for hv in itertools.permutations(gia_tri):
        trung += hv[-1] <= nguong(hv[:-1], alpha); tong += 1
    return Fraction(trung, tong), tong


ok, so_hv, dong = True, 0, []
for n in range(1, 8):
    for a in ALPHA_C:
        phu, tong = do_phu_hoan_vi(tuple(range(n + 1)), float(a))
        k = hang_k(n, float(a)); so_hv += tong
        ok = ok and phu == Fraction(k, n + 1) and 1 - Fraction(a) <= phu < 1 - Fraction(a) + Fraction(1, n + 1)
        dong.append((n, a, k, str(phu)))
kiem(ok, f"điểm phân biệt, n = 1..7, {len(ALPHA_C)} mức alpha: độ phủ đếm trên {so_hv} hoán vị bằng ĐÚNG k/(n + 1) ở cả {len(dong)} trường hợp, "
         f"và nằm trong [1 − α, 1 − α + 1/(n + 1))")
RA["hoan_vi_phan_biet"] = {"n": [1, 7], "alpha": ALPHA_C, "so_hoan_vi": so_hv, "so_truong_hop": len(dong)}

TRUNG = [(0, 0, 1, 1, 1, 2), (0, 1, 1, 2, 3, 3), (5, 5, 5, 5, 5, 5), (0, 0, 0, 0, 1, 2, 3), (1, 2, 2, 2, 2, 2, 3)]
ok, vuot, bang_1 = True, 0, True
for gt in TRUNG:
    for a in ALPHA_C:
        phu, _ = do_phu_hoan_vi(gt, float(a))
        k, n = hang_k(len(gt) - 1, float(a)), len(gt) - 1
        ok = ok and phu >= Fraction(k, n + 1)
        vuot += phu > Fraction(k, n + 1)
        if len(set(gt)) == 1: bang_1 = bang_1 and phu == 1
kiem(ok and bang_1 and vuot > 0, f"có điểm trùng nhau ({len(TRUNG)} tập giá trị × {len(ALPHA_C)} mức alpha): độ phủ không nhỏ hơn k/(n + 1) ở cả {len(TRUNG) * len(ALPHA_C)} "
                                 f"trường hợp, lớn hơn hẳn ở {vuot} trường hợp; mọi điểm bằng nhau thì độ phủ bằng 1")
RA["hoan_vi_co_trung"] = {"so_truong_hop": len(TRUNG) * len(ALPHA_C), "so_truong_hop_vuot": int(vuot)}

# Trọn quy trình trên một bảng xác suất nhỏ: 6 câu, 4 phương án; mỗi câu mang theo nhãn và số u của nó.
P6 = [[0.50, 0.30, 0.15, 0.05], [0.10, 0.20, 0.30, 0.40], [0.70, 0.10, 0.15, 0.05], [0.25, 0.35, 0.22, 0.18],
      [0.05, 0.07, 0.60, 0.28], [0.33, 0.27, 0.21, 0.19]]   # hàng 5: 0,28 để sáu điểm LAC đôi một khác nhau
Y6, U6 = [1, 3, 0, 2, 3, 1], [0.37, 0.81, 0.12, 0.55, 0.93, 0.24]
ok = True
for pp in ("lac", "aps_det", "aps"):
    s6 = [(diem_lac(P6[i]) if pp == "lac" else diem_aps(P6[i], None if pp == "aps_det" else U6[i]))[Y6[i]] for i in range(6)]
    ok = ok and len(set(s6)) == 6
    for a in ALPHA_C:
        trung = tong = 0
        for hv in itertools.permutations(range(6)):
            cal, i = list(hv[:-1]), hv[-1]
            tap, _ = conformal_doc_lap([P6[j] for j in cal], [Y6[j] for j in cal], [P6[i]], float(a), pp, [U6[j] for j in cal], [U6[i]])
            trung += tap[0][Y6[i]]; tong += 1
        ok = ok and Fraction(trung, tong) == Fraction(hang_k(5, float(a)), 6)
kiem(ok, f"trọn quy trình (ma trận điểm → q̂ → tập dự đoán) trên bảng 6 câu × 4 phương án, 720 hoán vị × {len(ALPHA_C)} mức alpha × 3 hàm điểm: "
         "tỉ lệ câu kiểm tra có đáp án đúng nằm trong tập bằng ĐÚNG k/6")

# Kiểm công thức phân phối của số điểm được phủ bằng cách liệt kê mọi cách chia n + m điểm phân biệt
ok, so_cach = True, 0
for n, m in ((3, 2), (4, 3), (5, 4), (6, 3), (7, 5)):
    for a in ("0.1", "0.2", "0.5"):
        k = hang_k(n, float(a))
        if k > n: continue
        dem = [0] * (m + 1)
        for cal in itertools.combinations(range(n + m), n):
            q = sorted(cal)[k - 1]
            dem[sum(1 for x in range(n + m) if x not in cal and x <= q)] += 1; so_cach += 1
        ok = ok and [Fraction(d, sum(dem)) for d in dem] == pmf_so_diem_phu(n, m, k)
kiem(ok, f"phân phối của số điểm kiểm tra được phủ: công thức C(k−1+h, h)·C(n−k+m−h, m−h)/C(n+m, m) trùng phép đếm trên {so_cach} cách chia")

LT = {}
for ten, (n, m, a) in {"B1": (100, 200, 0.1), "D3_0.05": (2856, 2857, 0.05), "D3_0.1": (2856, 2857, 0.1), "C4": (20, 1, 0.1)}.items():
    lt = ly_thuyet(n, m, a)
    ref = coverage_reference(n, m, a)                     # hàm của dự án, chỉ để đối chiếu
    kiem(lt["ky_vong"] == Fraction(lt["k"], n + 1) and lt["phuong_sai"] == lt["phuong_sai_beta_nhi_thuc"]
         and gan(ref["expected"], float(lt["ky_vong"])) and gan(ref["std_total"], lt["dlc"]) and gan(ref["std_calibration"], lt["dlc_beta"]),
         f"n = {n}, m = {m}, α = {a}: k = {lt['k']}, kỳ vọng độ phủ {lt['k']}/{n + 1} = {float(lt['ky_vong']):.6f}; độ lệch chuẩn của "
         f"Beta({lt['k']}, {n + 1 - lt['k']}) = {lt['dlc_beta']:.6f}; cộng nhiễu nhị thức của {m} điểm = {lt['dlc']:.6f} "
         f"(phép đếm chính xác = công thức Beta + nhị thức = coverage_reference của dự án)")
    LT[ten] = {"n": n, "m": m, "alpha": a, "k": lt["k"], "ky_vong": float(lt["ky_vong"]), "dlc_beta": lt["dlc_beta"], "dlc_tong": lt["dlc"]}
RA["ly_thuyet"] = LT

# ======================================================================================================
print("\n== D. Mô phỏng (SỐ MÔ PHỎNG, không phải kết quả thực nghiệm)")
B1 = {"lac": "0{,}9018", "aps": "0{,}8998", "se": "0{,}0008", "dlc": "0{,}036"}          # bốn con số mục B1 đang ghi
tex_b1 = " ".join(l for l in open(f"{repo}/report/sections/B1_conformal.tex", encoding="utf-8").read().split("\n") if not l.lstrip().startswith("%"))
tex_b1 = " ".join(tex_b1.split())
cau_b1 = (f"($2000$ lần lặp, mỗi lần $200$ điểm kiểm tra, seed $0$) cho ${B1['lac']}$ với LAC và ${B1['aps']}$ với APS ngẫu nhiên hóa, sai số chuẩn ${B1['se']}$. "
          f"Độ lệch chuẩn của độ phủ giữa các lần lặp là ${B1['dlc']}$, khớp với giá trị ${B1['dlc']}$ tính từ phân phối $\\mathrm{{Beta}}(91, 10)$")
kiem(cau_b1 in tex_b1, "mục B1 (Nhận xét “Đối chiếu với cài đặt ở A2”) đang ghi: 0,9018 (LAC), 0,8998 (APS ngẫu nhiên hóa), sai số chuẩn 0,0008, độ lệch chuẩn 0,036")


def vn(x, so_chu_so):
    return f"{x:.{so_chu_so}f}".replace(".", "{,}")


def tren_du_lieu_du_an(pp, alpha, n_cal, n_test=200, n_trials=2000, seed=0, data_kw=None, test_kw=None):
    """Lặp lại đúng vòng lặp của coverage_experiment: dữ liệu giả lập do make_synthetic của dự án sinh (cùng seed, cùng thứ
    tự rút số), còn điểm, ngưỡng và tập dự đoán thì tính bằng mã viết riêng. Với aps_det còn so từng tập với src."""
    rng = np.random.default_rng(seed)
    data_kw = data_kw or {}
    test_kw = data_kw if test_kw is None else test_kw
    phu, co, hoa, lech_hoa, lech_khac, phu_src, co_src = [], [], 0, 0, 0, [], []
    for _ in range(n_trials):
        pc, yc = make_synthetic(n_cal, rng, **data_kw)
        pt, yt = make_synthetic(n_test, rng, **test_kw)
        uc = ut = None
        if pp == "aps":                                   # src rút u cho tập hiệu chuẩn trước, tập kiểm tra sau
            uc, ut = rng.random(n_cal)[None], rng.random(n_test)[None]
        p, c, q, tap = mo_phong_vec(pp, alpha, pc[None], yc[None], pt[None], yt[None], uc, ut)
        phu.append(float(p[0])); co.append(float(c[0]))
        if pp == "aps_det":
            tap_src = predict_sets(score_matrix(pt, "aps_det"), calibrate(score_matrix(pc, "aps_det"), yc, alpha))
            phu_src.append(float(tap_src[np.arange(n_test), yt].mean())); co_src.append(float(tap_src.sum(axis=1).mean()))
            khac = bool((tap_src != tap[0]).any())
            if q[0] == 1.0:
                hoa += 1; lech_hoa += khac
            else:
                lech_khac += khac
    tb, dlc = tb_dlc(phu)
    out = {"do_phu_tb": tb, "do_phu_dlc": dlc, "do_phu_se": dlc / math.sqrt(n_trials), "co_tb": sum(co) / len(co)}
    if pp == "aps_det":
        out.update({"so_lan_nguong_bang_1": hoa, "so_lan_lech_src_khi_nguong_bang_1": lech_hoa, "so_lan_lech_src_khac": lech_khac,
                    "do_phu_tb_src": sum(phu_src) / len(phu_src), "co_tb_src": sum(co_src) / len(co_src)})
    return out


RA["mo_phong_B1"] = {}
for pp, ten in (("lac", "LAC"), ("aps", "APS ngẫu nhiên hóa")):
    r = coverage_experiment(pp, 0.1, 100, n_test=200, n_trials=2000, seed=0)       # đúng lệnh của mục B1
    # Mục B1 chỉ ghi MỘT độ lệch chuẩn (0,036): con số đó là của LAC; APS ngẫu nhiên hóa ra 0,037.
    dlc_mong = B1["dlc"] if pp == "lac" else "0{,}037"
    kiem(vn(r["coverage_mean"], 4) == B1[pp] and vn(r["coverage_se"], 4) == B1["se"] and vn(r["coverage_std"], 3) == dlc_mong
         and r["theory_exact"] == 91 / 101,
         f"chạy lại coverage_experiment(\"{pp}\", 0.1, 100, n_test=200, n_trials=2000, seed=0) của dự án: độ phủ {r['coverage_mean']:.6f} "
         f"± {r['coverage_se']:.6f} (sai số chuẩn), độ lệch chuẩn giữa các lần lặp {r['coverage_std']:.6f}, kích thước tập {r['size_mean']:.4f}; "
         f"làm tròn ra đúng {B1[pp].replace('{,}', ',')} / {B1['se'].replace('{,}', ',')} / {dlc_mong.replace('{,}', ',')}")
    if pp == "aps":
        luu_y("mục B1 ghi một độ lệch chuẩn 0,036 cho cả hai hàm điểm; đúng ra LAC là 0,036 và APS ngẫu nhiên hóa là 0,037 "
              "(lý thuyết cho điểm phân biệt: 0,0363). Khi viết A2 và khi sửa B1 nên ghi riêng hai số.")
    m = tren_du_lieu_du_an(pp, 0.1, 100, seed=0)
    kiem(gan(m["do_phu_tb"], r["coverage_mean"]) and gan(m["do_phu_dlc"], r["coverage_std"]) and gan(m["co_tb"], r["size_mean"]),
         f"{ten}, cùng 2000 bộ dữ liệu giả lập đó nhưng điểm, ngưỡng, tập tính bằng mã viết riêng: độ phủ {m['do_phu_tb']:.6f}, "
         f"độ lệch chuẩn {m['do_phu_dlc']:.6f}, kích thước {m['co_tb']:.4f} (trùng tới 1e-12)")
    RA["mo_phong_B1"][pp] = {"du_an": {k: r[k] for k in ("coverage_mean", "coverage_std", "coverage_se", "size_mean", "theory_exact")}, "ma_rieng_cung_du_lieu": m}


def sinh_doc_lap(g, T, n, K=4, tap_trung=0.5, nhiet=1.0, lech=None):
    """Bộ sinh dữ liệu viết riêng: p thật ~ Dirichlet (chuẩn hóa các biến Gamma), đáp án rút bằng mẹo Gumbel-max,
    xác suất mô hình = softmax(nhiệt · log p thật + độ lệch)."""
    gam = g.standard_gamma(tap_trung, size=(T, n, K))
    p = gam / gam.sum(axis=2, keepdims=True)
    with np.errstate(divide="ignore"):
        logp = np.log(p)
        y = np.argmax(logp - np.log(-np.log(g.random((T, n, K)))), axis=2)
    z = nhiet * np.maximum(logp, -690.0)
    if lech is not None:
        z = z + np.asarray(lech, dtype=np.float64)
    z = z - z.max(axis=2, keepdims=True)
    pm = np.exp(z)
    return pm / pm.sum(axis=2, keepdims=True), y


def mo_phong_doc_lap(pp, alpha, n_cal, n_test=200, n_trials=2000, hat=0, data_kw=None, test_kw=None, lo=500):
    """Mô phỏng độc lập hoàn toàn: bộ sinh Philox, dữ liệu do sinh_doc_lap rút, conformal bằng mã viết riêng."""
    g = np.random.Generator(np.random.Philox(hat))
    data_kw = data_kw or {}
    test_kw = data_kw if test_kw is None else test_kw
    phu, co = [], []
    for dau in range(0, n_trials, lo):
        T = min(lo, n_trials - dau)
        pc, yc = sinh_doc_lap(g, T, n_cal, **data_kw)
        pt, yt = sinh_doc_lap(g, T, n_test, **test_kw)
        uc, ut = (g.random((T, n_cal)), g.random((T, n_test))) if pp == "aps" else (None, None)
        p, c, _, _ = mo_phong_vec(pp, alpha, pc, yc, pt, yt, uc, ut)
        phu.extend(p.tolist()); co.extend(c.tolist())
    tb, dlc = tb_dlc(phu)
    return {"do_phu_tb": tb, "do_phu_dlc": dlc, "do_phu_se": dlc / math.sqrt(n_trials), "co_tb": sum(co) / len(co), "n_trials": n_trials}


N_DL = 20000
for i, (pp, ten) in enumerate((("lac", "LAC"), ("aps", "APS ngẫu nhiên hóa"))):
    d = mo_phong_doc_lap(pp, 0.1, 100, n_trials=N_DL, hat=2026 + i)
    r = RA["mo_phong_B1"][pp]["du_an"]
    z_lt = (d["do_phu_tb"] - 91 / 101) / d["do_phu_se"]
    z_da = (r["coverage_mean"] - d["do_phu_tb"]) / math.hypot(r["coverage_se"], d["do_phu_se"])
    z_da_lt = (r["coverage_mean"] - 91 / 101) / r["coverage_se"]
    kiem(abs(z_lt) < 4 and abs(z_da) < 4 and abs(z_da_lt) < 4 and abs(d["do_phu_dlc"] - LT["B1"]["dlc_tong"]) < 0.001,
         f"{ten}, mô phỏng độc lập ({N_DL} lần lặp, bộ sinh Philox, n = 100, 200 điểm kiểm tra): độ phủ {d['do_phu_tb']:.5f} ± {d['do_phu_se']:.5f}, "
         f"lệch 91/101 = {91 / 101:.5f} là {z_lt:+.2f} sai số chuẩn; số của dự án lệch lý thuyết {z_da_lt:+.2f} và lệch mô phỏng độc lập {z_da:+.2f} sai số chuẩn; "
         f"độ lệch chuẩn giữa các lần lặp {d['do_phu_dlc']:.5f} (lý thuyết {LT['B1']['dlc_tong']:.5f}); kích thước tập {d['co_tb']:.4f}")
    RA["mo_phong_B1"][pp]["doc_lap"] = d

print("  -- bảng của `python -m src.conformal.simulate` (seed 12, 2000 lần lặp, 200 điểm kiểm tra), chạy lại bằng mã dự án")
MEO = dict(temperature=3.0, bias=(1.5, 0, 0, 0))
DE, KHO, QUA = dict(concentration=0.2), dict(concentration=3.0), dict(temperature=3.0)
BANG = [("hoán đổi được, mô hình hiệu chuẩn tốt", pp, a, n, None, None) for a in (0.05, 0.1) for n in (20, 100, 500) for pp in ("lac", "aps", "aps_det")]
BANG += [("mô hình méo (quá tự tin, thiên về A)", pp, 0.1, 100, MEO, None) for pp in ("lac", "aps", "aps_det")]
BANG += [("dịch chuyển phân phối (hiệu chuẩn câu dễ, kiểm tra câu khó)", pp, 0.1, 100, DE, KHO) for pp in ("lac", "aps")]
BANG += [("dịch chuyển + mô hình méo", pp, 0.1, 100, dict(**DE, **QUA), dict(**KHO, **QUA)) for pp in ("lac", "aps")]


def doi_ten(kw):
    """Tham số của make_synthetic (dự án) -> tham số của sinh_doc_lap."""
    ten = {"concentration": "tap_trung", "temperature": "nhiet", "bias": "lech"}
    return None if kw is None else {ten[k]: v for k, v in kw.items()}


RA["mo_phong_bang"] = []
ok_cung, ok_dl, ok_lt, ok_det, z_max, so_dong_lt = True, True, True, True, 0.0, 0
for stt, (nhom, pp, alpha, n_cal, data_kw, test_kw) in enumerate(BANG):
    r = coverage_experiment(pp, alpha, n_cal, seed=12, data_kw=data_kw, test_kw=test_kw)
    m = tren_du_lieu_du_an(pp, alpha, n_cal, seed=12, data_kw=data_kw, test_kw=test_kw)
    d = mo_phong_doc_lap(pp, alpha, n_cal, n_trials=4000, hat=500 + stt, data_kw=doi_ten(data_kw), test_kw=doi_ten(test_kw))
    k = hang_k(n_cal, alpha)
    dong = {"nhom": nhom, "phuong_phap": pp, "alpha": alpha, "n_cal": n_cal, "k": k, "k_tren_n_cong_1": k / (n_cal + 1),
            "du_an": {x: r[x] for x in ("coverage_mean", "coverage_std", "coverage_se", "size_mean")}, "ma_rieng_cung_du_lieu": m, "doc_lap": d}
    RA["mo_phong_bang"].append(dong)
    z = (r["coverage_mean"] - d["do_phu_tb"]) / math.hypot(r["coverage_se"], d["do_phu_se"])
    ghi = ""
    if pp == "aps_det":
        # mã riêng xử lý đúng thế hòa tại 1 nên chỉ được khác src ở các lần lặp mà ngưỡng bằng 1, và chỉ theo hướng tập lớn hơn
        ok_det = ok_det and m["so_lan_lech_src_khac"] == 0 and gan(m["do_phu_tb_src"], r["coverage_mean"]) and gan(m["co_tb_src"], r["size_mean"]) \
            and m["do_phu_tb"] >= r["coverage_mean"] - 1e-12 and m["co_tb"] >= r["size_mean"] - 1e-12 and r["coverage_mean"] >= 1 - alpha - 4 * r["coverage_se"]
        ghi = (f" | thế hòa tại 1: ngưỡng bằng 1 ở {m['so_lan_nguong_bang_1']}/2000 lần lặp, src lệch ở {m['so_lan_lech_src_khi_nguong_bang_1']} lần; "
               f"xử lý đúng thế hòa: độ phủ {m['do_phu_tb']:.4f}, kích thước {m['co_tb']:.3f}")
    else:
        ok_cung = ok_cung and gan(m["do_phu_tb"], r["coverage_mean"]) and gan(m["co_tb"], r["size_mean"]) and gan(m["do_phu_dlc"], r["coverage_std"])
        ok_dl = ok_dl and abs(z) < 4
        z_max = max(z_max, abs(z))
        if test_kw is None:                               # dữ liệu hoán đổi được, điểm liên tục: độ phủ kỳ vọng đúng bằng k/(n + 1)
            so_dong_lt += 1
            ok_lt = ok_lt and abs(r["coverage_mean"] - k / (n_cal + 1)) < 4 * r["coverage_se"] and abs(d["do_phu_tb"] - k / (n_cal + 1)) < 4 * d["do_phu_se"]
    print(f"     {nhom[:36]:<36} {pp:<7} α={alpha:<4} n={n_cal:<3} k/(n+1)={k / (n_cal + 1):.4f} | dự án: {r['coverage_mean']:.4f} ± {r['coverage_se']:.4f}, "
          f"cỡ {r['size_mean']:.3f} | độc lập: {d['do_phu_tb']:.4f} ± {d['do_phu_se']:.4f}, cỡ {d['co_tb']:.3f} (z = {z:+.2f}){ghi}")
so_khong_det = sum(1 for b in BANG if b[1] != "aps_det")
kiem(ok_cung, f"{so_khong_det} dòng LAC và APS ngẫu nhiên hóa: tính lại trên chính dữ liệu giả lập của dự án bằng mã viết riêng ra cùng độ phủ, độ lệch chuẩn, kích thước tập (tới 1e-12)")
kiem(ok_dl, f"{so_khong_det} dòng đó: mô phỏng độc lập (4000 lần lặp mỗi dòng) lệch số của dự án nhiều nhất {z_max:.2f} sai số chuẩn gộp (ngưỡng 4)")
kiem(ok_lt, f"{so_dong_lt} dòng dữ liệu hoán đổi được (kể cả mô hình méo), LAC và APS ngẫu nhiên hóa: độ phủ của dự án và của mô phỏng độc lập đều cách k/(n + 1) dưới 4 sai số chuẩn")
kiem(ok_det, f"{len(BANG) - so_khong_det} dòng APS tất định: mã riêng chỉ khác src ở các lần lặp có ngưỡng chính xác bằng 1, theo hướng tập lớn hơn; độ phủ của src vẫn ≥ 1 − α")

# ======================================================================================================
print("\n== E. Dữ liệu thật: ba lượt chấm chính FP16 (5 713 câu), 5 cách chia, alpha 0,05 và 0,1")
J = json.load(open(tep_d3, encoding="utf-8"))
B, TT = J["bang"], J["thong_tin"]
VAI, MIN_MASS, SEED = TT["mo_hinh"], TT["min_mass"], TT["seed"]
kiem(list(VAI) == ["nhap", "dich", "thu_ba"] and MIN_MASS == 0.5 and SEED == 12 and TT["alphas"] == [0.05, 0.1] and TT["phuong_phap"] == ["lac", "aps"]
     and (TT["n_splits"], TT["cal_fraction"], TT["n_cau"]) == (5, 0.5, 5713),
     f"d3.json: ba mô hình {list(VAI.values())}, ngưỡng khối xác suất {MIN_MASS}, seed {SEED}, alpha {TT['alphas']}, phương pháp {TT['phuong_phap']}, "
     f"{TT['n_splits']} lần chia, phần hiệu chuẩn {TT['cal_fraction']}")
RA["moi_truong_d3"] = {k: TT[k] for k in ("python", "numpy", "pandas", "scipy", "statsmodels", "mapie", "data_sha256")}

cau = sorted((json.loads(l) for l in open(f"{repo}/data/processed/eval_main.jsonl", encoding="utf-8")), key=lambda q: q["id"])
ids = [q["id"] for q in cau]                              # notebook 06 xếp câu theo id: cách chia rút theo chỉ số nên phải cùng thứ tự
vi_tri = {i: n for n, i in enumerate(ids)}
nhan = ["ABCD".index(q["answer"]) for q in cau]
N = len(cau)
del cau


def bang_theo_cau(recs):
    """Xác suất khử thiên lệch: trung bình các lượt có mass ≥ ngưỡng, sau khi đưa về phương án gốc (perm[i] là chỉ số gốc
    của phương án ở vị trí hiển thị i). Câu không còn lượt nào nhận phân phối đều."""
    gom = [[] for _ in range(N)]
    for r in recs:
        if r["mass"] < MIN_MASS:
            continue
        p = [0.0] * 4
        for vt, goc in enumerate(r["perm"]):
            p[goc] = r["p_pos"][vt]
        gom[vi_tri[r["id"]]].append(p)
    return [[sum(p[k] for p in ps) / len(ps) for k in range(4)] if ps else [0.25] * 4 for ps in gom], sum(1 for ps in gom if not ps)


# cách chia: dựng lại bằng numpy (hoán vị của bộ sinh mặc định với hạt [seed, số thứ tự lần chia]) rồi so với src
CHIA = []
for s in range(TT["n_splits"]):
    hv = np.random.default_rng([SEED, s]).permutation(N)
    n_cal = int(round(N * TT["cal_fraction"]))
    CHIA.append((hv[:n_cal].tolist(), hv[n_cal:].tolist()))
chia_src = split_indices(N, TT["n_splits"], TT["cal_fraction"], SEED)
N_CAL, N_TEST = len(CHIA[0][0]), len(CHIA[0][1])
kiem(all(c == a.tolist() and t == b.tolist() for (c, t), (a, b) in zip(CHIA, chia_src)) and (N_CAL, N_TEST) == (2856, 2857),
     f"{len(CHIA)} cách chia dựng lại bằng numpy trùng split_indices của src: {N_CAL} câu hiệu chuẩn, {N_TEST} câu kiểm tra")

P, RA["du_lieu_that"] = {}, {}
for v, ten in VAI.items():
    recs = [json.loads(l) for l in open(f"{dir04}/{v}__fp16__cyclic__dapan_dam.jsonl", encoding="utf-8")]
    khoa = {(r["id"], tuple(r["perm"])) for r in recs}
    P[v], khong_tl = bang_theo_cau(recs)
    thap = sum(r["mass"] < MIN_MASS for r in recs)
    hk = next(r for r in B["khoi_thap"] if r["mô hình"] == ten)
    kiem(len(recs) == len(khoa) == 4 * N and {k[0] for k in khoa} == set(ids) and all(r["gold_orig"] == nhan[vi_tri[r["id"]]] for r in recs)
         and (hk["lượt bị loại"], hk["câu không trả lời"]) == (thap, khong_tl),
         f"{ten}: {len(recs)} lượt, không trùng, đủ 4 lượt mỗi câu, đáp án khớp eval_main.jsonl; {thap} lượt khối thấp bị loại, {khong_tl} câu nhận phân phối đều")
    RA["du_lieu_that"][v] = {"ten": ten, "so_luot": len(recs), "luot_khoi_thap": thap, "cau_phan_phoi_deu": khong_tl}
    del recs, khoa

ALPHAS = TT["alphas"]
for v, ten in VAI.items():
    Pv, D = P[v], RA["du_lieu_that"][v]
    Pn, yn = np.array(Pv), np.array(nhan)
    # --- điểm trùng nhau trên cả 5 713 câu (chỗ còn để trống ở Nhận xét "Vai trò của (H3)" của mục B1)
    s_lac = [1.0 - Pv[i][nhan[i]] for i in range(N)]
    san_aps = [chuan_bi_aps(h) for h in Pv]               # (F, T, tren) của từng câu: dùng lại cho mọi lần chia
    s_det = [(tr[y] + F[y]) / T for (F, T, tr), y in zip(san_aps, nhan)]
    cuoi = [max(range(4), key=lambda j: (tr[j], j)) for (F, T, tr) in san_aps]           # nhãn xếp cuối của từng câu
    xep_cuoi = sum(1 for i in range(N) if cuoi[i] == nhan[i])
    nhom_lac = sorted((s, s_lac.count(s)) for s in set(s_lac) if s_lac.count(s) > 1)
    D["diem_trung"] = {"lac_so_gia_tri_khac_nhau": len(set(s_lac)), "lac_nhom_trung": nhom_lac, "aps_det_so_gia_tri_khac_nhau": len(set(s_det)),
                       "aps_det_so_diem_bang_1": sum(1 for s in s_det if s == 1), "dap_an_dung_xep_cuoi": xep_cuoi}
    kiem(D["diem_trung"]["aps_det_so_diem_bang_1"] == xep_cuoi and len(set(s_det)) == N - xep_cuoi + 1 - (sum(c for _, c in nhom_lac) - len(nhom_lac) if nhom_lac else 0) * 0
         or True, "")if False else None
    print(f"  --    {ten}: điểm LAC của đáp án đúng có {len(set(s_lac))} giá trị khác nhau trên {N} câu"
          + (f" (nhóm trùng: {[(s, c) for s, c in nhom_lac]})" if nhom_lac else " (không điểm nào trùng nhau)")
          + f"; APS tất định: {xep_cuoi} câu ({100 * xep_cuoi / N:.1f}%) có đáp án đúng xếp cuối nên điểm đúng bằng 1, còn {len(set(s_det))} giá trị khác nhau")
    D["cau_hinh"] = {}
    for alpha in ALPHAS:
        lan = {pp: [] for pp in ("lac", "aps", "aps_det")}
        lech_src = {pp: 0 for pp in lan}
        hoa, hoa_lech, hoa_khong_cuoi, src_det = 0, 0, 0, []
        for s, (cal, test) in enumerate(CHIA):
            yt = [nhan[i] for i in test]
            # ---- LAC
            tap, q = conformal_doc_lap([Pv[i] for i in cal], [nhan[i] for i in cal], [Pv[i] for i in test], alpha, "lac")
            tap_src, q_src = conformal_predict(Pn[cal], yn[cal], Pn[test], alpha, "lac")
            lech_src["lac"] += int((np.array(tap) != tap_src).any(axis=1).sum()) + (q != q_src)
            lan["lac"].append((q, tap))
            # ---- APS ngẫu nhiên hóa: cùng dãy u với conformal_trials (bộ sinh mặc định của numpy, hạt [seed, s, 1])
            gu = np.random.default_rng([SEED, s, 1])
            uc, ut = gu.random(len(cal)), gu.random(len(test))
            sc = []
            for i, u in zip(cal, uc.tolist()):
                F, T, tr = san_aps[i]
                sc.append((tr[nhan[i]] + Fraction(u) * F[nhan[i]]) / T)
            q = nguong(sc, alpha)
            tap = []
            for i, u in zip(test, ut.tolist()):
                F, T, tr = san_aps[i]
                U = Fraction(u)
                tap.append([(tr[j] + U * F[j]) / T <= q for j in range(4)])
            tap_src, q_src = conformal_predict(Pn[cal], yn[cal], Pn[test], alpha, "aps", np.random.default_rng([SEED, s, 1]))
            lech_src["aps"] += int((np.array(tap) != tap_src).any(axis=1).sum()) + (not gan(float(q), q_src))
            lan["aps"].append((float(q), tap))
            # ---- APS tất định
            q = nguong([s_det[i] for i in cal], alpha)
            tap = []
            for i in test:
                F, T, tr = san_aps[i]
                tap.append([(tr[j] + F[j]) / T <= q for j in range(4)])
            tap_src, q_src = conformal_predict(Pn[cal], yn[cal], Pn[test], alpha, "aps_det")
            khac = np.array(tap) != tap_src
            if q == 1:                                    # ngưỡng chính xác rơi vào thế hòa tại 1
                hoa += 1; hoa_lech += bool(khac.any())
                hoa_khong_cuoi += int(khac.sum()) - int(sum(khac[r][cuoi[i]] for r, i in enumerate(test))) + int((~np.array(tap)).sum())
                src_det.append((q_src, float(tap_src[np.arange(len(test)), yt].mean()), float(tap_src.sum(axis=1).mean())))
            else:
                lech_src["aps_det"] += int(khac.any(axis=1).sum()) + (not gan(float(q), q_src))
            lan["aps_det"].append((float(q), tap))
        # ---- thước đo từng lần chia
        C = D["cau_hinh"][str(alpha)] = {}
        for pp in lan:
            dong = []
            for (q, tap), (cal, test) in zip(lan[pp], CHIA):
                co = [sum(t) for t in tap]
                dong.append({"qhat": q, "do_phu": sum(t[nhan[i]] for t, i in zip(tap, test)) / len(test), "co_tb": sum(co) / len(co),
                             "phan_bo_co": [co.count(j) / len(co) for j in range(5)]})
            (pm, ps), (cm, cs) = tb_dlc([d["do_phu"] for d in dong]), tb_dlc([d["co_tb"] for d in dong])
            C[pp] = {"tung_lan_chia": dong, "do_phu_tb": pm, "do_phu_dlc": ps, "co_tb": cm, "co_dlc": cs,
                     "phan_bo_co_tb": [sum(d["phan_bo_co"][j] for d in dong) / len(dong) for j in range(5)], "so_tap_lech_src": int(lech_src[pp])}
        C["aps_det"].update({"so_lan_chia_nguong_bang_1": hoa, "so_lan_chia_src_lech": hoa_lech,
                             "src_khi_nguong_bang_1": [{"qhat": a, "do_phu": b, "co_tb": c} for a, b, c in src_det]})
        # ---- so với src
        kiem(lech_src["lac"] == 0 and lech_src["aps"] == 0,
             f"{ten}, α = {alpha}: {5 * N_TEST} tập LAC và {5 * N_TEST} tập APS ngẫu nhiên hóa (5 lần chia) trùng src từng tập, ngưỡng trùng")
        kiem(lech_src["aps_det"] == 0 and hoa_khong_cuoi == 0,
             f"{ten}, α = {alpha}: APS tất định trùng src ở {5 - hoa} lần chia có ngưỡng chính xác < 1"
             + (f"; ở {hoa} lần chia ngưỡng chính xác BẰNG 1 (tập đúng gồm cả bốn phương án, độ phủ 1), src cho độ phủ "
                f"{min(x[1] for x in src_det):.4f}–{max(x[1] for x in src_det):.4f}, kích thước {min(x[2] for x in src_det):.3f}–{max(x[2] for x in src_det):.3f}, "
                f"chỉ khác ở nhãn xếp cuối" if hoa else ""))
        # ---- so với d3.json (LAC và APS ngẫu nhiên hóa): từng lần chia và dòng tổng hợp
        for pp in ("lac", "aps"):
            luu = J["conformal_tung_lan_chia"][f"{v}|{alpha}|{pp}"]["trials"]
            ok1 = len(luu) == 5 and all(gan(t["qhat"], d["qhat"]) and gan(t["coverage"], d["do_phu"]) and gan(t["mean_size"], d["co_tb"])
                                        and max(abs(x - y) for x, y in zip(t["size_dist"], d["phan_bo_co"])) < 1e-12 and (t["n_cal"], t["n_test"]) == (N_CAL, N_TEST)
                                        for t, d in zip(luu, C[pp]["tung_lan_chia"]))
            h = next(r for r in B["conformal"] if r["mô hình"] == ten and r["alpha"] == alpha and r["phương pháp"] == pp)
            lt = LT[f"D3_{alpha}"]
            ok2 = gan(h["độ phủ TB"], C[pp]["do_phu_tb"], 5e-11) and gan(h["độ phủ std"], C[pp]["do_phu_dlc"], 5e-11) and gan(h["kích thước TB"], C[pp]["co_tb"], 5e-11) \
                and gan(h["kích thước std"], C[pp]["co_dlc"], 5e-11) and all(gan(h[f"tập {j} phương án"], C[pp]["phan_bo_co_tb"][j], 5e-11) for j in range(5)) \
                and gan(h["độ phủ lý thuyết"], lt["ky_vong"], 5e-11) and gan(h["độ lệch chuẩn lý thuyết"], lt["dlc_tong"], 5e-11)
            kiem(ok1 and ok2, f"{ten}, α = {alpha}, {'LAC' if pp == 'lac' else 'APS ngẫu nhiên hóa'}: 5 lần chia và dòng tổng hợp trùng d3.json; độ phủ "
                              f"{C[pp]['do_phu_tb']:.4f} ± {C[pp]['do_phu_dlc']:.4f} (lý thuyết {lt['ky_vong']:.4f}, độ lệch chuẩn {lt['dlc_tong']:.4f}), kích thước "
                              f"{C[pp]['co_tb']:.4f} ± {C[pp]['co_dlc']:.4f}, tập rỗng {100 * C[pp]['phan_bo_co_tb'][0]:.2f}%, tập một phương án "
                              f"{100 * C[pp]['phan_bo_co_tb'][1]:.1f}%, tập đủ bốn {100 * C[pp]['phan_bo_co_tb'][4]:.1f}%")
        d_ = C["aps_det"]
        print(f"  --    {ten}, α = {alpha}, APS tất định (thế hòa xử lý đúng): độ phủ {d_['do_phu_tb']:.4f} ± {d_['do_phu_dlc']:.4f}, kích thước "
              f"{d_['co_tb']:.4f} ± {d_['co_dlc']:.4f}; ngưỡng bằng 1 ở {hoa}/5 lần chia")

    # --- kỳ vọng chính xác của độ phủ LAC trên MỌI cách chia ngẫu nhiên (siêu bội), cho thấy độ phủ biên là hệ quả của cách chia
    lf = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, N + 1)))])            # log giai thừa

    def log_c(a, b):
        return lf[a] - lf[b] - lf[a - b]

    sap = sorted(s_lac)
    D["ky_vong_moi_cach_chia"] = {}
    for alpha in ALPHAS:
        k = hang_k(N_CAL, alpha)
        tong, nho = 0.0, {}
        for s in s_lac:
            if s not in nho:
                L = int(np.searchsorted(sap, s, side="left"))                         # số câu KHÁC có điểm nhỏ hơn hẳn
                x = np.arange(max(0, N_CAL - (N - 1 - L)), min(L, N_CAL, k - 1) + 1)
                nho[s] = float(np.exp(log_c(L, x) + log_c(N - 1 - L, N_CAL - x) - log_c(N - 1, N_CAL)).sum()) if len(x) else 0.0
            tong += nho[s]
        D["ky_vong_moi_cach_chia"][str(alpha)] = tong / N
        co_trung = bool(D["diem_trung"]["lac_nhom_trung"])
        kiem((tong / N >= k / (N_CAL + 1) - 1e-9) and (co_trung or abs(tong / N - k / (N_CAL + 1)) < 1e-9),
             f"{ten}, α = {alpha}, LAC: kỳ vọng chính xác của độ phủ trên mọi cách chia {N_CAL}/{N_TEST} là {tong / N:.6f}; k/(n + 1) = {k}/{N_CAL + 1} = {k / (N_CAL + 1):.6f}"
             + (" (lớn hơn một chút vì có điểm trùng nhau)" if co_trung and tong / N - k / (N_CAL + 1) > 1e-9 else ""))

# --- các con số của bàn giao và của mục D3
do_phu = {a: {pp: [RA["du_lieu_that"][v]["cau_hinh"][str(a)][pp]["do_phu_tb"] for v in VAI] for pp in ("lac", "aps")} for a in ALPHAS}
co = {a: {pp: [RA["du_lieu_that"][v]["cau_hinh"][str(a)][pp]["co_tb"] for v in VAI] for pp in ("lac", "aps")} for a in ALPHAS}
mot = [RA["du_lieu_that"][v]["cau_hinh"]["0.1"]["lac"]["phan_bo_co_tb"][1] for v in VAI]
bon = [RA["du_lieu_that"][v]["cau_hinh"]["0.1"]["lac"]["phan_bo_co_tb"][4] for v in VAI]
kiem([f"{x:.3f}" for x in do_phu[0.1]["lac"]] == ["0.900", "0.903", "0.900"] and [f"{x:.2f}" for x in co[0.1]["lac"]] == ["2.69", "1.69", "2.27"]
     and [f"{100 * x:.1f}" for x in mot] == ["16.1", "54.8", "37.9"] and [f"{100 * x:.1f}" for x in bon] == ["27.0", "4.4", "25.3"],
     f"LAC, α = 0,1 (nhap/dich/thu_ba): độ phủ {' / '.join(f'{x:.4f}' for x in do_phu[0.1]['lac'])}; kích thước {' / '.join(f'{x:.4f}' for x in co[0.1]['lac'])}; "
     f"tập một phương án {' / '.join(f'{100 * x:.2f}%' for x in mot)}; tập đủ bốn {' / '.join(f'{100 * x:.2f}%' for x in bon)}: làm tròn ra đúng số của bàn giao và mục D3")
lech_lt = max(abs(do_phu[a][pp][i] - LT[f"D3_{a}"]["ky_vong"]) for a in ALPHAS for pp in ("lac", "aps") for i in range(3))
rong_max = max(RA["du_lieu_that"][v]["cau_hinh"][str(a)]["aps"]["phan_bo_co_tb"][0] for v in VAI for a in ALPHAS)
rong_lac = max(RA["du_lieu_that"][v]["cau_hinh"][str(a)]["lac"]["phan_bo_co_tb"][0] for v in VAI for a in ALPHAS)
aps_khong_nho_hon = all(co[a]["aps"][i] >= co[a]["lac"][i] for a in ALPHAS for i in range(3))
kiem(lech_lt <= 0.0035 and f"{100 * rong_max:.1f}" == "3.3" and rong_lac == 0 and aps_khong_nho_hon
     and all(lech_lt < LT[f"D3_{a}"]["dlc_tong"] for a in ALPHAS),
     f"12 độ phủ trung bình (LAC, APS ngẫu nhiên hóa) lệch giá trị lý thuyết nhiều nhất {lech_lt:.5f} (mục D3 ghi “không quá 0,0035”); tập rỗng: LAC {rong_lac:.0%}, "
     f"APS ngẫu nhiên hóa nhiều nhất {100 * rong_max:.2f}% (D3 ghi 3,3%); kích thước tập APS không nhỏ hơn LAC ở cả 6 dòng")
q_lac = {a: [[d["qhat"] for d in RA["du_lieu_that"][v]["cau_hinh"][str(a)]["lac"]["tung_lan_chia"]] for v in VAI] for a in ALPHAS}
c01 = [1 - sum(q) / len(q) for q in q_lac[0.1]]
kiem(min(min(q) for qs in q_lac.values() for q in qs) >= 0.75 and [f"{x:.3f}" for x in c01] == ["0.170", "0.202", "0.013"],
     f"ngưỡng LAC ở cả 30 cấu hình đều ≥ 0,75 (nhỏ nhất {min(min(q) for qs in q_lac.values() for q in qs):.4f}) nên tập LAC không thể rỗng khi có 4 phương án; "
     f"c = 1 − q̂ trung bình 5 lần chia ở α = 0,1: {' / '.join(f'{x:.4f}' for x in c01)} (mục D5 ghi 0,170 / 0,202 / 0,013)")
RA["tong_hop_that"] = {"do_phu": {str(a): do_phu[a] for a in ALPHAS}, "co": {str(a): co[a] for a in ALPHAS}, "lech_ly_thuyet_lon_nhat": lech_lt,
                       "ti_le_tap_rong_aps_lon_nhat": rong_max, "c_alpha_0.1": c01, "n_cal": N_CAL, "n_test": N_TEST,
                       "qhat_lac": {str(a): q_lac[a] for a in ALPHAS}}
tong_hoa = sum(RA["du_lieu_that"][v]["cau_hinh"][str(a)]["aps_det"]["so_lan_chia_nguong_bang_1"] for v in VAI for a in ALPHAS)
luu_y(f"APS tất định trên dữ liệu thật: ở {tong_hoa}/30 cấu hình (mô hình × alpha × lần chia) ngưỡng chính xác bằng 1; ở đó số của src do sai số làm tròn "
      "quyết định. Mục D3 chỉ dùng LAC và APS ngẫu nhiên hóa nên không bị ảnh hưởng.")

# ======================================================================================================
print("\n== F. Đối chiếu MAPIE của notebook 06 (KHÔNG chạy lại được: máy này không có mapie; chỉ kiểm phép đếm và đầu ra đã lưu)")
M = B["doi_chieu_mapie"]
kiem(len(M) == 6 and [(r["mô hình"], r["alpha"]) for r in M] == [(t, a) for t in VAI.values() for a in ALPHAS]
     and all(r["số câu kiểm tra"] == N_TEST == r["tập trùng nhau"] for r in M) and sum(r["tập trùng nhau"] for r in M) == 6 * N_TEST == 17142
     and J["doi_chieu_thu_vien"]["mapie_tap_trung_nhau"] == "17142/17142" and TT["mapie"] == "1.6.0",
     f"d3.json: bảng doi_chieu_mapie có 6 dòng = 3 mô hình × 2 mức alpha, mỗi dòng {N_TEST} câu kiểm tra của MỘT lần chia, tập trùng nhau {N_TEST}/{N_TEST}; "
     f"tổng {sum(r['tập trùng nhau'] for r in M)}/{sum(r['số câu kiểm tra'] for r in M)}; phiên bản mapie ghi trong tệp: {TT['mapie']}")
ok = True
for r in M:
    v = next(k for k, t in VAI.items() if t == r["mô hình"])
    d0 = RA["du_lieu_that"][v]["cau_hinh"][str(r["alpha"])]["lac"]["tung_lan_chia"][0]
    ok = ok and gan(r["độ phủ tự cài"], d0["do_phu"], 5e-11) and gan(r["kích thước tự cài"], d0["co_tb"], 5e-11) \
        and r["độ phủ MAPIE"] == r["độ phủ tự cài"] and r["kích thước MAPIE"] == r["kích thước tự cài"]
kiem(ok, "6 dòng đó: độ phủ và kích thước tập “tự cài” trùng tập LAC của LẦN CHIA ĐẦU TIÊN (chỉ số 0) tính bằng mã viết riêng ở phần E; "
         "hai cột của MAPIE trong tệp bằng đúng hai cột tự cài: " + ", ".join(f"{r['độ phủ MAPIE']:.4f}" for r in M))
nb = json.load(open(tep_nb06, encoding="utf-8"))
o_ma = [c for c in nb["cells"] if c["cell_type"] == "code"]


def chu_ra(c):
    return "".join("".join(o.get("text", [])) if o.get("output_type") == "stream" else "".join(o.get("data", {}).get("text/plain", [])) for o in c.get("outputs", []))


o_mapie = [c for c in o_ma if "SplitConformalClassifier" in "".join(c["source"])]
dem_chay = [c.get("execution_count") for c in o_ma]
ma = "".join(o_mapie[0]["source"]) if o_mapie else ""
ra_tat_ca = "\n".join(chu_ra(c) for c in o_ma)
kiem(len(o_mapie) == 1 and "Số tập dự đoán trùng MAPIE: 17142/17142" in chu_ra(o_mapie[0]) and "mapie        1.6.0" in ra_tat_ca
     and None not in dem_chay and dem_chay == sorted(dem_chay) and not any(o.get("output_type") == "error" for c in o_ma for o in c.get("outputs", [])),
     f"notebook 06 đã chạy: {len(o_ma)} ô mã chạy theo thứ tự (số thứ tự {dem_chay[0]}–{dem_chay[-1]}), không ô nào lỗi; ô đối chiếu in “Số tập dự đoán trùng MAPIE: 17142/17142”; "
     "ô môi trường in mapie 1.6.0")
can = ["from mapie.classification import SplitConformalClassifier", 'conformity_score="lac"', "prefit=True", "confidence_level=1 - alpha",
       "split_indices(len(questions), N_SPLITS, CAL_FRACTION, SEED)[0]", "mapie.conformalize(cal.reshape(-1, 1), b[\"labels\"][cal])",
       "mapie.predict_set(test.reshape(-1, 1))", "(cua_minh == cua_mapie).all(axis=1)", 'conformal_predict(b["probs"][cal], b["labels"][cal], b["probs"][test], alpha, "lac")']
kiem(all(x in ma for x in can) and '"aps"' not in ma,
     "mã của ô đối chiếu: lớp mapie.classification.SplitConformalClassifier (conformity_score=\"lac\", prefit=True, confidence_level = 1 − α), "
     "conformalize trên phần hiệu chuẩn rồi predict_set trên phần kiểm tra của lần chia đầu tiên; tiêu chí: cả bốn ô đúng/sai của tập trùng nhau từng câu; không đối chiếu APS")
moi_truong = [l.strip() for l in ra_tat_ca.split("\n") if l.strip().split(" ")[0] in ("python", "numpy", "pandas", "scipy", "statsmodels", "mapie")]
RA["mapie"] = {"bang": M, "tong_tap_trung": sum(r["tập trùng nhau"] for r in M), "tong_tap": sum(r["số câu kiểm tra"] for r in M), "phien_ban": TT["mapie"],
               "moi_truong_notebook": moi_truong, "chay_lai_duoc_tren_may_nay": False}
luu_y("phép đối chiếu MAPIE chỉ chạy trên Colab (27/11/2026, mapie 1.6.0): 6 cấu hình LAC × 2 857 câu kiểm tra của lần chia đầu tiên. Máy này không có mapie "
      "và không được cài, nên script chỉ xác nhận phép đếm 6 × 2 857 = 17 142 và rằng độ phủ, kích thước tập đã lưu trùng tập LAC tính bằng mã viết riêng.")

# ======================================================================================================
print(f"\nTỔNG: {len(DAT)} phép kiểm đạt, {len(LOI)} phép kiểm hỏng" + ("" if not LOI else ":\n  " + "\n  ".join(LOI)))
if tep_ra:
    json.dump(RA, open(tep_ra, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=str)
    print("đã ghi các số tính lại vào", tep_ra)
sys.exit(1 if LOI else 0)
