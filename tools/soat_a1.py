"""Soát độc lập số liệu của mục A1 (khung đánh giá trắc nghiệm theo log-xác suất; hoán vị thứ tự phương án).

VIỆC
  Tính lại từ SỐ ĐO THÔ (bốn log-xác suất `logp_pos` của từng lượt chấm) bằng mã viết riêng ở đây, không
  import gì của dự án, rồi so với các tệp tổng hợp trên Drive và với các con số ghi ở bàn giao cũ, ở báo cáo:
    A. ba tệp bản ghi của lượt chấm chính FP16: số bản ghi, tính đầy đủ (mỗi câu đủ 4 phép dịch vòng, không
       trùng), thứ tự câu, đáp án khớp eval_main.jsonl, dấu vân tay câu hỏi, cách dựng prompt, tệp trạng thái;
       các trường suy ra (p_pos, mass, pred_pos, pred_orig, gold_pos, correct) tính lại từ logp_pos;
    B. độ chính xác: thứ tự gốc, từng hoán vị, trung bình và độ lệch chuẩn qua 4 hoán vị (ddof = 1 và ddof = 0),
       khử thiên lệch (không lọc; và với quy tắc MIN_MASS = 0,5 của D3), tỉ lệ nhất quán;
    C. thiên lệch vị trí: tần suất chọn A/B/C/D, độ chính xác theo vị trí của đáp án đúng, độ chênh lớn nhất,
       khi-bình phương so với phân bố đều (3 bậc tự do);
    D. khối xác suất trên bốn chữ cái: trung bình, nhỏ nhất, số lượt dưới 0,1 / 0,5 / 0,99, số câu dính,
       theo môn và theo dạng phương án;
    E. lượt thử 100 câu với ba định dạng tiền tố (bảng chọn tiền tố), phép đối chiếu với generate;
    F. notebook 05 (Gemma viết thẳng giá trị đáp án): dựng lại từ chi_tiet.json;
    G. (tùy chọn) notebook 01 trên 10 câu mẫu;
    H. so với số đã ghi trước đó (chép sẵn bên dưới từ ghi chép nội bộ ngày 27/11/2026, không có trong kho) và ở các tệp
       report/sections/D2, D3 (in ĐẠT hoặc LỆCH);
    I. (nếu máy có scipy) đối chiếu với thư viện chuẩn ngay trên máy: thống kê khi-bình phương và giá trị p với
       scipy.stats.chisquare, khối xác suất và phép chuẩn hóa với scipy.special.logsumexp / softmax;
    K. (tùy chọn) đầu ra của các notebook ĐÃ CHẠY tải từ Drive (04 v3, 05, 01): ô nào đã chạy, có lỗi không, các dòng
       đã in (số test đạt, môi trường, số câu, tốc độ, token chữ cái) có trùng số tính lại và tệp trạng thái không;
    L. (tùy chọn) tính tái lập: 200 câu cũ được notebook 17 chấm lại ở một phiên Colab khác có cho đúng từng
       log-xác suất của lượt chấm chính hay không.
  Mỗi phép kiểm in một dòng ĐẠT/HỎNG kèm số. Dòng LỆCH là chỗ số tính lại khác số đã ghi ở bàn giao cũ hoặc
  báo cáo (không làm script thoát lỗi, nhưng được đếm và liệt kê ở cuối). Thoát mã 1 nếu có phép kiểm HỎNG.

ĐỊNH NGHĨA MƯỢN (chép định nghĩa, không import): bốn phép dịch vòng và quy ước perm[i] = chỉ số gốc của phương
  án ở vị trí hiển thị i (src/eval/mcq.py); "nhất quán" = mô hình chọn cùng một nội dung phương án ở cả 4 hoán
  vị (summarize của src/eval/mcq.py); thứ tự xáo cố định seed 12 và dấu vân tay câu hỏi (src/eval/run.py); lời
  dẫn của prompt (format_prompt); dạng phương án "một chữ số" / "số khác" / "không phải số" (option_format của
  src/eval/abstain.py, trùng với biểu thức MOT_CHU_SO của notebook 05 ở lớp "một chữ số"); cách đọc chữ cái đầu
  của văn bản generate (chu_cai_dau của notebook 04); cách phân loại và đọc theo giá trị của notebook 05.

CÁCH DÙNG
  python -I tools/soat_a1.py <thư mục có ba tệp bản ghi lượt chấm chính> <thư mục tải về của results/04_cham_chinh>
         <thư mục tải về của results/05_khoi_thap_gemma> <eval_main.jsonl>
         [--d3 <d3.json của notebook 06>] [--kq01 <thư mục tải về của results/01_A1_mau_10_cau>]
         [--nb04 <04_cham_chinh_du_lieu_that_v3.ipynb đã chạy>] [--nb05 <05_kiem_tra_khoi_thap_gemma.ipynb đã chạy>]
         [--nb01 <01_A1_danh_gia_trac_nghiem.ipynb trên Drive>] [--repo <thư mục repo, để so mã của notebook đã chạy
         với notebooks/ trong repo; chỉ đọc tệp .ipynb như JSON>] [--goc17 <thư mục có ba tệp
         goc__<vai>__fp16__cyclic__dapan_dam.jsonl của results/17_D2c_cau_sau_moc: 200 câu cũ được chấm lại ở phiên Colab
         khác, dùng để kiểm tính tái lập của cách chấm>] [--ra <tệp .json để ghi các số đã tính lại>]
  Chỉ cần thư viện chuẩn (mục I cần thêm scipy và numpy; không có thì mục đó bị bỏ qua và được ghi rõ).
  Tệp tải về là dữ liệu không tin cậy: chỉ đọc như JSON/CSV; không in nội dung đề.

TỆP CẦN CÓ
  thư mục bản ghi chính : <vai>__fp16__cyclic__dapan_dam.jsonl với vai = nhap, dich, thu_ba (22 852 dòng mỗi tệp);
  thư mục results/04    : với ba đuôi "", "__dapan", "__dapan_dam": <vai>__fp16__cyclic<đuôi>__trang_thai.json,
                          …__doi_chieu_generate.json, …__tong_hop_thu_100.json; hai đuôi đầu thêm tệp .jsonl của
                          lượt thử; đuôi __dapan_dam thêm …__tong_hop.json và …__cau_hoi.json; các bảng
                          so_sanh_tien_to.csv, tong_hop__dapan_dam.csv, tong_hop_thu_100.csv,
                          tong_hop_thu_100_dapan.csv, tong_hop_thu_100__dapan_dam.csv;
  thư mục results/05    : chi_tiet.json, tong_hop.json;
  thư mục results/01    : (tùy chọn) <vai>__fp16__cyclic.jsonl, …__tong_hop.json, …__doi_chieu.json.

LOẠI SỐ LIỆU
  Mục A–D và H: số đo của LƯỢT CHẤM CHÍNH (FP16, tiền tố "Đáp án: **", 5 713 câu × 4 phép dịch vòng, Colab T4).
  Mục E: LƯỢT THỬ 100 câu, chỉ dùng cho bảng chọn tiền tố, không phải kết quả đánh giá.
  Mục F: notebook 05, 79 lượt đo lại của Gemma 4 E2B. Mục G: 10 câu MẪU tự đặt, không phải kết quả.
"""
import csv
import hashlib
import json
import math
import os
import random
import re
import sys
from collections import Counter, defaultdict
from decimal import ROUND_HALF_UP, Decimal
from statistics import median

# ------------------------------------------------------------------------------------------------------
# Tham số dòng lệnh
# ------------------------------------------------------------------------------------------------------
VI_TRI, TUY_CHON = [], {}
_a = sys.argv[1:]
while _a:
    if _a[0] in ("--d3", "--kq01", "--ra", "--nb04", "--nb05", "--nb01", "--repo", "--goc17") and len(_a) >= 2:
        TUY_CHON[_a[0][2:]] = _a[1]
        _a = _a[2:]
    else:
        VI_TRI.append(_a[0])
        _a = _a[1:]
if len(VI_TRI) != 4:
    print(__doc__)
    sys.exit(2)
DIR_CHINH, DIR04, DIR05, TEP_CAU = VI_TRI

VAI = ["nhap", "dich", "thu_ba"]
TEN = {"nhap": "Qwen3.5-0.8B", "dich": "Qwen3.5-4B", "thu_ba": "Gemma 4 E2B"}
MODEL_ID = {"nhap": "Qwen/Qwen3.5-0.8B", "dich": "Qwen/Qwen3.5-4B", "thu_ba": "google/gemma-4-E2B-it"}
CHU = "ABCD"
PERMS = [tuple((i + s) % 4 for i in range(4)) for s in range(4)]     # bốn phép dịch vòng; PERMS[0] là thứ tự gốc
TEN_PERM = ["".join(CHU[i] for i in p) for p in PERMS]               # "ABCD", "BCDA", "CDAB", "DABC"
MIN_MASS = 0.5            # ngưỡng khối xác suất đã chốt cho D3
SEED = 12
N_THU = 100               # số câu của lượt thử (100 câu đầu theo thứ tự xáo cố định)
N_DOI_CHIEU = 20          # số câu đối chiếu với generate
TIEN_TO = {"": "", "__dapan": "Đáp án:", "__dapan_dam": "Đáp án: **"}
TEN_TIEN_TO = {"": "không tiền tố", "__dapan": "\"Đáp án:\"", "__dapan_dam": "\"Đáp án: **\""}
LOI_DAN = "Hãy chọn đáp án đúng. Chỉ trả lời bằng một chữ cái A, B, C hoặc D."

DAT, HONG, LECH, KHOP_CU, RA = [], [], [], [], {}


def kiem(dk, ten):
    """Một phép kiểm: số tính lại so với tệp kết quả, hoặc tính nhất quán bên trong của dữ liệu."""
    print(("  ĐẠT   " if dk else "  HỎNG  ") + ten)
    (DAT if dk else HONG).append(ten)
    return dk


def so_cu(dk, ten):
    """So với con số đã ghi ở bàn giao cũ hoặc ở báo cáo. Khác thì in LỆCH (không tính là phép kiểm hỏng)."""
    print(("  ĐẠT   " if dk else "  LỆCH  ") + ten)
    (KHOP_CU if dk else LECH).append(ten)
    return dk


def gan(a, b, sai=1e-12):
    if a is None or b is None:
        return a is None and b is None
    return abs(a - b) <= sai * max(1.0, abs(b))


def tron(x, d):
    """Làm tròn kiểu tính tay (nửa thì lên) tới d chữ số thập phân, trả về chuỗi."""
    return str(Decimal(repr(float(x))).quantize(Decimal(1).scaleb(-d), rounding=ROUND_HALF_UP))


def khop_tron(moi, cu, d):
    """Số tính lại `moi`, sau khi làm tròn d chữ số, có trùng con số đã ghi `cu` hay không."""
    return tron(moi, d) == tron(cu, d)


def doc_json(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def doc_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(dong) for dong in f if dong.strip()]


def doc_csv(p):
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def sha256_tep(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for khoi in iter(lambda: f.read(1 << 20), b""):
            h.update(khoi)
    return h.hexdigest()


def tb(x):
    t = 0.0
    for y in x:
        t += y
    return t / len(x)


def dlc(x, ddof):
    m = tb(x)
    return math.sqrt(sum((y - m) ** 2 for y in x) / (len(x) - ddof))


def phan_vi(x, q):
    """Phân vị nội suy tuyến tính (quy ước mặc định của numpy.percentile), viết riêng."""
    s = sorted(x)
    vt = q * (len(s) - 1)
    lo, hi = math.floor(vt), math.ceil(vt)
    return s[lo] + (s[hi] - s[lo]) * (vt - lo)


def chi2_duoi_3(x):
    """Xác suất đuôi phải của khi-bình phương 3 bậc tự do (dạng đóng)."""
    return 1.0 if x <= 0 else math.erfc(math.sqrt(x / 2)) + math.sqrt(2 * x / math.pi) * math.exp(-x / 2)


Z_975 = 1.959963984540054          # phân vị 97,5% của phân phối chuẩn


def wilson(k, n, z=Z_975):
    """Khoảng tin cậy Wilson 95% cho tỉ lệ k/n (công thức chuẩn, viết riêng)."""
    p = k / n
    mau = 1 + z * z / n
    tam = (p + z * z / (2 * n)) / mau
    nua = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / mau
    return tam - nua, tam + nua


# ------------------------------------------------------------------------------------------------------
# Tính lại từ số đo thô
# ------------------------------------------------------------------------------------------------------
def tinh_lai(r):
    """Từ bốn log-xác suất thô của một lượt chấm: phân phối trên bốn vị trí, khối xác suất, vị trí được chọn,
    phương án gốc được chọn, vị trí của đáp án đúng, đúng hay sai."""
    lp = r["logp_pos"]
    m = max(lp)
    e = [math.exp(x - m) for x in lp]
    tong = ((e[0] + e[1]) + e[2]) + e[3]
    p = [x / tong for x in e]
    vt = max(range(4), key=lambda j: p[j])                 # hòa thì lấy vị trí đầu tiên
    perm = r["perm"]
    return {"p": p, "khoi": tong * math.exp(m), "vt": vt, "goc": perm[vt],
            "vt_dung": perm.index(r["gold_orig"]), "dung": perm[vt] == r["gold_orig"],
            "hoa": sorted(lp)[-1] == sorted(lp)[-2]}


def soat_truong_suy_ra(recs):
    """So các trường suy ra đã lưu trong bản ghi với giá trị tính lại từ logp_pos. Trả về số chỗ lệch."""
    lech = Counter()
    for r in recs:
        t = tinh_lai(r)
        lech["p_pos"] += max(abs(a - b) for a, b in zip(t["p"], r["p_pos"])) > 1e-12
        lech["mass"] += not gan(t["khoi"], r["mass"])
        lech["pred_pos"] += t["vt"] != r["pred_pos"]
        lech["pred_orig"] += t["goc"] != r["pred_orig"]
        lech["gold_pos"] += t["vt_dung"] != r["gold_pos"]
        lech["correct"] += t["dung"] != r["correct"]
        lech["hoa"] += t["hoa"]
        lech["logp_duong"] += not all(math.isfinite(x) and x <= 1e-6 for x in r["logp_pos"])
        lech["khoi_qua_1"] += t["khoi"] > 1 + 1e-6
    return lech


def ve_goc(p, perm):
    """Đưa phân phối trên vị trí hiển thị về phân phối trên phương án gốc."""
    q = [0.0] * 4
    for vt, goc in enumerate(perm):
        q[goc] = p[vt]
    return q


def gom_theo_cau(recs):
    """{id: [(perm, bản ghi, giá trị tính lại), ...]}: câu theo thứ tự xuất hiện trong tệp, các lượt của một câu
    xếp theo thứ tự bốn phép dịch vòng (phần tử đầu luôn là lượt ở thứ tự gốc)."""
    d = {}
    for r in recs:
        d.setdefault(r["id"], []).append((tuple(r["perm"]), r, tinh_lai(r)))
    for luot in d.values():
        luot.sort(key=lambda x: PERMS.index(x[0]))
    return d


def khu_thien_lech(luot, nguong=0.0, dung_p_da_luu=False):
    """Xác suất khử thiên lệch của một câu: trung bình các lượt có khối >= ngưỡng, trong không gian phương án
    gốc. Trả về (p̄ hoặc None, số lượt được dùng)."""
    ps = [ve_goc(r["p_pos"] if dung_p_da_luu else t["p"], perm) for perm, r, t in luot if t["khoi"] >= nguong]
    if not ps:
        return None, 0
    pb = []
    for k in range(4):
        s = 0.0
        for p in ps:
            s += p[k]
        pb.append(s / len(ps))
    return pb, len(ps)


def du_doan(pb):
    return -1 if pb is None else max(range(4), key=lambda k: pb[k])


def tom_tat(recs):
    """Mọi thước đo của A1 trên một tập bản ghi (mỗi câu đủ 4 hoán vị), tính từ logp_pos."""
    theo_cau = gom_theo_cau(recs)
    n_cau, n = len(theo_cau), len(recs)
    T = [t for luot in theo_cau.values() for _, _, t in luot]
    R = [r for luot in theo_cau.values() for _, r, _ in luot]
    dung_hv = {p: [] for p in PERMS}
    for luot in theo_cau.values():
        for perm, _, t in luot:
            dung_hv[perm].append(t["dung"])
    acc_hv = [sum(dung_hv[p]) / len(dung_hv[p]) for p in PERMS]
    nhan = {i: luot[0][1]["gold_orig"] for i, luot in theo_cau.items()}
    pb = {i: khu_thien_lech(luot)[0] for i, luot in theo_cau.items()}
    pred = {i: du_doan(pb[i]) for i in theo_cau}
    khoang_cach = []                                       # hiệu giữa hai xác suất khử thiên lệch lớn nhất
    for i in theo_cau:
        s = sorted(pb[i])
        khoang_cach.append(s[-1] - s[-2])
    dem_chon = [sum(t["vt"] == j for t in T) for j in range(4)]
    dem_dap_an = [sum(t["vt_dung"] == j for t in T) for j in range(4)]
    acc_vt = [sum(t["dung"] for t in T if t["vt_dung"] == j) / max(1, dem_dap_an[j]) for j in range(4)]
    ky_vong = n / 4
    chi2 = sum((c - ky_vong) ** 2 / ky_vong for c in dem_chon)
    khoi = [t["khoi"] for t in T]
    so_dung = Counter(sum(t["dung"] for _, _, t in luot) for luot in theo_cau.values())
    chi_dung = [0, 0, 0, 0]                                # số câu CHỈ đúng ở phép dịch vòng thứ s (sai ở ba phép còn lại)
    for luot in theo_cau.values():
        dd = [t["dung"] for _, _, t in luot]
        if len(dd) == 4 and sum(dd) == 1:
            chi_dung[dd.index(True)] += 1
    return {
        "so_cau_chi_dung_o_mot_hoan_vi": chi_dung,
        "theo_cau": theo_cau, "nhan": nhan, "pb": pb, "pred": pred,
        "n_cau": n_cau, "n_luot": n,
        "k_goc": sum(dung_hv[PERMS[0]]), "acc_goc": acc_hv[0],
        "k_hv": [sum(dung_hv[p]) for p in PERMS], "acc_hv": acc_hv, "acc_tb": tb(acc_hv),
        "acc_dlc_ddof1": dlc(acc_hv, 1), "acc_dlc_ddof0": dlc(acc_hv, 0),
        "acc_moi_luot": sum(t["dung"] for t in T) / n,
        "k_khu": sum(pred[i] == nhan[i] for i in theo_cau),
        "acc_khu": sum(pred[i] == nhan[i] for i in theo_cau) / n_cau,
        "khoang_cach_nho_nhat": min(khoang_cach), "so_cau_gan_hoa": sum(g < 1e-9 for g in khoang_cach),
        "k_nhat_quan": sum(len({t["goc"] for _, _, t in luot}) == 1 for luot in theo_cau.values()),
        "nhat_quan": sum(len({t["goc"] for _, _, t in luot}) == 1 for luot in theo_cau.values()) / n_cau,
        "k_bam_vi_tri": sum(len({t["vt"] for _, _, t in luot}) == 1 for luot in theo_cau.values()),
        "so_cau_theo_so_hoan_vi_dung": [so_dung.get(j, 0) for j in range(5)],
        "k_khu_khac_goc": sum(pred[i] != luot[0][2]["goc"] for i, luot in theo_cau.items()),
        "dem_chon": dem_chon, "tan_suat_chon": [c / n for c in dem_chon],
        "dem_dap_an": dem_dap_an,
        "p_tb_vi_tri": [tb([t["p"][j] for t in T]) for j in range(4)],
        "acc_theo_vi_tri_dap_an": acc_vt, "chenh_vi_tri": max(acc_vt) - min(acc_vt),
        "chi2": chi2, "chi2_p": chi2_duoi_3(chi2),
        "khoi_tb": tb(khoi), "khoi_nho_nhat": min(khoi), "khoi_trung_vi": median(khoi),
        "luot_duoi_0.1": sum(x < 0.1 for x in khoi), "luot_duoi_0.5": sum(x < 0.5 for x in khoi),
        "luot_duoi_0.99": sum(x < 0.99 for x in khoi),
        "hoa_logp": sum(t["hoa"] for t in T),
    }


def loc_nguong(S, nguong):
    """Độ chính xác khử thiên lệch khi bỏ các lượt có khối < ngưỡng; câu không còn lượt nào tính là sai."""
    dung = tra_loi = bo_bot = luot_bo = doi = 0
    pred = {}
    for i, luot in S["theo_cau"].items():
        pb, n_dung = khu_thien_lech(luot, nguong)
        pred[i] = du_doan(pb)
        luot_bo += len(luot) - n_dung
        tra_loi += n_dung > 0
        bo_bot += 0 < n_dung < len(luot)
        dung += pred[i] == S["nhan"][i]
        doi += pred[i] != S["pred"][i]
    return {"k": dung, "acc": dung / S["n_cau"], "luot_bi_loai": luot_bo, "cau_khong_tra_loi": S["n_cau"] - tra_loi,
            "cau_bi_bo_bot_luot": bo_bot, "acc_bo_cau_khong_tra_loi": dung / tra_loi,
            "so_cau_doi_du_doan": doi, "pred": pred}


def so_tong_hop(S, J, ten, sai=1e-12):
    """So một bảng tóm tắt tính lại với tệp <lượt>__tong_hop*.json của notebook 04."""
    ok = (J["n_questions"], J["n_questions_full"], J["n_excluded_from_bias"], J["n_perms"], J["n_records"]) \
        == (S["n_cau"], S["n_cau"], 0, 4, S["n_luot"])
    ok = ok and gan(J["acc_identity"], S["acc_goc"], sai) and gan(J["acc_mean"], S["acc_tb"], sai)
    ok = ok and all(gan(J["acc_per_perm"][t], a, sai) for t, a in zip(TEN_PERM, S["acc_hv"])) and len(J["acc_per_perm"]) == 4
    ok = ok and gan(J["acc_std"], S["acc_dlc_ddof1"], sai) and gan(J["acc_debiased"], S["acc_khu"], sai)
    ok = ok and gan(J["consistency"], S["nhat_quan"], sai)
    ok = ok and all(gan(a, b, sai) for a, b in zip(J["pred_pos_freq"], S["tan_suat_chon"]))
    ok = ok and all(gan(a, 0.25, sai) for a in J["gold_pos_freq"]) and J["balanced_design"] is True
    ok = ok and all(gan(a, b, sai) for a, b in zip(J["mean_p_pos"], S["p_tb_vi_tri"]))
    ok = ok and all(gan(a, b, sai) for a, b in zip(J["acc_by_gold_pos"], S["acc_theo_vi_tri_dap_an"]))
    ok = ok and gan(J["acc_gold_pos_spread"], S["chenh_vi_tri"], sai) and gan(J["chi2"], S["chi2"], 1e-10)
    ok = ok and math.isclose(J["chi2_p"], S["chi2_p"], rel_tol=1e-8, abs_tol=1e-300)
    ok = ok and gan(J["mean_mass"], S["khoi_tb"], sai) and math.isclose(J["min_mass"], S["khoi_nho_nhat"], rel_tol=1e-9)
    return kiem(ok, ten)


# ======================================================================================================
print("== A. Dữ liệu câu hỏi và ba tệp bản ghi của lượt chấm chính")
CAU = doc_jsonl(TEP_CAU)
N = len(CAU)
NHAN = {q["id"]: CHU.index(q["answer"].strip().upper()) if isinstance(q["answer"], str) else int(q["answer"]) for q in CAU}
MON = {q["id"]: q["subject"] for q in CAU}
PHUONG_AN = {q["id"]: list(q["options"]) for q in CAU}
SHA_CAU = sha256_tep(TEP_CAU)
THU_TU = sorted(NHAN)
random.Random(SEED).shuffle(THU_TU)                    # thứ tự xáo cố định của dự án (fixed_order, seed 12)
CAU_THU = THU_TU[:N_THU]
TAP_THU = set(CAU_THU)
kiem(N == len(NHAN) == 5713 and all(len(q["options"]) == 4 for q in CAU) and all(q.get("shuffle_ok", True) for q in CAU),
     f"eval_main.jsonl: {N} câu, id không trùng, mỗi câu 4 phương án, {sum(not q.get('shuffle_ok', True) for q in CAU)} câu không hoán vị được; "
     f"SHA-256 {SHA_CAU[:16]}…")
theo_mon = dict(sorted(Counter(MON.values()).items()))
theo_nam = dict(sorted(Counter(q["year"] for q in CAU).items()))
MON_04 = {"Giáo dục công dân": 781, "Hóa học": 693, "Lịch sử": 789, "Sinh học": 642, "Tiếng Anh": 514, "Toán": 1235,
          "Vật lí": 640, "Địa lí": 419}                # in ở Mục 3 của notebook 04 v3 đã chạy
NAM_04 = {2017: 1046, 2018: 499, 2019: 642, 2020: 1027, 2021: 1040, 2022: 918, 2023: 541}
kiem(theo_mon == dict(sorted(MON_04.items())) and theo_nam == NAM_04,
     f"số câu theo môn và theo năm trùng đầu ra notebook 04 v3: {theo_mon}; {theo_nam}")


def dung_prompt(cau_hoi, phuong_an, perm=PERMS[0]):
    """Nội dung gửi cho mô hình (chép định nghĩa của format_prompt)."""
    return "\n".join([f"Câu hỏi: {cau_hoi}"] + [f"{CHU[i]}. {phuong_an[perm[i]]}" for i in range(4)] + [LOI_DAN])


do_dai = [len(dung_prompt(q["question"], q["options"])) for q in CAU]
DO_DAI = {q["id"]: d for q, d in zip(CAU, do_dai)}
RA["du_lieu"] = {"n_cau": N, "sha256": SHA_CAU, "theo_mon": theo_mon, "theo_nam": {str(k): v for k, v in theo_nam.items()},
                 "do_dai_prompt_trung_vi": int(median(do_dai)), "do_dai_prompt_phan_vi_95": int(phan_vi(do_dai, 0.95)),
                 "do_dai_prompt_lon_nhat": max(do_dai), "so_cau_khong_hoan_vi_duoc": sum(not q.get("shuffle_ok", True) for q in CAU)}
kiem((int(median(do_dai)), int(phan_vi(do_dai, 0.95)), max(do_dai)) == (309, 784, 3179),
     f"độ dài prompt ở thứ tự gốc (ký tự): trung vị {int(median(do_dai))}, phân vị 95% {int(phan_vi(do_dai, 0.95))}, lớn nhất {max(do_dai)}"
     " (notebook 04 v3 in 309, 784, 3179)")
DAP_AN_GOC = [sum(a == j for a in NHAN.values()) for j in range(4)]      # đáp án đúng của đề gốc nằm ở A/B/C/D bao nhiêu câu
RA["du_lieu"]["so_cau_theo_chu_cai_dap_an_goc"] = DAP_AN_GOC
RA["du_lieu"]["ti_le_theo_chu_cai_dap_an_goc"] = [c / N for c in DAP_AN_GOC]
print(f"         đáp án đúng của đề gốc ở A/B/C/D: {DAP_AN_GOC} câu = {[round(100 * c / N, 2) for c in DAP_AN_GOC]} % "
      "(không đều, nên tần suất chọn vị trí chỉ so được trên thiết kế cân bằng của 4 phép dịch vòng)")
MA_PROMPT = hashlib.sha256(dung_prompt("Câu hỏi mẫu?", ("một", "hai", "ba", "bốn")).encode("utf-8")).hexdigest()[:12]


def dau_van_tay(q):
    """Dấu vân tay nội dung một câu (chép định nghĩa của question_fingerprint)."""
    noi_dung = json.dumps([q["question"], list(q["options"]), NHAN[q["id"]], q.get("shuffle_ok", True)], ensure_ascii=False)
    return hashlib.sha256(noi_dung.encode("utf-8")).hexdigest()[:16]


VAN_TAY = {q["id"]: dau_van_tay(q) for q in CAU}
REC, S, MOI_TRUONG = {}, {}, {}
RA["trang_thai"] = {}
for v in VAI:
    ten_luot = f"{v}__fp16__cyclic__dapan_dam"
    recs = doc_jsonl(os.path.join(DIR_CHINH, ten_luot + ".jsonl"))
    REC[v] = recs
    khoa = [(r["id"], tuple(r["perm"])) for r in recs]
    hv_cau = defaultdict(set)
    for i, p in khoa:
        hv_cau[i].add(p)
    du = len(recs) == len(set(khoa)) == 4 * N and set(hv_cau) == set(NHAN) and all(h == set(PERMS) for h in hv_cau.values())
    khop = all(r["gold_orig"] == NHAN[r["id"]] and r["subject"] == MON[r["id"]] and r["shuffle_ok"] is True for r in recs)
    dung_thu_tu = khoa == [(i, p) for i in THU_TU for p in PERMS]
    kiem(du and khop and dung_thu_tu,
         f"{TEN[v]}: {len(recs)} bản ghi = {N} câu × 4 phép dịch vòng, không trùng, không thiếu; đáp án và môn khớp eval_main.jsonl; "
         "thứ tự câu đúng thứ tự xáo cố định seed 12")
    lech = soat_truong_suy_ra(recs)
    kiem(all(lech[k] == 0 for k in ("p_pos", "mass", "pred_pos", "pred_orig", "gold_pos", "correct", "logp_duong", "khoi_qua_1")),
         f"{TEN[v]}: p_pos, mass, pred_pos, pred_orig, gold_pos, correct tính lại từ logp_pos trùng bản ghi "
         f"(số chỗ lệch: {dict((k, lech[k]) for k in ('p_pos', 'mass', 'pred_pos', 'pred_orig', 'gold_pos', 'correct'))}); "
         f"{lech['hoa']} lượt có hai log-xác suất lớn nhất bằng nhau")
    S[v] = tom_tat(recs)

    st = doc_json(os.path.join(DIR04, ten_luot + "__trang_thai.json"))
    ph = st["sessions"]
    meta = ph[-1]["meta"]
    khop_tt = (st["n_records"], st["n_expected"], st["n_questions"], st["complete"], st["n_other_records"]) == (4 * N, 4 * N, N, True, 0) \
        and [(s["n_questions_requested"], s["n_new_records"], s["n_rescored_questions"]) for s in ph] == [(N_THU, 4 * N_THU, 0), (N, 4 * (N - N_THU), 0)] \
        and all(s["meta"]["data_sha256"] == SHA_CAU and s["meta"]["answer_prefix"] == "Đáp án: **" and s["meta"]["seed"] == SEED for s in ph) \
        and st["protocol"] == {"model_id": MODEL_ID[v], "mode": "fp16", "perm_scheme": "cyclic", "answer_prefix": "Đáp án: **",
                               "prompt_format": MA_PROMPT}
    kiem(khop_tt, f"{TEN[v]}: tệp trạng thái ghi {st['n_records']}/{st['n_expected']} lượt, đủ; hai phiên (thử {ph[0]['n_new_records']} lượt, "
                  f"chính {ph[1]['n_new_records']} lượt), không câu nào bị chấm lại; mã băm dữ liệu trùng eval_main.jsonl trên máy; "
                  f"mã cách dựng prompt {st['protocol']['prompt_format']} trùng mã tính lại từ lời dẫn")
    moi_truong = {k: meta[k] for k in ("python", "torch", "transformers", "bitsandbytes", "flash_linear_attention", "gpu")}
    MOI_TRUONG[v] = moi_truong
    chinh = ph[1]
    RA["trang_thai"][v] = {"phien_thu": {k: ph[0][k] for k in ("started_at", "ended_at", "n_new_records", "seconds", "seconds_per_record")},
                           "phien_chinh": {k: chinh[k] for k in ("started_at", "ended_at", "n_new_records", "seconds", "seconds_per_record")},
                           "giay_moi_luot_tinh_lai": chinh["seconds"] / chinh["n_new_records"], "phut": chinh["seconds"] / 60,
                           "letter_tokens": meta["letter_tokens"], "moi_truong": moi_truong}
    kiem(abs(chinh["seconds"] / chinh["n_new_records"] - chinh["seconds_per_record"]) <= 5.0001e-5,
         f"{TEN[v]}: phiên chính {chinh['started_at']} → {chinh['ended_at']}: {chinh['seconds']} giây cho {chinh['n_new_records']} lượt = "
         f"{chinh['seconds'] / chinh['n_new_records']:.5f} giây/lượt (tệp ghi {chinh['seconds_per_record']}); {chinh['seconds'] / 60:.1f} phút")
    vt = doc_json(os.path.join(DIR04, ten_luot + "__cau_hoi.json"))
    kiem(vt == VAN_TAY, f"{TEN[v]}: dấu vân tay của {len(vt)} câu đã chấm trùng dấu vân tay tính lại từ eval_main.jsonl trên máy")
kiem(MOI_TRUONG["nhap"] == MOI_TRUONG["dich"] == MOI_TRUONG["thu_ba"], f"ba lượt chạy cùng môi trường: {MOI_TRUONG['nhap']}")
RA["moi_truong"] = MOI_TRUONG["nhap"]
RA["ma_cach_dung_prompt"] = MA_PROMPT
RA["tong_so_luot_ba_mo_hinh"] = sum(len(REC[v]) for v in VAI)

# ======================================================================================================
print("\n== B. Độ chính xác (tính từ logp_pos), so với tệp tổng hợp của notebook 04")
RA["chinh"] = {}
LOC = {}
for v in VAI:
    s = S[v]
    LOC[v] = {ng: loc_nguong(s, ng) for ng in (0.1, 0.5, 0.9)}
    loc = LOC[v][MIN_MASS]
    da_luu = {i: du_doan(khu_thien_lech(luot, 0.0, dung_p_da_luu=True)[0]) for i, luot in s["theo_cau"].items()}
    kiem(da_luu == s["pred"] and s["so_cau_gan_hoa"] == 0 and gan(s["acc_moi_luot"], s["acc_tb"]),
         f"{TEN[v]}: dự đoán khử thiên lệch không đổi khi dùng p_pos đã lưu thay cho p tính lại từ logp_pos; "
         f"không câu nào có hai xác suất đứng đầu cách nhau dưới 1e-9 (nhỏ nhất {s['khoang_cach_nho_nhat']:.3g})")
    so_tong_hop(s, doc_json(os.path.join(DIR04, f"{v}__fp16__cyclic__dapan_dam__tong_hop.json")),
                f"{TEN[v]}: thứ tự gốc {s['k_goc']}/{N} = {s['acc_goc']:.4f}; từng hoán vị {[round(a, 4) for a in s['acc_hv']]}; "
                f"TB {s['acc_tb']:.4f} ± {s['acc_dlc_ddof1']:.4f} (ddof = 1; ddof = 0 cho {s['acc_dlc_ddof0']:.4f}); "
                f"khử thiên lệch không lọc {s['k_khu']}/{N} = {s['acc_khu']:.4f}; nhất quán {s['k_nhat_quan']}/{N} = {s['nhat_quan']:.4f} "
                "[trùng …__tong_hop.json]")
    print(f"         quy tắc MIN_MASS = {MIN_MASS}: bỏ {loc['luot_bi_loai']} lượt, {loc['cau_bi_bo_bot_luot']} câu bị bỏ bớt lượt, "
          f"{loc['cau_khong_tra_loi']} câu không còn lượt nào (tính sai) → {loc['k']}/{N} = {loc['acc']:.4f}; "
          f"{loc['so_cau_doi_du_doan']} câu đổi dự đoán so với không lọc")
    print(f"         số câu đúng ở 0/1/2/3/4 hoán vị: {s['so_cau_theo_so_hoan_vi_dung']}; "
          f"dự đoán khử thiên lệch khác dự đoán ở thứ tự gốc: {s['k_khu_khac_goc']} câu; "
          f"chọn cùng một VỊ TRÍ ở cả 4 hoán vị: {s['k_bam_vi_tri']} câu")
    print(f"         số câu CHỈ đúng ở một phép dịch vòng (ABCD/BCDA/CDAB/DABC): {s['so_cau_chi_dung_o_mot_hoan_vi']}")
    w_khu, w_goc = wilson(loc["k"], N), wilson(s["k_goc"], N)
    print(f"         khoảng Wilson 95%: khử thiên lệch (MIN_MASS) [{w_khu[0]:.4f}; {w_khu[1]:.4f}], thứ tự gốc [{w_goc[0]:.4f}; {w_goc[1]:.4f}]")
    con_lai = [i for i in s["theo_cau"] if i not in TAP_THU]
    acc_bo_thu = sum(loc["pred"][i] == NHAN[i] for i in con_lai) / len(con_lai)
    acc_100 = sum(loc["pred"][i] == NHAN[i] for i in CAU_THU) / N_THU
    RA["chinh"][v] = {k: s[k] for k in s if k not in ("theo_cau", "nhan", "pb", "pred")}
    RA["chinh"][v].update({
        "min_mass": {k: loc[k] for k in loc if k != "pred"},
        "nguong_0.1": {k: LOC[v][0.1][k] for k in LOC[v][0.1] if k != "pred"},
        "nguong_0.9": {k: LOC[v][0.9][k] for k in LOC[v][0.9] if k != "pred"},
        "acc_min_mass_bo_100_cau_thu": acc_bo_thu, "acc_min_mass_rieng_100_cau_thu": acc_100,
        "loi_khu_so_voi_thu_tu_goc": s["acc_khu"] - s["acc_goc"], "loi_khu_so_voi_tb_4_hoan_vi": s["acc_khu"] - s["acc_tb"],
        "loi_khu_min_mass_so_voi_thu_tu_goc": loc["acc"] - s["acc_goc"],
        "wilson95_khu_min_mass": list(w_khu), "wilson95_thu_tu_goc": list(w_goc),
        "wilson95_khu_khong_loc": list(wilson(s["k_khu"], N)),
    })

bang_chinh = {r["lượt chạy"]: r for r in doc_csv(os.path.join(DIR04, "tong_hop__dapan_dam.csv"))}
ok = True
for v in VAI:
    r, s = bang_chinh[f"{v}__fp16__cyclic__dapan_dam"], S[v]
    cap = [("acc gốc", s["acc_goc"], 4), ("acc TB", s["acc_tb"], 4), ("acc std", s["acc_dlc_ddof1"], 4), ("acc khử lệch", s["acc_khu"], 4),
           ("nhất quán", s["nhat_quan"], 4), ("chọn A", s["tan_suat_chon"][0], 3), ("chọn B", s["tan_suat_chon"][1], 3),
           ("chọn C", s["tan_suat_chon"][2], 3), ("chọn D", s["tan_suat_chon"][3], 3), ("chi2", s["chi2"], 2),
           ("khối XS TB", s["khoi_tb"], 3), ("khối XS nhỏ nhất", s["khoi_nho_nhat"], 3),
           ("lượt khối XS < 0,1 (%)", 100 * s["luot_duoi_0.1"] / s["n_luot"], 1)]
    ok = ok and r["số câu"] == str(N) and r["đủ"] == "True" and all(abs(float(r[c]) - x) <= 0.5 * 10 ** -d + 1e-9 for c, x, d in cap)
kiem(ok, "bảng tong_hop__dapan_dam.csv (số đã làm tròn) trùng số tính lại ở cả 13 cột số của ba mô hình")

if "d3" in TUY_CHON:
    D3 = doc_json(TUY_CHON["d3"])["bang"]
    ok = True
    for v in VAI:
        s, loc = S[v], LOC[v][MIN_MASS]
        h = next(r for r in D3["do_chinh_xac"] if r["mô hình"] == TEN[v])
        k = next(r for r in D3["khoi_thap"] if r["mô hình"] == TEN[v])
        ok = ok and (h["số câu"], h["số câu đúng"]) == (N, loc["k"]) and gan(h["acc khử thiên lệch"], loc["acc"], 5e-10) \
            and gan(h["acc thứ tự gốc"], s["acc_goc"], 5e-10) and gan(h["acc TB 4 hoán vị"], s["acc_tb"], 5e-10) \
            and gan(h["std 4 hoán vị"], s["acc_dlc_ddof1"], 5e-10) and gan(h["nhất quán"], s["nhat_quan"], 5e-10) \
            and (k["số lượt"], k["lượt bị loại"], k["câu bị bỏ bớt lượt"], k["câu không trả lời"]) \
            == (s["n_luot"], loc["luot_bi_loai"], loc["cau_bi_bo_bot_luot"], loc["cau_khong_tra_loi"]) \
            and gan(k["khối TB"], s["khoi_tb"], 5e-10)
        for r in D3["do_nhay_nguong"]:
            if r["mô hình"] != TEN[v] or r["ngưỡng"] == 0.0:
                continue
            x = LOC[v][r["ngưỡng"]]
            ok = ok and (r["lượt bị loại"], r["câu không trả lời"], r["số câu đổi dự đoán so với không lọc"]) \
                == (x["luot_bi_loai"], x["cau_khong_tra_loi"], x["so_cau_doi_du_doan"]) \
                and gan(r["acc (không trả lời = sai)"], x["acc"], 5e-10) and gan(r["acc (bỏ câu không trả lời)"], x["acc_bo_cau_khong_tra_loi"], 5e-10)
        t = next(r for r in D3["do_nhay_cau_thu"] if r["mô hình"] == TEN[v])
        ok = ok and gan(t["acc bỏ 100 câu thử"], RA["chinh"][v]["acc_min_mass_bo_100_cau_thu"], 5e-10) \
            and gan(t["acc riêng 100 câu thử"], RA["chinh"][v]["acc_min_mass_rieng_100_cau_thu"], 5e-10)
    kiem(ok, "d3.json (notebook 06): độ chính xác với MIN_MASS, số câu đúng, thứ tự gốc, TB và ĐLC 4 hoán vị, nhất quán, bảng khối thấp, "
             "độ nhạy theo ngưỡng 0,1 / 0,5 / 0,9 và độ nhạy bỏ 100 câu thử đều trùng số tính lại")

# ======================================================================================================
print("\n== C. Thiên lệch vị trí (22 852 lượt mỗi mô hình; thiết kế cân bằng: đáp án đúng đứng ở mỗi vị trí đúng 5 713 lần)")
for v in VAI:
    s = S[v]
    kiem(s["dem_dap_an"] == [N] * 4 and sum(s["dem_chon"]) == 4 * N,
         f"{TEN[v]}: chọn A/B/C/D = {s['dem_chon']} lượt = {[round(100 * x, 2) for x in s['tan_suat_chon']]} %; "
         f"độ chính xác khi đáp án đúng ở A/B/C/D = {[round(x, 4) for x in s['acc_theo_vi_tri_dap_an']]}, chênh {s['chenh_vi_tri']:.4f}; "
         f"khi-bình phương so với phân bố đều (kỳ vọng {N} lượt mỗi vị trí, 3 bậc tự do) = {s['chi2']:.2f}, p ≈ {s['chi2_p']:.3g}")
    print(f"         xác suất trung bình đặt lên A/B/C/D: {[round(x, 4) for x in s['p_tb_vi_tri']]}")

# ======================================================================================================
print("\n== D. Khối xác suất trên bốn chữ cái")
_MOT_CHU_SO = re.compile(r"^\$?\s*\d\s*\$?\.?$")
_SO = re.compile(r"^\$?\s*[-+−]?\d+(?:[.,]\d+)?\s*\$?\.?$")
DANG = ("một chữ số", "số khác", "không phải số")


def dang_phuong_an(phuong_an):
    """Dạng của bốn phương án (chép định nghĩa option_format của src/eval/abstain.py)."""
    o = [str(x).strip() for x in phuong_an]
    if all(_MOT_CHU_SO.match(x) for x in o):
        return DANG[0]
    if all(_SO.match(x) for x in o):
        return DANG[1]
    return DANG[2]


DANG_CAU = {i: dang_phuong_an(PHUONG_AN[i]) for i in NHAN}
SO_CAU_DANG = Counter(DANG_CAU.values())
RA["dang_phuong_an"] = {d: SO_CAU_DANG[d] for d in DANG}
RA["dang_phuong_an"]["mot_chu_so_trong_100_cau_thu"] = sum(DANG_CAU[i] == DANG[0] for i in CAU_THU)
RA["khoi"] = {}
for v in VAI:
    s = S[v]
    thap = {i: sum(t["khoi"] < MIN_MASS for _, _, t in luot) for i, luot in s["theo_cau"].items()}
    cau_thap = sorted(i for i, c in thap.items() if c)
    phan_bo = Counter(thap[i] for i in cau_thap)
    mon_cau = Counter(MON[i] for i in cau_thap)
    mon_luot = Counter()
    dang_luot, dang_cau_thap, hv_luot = Counter(), Counter(DANG_CAU[i] for i in cau_thap), Counter()
    khoi_dang = defaultdict(list)
    for i, luot in s["theo_cau"].items():
        for perm, _, t in luot:
            khoi_dang[DANG_CAU[i]].append(t["khoi"])
            if t["khoi"] < MIN_MASS:
                mon_luot[MON[i]] += 1
                dang_luot[DANG_CAU[i]] += 1
                hv_luot[TEN_PERM[PERMS.index(perm)]] += 1
    acc_dang, acc_dang_loc = {}, {}
    for d in DANG:
        ids = [i for i in s["theo_cau"] if DANG_CAU[i] == d]
        acc_dang[d] = sum(s["pred"][i] == NHAN[i] for i in ids) / len(ids)
        acc_dang_loc[d] = sum(LOC[v][MIN_MASS]["pred"][i] == NHAN[i] for i in ids) / len(ids)
    khoi_thu_1cs = [t["khoi"] for i in CAU_THU if DANG_CAU[i] == DANG[0] for _, _, t in s["theo_cau"][i]]
    con = [i for i in s["theo_cau"] if not thap[i]]
    k_con = sum(s["pred"][i] == NHAN[i] for i in con)
    acc_vt_con = []
    for j in range(4):
        x = [t["dung"] for i in con for _, _, t in s["theo_cau"][i] if t["vt_dung"] == j]
        acc_vt_con.append(sum(x) / len(x))
    chi_dung_con = [0, 0, 0, 0]                            # như so_cau_chi_dung_o_mot_hoan_vi, trên các câu không dính
    for i in con:
        dd = [t["dung"] for _, _, t in s["theo_cau"][i]]
        if sum(dd) == 1:
            chi_dung_con[dd.index(True)] += 1
    RA["khoi"][v] = {
        "so_cau_chi_dung_o_mot_hoan_vi_bo_cac_cau_dinh": chi_dung_con,
        "khoi_tb": s["khoi_tb"], "khoi_trung_vi": s["khoi_trung_vi"], "khoi_nho_nhat": s["khoi_nho_nhat"],
        "luot_duoi_0.1": s["luot_duoi_0.1"], "luot_duoi_0.5": s["luot_duoi_0.5"], "luot_duoi_0.99": s["luot_duoi_0.99"],
        "so_cau_co_luot_duoi_0.5": len(cau_thap), "so_cau_theo_so_luot_thap": {str(k): phan_bo[k] for k in sorted(phan_bo)},
        "cau_thap_theo_mon": dict(mon_cau), "luot_thap_theo_mon": dict(mon_luot),
        "luot_thap_theo_dang": {d: dang_luot[d] for d in DANG}, "cau_thap_theo_dang": {d: dang_cau_thap[d] for d in DANG},
        "luot_thap_theo_hoan_vi": {t: hv_luot[t] for t in TEN_PERM},
        "khoi_tb_theo_dang": {d: tb(khoi_dang[d]) for d in DANG},
        "acc_khu_theo_dang_khong_loc": acc_dang, "acc_khu_theo_dang_min_mass": acc_dang_loc,
        "khoi_nho_nhat_cau_mot_chu_so_trong_100_cau_thu": min(khoi_thu_1cs),
        "acc_khu_bo_han_cac_cau_dinh": k_con / len(con), "so_cau_con_lai": len(con),
        "acc_khu_coi_cac_cau_dinh_la_sai": k_con / N,
        "chenh_vi_tri_bo_cac_cau_dinh": max(acc_vt_con) - min(acc_vt_con),
        "id_cau_thap": cau_thap,
    }
    kiem(sum(phan_bo.values()) == len(cau_thap) and sum(k * c for k, c in phan_bo.items()) == s["luot_duoi_0.5"]
         and sum(dang_luot.values()) == s["luot_duoi_0.5"],
         f"{TEN[v]}: khối TB {s['khoi_tb']:.6f}, trung vị {s['khoi_trung_vi']:.6f}, nhỏ nhất {s['khoi_nho_nhat']:.3g}; "
         f"lượt < 0,1: {s['luot_duoi_0.1']}; < 0,5: {s['luot_duoi_0.5']} (thuộc {len(cau_thap)} câu, số câu theo số lượt thấp "
         f"{dict(sorted(phan_bo.items()))}); < 0,99: {s['luot_duoi_0.99']}")
    if cau_thap:
        dd_dinh = int(median(DO_DAI[i] for i in cau_thap))
        dd_1cs = int(median(DO_DAI[i] for i in NHAN if DANG_CAU[i] == DANG[0]))
        RA["khoi"][v].update({"do_dai_prompt_trung_vi_cau_dinh": dd_dinh, "do_dai_prompt_trung_vi_cau_mot_chu_so": dd_1cs,
                              "so_cau_dinh_trong_100_cau_thu": sum(i in TAP_THU for i in cau_thap)})
        print(f"         độ dài prompt trung vị (ký tự): {dd_dinh} ở {len(cau_thap)} câu dính, {dd_1cs} ở {SO_CAU_DANG[DANG[0]]} câu một chữ số, "
              f"{int(median(do_dai))} ở cả bộ; số câu dính nằm trong 100 câu thử: {sum(i in TAP_THU for i in cau_thap)}")
        print(f"         câu dính theo môn {dict(mon_cau)}; lượt thấp theo môn {dict(mon_luot)}; theo hoán vị {dict(hv_luot)}")
        print(f"         lượt thấp theo dạng phương án {dict((d, dang_luot[d]) for d in DANG)}; câu dính theo dạng {dict((d, dang_cau_thap[d]) for d in DANG)}; "
              f"khối TB theo dạng {dict((d, round(tb(khoi_dang[d]), 4)) for d in DANG)}")
        print(f"         độ chính xác khử thiên lệch theo dạng (không lọc) {dict((d, round(acc_dang[d], 4)) for d in DANG)}; "
              f"với MIN_MASS {dict((d, round(acc_dang_loc[d], 4)) for d in DANG)}")
        print(f"         bỏ hẳn {len(cau_thap)} câu dính: {k_con}/{len(con)} = {k_con / len(con):.4f}; coi {len(cau_thap)} câu đó là sai: "
              f"{k_con}/{N} = {k_con / N:.4f}; chênh vị trí trên {len(con)} câu còn lại {max(acc_vt_con) - min(acc_vt_con):.4f}")
kiem(sum(SO_CAU_DANG.values()) == N,
     f"dạng phương án của {N} câu: {dict((d, SO_CAU_DANG[d]) for d in DANG)}; trong 100 câu thử có "
     f"{RA['dang_phuong_an']['mot_chu_so_trong_100_cau_thu']} câu dạng một chữ số (khối nhỏ nhất của Gemma ở các câu đó "
     f"{RA['khoi']['thu_ba']['khoi_nho_nhat_cau_mot_chu_so_trong_100_cau_thu']:.4f})")
_MOT_CHU_SO_NB05 = re.compile(r"\$?\s*\d\s*\$?\.?")        # biểu thức MOT_CHU_SO của notebook 05, dùng với fullmatch
mot_chu_so_nb05 = {i for i in NHAN if all(_MOT_CHU_SO_NB05.fullmatch(str(o).strip()) for o in PHUONG_AN[i])}
kiem(mot_chu_so_nb05 == {i for i in NHAN if DANG_CAU[i] == DANG[0]},
     f"lớp \"một chữ số\" theo option_format (src/eval/abstain.py) trùng lớp theo biểu thức MOT_CHU_SO của notebook 05 ở cả {N} câu "
     f"({len(mot_chu_so_nb05)} câu)")

# ======================================================================================================
print("\n== E. Lượt thử 100 câu với ba định dạng tiền tố (bảng chọn tiền tố); đối chiếu với generate")


def chu_cai_dau(van_ban):
    """Chữ cái A–D đầu tiên của văn bản generate, bỏ khoảng trắng và ký tự trang trí ở đầu (định nghĩa của notebook 04)."""
    t = van_ban.strip().lstrip("*#([\"' ")
    return t[0] if t and t[0] in CHU else None


BANG_TIEN_TO = {(r["mô hình"], r["tiền tố"]): r for r in doc_csv(os.path.join(DIR04, "so_sanh_tien_to.csv"))}
BANG_THU = {}
for ten_csv in ("tong_hop_thu_100.csv", "tong_hop_thu_100_dapan.csv", "tong_hop_thu_100__dapan_dam.csv"):
    for r in doc_csv(os.path.join(DIR04, ten_csv)):
        BANG_THU[r["lượt chạy"]] = r
THU, RA["thu"] = {}, {}
for v in VAI:
    RA["thu"][v] = {}
    for duoi in TIEN_TO:
        ten_luot = f"{v}__fp16__cyclic{duoi}"
        recs = REC[v][:4 * N_THU] if duoi == "__dapan_dam" else doc_jsonl(os.path.join(DIR04, ten_luot + ".jsonl"))
        khoa = [(r["id"], tuple(r["perm"])) for r in recs]
        lech = soat_truong_suy_ra(recs)
        s = tom_tat(recs)
        THU[(v, duoi)] = s
        ok = khoa == [(i, p) for i in CAU_THU for p in PERMS] and all(r["gold_orig"] == NHAN[r["id"]] for r in recs) \
            and all(lech[k] == 0 for k in ("p_pos", "mass", "pred_pos", "pred_orig", "gold_pos", "correct"))
        st = doc_json(os.path.join(DIR04, ten_luot + "__trang_thai.json"))
        ph = st["sessions"][0]
        ok = ok and (ph["n_questions_requested"], ph["n_new_records"]) == (N_THU, 4 * N_THU) and ph["meta"]["data_sha256"] == SHA_CAU \
            and ph["meta"].get("answer_prefix", "") == TIEN_TO[duoi] \
            and {k: ph["meta"][k] for k in MOI_TRUONG[v]} == MOI_TRUONG[v]
        # ---- đối chiếu với generate: 20 câu đầu, thứ tự gốc ----
        dc = doc_json(os.path.join(DIR04, ten_luot + "__doi_chieu_generate.json"))
        goc = {i: luot[0][2] for i, luot in s["theo_cau"].items()}
        ok_dc = [d["id"] for d in dc] == THU_TU[:N_DOI_CHIEU] \
            and all(d["bo_cham"] == CHU[goc[d["id"]]["vt"]] and d["generate"] == chu_cai_dau(d["van_ban_generate"])
                    and d["khop"] == (d["generate"] == d["bo_cham"]) for d in dc)
        n_khop, n_chu = sum(d["khop"] for d in dc), sum(d["generate"] is not None for d in dc)
        # ---- so với các bảng CSV và tệp tổng hợp của lượt thử ----
        r1 = BANG_TIEN_TO[(MODEL_ID[v], TIEN_TO[duoi] or "(không)")]
        cap = [("khối XS TB", s["khoi_tb"], 3), ("lượt khối XS < 0,1 (%)", 100 * s["luot_duoi_0.1"] / 400, 1),
               ("lượt khối XS < 0,5 (%)", 100 * s["luot_duoi_0.5"] / 400, 1), ("acc khử lệch", s["acc_khu"], 3), ("nhất quán", s["nhat_quan"], 3)]
        ok_csv = r1["số câu"] == "100" and all(abs(float(r1[c]) - x) <= 0.5 * 10 ** -d + 1e-9 for c, x, d in cap) \
            and r1["generate ra chữ cái"] == f"{n_chu}/{len(dc)}" and r1["khớp generate"] == f"{n_khop}/{len(dc)}"
        r2 = BANG_THU[ten_luot]
        cap2 = [("acc gốc", s["acc_goc"], 4), ("acc TB", s["acc_tb"], 4), ("acc std", s["acc_dlc_ddof1"], 4), ("acc khử lệch", s["acc_khu"], 4),
                ("nhất quán", s["nhat_quan"], 4), ("chọn A", s["tan_suat_chon"][0], 3), ("chọn B", s["tan_suat_chon"][1], 3),
                ("chọn C", s["tan_suat_chon"][2], 3), ("chọn D", s["tan_suat_chon"][3], 3), ("chi2", s["chi2"], 2),
                ("khối XS TB", s["khoi_tb"], 3), ("khối XS nhỏ nhất", s["khoi_nho_nhat"], 3)]
        ok_csv = ok_csv and all(abs(float(r2[c]) - x) <= 0.5 * 10 ** -d + 1e-9 for c, x, d in cap2) and r2["khớp generate"] == f"{n_khop}/{len(dc)}"
        kiem(ok and ok_dc and ok_csv,
             f"{TEN[v]}, {TEN_TIEN_TO[duoi]}: 400 lượt = 100 câu đầu × 4; khối TB {s['khoi_tb']:.4f}, nhỏ nhất {s['khoi_nho_nhat']:.3g}, "
             f"< 0,1: {s['luot_duoi_0.1']}/400, < 0,5: {s['luot_duoi_0.5']}/400; khử thiên lệch {s['k_khu']}/100; nhất quán {s['k_nhat_quan']}/100; "
             f"generate ra chữ cái {n_chu}/{len(dc)}, khớp bộ chấm {n_khop}/{len(dc)}; chọn A/B/C/D {[round(100 * x, 1) for x in s['tan_suat_chon']]} % "
             "[trùng bản ghi, tệp đối chiếu và hai bảng CSV]")
        so_tong_hop(s, doc_json(os.path.join(DIR04, ten_luot + "__tong_hop_thu_100.json")), f"{TEN[v]}, {TEN_TIEN_TO[duoi]}: …__tong_hop_thu_100.json trùng số tính lại")
        mon_thap = Counter(MON[i] for i, luot in s["theo_cau"].items() for _, _, t in luot if t["khoi"] < 0.1)
        RA["thu"][v][duoi or "khong"] = {
            **{k: s[k] for k in ("khoi_tb", "khoi_nho_nhat", "luot_duoi_0.1", "luot_duoi_0.5", "k_khu", "acc_khu", "k_nhat_quan", "nhat_quan",
                                 "k_goc", "acc_goc", "acc_tb", "acc_dlc_ddof1", "tan_suat_chon", "dem_chon", "chi2")},
            "generate_so_cau": len(dc), "generate_ra_chu_cai": n_chu, "generate_khop": n_khop,
            "generate_id_lech": [d["id"] for d in dc if not d["khop"]],
            "generate_van_ban_khong_ra_chu_cai": [d["van_ban_generate"] for d in dc if d["generate"] is None],
            "giay_moi_luot": ph["seconds_per_record"], "bat_dau": ph["started_at"], "ket_thuc": ph["ended_at"],
            "giay": ph["seconds"], "luot_duoi_0.1_theo_mon": dict(mon_thap),
            "wilson95_khu": list(wilson(s["k_khu"], N_THU)), "khoi_trung_vi": s["khoi_trung_vi"],
            "generate_viet_in_dam": sum(d["van_ban_generate"].strip().startswith("**") for d in dc),
            "acc_theo_vi_tri_dap_an": s["acc_theo_vi_tri_dap_an"], "chenh_vi_tri": s["chenh_vi_tri"],
        }
RA["id_20_cau_doi_chieu"] = THU_TU[:N_DOI_CHIEU]
RA["thu"]["so_cau_thu_theo_mon"] = dict(sorted(Counter(MON[i] for i in CAU_THU).items()))
RA["thu"]["so_cau_doi_chieu_theo_mon"] = dict(sorted(Counter(MON[i] for i in THU_TU[:N_DOI_CHIEU]).items()))
print(f"         100 câu thử theo môn: {RA['thu']['so_cau_thu_theo_mon']}; 20 câu đối chiếu generate theo môn: {RA['thu']['so_cau_doi_chieu_theo_mon']}")
RA["thu"]["so_cau_doi_dap_an"] = {}
for v in VAI:
    doi = {}
    for a, b in (("", "__dapan_dam"), ("", "__dapan"), ("__dapan", "__dapan_dam")):
        A, B = THU[(v, a)], THU[(v, b)]
        doi[f"{a or 'khong'}|{b}"] = {
            "thu_tu_goc": sum(A["theo_cau"][i][0][2]["goc"] != B["theo_cau"][i][0][2]["goc"] for i in CAU_THU),
            "khu_thien_lech": sum(A["pred"][i] != B["pred"][i] for i in CAU_THU),
            "it_nhat_mot_hoan_vi": sum(any(x[2]["goc"] != y[2]["goc"] for x, y in zip(A["theo_cau"][i], B["theo_cau"][i])) for i in CAU_THU),
        }
    RA["thu"]["so_cau_doi_dap_an"][v] = doi
    x = doi["khong|__dapan_dam"]
    print(f"         {TEN[v]}: không tiền tố so với \"Đáp án: **\": đổi phương án được chọn ở thứ tự gốc {x['thu_tu_goc']}/100 câu; "
          f"đổi dự đoán khử thiên lệch {x['khu_thien_lech']}/100; đổi ở ít nhất một hoán vị {x['it_nhat_mot_hoan_vi']}/100")
dc_int = {}
for che_do in ("int4", "int8"):
    p = os.path.join(DIR04, f"dich__{che_do}__cyclic__dapan_dam__doi_chieu_generate.json")
    if os.path.exists(p):
        dc = doc_json(p)
        dc_int[che_do] = (sum(d["khop"] for d in dc), len(dc), [d["id"] for d in dc] == THU_TU[:N_DOI_CHIEU])
if dc_int:
    RA["doi_chieu_generate_int"] = {k: {"khop": a, "so_cau": b} for k, (a, b, _) in dc_int.items()}
    print(f"         (D4) Qwen3.5-4B INT4, INT8: khớp generate {dict((k, f'{a}/{b}') for k, (a, b, _) in dc_int.items())}, cùng 20 câu: "
          f"{all(c for _, _, c in dc_int.values())}")

# ======================================================================================================
print("\n== F. Notebook 05: Gemma viết thẳng giá trị đáp án ở các lượt khối thấp (dựng lại từ chi_tiet.json)")
BO_DAU = "*#([\"' "


def phan_loai(van_ban):
    """Mô hình mở đầu bằng "chữ cái", "con số" hay "khác" (định nghĩa của notebook 05)."""
    t = van_ban.strip().lstrip(BO_DAU + "$\\{")
    if re.match(r"[A-D](?![A-Za-zÀ-ỹ])", t):
        return "chữ cái"
    if re.match(r"[-−+]?\d", t):
        return "con số"
    return "khác"


def chuan_hoa(s):
    return re.sub(r"[\s$]", "", str(s)).replace("−", "-").rstrip(".")


def vi_tri_theo_gia_tri(van_ban, hien_thi):
    """Vị trí hiển thị của phương án mà văn bản mở đầu bằng đúng nội dung của nó; None nếu không khớp hoặc
    khớp nhập nhằng (định nghĩa của notebook 05)."""
    t = van_ban.strip().lstrip(BO_DAU).replace("−", "-")
    khop = []
    for vt, nd in enumerate(hien_thi):
        c = chuan_hoa(nd)
        if not c:
            continue
        m = re.match(r"[\s$]*" + r"[\s$]*".join(re.escape(ky_tu) for ky_tu in c), t)
        if not m or re.match(r"[0-9A-Za-zÀ-ỹ]|[.,]\d", t[m.end():]):
            continue
        khop.append((len(c), vt))
    if not khop:
        return None
    dai_nhat = max(n for n, _ in khop)
    ung = [vt for n, vt in khop if n == dai_nhat]
    return ung[0] if len(ung) == 1 else None


def so_nguyen_dau(van_ban):
    m = re.match(r"[-−+]?\d+", van_ban.strip().lstrip(BO_DAU + "$\\{").replace("−", "-"))
    return m.group(0) if m else None


CT = doc_json(os.path.join(DIR05, "chi_tiet.json"))
KQ = CT["ket_qua"]
TH05 = doc_json(os.path.join(DIR05, "tong_hop.json"))["tong_hop"]
BG = {(r["id"], tuple(r["perm"])): r for r in REC["thu_ba"]}
G = S["thu_ba"]
NH = {"thấp": [r for r in KQ if r["nhom"] == "thấp"], "đối chứng": [r for r in KQ if r["nhom"] == "đối chứng"]}
tap_thap = {(i, perm) for i, luot in G["theo_cau"].items() for perm, _, t in luot if t["khoi"] < MIN_MASS}
ung_vien = sorted(i for i, luot in G["theo_cau"].items() if DANG_CAU[i] == DANG[0] and all(t["khoi"] >= 0.99 for _, _, t in luot))
mau_doi_chung = sorted(random.Random(SEED).sample(ung_vien, 23))
kiem(len(KQ) == CT["da_xem"] == CT["can_xem"] == 79 and {(r["id"], tuple(r["perm"])) for r in NH["thấp"]} == tap_thap
     and [r["id"] for r in NH["đối chứng"]] == mau_doi_chung and all(tuple(r["perm"]) == PERMS[0] for r in NH["đối chứng"])
     and CT["thong_tin"]["data_sha256"] == SHA_CAU and CT["thong_tin"]["answer_prefix"] == "Đáp án: **"
     and {k: CT["thong_tin"][k] for k in MOI_TRUONG["thu_ba"]} == MOI_TRUONG["thu_ba"],
     f"chi_tiet.json: {len(KQ)} lượt = {len(NH['thấp'])} lượt khối < 0,5 (đúng tập lượt thấp của bản ghi chính, {len({r['id'] for r in NH['thấp']})} câu) + "
     f"{len(NH['đối chứng'])} câu đối chứng ở thứ tự gốc (đúng mẫu seed 12 rút từ {len(ung_vien)} câu một chữ số có cả 4 lượt khối ≥ 0,99); cùng môi trường lượt chính")
lech_logp = max(max(abs(a - b) for a, b in zip(r["logp_chu_cai"], BG[(r["id"], tuple(r["perm"]))]["logp_pos"])) for r in KQ)
lech_khoi = max(abs(r["khoi_do_lai"] - r["khoi_da_ghi"]) for r in KQ)
kiem(all(r["khoi_da_ghi"] == BG[(r["id"], tuple(r["perm"]))]["mass"] for r in KQ) and lech_logp == 0.0 and lech_khoi < 1e-12
     and all(gan(sum(math.exp(x) for x in r["logp_chu_cai"]), r["khoi_do_lai"], 1e-9) for r in KQ)
     and all(r["chu_cai_bo_cham"] == r["chu_cai_da_ghi"] == CHU[tinh_lai(BG[(r["id"], tuple(r["perm"]))])["vt"]] for r in KQ),
     f"đo lại trùng lượt chấm chính: bốn log-xác suất trùng tuyệt đối ở 79/79 lượt (lệch lớn nhất {lech_logp}), "
     f"khối đo lại lệch khối đã ghi nhiều nhất {lech_khoi:.3g}, chữ cái của bộ chấm trùng 79/79")
ok = True
for r in KQ:
    perm = r["perm"]
    hien_thi = [PHUONG_AN[r["id"]][perm[vt]] for vt in range(4)]
    vt_gt = vi_tri_theo_gia_tri(r["van_ban_sinh"], hien_thi)
    ok = ok and r["phuong_an_hien_thi"] == hien_thi and r["kieu"] == phan_loai(r["van_ban_sinh"]) and r["mon"] == MON[r["id"]] \
        and r["dap_an_dung"] == CHU[perm.index(NHAN[r["id"]])] \
        and r["dung_theo_bo_cham"] == (perm[CHU.index(r["chu_cai_bo_cham"])] == NHAN[r["id"]]) \
        and r["chu_cai_theo_gia_tri"] == (None if vt_gt is None else CHU[vt_gt]) \
        and r["dung_theo_gia_tri"] == (None if vt_gt is None else perm[vt_gt] == NHAN[r["id"]])
kiem(ok, "79 lượt: phương án hiển thị, đáp án đúng, kiểu mở đầu, chữ cái đọc theo giá trị và đúng/sai (hai cách đọc) dựng lại từ "
         "eval_main.jsonl và văn bản sinh đều trùng chi_tiet.json")
RA["nb05"] = {}
for nhom, rr in NH.items():
    kieu = Counter(r["kieu"] for r in rr)
    doc_duoc = [r for r in rr if r["kieu"] == "con số" and r["dung_theo_gia_tri"] is not None]
    lech = [r for r in rr if abs(r["khoi_do_lai"] - r["khoi_da_ghi"]) > 0.01
            or not 0.5 <= (r["khoi_do_lai"] + 1e-12) / (r["khoi_da_ghi"] + 1e-12) <= 2]
    t = {"so_luot": len(rr), "so_cau": len({r["id"] for r in rr}), "viet_chu_cai": kieu["chữ cái"], "viet_con_so": kieu["con số"],
         "viet_khac": kieu["khác"], "top1_la_chu_so": sum(r["top"][0]["van_ban"].strip().isdigit() for r in rr),
         "p_top1_trung_vi": round(median(r["top"][0]["p"] for r in rr), 4),
         "con_so_trung_mot_phuong_an": len(doc_duoc), "dung_neu_doc_theo_con_so": sum(r["dung_theo_gia_tri"] for r in doc_duoc),
         "dung_theo_bo_cham_tren_cac_luot_do": sum(r["dung_theo_bo_cham"] for r in doc_duoc),
         "dung_theo_bo_cham": sum(r["dung_theo_bo_cham"] for r in rr), "khoi_do_lai_lech_so_voi_da_ghi": len(lech),
         "chu_cai_khac_luot_cham_chinh": sum(r["chu_cai_bo_cham"] != r["chu_cai_da_ghi"] for r in rr)}
    RA["nb05"][nhom] = t
    kiem(t == TH05[nhom],
         f"nhóm {nhom}: {t['so_luot']} lượt, {t['so_cau']} câu; viết con số {t['viet_con_so']}, chữ cái {t['viet_chu_cai']}, khác {t['viet_khac']}; "
         f"token đứng đầu là chữ số {t['top1_la_chu_so']}; con số trùng đúng một phương án {t['con_so_trung_mot_phuong_an']}, trong đó đọc theo giá trị "
         f"đúng {t['dung_neu_doc_theo_con_so']}, bộ chấm đúng {t['dung_theo_bo_cham_tren_cac_luot_do']}; bộ chấm đúng trên cả nhóm {t['dung_theo_bo_cham']} "
         "[trùng tong_hop.json]")
so = [r for r in NH["thấp"] if r["kieu"] == "con số"]
khac_1234 = [r for r in so if sorted(chuan_hoa(o) for o in r["phuong_an_hien_thi"]) != ["1", "2", "3", "4"]]
# trong đó, các lượt mà cả bốn phương án đều LÀ SỐ (theo biểu thức "số" của option_format); phần còn lại là câu có
# phương án dạng biểu thức, ở đó con số mô hình viết không thể trùng nguyên văn một phương án
khac_1234_la_so = [r for r in khac_1234 if all(_SO.match(str(o).strip()) for o in r["phuong_an_hien_thi"])]
khong_la_so_thu_tu = [r for r in so if so_nguyen_dau(r["van_ban_sinh"]) not in ("1", "2", "3", "4")]
theo_cau05 = defaultdict(list)
for r in NH["thấp"]:
    theo_cau05[r["id"]].append(r)
nhieu = {i: x for i, x in theo_cau05.items() if len(x) >= 2}
du_doc = on_gt = on_tt = doi_so = 0
for i, x in nhieu.items():
    d = [r for r in x if r["kieu"] == "con số" and r["chu_cai_theo_gia_tri"] is not None]
    if len(d) < 2:
        continue
    du_doc += 1
    on_gt += len({r["perm"][CHU.index(r["chu_cai_theo_gia_tri"])] for r in d}) == 1       # cùng một phương án gốc ở mọi lượt
    so_viet = [so_nguyen_dau(r["van_ban_sinh"]) for r in d]
    doi_so += len(set(so_viet)) > 1
    # đọc con số như SỐ THỨ TỰ phương án (1 → A, …, 4 → D): chỉ đọc được khi mọi con số thuộc 1..4
    if all(s_ in ("1", "2", "3", "4") for s_ in so_viet):
        on_tt += len({r["perm"][int(s_) - 1] for r, s_ in zip(d, so_viet)}) == 1
kieu_khac = [r["van_ban_sinh"] for r in NH["thấp"] if r["kieu"] == "khác"]
# chữ cái đầu của văn bản generate (định nghĩa chu_cai_dau của notebook 04) có trùng chữ cái bộ chấm chọn hay không
khop_gen = {nhom: sum(chu_cai_dau(r["van_ban_sinh"]) == r["chu_cai_bo_cham"] for r in rr) for nhom, rr in NH.items()}
print(f"         generate (8 token) mở đầu bằng đúng chữ cái bộ chấm chọn: nhóm đối chứng {khop_gen['đối chứng']}/{len(NH['đối chứng'])} lượt, "
      f"nhóm thấp {khop_gen['thấp']}/{len(NH['thấp'])} lượt")
RA["nb05"]["bo_sung"] = {
    "doi_chung_generate_trung_chu_cai_bo_cham": khop_gen["đối chứng"], "thap_generate_trung_chu_cai_bo_cham": khop_gen["thấp"],
    "luot_viet_con_so_co_tap_phuong_an_khac_1234": len(khac_1234),
    "trong_do_con_so_trung_mot_phuong_an": sum(r["dung_theo_gia_tri"] is not None for r in khac_1234),
    "luot_viet_con_so_bon_phuong_an_la_so_khac_1234": len(khac_1234_la_so),
    "trong_do_con_so_thuoc_tap_phuong_an": sum(r["dung_theo_gia_tri"] is not None for r in khac_1234_la_so),
    "luot_viet_con_so_khong_the_la_so_thu_tu_1_den_4": len(khong_la_so_thu_tu),
    "so_cau_cua_cac_luot_do": len({r["id"] for r in khong_la_so_thu_tu}),
    "luot_thap_o_cau_mot_chu_so": sum(DANG_CAU[r["id"]] == DANG[0] for r in NH["thấp"]),
    "cau_thap_la_cau_mot_chu_so": len({r["id"] for r in NH["thấp"] if DANG_CAU[r["id"]] == DANG[0]}),
    "ti_le_dung_doc_theo_gia_tri": RA["nb05"]["thấp"]["dung_neu_doc_theo_con_so"] / RA["nb05"]["thấp"]["con_so_trung_mot_phuong_an"],
    "ti_le_dung_bo_cham_tren_cac_luot_do": RA["nb05"]["thấp"]["dung_theo_bo_cham_tren_cac_luot_do"] / RA["nb05"]["thấp"]["con_so_trung_mot_phuong_an"],
    "p_top1_nho_nhat_nhom_thap": min(r["top"][0]["p"] for r in NH["thấp"]),
    "n_token_sinh": CT["thong_tin"]["n_token_sinh"], "top_k": CT["thong_tin"]["top_k"],
    "cau_co_tu_2_luot_thap": len(nhieu), "cau_co_tu_2_luot_doc_duoc_theo_gia_tri": du_doc,
    "on_dinh_khi_doc_theo_gia_tri": on_gt, "on_dinh_khi_doc_theo_so_thu_tu": on_tt, "con_so_doi_theo_thu_tu_phuong_an": doi_so,
    "luot_kieu_khac_la_phan_so": sum("frac" in t for t in kieu_khac),
    "khoi_do_lai_lech_lon_nhat": lech_khoi, "logp_lech_lon_nhat": lech_logp,
    "so_cau_ung_vien_doi_chung": len(ung_vien), "khoi_nho_nhat_doi_chung": min(r["khoi_do_lai"] for r in NH["đối chứng"]),
    "luot_thap_theo_mon": dict(Counter(r["mon"] for r in NH["thấp"])),
    "ti_le_cau_mot_chu_so_bi_dinh": RA["khoi"]["thu_ba"]["cau_thap_theo_dang"][DANG[0]] / SO_CAU_DANG[DANG[0]],
}
b = RA["nb05"]["bo_sung"]
print(f"         bổ sung: {b['luot_viet_con_so_co_tap_phuong_an_khac_1234']} lượt viết con số có tập phương án khác {{1,2,3,4}}, trong đó "
      f"{b['luot_viet_con_so_bon_phuong_an_la_so_khac_1234']} lượt có cả bốn phương án là số (con số viết ra thuộc tập phương án ở "
      f"{b['trong_do_con_so_thuoc_tap_phuong_an']} lượt) và {b['luot_viet_con_so_co_tap_phuong_an_khac_1234'] - b['luot_viet_con_so_bon_phuong_an_la_so_khac_1234']} "
      f"lượt có phương án dạng biểu thức; {b['luot_viet_con_so_khong_the_la_so_thu_tu_1_den_4']} lượt ({b['so_cau_cua_cac_luot_do']} câu) viết con số "
      f"không thể là số thứ tự 1–4; {b['cau_co_tu_2_luot_thap']} câu có từ 2 lượt thấp, "
      f"{b['cau_co_tu_2_luot_doc_duoc_theo_gia_tri']} câu có từ 2 lượt đọc được theo giá trị: ổn định khi đọc theo giá trị {b['on_dinh_khi_doc_theo_gia_tri']}, "
      f"khi đọc theo số thứ tự {b['on_dinh_khi_doc_theo_so_thu_tu']}, con số viết ra đổi qua hoán vị {b['con_so_doi_theo_thu_tu_phuong_an']}; "
      f"lượt kiểu \"khác\" là phân số: {b['luot_kieu_khac_la_phan_so']}")

# ======================================================================================================
if "kq01" in TUY_CHON:
    print("\n== G. Notebook 01 (17/11/2026): 10 câu MẪU tự đặt, không tiền tố; chỉ để thử đường ống, không phải kết quả")
    RA["nb01"] = {}
    for v in VAI:
        recs = doc_jsonl(os.path.join(TUY_CHON["kq01"], f"{v}__fp16__cyclic.jsonl"))
        s = tom_tat(recs)
        J = doc_json(os.path.join(TUY_CHON["kq01"], f"{v}__fp16__cyclic__tong_hop.json"))
        dc = doc_json(os.path.join(TUY_CHON["kq01"], f"{v}__fp16__cyclic__doi_chieu.json"))
        ids = sorted(s["theo_cau"])
        la_mau = ids == [f"mau-{k:02d}" for k in range(1, 11)] and not (set(ids) & set(NHAN)) and len(recs) == 40
        ok_dc = len(dc) == 10 and all(d["bo_cham"] == CHU[s["theo_cau"][d["id"]][0][2]["vt"]] and d["generate"] == chu_cai_dau(d["van_ban_generate"])
                                      and d["khop"] == (d["generate"] == d["bo_cham"]) for d in dc) \
            and (J["doi_chieu_generate_khop"], J["doi_chieu_generate_tong"]) == (sum(d["khop"] for d in dc), 10) and J["model_id"] == MODEL_ID[v]
        RA["nb01"][v] = {"n_cau": s["n_cau"], "n_luot": s["n_luot"], "acc_goc": s["acc_goc"], "acc_tb": s["acc_tb"], "acc_khu": s["acc_khu"],
                         "nhat_quan": s["nhat_quan"], "khoi_tb": s["khoi_tb"], "khoi_nho_nhat": s["khoi_nho_nhat"],
                         "generate_khop": sum(d["khop"] for d in dc), "generate_so_cau": len(dc)}
        so_tong_hop(s, J, f"{TEN[v]}: 40 lượt trên 10 câu mẫu (id mau-01…mau-10, không câu nào thuộc eval_main.jsonl: {la_mau}); thứ tự gốc {s['acc_goc']:.2f}, "
                          f"khử thiên lệch {s['acc_khu']:.2f}, khối TB {s['khoi_tb']:.3f}; khớp generate {sum(d['khop'] for d in dc)}/{len(dc)} "
                          f"(tệp đối chiếu nhất quán với bản ghi: {ok_dc}) [trùng …__tong_hop.json]")
        kiem(la_mau and ok_dc, f"{TEN[v]}: dữ liệu của notebook 01 là 10 câu mẫu, tệp đối chiếu generate khớp bản ghi")

# ======================================================================================================
print("\n== H. So với số đã ghi trước đó (ghi chép ngày 27/11/2026) và ở report/sections (thứ tự nhap / dich / thu_ba)")


def bo_ba(ten, cu, moi, d, nguon="ghi chép 27/11"):
    so_cu(all(khop_tron(m, c, d) for m, c in zip(moi, cu)),
          f"{ten} [{nguon}]: đã ghi {' / '.join(tron(c, d) for c in cu)}; tính lại {' / '.join(tron(m, d) for m in moi)} "
          f"(đủ chữ số: {' / '.join(f'{m:.6g}' for m in moi)})")


C, K, TT = RA["chinh"], RA["khoi"], RA["trang_thai"]
bo_ba("độ chính xác ở thứ tự gốc", [0.465, 0.698, 0.582], [C[v]["acc_goc"] for v in VAI], 3)
bo_ba("trung bình độ chính xác qua 4 hoán vị", [0.467, 0.695, 0.578], [C[v]["acc_tb"] for v in VAI], 3)
bo_ba("độ lệch chuẩn qua 4 hoán vị, ddof = 1", [0.004, 0.004, 0.004], [C[v]["acc_dlc_ddof1"] for v in VAI], 3)
print(f"         (với ddof = 0 sẽ là {' / '.join(tron(C[v]['acc_dlc_ddof0'], 3) for v in VAI)}: con số 0,004 là của ddof = 1)")
bo_ba("độ chính xác khử thiên lệch, không lọc khối", [0.499, 0.724, 0.600], [C[v]["acc_khu"] for v in VAI], 3)
bo_ba("độ chính xác khử thiên lệch, MIN_MASS = 0,5", [0.499, 0.724, 0.599], [C[v]["min_mass"]["acc"] for v in VAI], 3, "D3_danh_gia.tex")
bo_ba("tỉ lệ nhất quán qua 4 hoán vị", [0.283, 0.593, 0.493], [C[v]["nhat_quan"] for v in VAI], 3)
for v, cu in zip(VAI, ([24.4, 23.7, 38.1, 13.8], [29.1, 29.5, 23.3, 18.1], [25.8, 29.0, 25.6, 19.5])):
    moi = [100 * x for x in C[v]["tan_suat_chon"]]
    so_cu(all(khop_tron(m, c, 1) for m, c in zip(moi, cu)),
          f"tần suất chọn A–B–C–D (%), {TEN[v]} [bàn giao cũ]: đã ghi {cu}; tính lại {[float(tron(m, 1)) for m in moi]}")
bo_ba("chênh độ chính xác theo vị trí của đáp án đúng", [0.305, 0.154, 0.122], [C[v]["chenh_vi_tri"] for v in VAI], 3)
bo_ba("chênh theo vị trí, làm tròn 2 chữ số", [0.31, 0.15, 0.12], [C[v]["chenh_vi_tri"] for v in VAI], 2, "D2_ghi_nho.tex")
so_cu(khop_tron(K["thu_ba"]["chenh_vi_tri_bo_cac_cau_dinh"], 0.122, 3) and K["thu_ba"]["so_cau_con_lai"] == 5690,
      f"chênh vị trí của Gemma trên 5 690 câu (bỏ 23 câu dính) [bảng D2(a), D2_ghi_nho.tex]: đã ghi 0.122; tính lại "
      f"{tron(K['thu_ba']['chenh_vi_tri_bo_cac_cau_dinh'], 3)} trên {K['thu_ba']['so_cau_con_lai']} câu")
bo_ba("khi-bình phương của tần suất chọn vị trí", [2747, 798, 435], [C[v]["chi2"] for v in VAI], 0)
bo_ba("khối xác suất trung bình", [0.9994, 0.9997, 0.9971], [C[v]["khoi_tb"] for v in VAI], 4)
bo_ba("khối xác suất nhỏ nhất (hai mô hình Qwen)", [0.960, 0.974], [C[v]["khoi_nho_nhat"] for v in VAI[:2]], 3)
so_cu(f"{C['thu_ba']['khoi_nho_nhat']:.1e}" == "8.6e-09", f"khối xác suất nhỏ nhất của Gemma [bàn giao cũ]: đã ghi 8.6e-9; tính lại {C['thu_ba']['khoi_nho_nhat']:.4g}")
g = K["thu_ba"]
so_cu((g["luot_duoi_0.1"], g["luot_duoi_0.5"], g["so_cau_co_luot_duoi_0.5"], g["so_cau_theo_so_luot_thap"].get("4"), g["so_cau_theo_so_luot_thap"].get("1"),
       g["luot_duoi_0.99"]) == (47, 56, 23, 8, 9, 194),
      f"Gemma [bàn giao cũ]: 47 lượt < 0,1; 56 lượt < 0,5 thuộc 23 câu (8 câu thấp cả bốn, 9 câu thấp một hoán vị); 194 lượt < 0,99. Tính lại: "
      f"{g['luot_duoi_0.1']}; {g['luot_duoi_0.5']} thuộc {g['so_cau_co_luot_duoi_0.5']} câu {g['so_cau_theo_so_luot_thap']}; {g['luot_duoi_0.99']}")
so_cu(g["cau_thap_theo_mon"] == {"Hóa học": 10, "Sinh học": 7, "Toán": 6},
      f"Gemma, câu dính theo môn [bàn giao cũ]: Hóa 10, Sinh 7, Toán 6. Tính lại: {g['cau_thap_theo_mon']}")
so_cu((SO_CAU_DANG[DANG[0]], SO_CAU_DANG[DANG[1]], SO_CAU_DANG[DANG[2]]) == (317, 405, 4991)
      and [g["luot_thap_theo_dang"][d] for d in DANG] == [49, 4, 3] and khop_tron(g["khoi_tb_theo_dang"][DANG[0]], 0.953, 3),
      f"dạng phương án [bàn giao cũ]: một chữ số 317 câu chiếm 49/56 lượt thấp, khối TB 0.953; số khác 405 câu, 4 lượt; không phải số 4 991 câu, 3 lượt. "
      f"Tính lại: {dict((d, SO_CAU_DANG[d]) for d in DANG)}; lượt thấp {g['luot_thap_theo_dang']}; khối TB nhóm một chữ số {g['khoi_tb_theo_dang'][DANG[0]]:.4f}")
so_cu(RA["dang_phuong_an"]["mot_chu_so_trong_100_cau_thu"] == 7 and g["khoi_nho_nhat_cau_mot_chu_so_trong_100_cau_thu"] >= 0.97,
      f"100 câu thử có 7 câu dạng một chữ số, khối ≥ 0,97 [bàn giao cũ]. Tính lại: {RA['dang_phuong_an']['mot_chu_so_trong_100_cau_thu']} câu, "
      f"khối nhỏ nhất {g['khoi_nho_nhat_cau_mot_chu_so_trong_100_cau_thu']:.4f}")
so_cu(khop_tron(C["thu_ba"]["acc_khu"], 0.5997, 4) and khop_tron(C["thu_ba"]["min_mass"]["acc_bo_cau_khong_tra_loi"], 0.6000, 4)
      and khop_tron(g["acc_khu_bo_han_cac_cau_dinh"], 0.6000, 4) and khop_tron(g["acc_khu_coi_cac_cau_dinh_la_sai"], 0.5976, 4),
      f"độ nhạy của Gemma [bàn giao cũ]: 0.5997 (giữ nguyên) / 0.6000 (bỏ 56 lượt thấp, hoặc bỏ hẳn 23 câu) / 0.5976 (coi 23 câu là sai). Tính lại: "
      f"{C['thu_ba']['acc_khu']:.4f} / {C['thu_ba']['min_mass']['acc_bo_cau_khong_tra_loi']:.4f} (bỏ lượt thấp, bỏ 8 câu không còn lượt khỏi mẫu số) và "
      f"{g['acc_khu_bo_han_cac_cau_dinh']:.4f} (bỏ hẳn 23 câu) / {g['acc_khu_coi_cac_cau_dinh_la_sai']:.4f}")
so_cu([tron(C["thu_ba"]["acc_khu"], 4), tron(C["thu_ba"]["min_mass"]["acc"], 4), tron(C["thu_ba"]["nguong_0.9"]["acc"], 4)] == ["0.5997", "0.5992", "0.5985"],
      f"độ nhạy theo ngưỡng của Gemma [D3_danh_gia.tex]: không lọc 0.5997, ngưỡng 0,5 là 0.5992, ngưỡng 0,9 là 0.5985. Tính lại: "
      f"{C['thu_ba']['acc_khu']:.4f} / {C['thu_ba']['min_mass']['acc']:.4f} / {C['thu_ba']['nguong_0.9']['acc']:.4f}")
so_cu((C["thu_ba"]["min_mass"]["luot_bi_loai"], C["thu_ba"]["min_mass"]["cau_khong_tra_loi"]) == (56, 8)
      and all(C[v]["min_mass"]["luot_bi_loai"] == 0 for v in VAI[:2]),
      "quy tắc MIN_MASS chỉ đụng tới Gemma: 56 lượt bị loại, 8 câu không còn lượt nào [D3_danh_gia.tex]. Tính lại: "
      f"{[C[v]['min_mass']['luot_bi_loai'] for v in VAI]} lượt, {[C[v]['min_mass']['cau_khong_tra_loi'] for v in VAI]} câu")
loi = [100 * C[v]["loi_khu_min_mass_so_voi_thu_tu_goc"] for v in VAI]
so_cu(tron(min(loi), 1) == "1.7" and tron(max(loi), 1) == "3.4",
      f"khử thiên lệch thêm 1,7 đến 3,4 điểm phần trăm so với thứ tự gốc [D3_danh_gia.tex]. Tính lại (MIN_MASS): {[round(x, 2) for x in loi]}")
bo_ba("độ chính xác đổi khi bỏ 100 câu thử", [0.0009, 0.0011, 0.0007],
      [C[v]["acc_min_mass_bo_100_cau_thu"] - C[v]["min_mass"]["acc"] for v in VAI], 4, "D3_danh_gia.tex")
bo_ba("khoảng Wilson 95% của độ chính xác khử thiên lệch (MIN_MASS), cận dưới", [0.486, 0.712, 0.586],
      [C[v]["wilson95_khu_min_mass"][0] for v in VAI], 3, "D3_danh_gia.tex")
bo_ba("khoảng Wilson 95% của độ chính xác khử thiên lệch (MIN_MASS), cận trên", [0.512, 0.735, 0.612],
      [C[v]["wilson95_khu_min_mass"][1] for v in VAI], 3, "D3_danh_gia.tex")
chi_goc = [C["nhap"]["so_cau_chi_dung_o_mot_hoan_vi"], C["dich"]["so_cau_chi_dung_o_mot_hoan_vi"],
           K["thu_ba"]["so_cau_chi_dung_o_mot_hoan_vi_bo_cac_cau_dinh"]]
so_cu([x[0] for x in chi_goc] == [374, 187, 225]
      and [(min(x[1:]), max(x[1:])) for x in chi_goc] == [(347, 384), (153, 175), (205, 215)],
      "số câu CHỈ đúng ở thứ tự gốc 374 / 187 / 225; chỉ đúng ở một thứ tự đã xoay 347–384 / 153–175 / 205–215 [D2_ghi_nho.tex; Gemma trên 5 690 câu]. "
      f"Tính lại (ABCD/BCDA/CDAB/DABC): {chi_goc[0]} / {chi_goc[1]} / {chi_goc[2]}; Gemma trên cả 5 713 câu: {C['thu_ba']['so_cau_chi_dung_o_mot_hoan_vi']}")
bo_ba("Gemma: độ chính xác khử thiên lệch theo dạng phương án (một chữ số / số khác / không phải số)", [0.404, 0.360, 0.632],
      [g["acc_khu_theo_dang_khong_loc"][d] for d in DANG], 3)
n5, b5 = RA["nb05"]["thấp"], RA["nb05"]["bo_sung"]
so_cu((n5["viet_con_so"], n5["viet_chu_cai"], n5["viet_khac"], b5["luot_kieu_khac_la_phan_so"], n5["top1_la_chu_so"], RA["nb05"]["đối chứng"]["viet_chu_cai"])
      == (54, 1, 1, 1, 49, 23),
      f"notebook 05 [bàn giao cũ]: viết con số 54/56, phân số 1, chữ cái 1; token đứng đầu là chữ số 49 lượt; đối chứng viết chữ cái 23/23. Tính lại: "
      f"{n5['viet_con_so']}, {b5['luot_kieu_khac_la_phan_so']}, {n5['viet_chu_cai']}; {n5['top1_la_chu_so']}; {RA['nb05']['đối chứng']['viet_chu_cai']}/23")
so_cu((n5["dung_neu_doc_theo_con_so"], n5["dung_theo_bo_cham_tren_cac_luot_do"], n5["con_so_trung_mot_phuong_an"]) == (24, 15, 52),
      f"notebook 05 [bàn giao cũ]: đọc theo giá trị đúng 24/52, bộ chấm đúng 15/52. Tính lại: {n5['dung_neu_doc_theo_con_so']}/{n5['con_so_trung_mot_phuong_an']}, "
      f"{n5['dung_theo_bo_cham_tren_cac_luot_do']}/{n5['con_so_trung_mot_phuong_an']}")
so_cu((b5["cau_co_tu_2_luot_doc_duoc_theo_gia_tri"], b5["on_dinh_khi_doc_theo_gia_tri"], b5["on_dinh_khi_doc_theo_so_thu_tu"], b5["con_so_doi_theo_thu_tu_phuong_an"])
      == (13, 6, 0, 7),
      f"notebook 05 [bàn giao cũ]: đọc theo giá trị ổn định 6/13 câu, theo số thứ tự 0/13, con số đổi theo thứ tự phương án 7/13. Tính lại: "
      f"{b5['on_dinh_khi_doc_theo_gia_tri']}/{b5['cau_co_tu_2_luot_doc_duoc_theo_gia_tri']}, {b5['on_dinh_khi_doc_theo_so_thu_tu']}/"
      f"{b5['cau_co_tu_2_luot_doc_duoc_theo_gia_tri']}, {b5['con_so_doi_theo_thu_tu_phuong_an']}/{b5['cau_co_tu_2_luot_doc_duoc_theo_gia_tri']}")
so_cu(b5["luot_viet_con_so_bon_phuong_an_la_so_khac_1234"] == 18 and b5["trong_do_con_so_thuoc_tap_phuong_an"] == 18,
      "notebook 05 [bàn giao cũ]: \"ở 18 lượt có tập phương án khác {1, 2, 3, 4}, con số luôn thuộc tập phương án\". Tính lại: "
      f"{b5['luot_viet_con_so_bon_phuong_an_la_so_khac_1234']} lượt viết con số mà bốn phương án là số và khác {{1,2,3,4}}, con số thuộc tập phương án ở "
      f"{b5['trong_do_con_so_thuoc_tap_phuong_an']} lượt (kể cả câu có phương án dạng biểu thức thì là "
      f"{b5['luot_viet_con_so_co_tap_phuong_an_khac_1234']} lượt, trùng đúng một phương án ở {b5['trong_do_con_so_trung_mot_phuong_an']})")
so_cu(RA["nb05"]["thấp"]["so_cau"] == 23 and b5["cau_thap_la_cau_mot_chu_so"] == 20 and b5["so_cau_ung_vien_doi_chung"] == 249,
      "notebook 05 đã chạy in: câu có phương án một chữ số 20/23; đối chứng rút từ 249 câu. Tính lại: "
      f"{b5['cau_thap_la_cau_mot_chu_so']}/{RA['nb05']['thấp']['so_cau']}; {b5['so_cau_ung_vien_doi_chung']} câu")
so_cu(lech_khoi <= 2.3e-16 and lech_logp == 0.0, f"notebook 05 [bàn giao cũ]: khối đo lại trùng tới 1e-16, chữ cái trùng 79/79. Tính lại: lệch lớn nhất {lech_khoi:.3g}")
T_ = RA["thu"]
for v, cu in zip(VAI, ([0.935, 0.831, 0.999], [0.997, 0.731, 1.000], [0.682, 0.999, 1.000])):
    moi = [T_[v][k]["khoi_tb"] for k in ("khong", "__dapan", "__dapan_dam")]
    so_cu(all(khop_tron(m, c, 3) for m, c in zip(moi, cu)),
          f"lượt thử, khối TB (không tiền tố / \"Đáp án:\" / \"Đáp án: **\"), {TEN[v]} [bàn giao cũ]: đã ghi {cu}; tính lại {[float(tron(m, 3)) for m in moi]} "
          f"(đủ chữ số: {[round(m, 5) for m in moi]})")
so_cu(all((T_[v]["__dapan_dam"]["generate_khop"], T_[v]["__dapan_dam"]["generate_so_cau"]) == (20, 20) for v in VAI),
      f"lượt thử với \"Đáp án: **\": bộ chấm khớp generate 20/20 ở cả ba [bàn giao cũ]. Tính lại: "
      f"{[str(T_[v]['__dapan_dam']['generate_khop']) + '/' + str(T_[v]['__dapan_dam']['generate_so_cau']) for v in VAI]}")
bo_ba("lượt thử, độ chính xác khử thiên lệch trên 100 câu với \"Đáp án: **\"", [0.45, 0.66, 0.56], [T_[v]["__dapan_dam"]["acc_khu"] for v in VAI], 2)
x = T_["so_cau_doi_dap_an"]["nhap"]["khong|__dapan_dam"]
so_cu(x["thu_tu_goc"] == 59,
      f"Qwen3.5-0.8B đổi đáp án ở 59/100 câu khi đổi định dạng [bàn giao cũ]. Tính lại: {x['thu_tu_goc']}/100 là số câu đổi phương án được chọn Ở THỨ TỰ GỐC giữa "
      f"không tiền tố và \"Đáp án: **\"; dự đoán khử thiên lệch chỉ đổi ở {x['khu_thien_lech']}/100 câu")
so_cu(tron(100 * T_["nhap"]["khong"]["tan_suat_chon"][0], 0) == "67" and tron(100 * T_["nhap"]["__dapan_dam"]["tan_suat_chon"][2], 0) == "39",
      f"Qwen3.5-0.8B, hướng thiên lệch đổi: A 67% → C 39% [bàn giao cũ]. Tính lại trên 100 câu thử: chọn A {100 * T_['nhap']['khong']['tan_suat_chon'][0]:.2f}% "
      f"(không tiền tố) → chọn C {100 * T_['nhap']['__dapan_dam']['tan_suat_chon'][2]:.2f}% (\"Đáp án: **\")")
so_cu(tron(100 * T_["thu_ba"]["khong"]["luot_duoi_0.1"] / 400, 0) == "30",
      f"không tiền tố: Gemma bắt đầu bằng lời giải ở khoảng 30% lượt chấm [bàn giao cũ]. Tính lại: {T_['thu_ba']['khong']['luot_duoi_0.1']}/400 = "
      f"{100 * T_['thu_ba']['khong']['luot_duoi_0.1'] / 400:.2f}% lượt có khối < 0,1 (theo môn: {T_['thu_ba']['khong']['luot_duoi_0.1_theo_mon']}); "
      f"generate không ra chữ cái ở {20 - T_['thu_ba']['khong']['generate_ra_chu_cai']}/20 câu")
nua_rong = [(T_[v]["__dapan_dam"]["wilson95_khu"][1] - T_[v]["__dapan_dam"]["wilson95_khu"][0]) / 2 for v in VAI]
so_cu(all(tron(x, 1) == "0.1" for x in nua_rong),
      f"lượt thử: khoảng tin cậy của độ chính xác trên 100 câu rộng khoảng ±0,10 [bàn giao cũ]. Tính lại: nửa độ rộng khoảng Wilson 95% = "
      f"{' / '.join(f'{x:.4f}' for x in nua_rong)}")
so_cu([T_[v]["__dapan"]["generate_viet_in_dam"] > 0 for v in VAI] == [True, True, False],
      "tiền tố \"Đáp án:\": hai mô hình Qwen viết chữ cái in đậm, Gemma thì không [bàn giao cũ]. Tính lại trên 20 câu đối chiếu: generate mở đầu bằng \"**\" ở "
      f"{' / '.join(str(T_[v]['__dapan']['generate_viet_in_dam']) for v in VAI)} câu; khớp bộ chấm "
      f"{' / '.join(str(T_[v]['__dapan']['generate_khop']) for v in VAI)} trên 20")
uoc_luong = sum(T_[v]["khong"]["giay_moi_luot"] for v in VAI) * 4 * N / 60
so_cu(125 <= uoc_luong < 135,
      f"lượt thử không tiền tố: ước lượng thời gian chấm cả bộ khoảng 130 phút [bàn giao cũ]. Tính lại: tổng giây mỗi lượt của ba mô hình × {4 * N} lượt = "
      f"{uoc_luong:.1f} phút; lượt chính thật sự chấm hết {sum(TT[v]['phut'] for v in VAI):.1f} phút")
bo_ba("lượt thử không tiền tố, giây mỗi lượt", [0.084, 0.161, 0.103], [T_[v]["khong"]["giay_moi_luot"] for v in VAI], 3)
bo_ba("lượt chính, giây mỗi lượt", [0.092, 0.167, 0.109], [TT[v]["giay_moi_luot_tinh_lai"] for v in VAI], 3)
bo_ba("lượt chính, thời gian chấm (phút)", [34, 62, 41], [TT[v]["phut"] for v in VAI], 0)
so_cu(TT["nhap"]["phien_chinh"]["started_at"][11:16] == "19:21" and TT["thu_ba"]["phien_chinh"]["ended_at"][11:16] == "21:40",
      f"cả lượt từ 02:21 đến 04:40 giờ Việt Nam ngày 27/11 [bàn giao cũ]. Tệp trạng thái (UTC): {TT['nhap']['phien_chinh']['started_at']} → "
      f"{TT['thu_ba']['phien_chinh']['ended_at']}")
so_cu(RA["tong_so_luot_ba_mo_hinh"] == 68556, f"tổng số lượt chấm của ba mô hình [bàn giao cũ]: 68 556. Tính lại: {RA['tong_so_luot_ba_mo_hinh']}")

# ======================================================================================================
print("\n== I. Đối chiếu với thư viện chuẩn ngay trên máy này (scipy), trên số đo của lượt chấm chính")
try:
    import numpy as _np
    import scipy as _scipy
    from scipy import special as _special
    from scipy import stats as _stats
except Exception as _e:                                   # máy không có scipy/numpy: bỏ qua mục này, không tính là hỏng
    _scipy = None
    print(f"         BỎ QUA: không nạp được scipy/numpy ({type(_e).__name__}); mục này không được kiểm")
if _scipy is not None:
    RA["scipy"] = {"scipy": _scipy.__version__, "numpy": _np.__version__, "python": sys.version.split()[0]}
    for v in VAI:
        s = S[v]
        kq = _stats.chisquare(s["dem_chon"])              # mặc định: so với phân bố đều, bậc tự do = 4 − 1 = 3
        LP = _np.array([r["logp_pos"] for r in REC[v]], dtype=_np.float64)
        lech_khoi = float(_np.max(_np.abs(_np.exp(_special.logsumexp(LP, axis=1)) - _np.array([r["mass"] for r in REC[v]]))))
        lech_p = float(_np.max(_np.abs(_special.softmax(LP, axis=1) - _np.array([r["p_pos"] for r in REC[v]]))))
        lech_chi2 = abs(float(kq.statistic) - s["chi2"])
        ok = lech_chi2 <= 1e-9 * s["chi2"] and math.isclose(float(kq.pvalue), s["chi2_p"], rel_tol=1e-9, abs_tol=1e-300) \
            and math.isclose(float(_stats.chi2.sf(s["chi2"], 3)), s["chi2_p"], rel_tol=1e-9, abs_tol=1e-300) \
            and lech_khoi <= 1e-12 and lech_p <= 1e-12
        RA["scipy"][v] = {"chi2_scipy": float(kq.statistic), "p_scipy": float(kq.pvalue), "lech_chi2": lech_chi2,
                          "lech_khoi_lon_nhat": lech_khoi, "lech_p_lon_nhat": lech_p}
        kiem(ok, f"{TEN[v]}: scipy.stats.chisquare trên số lượt chọn A/B/C/D cho {float(kq.statistic):.6f} (lệch {lech_chi2:.3g} so với số tự tính), "
                 f"p = {float(kq.pvalue):.6g} (tự tính {s['chi2_p']:.6g}); exp(logsumexp(logp_pos)) lệch trường mass nhiều nhất {lech_khoi:.3g}; "
                 f"softmax(logp_pos) lệch trường p_pos nhiều nhất {lech_p:.3g} trên {len(REC[v])} lượt")

# ======================================================================================================
def doc_notebook(p):
    """Đọc một notebook như JSON: số ô, số thứ tự chạy của các ô mã, số đầu ra lỗi, chữ đã in của từng ô mã, mã nguồn."""
    nb = doc_json(p)
    o_ma = [c for c in nb["cells"] if c["cell_type"] == "code"]

    def chu_da_in(c):
        t = []
        for o in c.get("outputs", []):
            if o.get("output_type") == "stream":
                t.append("".join(o.get("text", [])))
            elif "data" in o and "text/plain" in o["data"]:
                t.append("".join(o["data"]["text/plain"]))
        return "".join(t)

    moc = [c.get("metadata", {}).get("executionInfo", {}).get("timestamp") for c in o_ma]
    return {"o": [(c["cell_type"], "".join(c.get("source", []))) for c in nb["cells"]],
            "dem": [c.get("execution_count") for c in o_ma],
            "loi": sum(o.get("output_type") == "error" for c in o_ma for o in c.get("outputs", [])),
            "ra": [chu_da_in(c) for c in o_ma], "nguon": ["".join(c.get("source", [])) for c in o_ma],
            "moc_ms": [m for m in moc if m is not None]}


def gio_utc(ms):
    import datetime as _dt
    return _dt.datetime.fromtimestamp(ms / 1000, _dt.timezone.utc).isoformat(timespec="seconds")


def so_voi_repo(nb, ten_tep):
    """So mã và chữ của notebook đã chạy với bản trong repo. Trả về (có so không, danh sách dòng khác nhau)."""
    if "repo" not in TUY_CHON:
        return False, []
    goc = doc_notebook(os.path.join(TUY_CHON["repo"], "notebooks", ten_tep))["o"]
    if len(goc) != len(nb["o"]):
        return True, [f"số ô khác nhau: {len(nb['o'])} và {len(goc)}"]
    khac = []
    for (la, a), (lb, b) in zip(nb["o"], goc):
        if la != lb:
            khac.append("loại ô khác nhau")
        for x, y in zip(a.splitlines(), b.splitlines()):
            if x != y:
                khac.append(f"{x.strip()[:60]} ≠ {y.strip()[:60]}")
        if len(a.splitlines()) != len(b.splitlines()):
            khac.append("số dòng khác nhau")
    return True, khac


if any(k in TUY_CHON for k in ("nb04", "nb05", "nb01")):
    print("\n== K. Đầu ra của các notebook đã chạy (bản tải từ Drive)")
    RA["notebook"] = {}
if "nb04" in TUY_CHON:
    nb = doc_notebook(TUY_CHON["nb04"])
    co_so, khac = so_voi_repo(nb, "04_cham_chinh_du_lieu_that.ipynb")
    tat_ca = "\n".join(nb["ra"])
    da_chay = [d for d in nb["dem"] if d is not None]
    kiem(nb["loi"] == 0 and len(da_chay) == len(nb["dem"]) and da_chay == sorted(da_chay)
         and any("N_QUESTIONS = None" in x and 'ANSWER_PREFIX = "Đáp án: **"' in x and "N_CHECK_GENERATE = 20" in x for x in nb["nguon"])
         and (not co_so or (len(khac) == 1 and "N_QUESTIONS = None" in khac[0] and "N_QUESTIONS = 100" in khac[0])),
         f"notebook 04 v3: {len(nb['dem'])} ô mã đều đã chạy, theo thứ tự {nb['dem']}, không ô nào lỗi; cấu hình N_QUESTIONS = None (cả bộ), "
         f"tiền tố \"Đáp án: **\", N_CHECK_GENERATE = 20" + ("; so với bản trong repo chỉ khác đúng một dòng: " + "; ".join(khac) if co_so else "; (không so với repo)"))
    can_co = ["33 passed", f"{N} câu hỏi", "Theo môn: " + str(theo_mon), "Theo năm: " + str(theo_nam),
              "Câu không hoán vị được (chỉ chấm thứ tự gốc): 0",
              f"Độ dài prompt (ký tự): trung vị {int(median(do_dai))}, phân vị 95% {int(phan_vi(do_dai, 0.95))}, lớn nhất {max(do_dai)}",
              f"{N} câu, {4 * N} lượt chấm mỗi mô hình, {12 * N} lượt cho 3 lượt chạy"] + [str(x) for x in MOI_TRUONG["nhap"].values()]
    for v in VAI:
        chinh = RA["trang_thai"][v]["phien_chinh"]
        can_co += ["Token chữ cái: " + str(RA["trang_thai"][v]["letter_tokens"]), f"Tốc độ phiên này: {chinh['seconds_per_record']:.3f} giây/lượt"]
        can_co += [f"{S[v]['acc_goc']:.4f}", f"{S[v]['acc_tb']:.4f}", f"{S[v]['acc_dlc_ddof1']:.4f}", f"{S[v]['acc_khu']:.4f}",
                   f"{S[v]['nhat_quan']:.4f}", f"{S[v]['chi2']:.2f}"]
    thieu = [x for x in can_co if x not in tat_ca]
    kiem(not thieu and tat_ca.count(f"Đã có {4 * N}/{4 * N} lượt chấm của lần chạy này") == 3,
         f"notebook 04 v3 đã in đúng {len(can_co)} chuỗi tính lại được: \"33 passed\", môi trường, số câu theo môn và theo năm, độ dài prompt, "
         "token chữ cái và tốc độ của ba mô hình, sáu số chính của bảng tổng hợp mỗi mô hình" + (f"; THIẾU: {thieu}" if thieu else ""))
    duoi_qwen = "'<|im_start|>', 'assistant', 'Ċ', '<think>', 'ĊĊ', '</think>', 'ĊĊ'"
    duoi_gemma = "'<|turn>', 'model', '\\n'"
    kiem(tat_ca.count(duoi_qwen) == 2 and tat_ca.count(duoi_gemma) == 1 and tat_ca.count("':', 'Ġ**']") == 2 and tat_ca.count("':', '▁**']") == 1,
         "notebook 04 v3: đuôi prompt của hai mô hình Qwen là phần mở lượt trả lời với khối <think> rỗng đã đóng (chế độ suy nghĩ tắt), của Gemma là "
         "'<|turn>', 'model'; cả ba kết thúc bằng các token của tiền tố, token cuối là '**'")
    RA["notebook"]["04_v3"] = {"so_o_ma": len(nb["dem"]), "thu_tu_chay": nb["dem"], "so_loi": nb["loi"],
                               "bat_dau_utc": gio_utc(min(nb["moc_ms"])) if nb["moc_ms"] else None,
                               "ket_thuc_utc": gio_utc(max(nb["moc_ms"])) if nb["moc_ms"] else None,
                               "so_test_dat": 33, "khac_repo": khac if co_so else None}
if "nb05" in TUY_CHON:
    nb = doc_notebook(TUY_CHON["nb05"])
    co_so, khac = so_voi_repo(nb, "05_kiem_tra_khoi_thap_gemma.ipynb")
    tat_ca = "\n".join(nb["ra"])
    g = RA["khoi"]["thu_ba"]
    can_co = [f"Nhóm thấp (khối < {MIN_MASS}): {g['luot_duoi_0.5']} lượt thuộc {g['so_cau_co_luot_duoi_0.5']} câu",
              "số hoán vị bị thấp trên mỗi câu: " + str({int(k): c for k, c in g["so_cau_theo_so_luot_thap"].items()}),
              "theo môn: " + str(dict(sorted(g["cau_thap_theo_mon"].items()))),
              f"câu có phương án một chữ số: {g['cau_thap_theo_dang'][DANG[0]]} / {g['so_cau_co_luot_duoi_0.5']}",
              f"Nhóm đối chứng: 23 câu, lấy ngẫu nhiên từ {len(ung_vien)} câu", "Đã xem 79/79 lượt"] + [str(x) for x in MOI_TRUONG["thu_ba"].values()]
    thieu = [x for x in can_co if x not in tat_ca]
    kiem(nb["loi"] == 0 and nb["dem"] == [1, 2, 3, 4, 5] and not thieu and (not co_so or not khac),
         f"notebook 05: 5 ô mã chạy theo thứ tự {nb['dem']}, không lỗi; đã in đúng {len(can_co)} chuỗi tính lại được (56 lượt thuộc 23 câu, phân bố theo số "
         "lượt thấp và theo môn, 20/23 câu một chữ số, đối chứng rút từ 249 câu, môi trường)"
         + ("; mã trùng bản trong repo" if co_so and not khac else "") + (f"; THIẾU: {thieu}" if thieu else "") + (f"; KHÁC REPO: {khac}" if khac else ""))
    RA["notebook"]["05"] = {"so_o_ma": len(nb["dem"]), "thu_tu_chay": nb["dem"], "so_loi": nb["loi"],
                            "bat_dau_utc": gio_utc(min(nb["moc_ms"])) if nb["moc_ms"] else None,
                            "ket_thuc_utc": gio_utc(max(nb["moc_ms"])) if nb["moc_ms"] else None, "khac_repo": khac if co_so else None}
if "nb01" in TUY_CHON:
    nb = doc_notebook(TUY_CHON["nb01"])
    co_so, khac = so_voi_repo(nb, "01_A1_danh_gia_trac_nghiem.ipynb")
    tat_ca = "\n".join(nb["ra"])
    nguon = "\n".join(nb["nguon"])
    da_chay = [d for d in nb["dem"] if d is not None]
    kiem(nb["loi"] == 0 and "15 passed" in tat_ca and 'data" / "samples" / "mcq_10.jsonl"' in nguon and "HFLetterScorer(model, processor)" in nguon
         and "answer_prefix" not in nguon and "pip -q install -U transformers" in nguon and (not co_so or not khac),
         f"notebook 01 (bản trên Drive): {len(nb['dem'])} ô mã, chỉ {len(da_chay)} ô đầu còn số thứ tự chạy {nb['dem']} (bản lưu trước khi chạy xong), không lỗi; "
         "đọc data/samples/mcq_10.jsonl (10 câu mẫu), bộ chấm KHÔNG có tiền tố trả lời, cài transformers bản mới nhất lúc đó (không ghim), bộ test lúc đó in \"15 passed\""
         + ("; mã trùng bản trong repo" if co_so and not khac else "") + (f"; KHÁC REPO: {khac}" if khac else ""))
    RA["notebook"]["01"] = {"so_o_ma": len(nb["dem"]), "thu_tu_chay": nb["dem"], "so_loi": nb["loi"],
                            "bat_dau_utc": gio_utc(min(nb["moc_ms"])) if nb["moc_ms"] else None,
                            "ket_thuc_utc": gio_utc(max(nb["moc_ms"])) if nb["moc_ms"] else None,
                            "so_test_dat_luc_do": 15, "khac_repo": khac if co_so else None}

# ======================================================================================================
if "goc17" in TUY_CHON:
    print("\n== L. Tái lập giữa hai phiên Colab: các câu cũ được notebook 17 (D2c) chấm lại, so với lượt chấm chính")
    RA["tai_lap"] = {}
    for v in VAI:
        chinh = {(r["id"], tuple(r["perm"])): r for r in REC[v]}
        lai = doc_jsonl(os.path.join(TUY_CHON["goc17"], f"goc__{v}__fp16__cyclic__dapan_dam.jsonl"))
        khoa = [(r["id"], tuple(r["perm"])) for r in lai]
        lech = [max(abs(a - b) for a, b in zip(r["logp_pos"], chinh[k]["logp_pos"])) for r, k in zip(lai, khoa) if k in chinh]
        n_cau = len({i for i, _ in khoa})
        RA["tai_lap"][v] = {"so_luot": len(lai), "so_cau": n_cau, "so_luot_trung_tuyet_doi": sum(x == 0.0 for x in lech),
                            "lech_logp_lon_nhat": max(lech) if lech else None,
                            "so_luot_trung_vi_tri_duoc_chon": sum(r["pred_pos"] == chinh[k]["pred_pos"] for r, k in zip(lai, khoa) if k in chinh)}
        kiem(len(lech) == len(lai) == len(set(khoa)) == 4 * n_cau and all(x == 0.0 for x in lech),
             f"{TEN[v]}: {len(lai)} lượt ({n_cau} câu × 4 phép dịch vòng) chấm lại ở notebook 17 đều thuộc lượt chấm chính; bốn log-xác suất trùng "
             f"tuyệt đối ở {sum(x == 0.0 for x in lech)}/{len(lai)} lượt (lệch lớn nhất {max(lech) if lech else float('nan')})")

# ======================================================================================================
if "ra" in TUY_CHON:
    RA["dem"] = {"dat": len(DAT), "hong": len(HONG), "khop_so_cu": len(KHOP_CU), "lech_so_cu": len(LECH), "cac_cho_lech": LECH}
    with open(TUY_CHON["ra"], "w", encoding="utf-8") as f:
        json.dump(RA, f, ensure_ascii=False, indent=1)
    print(f"\nĐã ghi các số tính lại vào {TUY_CHON['ra']}")

print(f"\nTỔNG: {len(DAT)} phép kiểm ĐẠT, {len(HONG)} phép kiểm HỎNG. "
      f"So với số đã ghi ở bàn giao cũ và báo cáo: {len(KHOP_CU)} chỗ khớp, {len(LECH)} chỗ LỆCH.")
if LECH:
    print("CÁC CHỖ LỆCH:\n  " + "\n  ".join(LECH))
print("KHÔNG LỖI: mọi số tính lại trùng các tệp kết quả." if not HONG else f"CÓ {len(HONG)} CHỖ KHÔNG ĐẠT:\n  " + "\n  ".join(HONG))
sys.exit(1 if HONG else 0)
