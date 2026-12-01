"""Soát độc lập số liệu mục A4 (speculative decoding tự cài: mô hình nháp Qwen3.5-0.8B, mô hình đích Qwen3.5-4B).

VIỆC
  Tính lại từ số đo thô, bằng mã viết riêng ở đây (KHÔNG import gì của src, trừ phần H tùy chọn), mọi con số của
  notebook 03 rồi so với các tệp tổng hợp và với đầu ra in trong notebook đã chạy:
    A. tệp, cấu hình, tính nhất quán nội bộ của runs_*.csv (mỗi dòng là một lần sinh);
    B. kiểm tra tính đúng trên mô hình thật (check_*.json của bản 1, check2_*.json của bản 2): số prompt mà dãy tham
       lam trùng generate của thư viện, độ lệch logit có cache/không cache, kiểm định khi-bình phương (tính lại p từ
       thống kê và số ô đã lưu; BẢNG ĐẾM THÔ KHÔNG ĐƯỢC LƯU nên thống kê là số chép), văn bản ở T = 0 của lượt chính;
    C. mô hình chi phí (cost_*.json, cost2_*.json: chỉ lưu trung bình, độ lệch chuẩn, trung vị của 10 lần đo, không
       lưu từng lần): tỉ số lượt nhiều token / lượt một token, độ dốc, c, và c của notebook 00;
    D. lượt chạy chính (runs_*.csv -> theo_seed.csv -> bang_tong_hop.csv, bang_chap_nhan_theo_vi_tri.csv): tỉ lệ
       chấp nhận, token mỗi vòng, token mỗi lượt gọi đích, ms/token, tăng tốc đo được, tăng tốc lý thuyết, tăng tốc
       theo mô hình chi phí, tỉ lệ chấp nhận theo vị trí trong vòng;
    E. đầu ra in trong hai bản notebook 03 đã chạy (thứ tự chạy, lỗi, dòng pytest, dòng nhật ký từng seed, bảng);
    F. phép đo trên câu thi thật ở D4 (notebook 09): tỉ lệ chấp nhận, token mỗi vòng, tỉ lệ chấp nhận theo vị trí;
    G. MÔ PHỎNG (không phải số đo): quy tắc chấp nhận min{1, p/q} và phân phối dư (p - q)+ chuẩn hóa, cài lại bằng
       NumPy; xác nhận token ra có phân phối p, xác suất chấp nhận = 1 - d_TV(p, q), cả dãy có phân phối của mô hình
       đích, số token mỗi vòng theo công thức của B3;
    H. (chỉ khi có --repo=<repo>) đối chiếu các hàm của src.specdec.core với bản NumPy ở G và so mã của notebook đã
       chạy với notebook trong repo. Phần này import torch và src: đó là thứ ĐƯỢC KIỂM, không phải số tham chiếu.
  Mỗi phép kiểm in một dòng ĐẠT/HỎNG kèm số; cuối cùng in tổng số phép kiểm đạt và hỏng; thoát mã 1 nếu có phép hỏng.

CÁCH DÙNG (tệp tải về là dữ liệu không tin cậy: để ở thư mục riêng, chạy với -I, chỉ đọc như JSON/CSV)
  python -I tools/soat_a4.py <kq03> <kq00> <notebook> <nb09> [tệp .json ghi số đã tính lại] [--repo=<repo>]

TỆP CẦN CÓ
  <kq03>      results/03_A4_speculative_decoding: info_, cost_, cost2_, check_, check2_ (.json) và runs_ (.csv) của hai
              cặp fp16-fp16, fp16-int8; theo_seed.csv, bang_tong_hop.csv, bang_chi_phi.csv, bang_kiem_tra.csv,
              bang_chap_nhan_theo_vi_tri.csv
  <kq00>      results/00_kiem_tra_mo_hinh_v2: env.json, tokenizer.json, ti_so_chi_phi.json, nhap__fp16.json,
              dich__fp16.json, dich__int8.json
  <notebook>  03_A4_speculative_decoding.ipynb và 03_A4_speculative_decoding_v2.ipynb (hai bản đã chạy trên Drive)
  <nb09>      results/09_D4_speculative_decoding: d4_specdec.json và do__<phiên>__{fp16,int4,int8}.json
Cần numpy (chỉ cho bộ sinh số ngẫu nhiên của phần G). Phần H cần thêm torch.
"""
import csv, datetime, json, math, os, re, sys
from statistics import median

import numpy as np

THU_TU = [a for a in sys.argv[1:] if not a.startswith("--")]
TUY_CHON = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
if len(THU_TU) < 4:
    sys.exit(__doc__)
d03, d00, dnb, d09 = THU_TU[:4]
tep_ra = THU_TU[4] if len(THU_TU) > 4 else None
repo = TUY_CHON.get("repo")
LOI, DAT, RA = [], [0], {}


def kiem(dk, ten):
    print(("  ĐẠT   " if dk else "  HỎNG  ") + ten)
    if dk:
        DAT[0] += 1
    else:
        LOI.append(ten)


def gan(a, b, sai=1e-9):
    """Hai số thực trùng nhau tới sai số tương đối `sai` (None/NaN chỉ trùng None/NaN)."""
    na, nb = a is None or a != a, b is None or b != b
    if na or nb:
        return na and nb
    return abs(a - b) <= sai * max(1.0, abs(b))


def tron(a, b, nd, them=0.0):
    """Số tính lại `a` làm tròn `nd` chữ số có ra số đã in `b` không (cho phép lệch nửa đơn vị cuối).
    `them`: phần lệch cho phép thêm khi `a` được tính từ các số đầu vào đã bị làm tròn."""
    na, nb = a is None or a != a, b is None or b != b
    if na or nb:
        return na and nb
    return abs(a - b) <= 0.5 * 10 ** (-nd) + them + 1e-9


def doc_json(duong):
    return json.load(open(duong, encoding="utf-8"))


def doc_csv(duong):
    with open(duong, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def so(x):
    return float(x) if x not in ("", None) else float("nan")


def tb_dlc(x):
    m = sum(x) / len(x)
    return m, (math.sqrt(sum((y - m) ** 2 for y in x) / (len(x) - 1)) if len(x) > 1 else float("nan"))


def chi2_sf(x, bac):
    """P(chi-bình phương với `bac` bậc tự do > x), công thức đóng cho bậc nguyên (không dùng scipy)."""
    if x <= 0:
        return 1.0
    h = x / 2.0
    if bac % 2 == 0:
        so_hang, tong = 1.0, 1.0
        for i in range(1, bac // 2):
            so_hang *= h / i
            tong += so_hang
        return math.exp(-h) * tong
    tong, so_hang = 0.0, math.sqrt(x)                       # so_hang = x^(i - 1/2) / (1·3·…·(2i − 1))
    for i in range(1, (bac - 1) // 2 + 1):
        if i > 1:
            so_hang *= x / (2 * i - 1)
        tong += so_hang
    return math.erfc(math.sqrt(h)) + math.sqrt(2.0 / math.pi) * math.exp(-h) * tong


def noi_suy(x, xs, ys):
    """Nội suy tuyến tính từng khúc, giữ giá trị biên ở ngoài khoảng (cùng quy ước với numpy.interp)."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for (x0, y0), (x1, y1) in zip(zip(xs, ys), zip(xs[1:], ys[1:])):
        if x0 <= x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def do_doc(xs, ys):
    """Độ dốc của đường thẳng bình phương tối thiểu."""
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def token_ly_thuyet(a, g):
    """Số token kỳ vọng mỗi vòng theo Định lý B3: tổng a^j, j = 0..g."""
    return float(g + 1) if a >= 1.0 else (1.0 - a ** (g + 1)) / (1.0 - a)


def tang_toc_ly_thuyet(a, g, c):
    return token_ly_thuyet(a, g) / (g * c + 1.0)


def pm(m, s, nd=3):
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def khop_pm(chuoi, m, s, nd=3):
    """Ô dạng "a ± b" của bảng tổng hợp có trùng trung bình m và độ lệch chuẩn s đã tính lại (làm tròn nd chữ số)."""
    a, b = chuoi.split("±")
    return tron(m, float(a), nd) and tron(s, float(b), nd)


CAP = ["fp16-fp16", "fp16-int8"]
TEN_CAP = {"fp16-fp16": "nháp FP16 – đích FP16", "fp16-int8": "nháp FP16 – đích INT8"}

# ======================================================================================================
print("== A. Tệp, cấu hình và tính nhất quán nội bộ của runs_*.csv")
can = [f"{k}_{t}.json" for t in CAP for k in ("info", "cost", "cost2", "check", "check2")] + [f"runs_{t}.csv" for t in CAP] \
    + ["theo_seed.csv", "bang_tong_hop.csv", "bang_chi_phi.csv", "bang_kiem_tra.csv", "bang_chap_nhan_theo_vi_tri.csv"]
thieu = [t for t in can if not os.path.isfile(os.path.join(d03, t))]
kiem(not thieu, f"thư mục kết quả notebook 03 có đủ {len(can)} tệp JSON/CSV cần dùng" + (f"; thiếu {thieu}" if thieu else ""))

INFO = {t: doc_json(f"{d03}/info_{t}.json") for t in CAP}
dai = INFO[CAP[0]]["do_dai_prompt"]
kiem(all(INFO[t]["do_dai_prompt"] == dai and INFO[t]["eos_ids"] == [248044, 248046] and INFO[t]["template_nhap_cho_cung_token"] is True
         and INFO[t]["pair"] == t for t in CAP) and len(dai) == 10,
     f"hai cặp dùng cùng {len(dai)} prompt, dài {min(dai)}–{max(dai)} token (tổng {sum(dai)}); token kết thúc {INFO[CAP[0]]['eos_ids']}; "
     f"template của mô hình nháp cho cùng dãy token")
bn = {t: (INFO[t]["bo_nho_dich_gb"], INFO[t]["bo_nho_ca_hai_gb"]) for t in CAP}
print(f"         bộ nhớ GPU sau khi tải (GiB, theo torch.cuda.memory_allocated): đích FP16 {bn[CAP[0]][0]}, cả hai {bn[CAP[0]][1]}; "
      f"đích INT8 {bn[CAP[1]][0]}, cả hai {bn[CAP[1]][1]}")
RA["info"] = {t: INFO[t] for t in CAP}

TOK, ENV = doc_json(f"{d00}/tokenizer.json"), doc_json(f"{d00}/env.json")
kiem(TOK["vocab_size_nhap"] == TOK["vocab_size_dich"] and TOK["tu_vung_trung_nhau"] is True and TOK["so_token_chi_co_o_nhap"] == 0
     and TOK["so_token_chi_co_o_dich"] == 0 and all(TOK["ma_hoa_cau_thu_giong_nhau"]) and TOK["token_dac_biet_giong_nhau"] is True
     and TOK["dung_chung_tokenizer"] is True,
     f"notebook 00: hai mô hình cùng từ vựng {TOK['vocab_size_dich']} token, 0 token riêng, mã hóa {len(TOK['ma_hoa_cau_thu_giong_nhau'])} câu thử "
     f"giống nhau, token đặc biệt giống nhau; chat_template giống nhau = {TOK['chat_template_giong_nhau']}")
print(f"         môi trường ghi ở notebook 00 bản 2: {json.dumps(ENV, ensure_ascii=False)}")
RA["tokenizer"], RA["env_nb00"] = TOK, ENV

SO_NGUYEN = ("seed", "prompt", "n_prompt_tokens", "gamma", "n_new", "rounds", "target_calls", "target_prefill_calls", "target_commit_calls",
             "target_tokens_fed", "draft_calls", "draft_tokens_fed", "n_drafted", "n_evaluated", "n_accepted")
SO_THUC = ("temperature", "beta_sum", "time_draft", "time_target", "time_snapshot", "time_verify", "time_total", "alpha_hat", "alpha_beta",
           "tokens_per_target_call", "ms_per_token")
RUNS = {}
GAMMA_MONG = {"fp16-fp16": [0, 1, 2, 3, 4, 6], "fp16-int8": [0, 2, 4]}
for t in CAP:
    rows = []
    for r in doc_csv(f"{d03}/runs_{t}.csv"):
        o = {k: int(r[k]) for k in SO_NGUYEN}
        o.update({k: so(r[k]) for k in SO_THUC})
        o.update(pair=r["pair"], ev=json.loads(r["eval_by_pos"]), ac=json.loads(r["acc_by_pos"]), text=r["text"])
        rows.append(o)
    RUNS[t] = rows
    nhom = {}
    for r in rows:
        nhom.setdefault((r["temperature"], r["gamma"], r["seed"]), []).append(r["prompt"])
    mong = {(T, g, s) for T in (0.0, 1.0) for g in GAMMA_MONG[t] for s in (12, 13, 14, 15, 16)}
    kiem(set(nhom) == mong and all(sorted(v) == list(range(10)) for v in nhom.values()) and all(r["pair"] == t for r in rows)
         and all(r["n_prompt_tokens"] == dai[r["prompt"]] for r in rows),
         f"{t}: {len(rows)} lần sinh = {len(nhom)} nhóm (2 nhiệt độ × {len(GAMMA_MONG[t])} gamma {GAMMA_MONG[t]} × 5 seed) × 10 prompt; "
         f"độ dài prompt khớp info_{t}.json")
    hong = []
    for r in rows:
        g, ev = r["gamma"], r["n_evaluated"]
        dk = [r["target_calls"] == r["rounds"] + r["target_prefill_calls"] + r["target_commit_calls"],
              r["draft_calls"] == r["n_drafted"], sum(r["ev"]) == ev, sum(r["ac"]) == r["n_accepted"], len(r["ev"]) == len(r["ac"]) == g,
              r["n_new"] <= r["n_accepted"] + r["rounds"], r["n_accepted"] <= ev <= r["n_drafted"],
              gan(r["tokens_per_target_call"], r["n_new"] / r["target_calls"], 1e-12), gan(r["ms_per_token"], 1000 * r["time_total"] / r["n_new"], 1e-12),
              r["time_draft"] + r["time_target"] + r["time_verify"] <= r["time_total"] * (1 + 1e-6)]
        if g == 0:
            dk += [r["rounds"] == r["n_new"] == r["target_calls"], r["n_drafted"] == 0, r["alpha_hat"] != r["alpha_hat"]]
        else:
            dk += [r["target_prefill_calls"] == 1, gan(r["alpha_hat"], r["n_accepted"] / ev, 1e-12), gan(r["alpha_beta"], r["beta_sum"] / ev, 1e-12),
                   all(a <= e for a, e in zip(r["ac"], r["ev"])), all(r["ev"][i + 1] <= r["ac"][i] for i in range(g - 1))]
        if not all(dk):
            hong.append((r["temperature"], r["gamma"], r["seed"], r["prompt"]))
    som = [(r["temperature"], r["gamma"], r["seed"], r["prompt"], r["n_new"]) for r in rows if r["n_new"] != 40]
    du = sum(r["n_new"] == r["n_accepted"] + r["rounds"] for r in rows)
    kiem(not hong and du == len(rows) - len(som) and all(r["n_new"] <= 40 for r in rows),
         f"{t}: {len(rows)} dòng đều tự nhất quán (số lượt gọi đích = số vòng + lượt đọc prompt + lượt đồng bộ; mỗi vòng xuất số token được nhận "
         f"+ 1; alpha_hat, alpha_beta, ms/token tính lại trùng); {len(rows) - len(som)} lần sinh đủ 40 token, {len(som)} lần dừng sớm vì gặp token "
         f"kết thúc {som if som else ''}")
    # T = 0: thuật toán tất định nên 5 seed phải cho cùng bộ đếm (chỉ thời gian khác nhau)
    bo = {}
    for r in rows:
        if r["temperature"] == 0.0:
            bo.setdefault((r["gamma"], r["prompt"]), set()).add((r["n_new"], r["rounds"], r["target_calls"], r["n_drafted"], r["n_evaluated"],
                                                                  r["n_accepted"], r["beta_sum"], tuple(r["ev"]), tuple(r["ac"])))
    kiem(all(len(v) == 1 for v in bo.values()) and all(r["beta_sum"] == r["n_accepted"] for r in rows if r["temperature"] == 0.0),
         f"{t}: ở T = 0 cả 5 seed cho cùng bộ đếm ở {len(bo)}/{len(bo)} (gamma, prompt) và beta_sum = số token được nhận "
         f"(5 seed khi đó là 5 lần lặp của phép đo thời gian)")
    RA.setdefault("runs", {})[t] = dict(n_dong=len(rows), n_nhom=len(nhom), dung_som=som, phut_do=sum(r["time_total"] for r in rows) / 60)
    print(f"         tổng thời gian sinh ghi trong tệp: {RA['runs'][t]['phut_do']:.1f} phút")

# ======================================================================================================
print("\n== B. Kiểm tra tính đúng trên mô hình thật (Mục 7 của notebook 03)")
BKT = {r["cặp"]: r for r in doc_csv(f"{d03}/bang_kiem_tra.csv")}
RA["check"] = {}
for ban, ten_ban in (("check", "bản 1"), ("check2", "bản 2")):
    for t in CAP:
        ck = doc_json(f"{d03}/{ban}_{t}.json")
        tl = ck["tham_lam"]
        n0, n4 = sum(r["gamma0_trung"] is True for r in tl), sum(r["gamma4_trung"] is True for r in tl)
        lech = {r["prompt"]: r["gamma4_tien_to_chung"] for r in tl if not r["gamma4_trung"]}
        kiem(len(tl) == 10 and [r["prompt"] for r in tl] == list(range(10)) and all(r["n_thu_vien"] == 40 for r in tl)
             and n0 == ck["tham_lam_so_prompt_trung_gamma0"] and n4 == ck["tham_lam_so_prompt_trung_gamma4"]
             and all((r["gamma0_tien_to_chung"] == r["n_thu_vien"]) == r["gamma0_trung"] and (r["gamma4_tien_to_chung"] == r["n_thu_vien"]) == r["gamma4_trung"]
                     for r in tl),
             f"{ban}_{t} ({ten_ban}): T = 0, 40 token/prompt: gamma = 0 trùng generate của thư viện {n0}/10 prompt, gamma = 4 trùng {n4}/10"
             + (f"; gamma = 4 lệch ở prompt -> số token chung đầu: {lech}" if lech else ""))
        cd, cn = ck["cache_dich"], ck["cache_nhap"]
        print(f"         logit có cache so với tính lại từ đầu (prompt 0, đưa token theo 3 lượt): đích lệch lớn nhất {cd['max_abs_logit_diff']}, "
              f"argmax trùng {cd['ti_le_argmax_trung']:.4f}; nháp lệch lớn nhất {cn['max_abs_logit_diff']}, argmax trùng {cn['ti_le_argmax_trung']:.4f}")
        fd = ck["token_dau"]
        ok, mo_ta = True, []
        for khoa, ten in (("so_voi_dich_p", "so với đích p"), ("so_voi_nhap_q", "so với nháp q")):
            o = fd[khoa]
            if o["so_o"] < 2:
                ok = ok and o["chi2"] != o["chi2"] and o["p_value"] != o["p_value"]
                mo_ta.append(f"{ten}: chỉ còn {o['so_o']} ô nên không kiểm định được (NaN)")
                continue
            bac = o["so_o"] - 1
            p_tinh, lo, hi = chi2_sf(o["chi2"], bac), chi2_sf(o["chi2"] + 0.005, bac), chi2_sf(o["chi2"] - 0.005, bac)
            ok = ok and lo * (1 - 1e-9) <= o["p_value"] <= hi * (1 + 1e-9)
            mo_ta.append(f"{ten}: {o['so_o']} ô, bậc tự do {bac}, chi2 = {o['chi2']} (đã làm tròn 2 chữ số) -> p tính lại {p_tinh:.6g} "
                         f"[{lo:.6g}; {hi:.6g}], p lưu {o['p_value']:.6g}")
        beta, do_duoc, n = fd["beta_ly_thuyet"], fd["ti_le_nhan_do_duoc"], fd["n"]
        se = math.sqrt(beta * (1 - beta) / n)
        z = (do_duoc - beta) / se
        dem = do_duoc * n
        kiem(ok and tron(se, fd["do_lech_chuan_cua_ti_le"], 4) and abs(dem - round(dem)) < 1e-6 and abs(z) < 3,
             f"{ban}_{t}: kiểm định khi-bình phương, n = {n} lần lấy mẫu, gamma = 1, vị trí {fd.get('vi_tri', 0)} của câu trả lời prompt 0, "
             f"nhiệt độ {fd.get('nhiet_do', 1.0)}, p_max của đích {fd['p_max_dich']}; " + "; ".join(mo_ta)
             + f"; tỉ lệ nhận đo {round(dem)}/{n} = {do_duoc} so với beta lý thuyết {beta} (lệch {z:+.2f} độ lệch chuẩn {se:.4f})")
        kiem(ck["assisted_thu_vien"].startswith("LỖI ValueError") and "stateful" in ck["assisted_thu_vien"],
             f"{ban}_{t}: generate(assistant_model=...) của thư viện báo lỗi với Qwen3.5 ({ck['assisted_thu_vien'][5:75]}…)")
        RA["check"][f"{ban}_{t}"] = dict(gamma0_trung=n0, gamma4_trung=n4, gamma4_lech=lech, cache_dich=cd, cache_nhap=cn, token_dau=fd,
                                         p_tinh_lai={k: (chi2_sf(fd[k]["chi2"], fd[k]["so_o"] - 1) if fd[k]["so_o"] >= 2 else None)
                                                     for k in ("so_voi_dich_p", "so_voi_nhap_q")},
                                         z_ti_le_nhan=z, so_lan_nhan=round(dem), generate_thu_vien_ms=ck["generate_thu_vien_ms_moi_token"])
        if ban == "check2":
            h = BKT[t]
            kiem(so(h["cache đích: lệch logit lớn nhất"]) == cd["max_abs_logit_diff"] and so(h["cache nháp: lệch logit lớn nhất"]) == cn["max_abs_logit_diff"]
                 and so(h["cache đích: argmax trùng"]) == cd["ti_le_argmax_trung"] and h["T=0, gamma=0 trùng thư viện"] == f"{n0}/10"
                 and h["T=0, gamma=4 trùng thư viện"] == f"{n4}/10" and so(h["generate thư viện (ms/token)"]) == ck["generate_thu_vien_ms_moi_token"]
                 and int(h["kiểm định: vị trí"]) == fd["vi_tri"] and so(h["kiểm định: nhiệt độ"]) == fd["nhiet_do"] and so(h["kiểm định: p_max của đích"]) == fd["p_max_dich"]
                 and int(h["kiểm định: số ô"]) == fd["so_voi_dich_p"]["so_o"] and so(h["kiểm định: p-value so với đích"]) == fd["so_voi_dich_p"]["p_value"]
                 and so(h["kiểm định: p-value so với nháp"]) == fd["so_voi_nhap_q"]["p_value"] and so(h["kiểm định: beta lý thuyết"]) == beta
                 and so(h["kiểm định: tỉ lệ nhận đo được"]) == do_duoc,
                 f"bang_kiem_tra.csv, dòng {t}: 14 ô trùng check2_{t}.json")
c2 = RA["check"]
kiem(c2["check2_fp16-fp16"]["cache_dich"]["max_abs_logit_diff"] <= 0.04 < c2["check2_fp16-fp16"]["cache_nhap"]["max_abs_logit_diff"]
     and c2["check_fp16-fp16"]["cache_dich"]["max_abs_logit_diff"] > 0.04,
     f"cặp FP16, câu 'logit có cache lệch không quá 0,04' CHỈ đúng cho mô hình đích ở bản 2 ({c2['check2_fp16-fp16']['cache_dich']['max_abs_logit_diff']}); "
     f"mô hình nháp ở bản 2 là {c2['check2_fp16-fp16']['cache_nhap']['max_abs_logit_diff']}; ở bản 1 là "
     f"{c2['check_fp16-fp16']['cache_dich']['max_abs_logit_diff']} (đích) và {c2['check_fp16-fp16']['cache_nhap']['max_abs_logit_diff']} (nháp)")
kiem(set(c2["check_fp16-int8"]["gamma4_lech"]) != set(c2["check2_fp16-int8"]["gamma4_lech"]),
     f"đích INT8: hai lần đo cho hai tập prompt lệch KHÁC nhau (bản 1: {sorted(c2['check_fp16-int8']['gamma4_lech'])}, "
     f"bản 2: {sorted(c2['check2_fp16-int8']['gamma4_lech'])}); logit có cache lệch tới {c2['check_fp16-int8']['cache_dich']['max_abs_logit_diff']} và "
     f"{c2['check2_fp16-int8']['cache_dich']['max_abs_logit_diff']}")

# Văn bản ở T = 0 của lượt chạy chính (chỉ lưu cho seed 12): speculative so với gamma = 0 bằng cùng vòng lặp
RA["van_ban_T0"] = {}
for t in CAP:
    txt = {(r["gamma"], r["prompt"]): r["text"] for r in RUNS[t] if r["temperature"] == 0.0 and r["seed"] == 12}
    kq = {}
    for g in GAMMA_MONG[t][1:]:
        khac = [p for p in range(10) if txt[(g, p)] != txt[(0, p)]]
        kq[g] = dict(trung=10 - len(khac), khac=khac)
    RA["van_ban_T0"][t] = kq
    tong_khac = sum(len(v["khac"]) for v in kq.values())
    if t == "fp16-fp16":
        kiem(all(len(txt[k]) > 0 for k in txt) and tong_khac == 2 and kq[2]["khac"] == [5] and kq[6]["khac"] == [5],
             f"{t}, lượt chính, T = 0: văn bản của speculative trùng gamma = 0 ở {sum(v['trung'] for v in kq.values())}/{10 * len(kq)} cặp (gamma, prompt); "
             + ", ".join(f"γ={g}: {v['trung']}/10" for g, v in kq.items()) + "; lệch ở prompt 5 với γ = 2 và γ = 6 (cặp FP16 KHÔNG trùng ở mọi gamma)")
    else:
        kiem(set(kq[4]["khac"]) == {int(k) for k in c2["check_fp16-int8"]["gamma4_lech"]},
             f"{t}, lượt chính, T = 0: " + ", ".join(f"γ={g}: trùng {v['trung']}/10, lệch ở prompt {v['khac']}" for g, v in kq.items())
             + "; tập prompt lệch của γ = 4 trùng check_fp16-int8.json (cùng phiên đo)")

# ======================================================================================================
print("\n== C. Mô hình chi phí (Mục 6 của notebook 03) và tỉ số c")
BCP = {(r["cặp"], r["mô hình"]): r for r in doc_csv(f"{d03}/bang_chi_phi.csv")}
RA["cost"] = {}
for ban, ten_ban in (("cost", "bản 1"), ("cost2", "bản 2")):
    for t in CAP:
        co = doc_json(f"{d03}/{ban}_{t}.json")
        ks = sorted(int(k) for k in co["dich"]["ms_theo_k"])
        c_tb = co["nhap"]["ms_theo_k"]["1"]["mean"] / co["dich"]["ms_theo_k"]["1"]["mean"]
        o = dict(ks=ks, do_dai_prompt=co["do_dai_prompt"], c=c_tb, c_luu=co["c"])
        # Tệp chỉ lưu trung bình và trung vị đã làm tròn 0,01 ms, nên số suy ra ở đây có thể lệch thêm so với số mà notebook
        # tính từ giá trị chưa làm tròn: tỉ số lệch tối đa 0,005·(1 + tỉ số)/t(1); độ dốc lệch tối đa 0,005·Σ|k − k̄|/Σ(k − k̄)².
        du_ti_so = lambda ti, t1: 0.005 * (1 + ti) / t1
        ok = ks == [1, 2, 3, 5, 9, 17] and tron(c_tb, co["c"], 3, du_ti_so(c_tb, co["dich"]["ms_theo_k"]["1"]["mean"])) and co["do_dai_prompt"] == dai[0]
        for vai in ("dich", "nhap"):
            m = co[vai]
            tb = {k: m["ms_theo_k"][str(k)]["mean"] for k in ks}
            o[vai] = dict(tb=tb, dlc={k: m["ms_theo_k"][str(k)]["std"] for k in ks}, snapshot=m["snapshot_ms"])
            if ban == "cost2":
                tv = {k: m["ms_theo_k"][str(k)]["median"] for k in ks}
                nhieu = [k for k in ks if k >= 2]
                ti_so, doc = sum(tv[k] for k in nhieu) / len(nhieu) / tv[1], do_doc(nhieu, [tv[k] for k in nhieu])
                ti_so_tb = sum(tb[k] for k in nhieu) / len(nhieu) / tb[1]
                kb = sum(nhieu) / len(nhieu)
                du_doc = 0.005 * sum(abs(k - kb) for k in nhieu) / sum((k - kb) ** 2 for k in nhieu)
                ok = ok and tron(ti_so, m["ti_so_nhieu_tren_mot"], 3, du_ti_so(ti_so, tv[1])) and tron(doc, m["b_ms_moi_token_k_tu_2"], 3, du_doc) \
                    and co["so_lan_lap"] == 10
                h = BCP[(t, vai)]
                ok = ok and all(h[f"t({k}) ms"] == f"{m['ms_theo_k'][str(k)]['mean']} ± {m['ms_theo_k'][str(k)]['std']}" for k in ks) \
                    and so(h["t(k>=2)/t(1)"]) == m["ti_so_nhieu_tren_mot"] and so(h["b, k>=2 (ms/token)"]) == m["b_ms_moi_token_k_tu_2"] \
                    and h["snapshot (ms)"] == f"{m['snapshot_ms']['mean']} ± {m['snapshot_ms']['std']}" \
                    and h["đọc prompt (ms)"] == f"{m['prefill_ms']['mean']} ± {m['prefill_ms']['std']}" and so(h["c"]) == co["c"]
                o[vai].update(tv=tv, ti_so_trung_vi=ti_so, ti_so_trung_binh=ti_so_tb, do_doc=doc, prefill=m["prefill_ms"],
                              khoang_tb_nhieu=(min(tb[k] for k in nhieu), max(tb[k] for k in nhieu)),
                              khoang_tv_nhieu=(min(tv[k] for k in nhieu), max(tv[k] for k in nhieu)))
        if ban == "cost2":
            o["c_trung_vi"] = co["nhap"]["ms_theo_k"]["1"]["median"] / co["dich"]["ms_theo_k"]["1"]["median"]
            ok = ok and tron(o["c_trung_vi"], co["c_trung_vi"], 3, du_ti_so(o["c_trung_vi"], co["dich"]["ms_theo_k"]["1"]["median"]))
            D, Nh = o["dich"], o["nhap"]
            kiem(ok, f"{ban}_{t} ({ten_ban}; 10 lần đo mỗi k, làm nóng riêng 2 lần; prompt 0 dài {co['do_dai_prompt']} token): đích t(1) = {D['tb'][1]} ± {D['dlc'][1]} ms "
                     f"(trung vị {D['tv'][1]}), t(2..17) trung bình {D['khoang_tb_nhieu'][0]}–{D['khoang_tb_nhieu'][1]} ms (trung vị {D['khoang_tv_nhieu'][0]}–"
                     f"{D['khoang_tv_nhieu'][1]}); t(k≥2)/t(1) = {D['ti_so_trung_vi']:.4f} theo trung vị ({D['ti_so_trung_binh']:.4f} theo trung bình), độ dốc "
                     f"{D['do_doc']:+.3f} ms/token; nháp t(1) = {Nh['tb'][1]} ± {Nh['dlc'][1]} ms (trung vị {Nh['tv'][1]}), tỉ số {Nh['ti_so_trung_vi']:.4f}; "
                     f"sao chép trạng thái: đích {D['snapshot']['mean']} ± {D['snapshot']['std']}, nháp {Nh['snapshot']['mean']} ± {Nh['snapshot']['std']} ms; "
                     f"đọc cả prompt: đích {D['prefill']['mean']}, nháp {Nh['prefill']['mean']} ms; c = {o['c']:.4f} (trung vị {o['c_trung_vi']:.4f}); "
                     f"hai dòng của bang_chi_phi.csv trùng")
        else:
            D, Nh = o["dich"], o["nhap"]
            # ở bản 1 lượt gọi đầu với k = 2 dính một lần biên dịch nhân; nếu 9 lần còn lại bằng nhau thì lần lạc = tb + 0,9·dlc·căn(10)
            lac = {vai: (o[vai]["tb"][2] + 0.9 * o[vai]["dlc"][2] * math.sqrt(10)) / 1000 for vai in ("dich", "nhap")}
            o["lan_lac_k2_giay"] = lac
            kiem(ok, f"{ban}_{t} ({ten_ban}, chỉ làm nóng một lần với k = 1): đích t(1) = {D['tb'][1]} ms, t(2) = {D['tb'][2]} ± {D['dlc'][2]} ms, t(3..17) "
                     f"{min(D['tb'][k] for k in ks[2:])}–{max(D['tb'][k] for k in ks[2:])} ms; nháp t(1) = {Nh['tb'][1]} ms; sao chép trạng thái: đích "
                     f"{D['snapshot']['mean']}, nháp {Nh['snapshot']['mean']} ms; c = {o['c']:.4f}"
                     + (f"; t(2) của cả hai mô hình dính một lần đo lạc (suy ra khoảng {lac['dich']:.1f} giây nếu 9 lần còn lại bằng nhau)" if D["tb"][2] > 1000 else ""))
        RA["cost"][f"{ban}_{t}"] = o
ff, fi = RA["cost"]["cost2_fp16-fp16"], RA["cost"]["cost2_fp16-int8"]
snap = [RA["cost"][k][vai]["snapshot"]["mean"] for k in RA["cost"] for vai in ("dich", "nhap")]
snap_ff = [RA["cost"][k][vai]["snapshot"]["mean"] for k in ("cost_fp16-fp16", "cost2_fp16-fp16") for vai in ("dich", "nhap")]
kiem(4.5 <= min(snap) and max(snap) < 9.5 and max(snap_ff) < 7,
     f"sao chép trạng thái (trung bình, ms): cả tám số đo của hai cặp, hai bản nằm trong {min(snap)}–{max(snap)}; riêng cặp FP16 {min(snap_ff)}–{max(snap_ff)} "
     f"(số 9 ms là của mô hình đích INT8 ở bản 2)")
NB00 = {v: doc_json(f"{d00}/{v}.json") for v in ("nhap__fp16", "dich__fp16", "dich__int8")}
TSCP = doc_json(f"{d00}/ti_so_chi_phi.json")
c00 = NB00["nhap__fp16"]["ms_moi_token_tb"] / NB00["dich__fp16"]["ms_moi_token_tb"]
c00_int8 = NB00["nhap__fp16"]["ms_moi_token_tb"] / NB00["dich__int8"]["ms_moi_token_tb"]
kiem(tron(c00, TSCP["fp16"], 3) and all(NB00[v]["so_token_sinh_ra"] == 64 for v in NB00),
     f"notebook 00 bản 2 (giải mã 64 token, một prompt): nháp FP16 {NB00['nhap__fp16']['ms_moi_token_tb']} ± {NB00['nhap__fp16']['ms_moi_token_std']}, đích FP16 "
     f"{NB00['dich__fp16']['ms_moi_token_tb']} ± {NB00['dich__fp16']['ms_moi_token_std']}, đích INT8 {NB00['dich__int8']['ms_moi_token_tb']} ± "
     f"{NB00['dich__int8']['ms_moi_token_std']} ms/token; c = {c00:.4f} (tệp ghi {TSCP['fp16']}); nháp FP16 / đích INT8 = {c00_int8:.4f}; "
     f"INT8 chậm hơn FP16 {NB00['dich__int8']['ms_moi_token_tb'] / NB00['dich__fp16']['ms_moi_token_tb']:.2f} lần")
cs = sorted([RA["cost"]["cost_fp16-fp16"]["c"], ff["c"], c00])
kiem(0.695 <= cs[0] and cs[-1] < 0.755 and ff["c_trung_vi"] < 0.695,
     f"cặp FP16: ba giá trị c tính theo trung bình là {cs[0]:.3f} (bản 2), {cs[1]:.3f} (notebook 00), {cs[2]:.3f} (bản 1), tức 0,70–0,75; "
     f"c theo trung vị của bản 2 là {ff['c_trung_vi']:.3f}")
RA["nb00"] = dict(ms_nhap=NB00["nhap__fp16"]["ms_moi_token_tb"], ms_dich=NB00["dich__fp16"]["ms_moi_token_tb"], ms_dich_int8=NB00["dich__int8"]["ms_moi_token_tb"],
                  dlc_nhap=NB00["nhap__fp16"]["ms_moi_token_std"], dlc_dich=NB00["dich__fp16"]["ms_moi_token_std"], dlc_dich_int8=NB00["dich__int8"]["ms_moi_token_std"],
                  c=c00, c_int8=c00_int8, bo_nho_gb={v: NB00[v]["bo_nho_sau_khi_tai_gb"] for v in NB00}, so_lop={v: NB00[v]["so_lop"] for v in NB00},
                  so_tham_so={v: NB00[v]["so_phan_tu_tham_so"] for v in NB00})

# ======================================================================================================
print("\n== D. Lượt chạy chính (Mục 8–9 của notebook 03): 10 câu mẫu tự đặt, 40 token mỗi câu, 5 seed")
COT_DEM = ("n_new", "rounds", "target_calls", "target_prefill_calls", "target_commit_calls", "target_tokens_fed", "draft_calls", "n_drafted",
           "n_evaluated", "n_accepted", "beta_sum", "time_draft", "time_target", "time_snapshot", "time_verify", "time_total")
THEO_SEED = {}
for t in CAP:
    for r in RUNS[t]:
        o = THEO_SEED.setdefault((t, r["temperature"], r["gamma"], r["seed"]), dict({k: 0 for k in COT_DEM}, n_gen=0))
        for k in COT_DEM:
            o[k] += r[k]
        o["n_gen"] += 1
for (t, T, g, s), o in THEO_SEED.items():
    o["alpha_hat"] = o["n_accepted"] / o["n_evaluated"] if o["n_evaluated"] else float("nan")
    o["alpha_beta"] = o["beta_sum"] / o["n_evaluated"] if o["n_evaluated"] else float("nan")
    o["tok_moi_luot_dich"] = o["n_new"] / o["target_calls"]
    o["tok_moi_vong"] = o["n_new"] / o["rounds"]
    o["ms_moi_token"] = 1000 * o["time_total"] / o["n_new"]
    for phan in ("draft", "target", "snapshot", "verify"):
        o[f"phan_{phan}"] = o[f"time_{phan}"] / o["time_total"]
for (t, T, g, s), o in THEO_SEED.items():
    o["tang_toc"] = THEO_SEED[(t, T, 0, s)]["ms_moi_token"] / o["ms_moi_token"]
ts_csv = doc_csv(f"{d03}/theo_seed.csv")
lech = 0
for r in ts_csv:
    o = THEO_SEED[(r["pair"], float(r["temperature"]), int(r["gamma"]), int(r["seed"]))]
    lech += sum(not gan(o[k], so(r[k])) for k in r if k not in ("pair", "temperature", "gamma", "seed"))
kiem(len(ts_csv) == len(THEO_SEED) == 90 and lech == 0 and all(o["n_gen"] == 10 for o in THEO_SEED.values()),
     f"theo_seed.csv: {len(ts_csv)} dòng (cặp, nhiệt độ, gamma, seed), mỗi dòng gộp 10 lần sinh; {len(ts_csv) * 27} ô số tính lại từ runs_*.csv đều trùng")

COST2 = {t: doc_json(f"{d03}/cost2_{t}.json") for t in CAP}


def tang_toc_chi_phi(cost, g, tok_vong, tok_lan):
    """Tăng tốc dự đoán khi thay hai giả định về chi phí bằng số đo ở Mục 6 (trung vị), theo đúng cách tính đã mô tả
    ở Mục 9.2 của notebook: mỗi vòng tốn (g − 1)·t_nháp(1) + t_nháp(2) + t_đích(g + 1) + sao chép trạng thái; mỗi lần
    sinh tốn thêm một lượt đọc prompt; mốc là một lượt đọc prompt rồi mỗi token một lượt t_đích(1)."""
    td = {int(k): v["median"] for k, v in cost["dich"]["ms_theo_k"].items()}
    tn = {int(k): v["median"] for k, v in cost["nhap"]["ms_theo_k"].items()}
    ks = sorted(td)
    cham = noi_suy(g + 1, ks, [td[k] for k in ks])
    nhap = (g - 1) * tn[1] + tn[2]
    sao = cost["dich"]["snapshot_ms"]["median"] + (cost["nhap"]["snapshot_ms"]["median"] if g >= 2 else 0.0)
    doc = cost["dich"]["prefill_ms"]["median"]
    return ((doc + (tok_lan - 1) * td[1]) / tok_lan) / ((nhap + cham + sao) / tok_vong + doc / tok_lan)


BTH = {(r["cặp"], float(r["T"]), int(r["gamma"])): r for r in doc_csv(f"{d03}/bang_tong_hop.csv")}
BVT = {(r["cặp"], float(r["T"]), int(r["gamma"]), int(r["vị trí"])): r for r in doc_csv(f"{d03}/bang_chap_nhan_theo_vi_tri.csv")}
RA["chinh"] = {}
dem_vi_tri = 0
for t in CAP:
    c = COST2[t]["c"]
    for T in (0.0, 1.0):
        for g in GAMMA_MONG[t]:
            nh = [THEO_SEED[(t, T, g, s)] for s in (12, 13, 14, 15, 16)]
            ms, tt = tb_dlc([o["ms_moi_token"] for o in nh]), tb_dlc([o["tang_toc"] for o in nh])
            h = BTH[(t, T, g)]
            o = dict(ms=ms, tang_toc=tt, so_seed=len(nh), phan={p: 100 * sum(x[f"phan_{p}"] for x in nh) / len(nh) for p in ("draft", "target", "snapshot", "verify")},
                     tang_toc_tung_seed=[x["tang_toc"] for x in nh], ms_tung_seed=[x["ms_moi_token"] for x in nh])
            ok = int(h["số seed"]) == 5 and khop_pm(h["ms/token"], *ms, 1) and khop_pm(h["tăng tốc đo được"], *tt) \
                and all(tron(o["phan"][p], so(h[cot]), 1) for p, cot in (("draft", "% nháp"), ("target", "% đích"), ("snapshot", "% snapshot"), ("verify", "% chấp nhận/từ chối")))
            if g > 0:
                ah, ab = tb_dlc([x["alpha_hat"] for x in nh]), tb_dlc([x["alpha_beta"] for x in nh])
                tv, tl = sum(x["tok_moi_vong"] for x in nh) / 5, sum(x["tok_moi_luot_dich"] for x in nh) / 5
                dong_bo = 100 * sum(x["target_commit_calls"] for x in nh) / sum(x["n_new"] for x in nh)
                lt, tlt = token_ly_thuyet(ab[0], g), tang_toc_ly_thuyet(ab[0], g, c)
                tcp = tang_toc_chi_phi(COST2[t], g, tv, sum(x["n_new"] for x in nh) / sum(x["n_gen"] for x in nh))
                o.update(alpha_hat=ah, alpha_beta=ab, tok_vong=tv, tok_vong_lt=lt, tok_luot_dich=tl, dong_bo_100=dong_bo, tang_toc_lt=tlt, tang_toc_chi_phi=tcp,
                         n_xet=sum(x["n_evaluated"] for x in nh), n_nhan=sum(x["n_accepted"] for x in nh), n_vong=sum(x["rounds"] for x in nh),
                         n_new=sum(x["n_new"] for x in nh), lech_chi_phi=tcp / tt[0] - 1, lech_ly_thuyet=tlt / tt[0] - 1)
                ok = ok and khop_pm(h["alpha_hat"], *ah) and khop_pm(h["alpha_beta"], *ab) and tron(tv, so(h["token/vòng đo"]), 3) and tron(lt, so(h["token/vòng lý thuyết"]), 3) \
                    and tron(tl, so(h["token/lượt đích"]), 3) and tron(dong_bo, so(h["lượt đồng bộ/100 token"]), 2) and tron(tlt, so(h["tăng tốc lý thuyết"]), 3) \
                    and tron(tcp, so(h["tăng tốc theo mô hình chi phí"]), 3)
                # tỉ lệ chấp nhận theo vị trí trong vòng: gộp mọi lần sinh của nhóm
                ev = [sum(r["ev"][i] for r in RUNS[t] if r["temperature"] == T and r["gamma"] == g) for i in range(g)]
                ac = [sum(r["ac"][i] for r in RUNS[t] if r["temperature"] == T and r["gamma"] == g) for i in range(g)]
                o.update(xet_theo_vi_tri=ev, nhan_theo_vi_tri=ac)
                ok_vt = all(int(BVT[(t, T, g, i + 1)]["số lần xét"]) == ev[i] and tron(ac[i] / ev[i], so(BVT[(t, T, g, i + 1)]["tỉ lệ nhận"]), 4) for i in range(g))
                dem_vi_tri += g
                kiem(ok and ok_vt,
                     f"{t} T={T:g} γ={g}: â = {pm(*ah)} ({o['n_nhan']}/{o['n_xet']}), alpha_beta = {pm(*ab)}; token/vòng {tv:.3f} (lý thuyết {lt:.3f}), token/lượt đích "
                     f"{tl:.3f}; {pm(*ms, 1)} ms/token; tăng tốc {pm(*tt)} (lý thuyết {tlt:.3f}, mô hình chi phí {tcp:.3f}, lệch {100 * o['lech_chi_phi']:+.1f}%); "
                     f"nháp {o['phan']['draft']:.1f}%, đích {o['phan']['target']:.1f}%, sao chép {o['phan']['snapshot']:.1f}%; theo vị trí "
                     + ", ".join(f"{a}/{e}={a / e:.3f}" for a, e in zip(ac, ev)))
            else:
                kiem(ok and tt[0] == 1.0 and tt[1] == 0.0, f"{t} T={T:g} γ=0 (giải mã thường bằng cùng vòng lặp): {pm(*ms, 1)} ms/token qua 5 seed; đích chiếm {o['phan']['target']:.1f}% "
                                              f"thời gian, bước chấp nhận/từ chối {o['phan']['verify']:.1f}%")
            RA["chinh"][f"{t}|{T:g}|{g}"] = o
kiem(len(BTH) == 18 and len(BVT) == dem_vi_tri == 44, f"bang_tong_hop.csv có 18 dòng, bang_chap_nhan_theo_vi_tri.csv có {len(BVT)} dòng: đều đã so hết")


def khoang(t, khoa, T=None):
    v = [o[khoa][0] if isinstance(o[khoa], tuple) else o[khoa] for k, o in RA["chinh"].items()
         if k.startswith(t + "|") and not k.endswith("|0") and (T is None or k.split("|")[1] == f"{T:g}")]
    return min(v), max(v)


tt_ff, tt_fi = khoang("fp16-fp16", "tang_toc"), khoang("fp16-int8", "tang_toc")
kiem(tron(tt_ff[0], 0.59, 2) and tron(tt_ff[1], 0.71, 2) and tt_ff[1] < 1,
     f"cặp FP16–FP16: tăng tốc trung bình qua 5 seed nằm trong {tt_ff[0]:.3f}–{tt_ff[1]:.3f} ở cả 10 ô (2 nhiệt độ × 5 gamma), tức luôn chậm hơn giải mã thường; "
     f"T = 0: {khoang('fp16-fp16', 'tang_toc', 0.0)[0]:.3f}–{khoang('fp16-fp16', 'tang_toc', 0.0)[1]:.3f}, T = 1: "
     f"{khoang('fp16-fp16', 'tang_toc', 1.0)[0]:.3f}–{khoang('fp16-fp16', 'tang_toc', 1.0)[1]:.3f}")
kiem(tron(tt_fi[0], 1.23, 2) and tron(tt_fi[1], 1.41, 2),
     f"cặp nháp FP16–đích INT8 so với đích INT8 giải mã thường: {tt_fi[0]:.3f}–{tt_fi[1]:.3f} ở cả 4 ô (2 nhiệt độ × gamma 2, 4)")
lc_ff = [abs(o["lech_chi_phi"]) for k, o in RA["chinh"].items() if k.startswith("fp16-fp16|") and not k.endswith("|0")]
lc_fi = [o["lech_chi_phi"] for k, o in RA["chinh"].items() if k.startswith("fp16-int8|") and not k.endswith("|0")]
ll_ff = [o["lech_ly_thuyet"] for k, o in RA["chinh"].items() if k.startswith("fp16-fp16|") and not k.endswith("|0")]
kiem(0.01 <= min(lc_ff) and max(lc_ff) < 0.045 and all(o["lech_chi_phi"] < 0 for k, o in RA["chinh"].items() if not k.endswith("|0")),
     f"cặp FP16–FP16: mô hình chi phí (có khoản lượt chấm nhiều token và khoản sao chép trạng thái) thấp hơn số đo {100 * min(lc_ff):.1f}–{100 * max(lc_ff):.1f}% "
     f"ở cả 10 ô; công thức lý thuyết thì cao hơn số đo {100 * min(ll_ff):.0f}–{100 * max(ll_ff):.0f}%")
kiem(min(lc_fi) < -0.10, f"cặp nháp FP16–đích INT8: mô hình chi phí KHÔNG khớp, thấp hơn số đo {-100 * max(lc_fi):.1f}–{-100 * min(lc_fi):.1f}% (4 ô)")
ah0, ah1 = khoang("fp16-fp16", "alpha_hat", 0.0), khoang("fp16-fp16", "alpha_hat", 1.0)
ab1 = khoang("fp16-fp16", "alpha_beta", 1.0)
tl_ff = khoang("fp16-fp16", "tok_luot_dich")
print(f"         cặp FP16–FP16: â ở T = 0 trong {ah0[0]:.3f}–{ah0[1]:.3f}, ở T = 1 trong {ah1[0]:.3f}–{ah1[1]:.3f} (alpha_beta {ab1[0]:.3f}–{ab1[1]:.3f}); "
      f"token mỗi lượt gọi đích {tl_ff[0]:.3f}–{tl_ff[1]:.3f}")
gm = RA["chinh"]
print(f"         giải mã thường bằng cùng vòng lặp (T = 0): {gm['fp16-fp16|0|0']['ms'][0]:.2f} ms/token (đích FP16), {gm['fp16-int8|0|0']['ms'][0]:.2f} (đích INT8), "
      f"tỉ số {gm['fp16-int8|0|0']['ms'][0] / gm['fp16-fp16|0|0']['ms'][0]:.2f}; generate của thư viện ở Mục 7: {c2['check2_fp16-fp16']['generate_thu_vien_ms']} và "
      f"{c2['check2_fp16-int8']['generate_thu_vien_ms']} ms/token (bản 2)")

# ======================================================================================================
print("\n== E. Đầu ra in trong hai bản notebook 03 đã chạy")
RA["notebook"] = {}
NB_TEXT = {}
for ten_tep, ban in (("03_A4_speculative_decoding.ipynb", "bản 1"), ("03_A4_speculative_decoding_v2.ipynb", "bản 2")):
    nb = doc_json(os.path.join(dnb, ten_tep))
    o_ma = [c for c in nb["cells"] if c["cell_type"] == "code"]
    ec = [c.get("execution_count") for c in o_ma]
    loi = [x for c in o_ma for x in c.get("outputs", []) if x.get("output_type") == "error"]
    van = []
    for c in o_ma:
        doan = []
        for x in c.get("outputs", []):
            if x.get("output_type") == "stream":
                doan.append("".join(x.get("text", [])))
            elif "data" in x and "text/plain" in x["data"]:
                doan.append("".join(x["data"]["text/plain"]))
        van.append(re.sub(r"\x1b\[[0-9;]*m", "", "".join(doan)))
    NB_TEXT[ban] = van
    moc = [c.get("metadata", {}).get("executionInfo", {}) for c in o_ma]
    t0 = min(m["timestamp"] - m["elapsed"] for m in moc if "timestamp" in m)
    t1 = max(m["timestamp"] for m in moc if "timestamp" in m)
    gio = [datetime.datetime.fromtimestamp(x / 1000, datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S") for x in (t0, t1)]
    o_chinh = max(range(len(o_ma)), key=lambda i: moc[i].get("elapsed", 0))
    qua = re.search(r"(\d+) passed", van[2])
    khac = re.search(r"(failed|skipped|error)", van[2])
    kiem(len(o_ma) == 15 and ec == list(range(ec[0], ec[0] + 15)) and not loi and qua is not None and khac is None and all(m.get("status") == "ok" for m in moc),
         f"notebook {ban}: 15 ô mã chạy đúng thứ tự (execution_count {ec[0]}–{ec[-1]}), không ô nào lỗi; pytest: {qua.group(1) if qua else '?'} passed, không có "
         f"failed/skipped; chạy từ {gio[0]} đến {gio[1]} UTC; ô đo (Mục 6–8) mất {moc[o_chinh]['elapsed'] / 60000:.1f} phút")
    RA["notebook"][ban] = dict(execution_count=ec, pytest_passed=int(qua.group(1)) if qua else None, bat_dau_utc=gio[0], ket_thuc_utc=gio[1],
                               phut_o_do=moc[o_chinh]["elapsed"] / 60000, gpu=nb.get("metadata", {}).get("colab", {}).get("gpuType"))
# bản 1: dòng nhật ký từng (nhiệt độ, gamma, seed) của cặp đích INT8 (cặp FP16 đã chạy ở phiên trước nên không còn dòng nào)
MAU = re.compile(r"\[(fp16-\w+)\] T=([\d.]+) gamma=(\d+) seed=(\d+):\s+([\d.]+) ms/token \|(?: alpha=([\d.]+) \|)?\s+(\d+) s")
dong = MAU.findall(NB_TEXT["bản 1"][9])
ok, dem_cap = True, {}
for t, T, g, s, ms, al, giay in dong:
    o = THEO_SEED[(t, float(T), int(g), int(s))]
    ok = ok and tron(o["ms_moi_token"], float(ms), 1) and (al == "" or tron(o["alpha_hat"], float(al), 3))
    dem_cap[t] = dem_cap.get(t, 0) + 1
kiem(ok and dem_cap == {"fp16-int8": 30},
     f"notebook bản 1: {len(dong)} dòng nhật ký của cặp fp16-int8 (ms/token và alpha từng seed) trùng số tính lại từ runs_fp16-int8.csv; không có dòng nào của "
     f"cặp fp16-fp16 (cặp này đã đo xong ở phiên trước, đầu ra của phiên đó không còn trong notebook)")
dong2 = MAU.findall(NB_TEXT["bản 2"][9])
mc = re.findall(r"c = ([\d.]+) \| lượt nhiều token / lượt một token: đích ([\d.]+), nháp ([\d.]+) \| snapshot đích ([\d.]+) ms", NB_TEXT["bản 2"][9])
kiem(not dong2 and len(mc) == 2 and all((float(a), float(b), float(cc), float(dd)) == (COST2[t]["c"], COST2[t]["dich"]["ti_so_nhieu_tren_mot"], COST2[t]["nhap"]["ti_so_nhieu_tren_mot"],
                                                                                   COST2[t]["dich"]["snapshot_ms"]["median"]) for t, (a, b, cc, dd) in zip(CAP, mc))
     and NB_TEXT["bản 2"][9].count("Kiểm tra tính đúng: xong sau") == 2,
     f"notebook bản 2: Mục 6 và Mục 7 được đo lại cho cả hai cặp (hai dòng 'c = …' trùng cost2_*.json: {mc}); KHÔNG có dòng nhật ký nào của Mục 8, tức lượt "
     f"chạy chính không chạy lại mà đọc runs_*.csv cũ")
thieu = [k for k, o in RA["chinh"].items() if pm(*o["tang_toc"]) not in NB_TEXT["bản 2"][11] or pm(*o["ms"], 1) not in NB_TEXT["bản 2"][11]]
thieu_kt = [x for x in ("0.0387", "0.04688", "10/10", "5/10", "0.136137", "0.4005", "0.1293", "0.14004", "3.37109") if x not in NB_TEXT["bản 2"][10]]
kiem(not thieu and not thieu_kt, "notebook bản 2: 18 cặp chuỗi 'ms/token' và 'tăng tốc đo được' tính lại đều có trong bảng in ở Mục 9.2; chín số chính của bảng kiểm tra "
                                 "(Mục 9.1) có trong đầu ra")

# ======================================================================================================
print("\n== F. Phép đo trên câu thi thật ở D4 (notebook 09): phần thay cho việc 'chạy lại Mục 8–9 trên dữ liệu thật'")
SD = doc_json(f"{d09}/d4_specdec.json")
CH, PH = SD["cau_hinh"], SD["phien"]
TEN_D4 = {"fp16": "FP16", "int4": "INT4 (NF4)", "int8": "INT8"}
kiem(CH["nhiet_do"] == 0.0 and len(CH["id_test"]) == 6 and len(CH["id_val"]) == 3 and CH["max_new_test"] == 160 and CH["max_new_val"] == 96 and CH["n_lap"] == 5
     and CH["n_lap_val"] == 1 and CH["muc"] == "PH" and CH["che_do_nhap"] == "fp16" and CH["gamma_thu"] == [1, 2, 3, 4, 6, 8] and not set(CH["id_test"]) & set(CH["id_val"]),
     f"notebook 09 (phiên {PH}, tạo lúc {SD['tao_luc']}): {len(CH['id_test'])} câu kiểm tra và {len(CH['id_val'])} câu validation mức {CH['muc']} của {CH['mon']} lấy từ "
     f"eval_main.jsonl (SHA-256 {CH['data_sha256'][:8]}…), {CH['max_new_test']} token mỗi câu ({CH['max_new_val']} ở validation), nhiệt độ {CH['nhiet_do']:g}, "
     f"{CH['n_lap']} lượt đo, gamma thử {CH['gamma_thu']}; CHỈ có T = 0")
RA["d4"] = dict(cau_hinh={k: CH[k] for k in ("nhiet_do", "max_new_test", "max_new_val", "n_lap", "n_lap_val", "muc", "mon", "gamma_thu", "che_do_nhap")},
                phien=PH, tao_luc=SD["tao_luc"], moi_truong=SD["moi_truong"], n_test=len(CH["id_test"]), n_val=len(CH["id_val"]))
for m in ("fp16", "int4", "int8"):
    kq = doc_json(f"{d09}/do__{PH}__{m}.json")
    te, g = kq["test"], kq["test"]["gamma"]
    S = [r for l in te["luot"] if l["gamma"] == g for r in l["runs"]]
    acc, xet, moi, vong, goi = (sum(r[k] for r in S) for k in ("n_accepted", "n_evaluated", "n_new", "rounds", "target_calls"))
    theo_lap = {gg: [1000 * sum(r["time_total"] for r in l["runs"]) / sum(r["n_new"] for r in l["runs"])
                     for l in sorted((l for l in te["luot"] if l["gamma"] == gg), key=lambda l: l["lap"])] for gg in (0, g)}
    tt = tb_dlc([b / s for b, s in zip(theo_lap[0], theo_lap[g])])
    ev, ac = [0] * g, [0] * g
    for v in te["vong"]:
        for n, dr in zip(v["accepted"], v["drafted"]):
            for i in range(dr):
                ev[i] += n >= i
                ac[i] += n > i
    val = {l["gamma"]: (sum(r["n_accepted"] for r in l["runs"]), sum(r["n_evaluated"] for r in l["runs"])) for l in kq["validation"]["luot"] if l["gamma"]}
    h, hl = next(r for r in SD["tang_toc"] if r["đích"] == TEN_D4[m]), next(r for r in SD["ly_thuyet"] if r["đích"] == TEN_D4[m])
    kiem(h["gamma"] == g and gan(h["tăng tốc (trung bình)"], tt[0], 5e-10) and gan(h["tăng tốc (độ lệch chuẩn)"], tt[1], 5e-10) and gan(hl["tỉ lệ chấp nhận"], acc / xet, 5e-10)
         and gan(hl["token mỗi vòng: đo"], moi / vong, 5e-10) and gan(hl["token mỗi lượt gọi đích"], moi / goi, 5e-10) and len(S) == 30 and kq["cau_hinh"] == CH
         and all(sum(v["accepted"]) == r["n_accepted"] for v, r in zip(te["vong"], next(l for l in te["luot"] if l["gamma"] == g)["runs"])),
         f"đích {TEN_D4[m]}, γ = {g} (chọn trên validation): â = {acc}/{xet} = {acc / xet:.4f} (5 lượt × 6 câu); token/vòng {moi / vong:.3f} (lý thuyết "
         f"{token_ly_thuyet(acc / xet, g):.3f}); token/lượt gọi đích {moi / goi:.3f}; tăng tốc {pm(*tt)}; theo vị trí trong vòng (một lượt, 6 câu): "
         + ", ".join(f"{a}/{e}={a / e:.3f}" for a, e in zip(ac, ev)) + "; validation â theo gamma: " + ", ".join(f"γ={gg}: {a / e:.3f}" for gg, (a, e) in sorted(val.items())))
    RA["d4"][m] = dict(gamma=g, n_nhan=acc, n_xet=xet, alpha=acc / xet, tok_vong=moi / vong, tok_vong_lt=token_ly_thuyet(acc / xet, g), tok_luot_dich=moi / goi, tang_toc=tt,
                       xet_theo_vi_tri=ev, nhan_theo_vi_tri=ac, val_alpha={gg: a / e for gg, (a, e) in val.items()}, val_dem={gg: [a, e] for gg, (a, e) in val.items()})

# ======================================================================================================
print("\n== G. MÔ PHỎNG bằng NumPy (không phải số đo): quy tắc chấp nhận/từ chối cài lại độc lập")
rng = np.random.default_rng(12)


def phan_phoi_du(p, q):
    du = np.maximum(p - q, 0.0)
    s = du.sum()
    return du / s if s > 0 else p.copy()


def mot_buoc(p, q, n, rng, du=None):
    """n lần độc lập của một bước: X ~ q; nhận nếu U < p(X)/q(X); từ chối thì lấy Z từ phân phối dư (hoặc từ `du` nếu cho)."""
    x = rng.choice(len(q), size=n, p=q)
    nhan = rng.random(n) * q[x] < p[x]                       # U < p/q viết không cần chia; q[x] > 0 vì x ~ q
    z = np.where(nhan, x, rng.choice(len(p), size=n, p=phan_phoi_du(p, q) if du is None else du))
    return z, nhan


def khi_binh_phuong(dem, p, n):
    """Kiểm định khớp phân phối: gộp các ô có kỳ vọng < 5 thành một ô; trả (thống kê, bậc tự do, p)."""
    lon = [i for i in range(len(p)) if n * p[i] >= 5]
    qs, kv = [dem[i] for i in lon], [n * p[i] for i in lon]
    if n - sum(kv) > 1e-9:
        qs.append(n - sum(qs)); kv.append(n - sum(kv))
    tk = sum((a - b) ** 2 / b for a, b in zip(qs, kv))
    return tk, len(qs) - 1, chi2_sf(tk, len(qs) - 1)


def tv_theo_tap(p, q):
    """d_TV theo định nghĩa max trên mọi tập con (duyệt hết 2^V tập)."""
    V = len(p)
    return max(abs(sum(p[i] - q[i] for i in range(V) if (S >> i) & 1)) for S in range(1 << V))


N_MP = 400_000
TRUONG_HOP = {
    "ví dụ tay p=(0,5;0,3;0,2), q=(0,2;0,5;0,3)": (np.array([0.5, 0.3, 0.2]), np.array([0.2, 0.5, 0.3])),
    "Dirichlet ngẫu nhiên, 8 token": (rng.dirichlet(np.ones(8)), rng.dirichlet(np.ones(8))),
    "giá đỡ khác nhau (có token xác suất 0 ở mỗi bên)": (np.array([0.0, 0.45, 0.25, 0.30, 0.0, 0.0]), np.array([0.30, 0.0, 0.40, 0.05, 0.25, 0.0])),
    "đích phân vân, nháp lệch xa (beta nhỏ)": (np.array([0.40, 0.25, 0.15, 0.10, 0.06, 0.04]), np.array([0.02, 0.03, 0.05, 0.05, 0.05, 0.80])),
    "p = q": (np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.1, 0.2, 0.3, 0.4])),
}
RA["mo_phong"] = {}
for ten, (p, q) in TRUONG_HOP.items():
    beta, tv = float(np.minimum(p, q).sum()), 0.5 * float(np.abs(p - q).sum())
    r = phan_phoi_du(p, q)
    dong_nhat = float(np.abs(np.minimum(p, q) + (1 - beta) * r - p).max())
    z, nhan = mot_buoc(p, q, N_MP, rng)
    dem = np.bincount(z, minlength=len(p))
    tk, bac, pv = khi_binh_phuong(dem, p, N_MP)
    se = math.sqrt(beta * (1 - beta) / N_MP)
    lech_beta = (nhan.mean() - beta) / se if se > 0 else 0.0
    cam = int(dem[p == 0].sum())                              # token có p = 0 không bao giờ được xuất
    # đối chứng: thay phân phối dư bằng p (sai) thì kiểm định phải bác bỏ, trừ khi p = q
    z_sai, _ = mot_buoc(p, q, N_MP, rng, du=p)
    pv_sai = khi_binh_phuong(np.bincount(z_sai, minlength=len(p)), p, N_MP)[2]
    ok = dong_nhat < 1e-12 and abs(beta - (1 - tv)) < 1e-12 and abs(tv - tv_theo_tap(p, q)) < 1e-12 and abs(lech_beta) < 4 and pv > 1e-3 and cam == 0 \
        and (pv_sai < 1e-6 if tv > 0 else nhan.all())
    kiem(ok, f"{ten}: beta = 1 − d_TV = {beta:.4f} (hai định nghĩa của d_TV trùng); |min(p,q) + d_TV·r − p| ≤ {dong_nhat:.1e}; {N_MP} lần: tỉ lệ nhận {nhan.mean():.4f} "
             f"(lệch {lech_beta:+.2f} độ lệch chuẩn), phân phối đầu ra so với p: chi2 = {tk:.2f}, bậc tự do {bac}, p = {pv:.3f}; token có p = 0 xuất {cam} lần; "
             + (f"thay phân phối dư bằng p thì bị bác bỏ (p = {pv_sai:.1e})" if tv > 0 else "mọi token nháp đều được nhận"))
    RA["mo_phong"][ten] = dict(beta=beta, ti_le_nhan=float(nhan.mean()), z=lech_beta, chi2=tk, bac=bac, p=pv, p_sai=pv_sai, n=N_MP)
# tham lam: p, q dồn vào một token
for i, j in ((2, 2), (2, 0)):
    p, q = np.eye(4)[i], np.eye(4)[j]
    z, nhan = mot_buoc(p, q, 1000, rng)
    kiem((z == i).all() and nhan.mean() == float(i == j), f"tham lam (one-hot), nháp {'trùng' if i == j else 'khác'} đích: tỉ lệ nhận {nhan.mean():.0f}, đầu ra luôn là token của đích")


def bang_mo_hinh(P, Q):
    """Bảng dùng cho sinh_day: xác suất dạng danh sách và hàm phân phối tích lũy của P, Q, phân phối dư, theo token trước."""
    tl = lambda M: [np.cumsum(h).tolist() for h in M]
    return dict(P=np.asarray(P).tolist(), Q=np.asarray(Q).tolist(), tP=tl(P), tQ=tl(Q), tR=tl([phan_phoi_du(a, b) for a, b in zip(np.asarray(P), np.asarray(Q))]))


def lay(tich_luy, u):
    for i, c_tl in enumerate(tich_luy):
        if u < c_tl:
            return i
    return len(tich_luy) - 1


def sinh_day(B, x0, L, gamma, u):
    """Bản cài riêng của cả vòng lặp trên mô hình Markov (phân phối token kế tiếp chỉ phụ thuộc token trước):
    nháp gamma token từ Q, chấm từ trái sang phải bằng P, dừng ở lần từ chối đầu, sửa bằng phân phối dư; nếu cả gamma
    token được nhận thì lấy thêm một token từ P. `u` là dãy số đều [0, 1) dùng lần lượt.
    Trả (dãy L token, danh sách (số nháp, số nhận) từng vòng)."""
    it = iter(u)
    P, Q = B["P"], B["Q"]
    ctx, vong = [x0], []
    while len(ctx) - 1 < L:
        g = min(gamma, L - (len(ctx) - 1) - 1)                 # không nháp quá số token còn được sinh
        xs, truoc = [], ctx[-1]
        for _ in range(g):
            xs.append(lay(B["tQ"][truoc], next(it))); truoc = xs[-1]
        truoc, n = ctx[-1], 0
        for x in xs:
            if next(it) * Q[truoc][x] < P[truoc][x]:           # U < p(x)/q(x)
                n += 1; truoc = x
            else:
                break
        t = lay(B["tP"][truoc] if n == g else B["tR"][truoc], next(it))
        ctx += xs[:n] + [t]
        vong.append((g, n))
    return ctx[1:], vong


P_M = np.array([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3], [0.3, 0.3, 0.4]])      # mô hình đích
Q_M = np.array([[0.3, 0.3, 0.4], [0.5, 0.2, 0.3], [0.1, 0.6, 0.3]])      # mô hình nháp
B_M = bang_mo_hinh(P_M, Q_M)
L_M, N_DAY = 4, 60_000
dung = {}
for a in range(3):
    for b in range(3):
        for c_ in range(3):
            for d_ in range(3):
                dung[(a, b, c_, d_)] = P_M[0][a] * P_M[a][b] * P_M[b][c_] * P_M[c_][d_]
khoa = sorted(dung)
RA["mo_phong_day"] = {}
for gamma in (1, 2, 3, 5):
    dem = dict.fromkeys(khoa, 0)
    for _ in range(N_DAY):
        day, _v = sinh_day(B_M, 0, L_M, gamma, rng.random(40).tolist())
        dem[tuple(day)] += 1
    tk, bac, pv = khi_binh_phuong([dem[k] for k in khoa], [dung[k] for k in khoa], N_DAY)
    kiem(pv > 1e-3, f"cả dãy {L_M} token trên mô hình Markov 3 token, gamma = {gamma}: {N_DAY} dãy so với tích p(z_t | z_<t) của mô hình đích trên {len(khoa)} dãy có thể: "
                    f"chi2 = {tk:.1f}, bậc tự do {bac}, p = {pv:.3f}")
    RA["mo_phong_day"][gamma] = dict(chi2=tk, bac=bac, p=pv, n=N_DAY)
# số token mỗi vòng: khi mọi vị trí có cùng p, q thì các lần chấp nhận độc lập, cùng xác suất a = 1 − d_TV
p_d, q_d = np.array([0.5, 0.3, 0.2]), np.array([0.2, 0.5, 0.3])
a_d = float(np.minimum(p_d, q_d).sum())
B_D = bang_mo_hinh(np.tile(p_d, (3, 1)), np.tile(q_d, (3, 1)))
RA["mo_phong_vong"] = {}
for gamma in (1, 2, 4, 8):
    vong = []
    for _ in range(300):
        vong += [v for v in sinh_day(B_D, 0, 400, gamma, rng.random(6000).tolist())[1] if v[0] == gamma]
    tok = [n + 1 for _, n in vong]
    m, s = tb_dlc(tok)
    lt = token_ly_thuyet(a_d, gamma)
    xet, nhan = sum(n + (n < g) for g, n in vong), sum(n for _, n in vong)
    zz = (m - lt) / (s / math.sqrt(len(tok)))
    kiem(abs(zz) < 4 and abs(nhan / xet - a_d) < 4 * math.sqrt(a_d * (1 - a_d) / xet),
         f"chấp nhận độc lập với a = {a_d:.2f}, gamma = {gamma}: {len(tok)} vòng, trung bình {m:.4f} token/vòng so với (1 − a^(γ+1))/(1 − a) = {lt:.4f} "
         f"(lệch {zz:+.2f} sai số chuẩn); (số nhận)/(số xét) = {nhan}/{xet} = {nhan / xet:.4f}")
    RA["mo_phong_vong"][gamma] = dict(n_vong=len(tok), tb=m, ly_thuyet=lt, z=zz, alpha=nhan / xet)

# ======================================================================================================
if repo:
    print("\n== H. Đối chiếu mã của dự án (src.specdec.core) với bản NumPy ở trên; mã notebook đã chạy với notebook trong repo")
    sys.path.insert(0, repo)
    import torch
    from src.specdec.core import (FunctionLM, acceptance_prob, expected_tokens_per_round, residual, speculative_generate,
                                  theoretical_speedup, to_probs)

    lech = 0.0
    for ten, (p, q) in TRUONG_HOP.items():
        tp, tq = torch.tensor(p, dtype=torch.float64), torch.tensor(q, dtype=torch.float64)
        lech = max(lech, abs(float(acceptance_prob(tp, tq)) - float(np.minimum(p, q).sum())), float(np.abs(residual(tp, tq).numpy() - phan_phoi_du(p, q)).max()))
    kiem(lech < 1e-12, f"acceptance_prob và residual của src trùng bản NumPy trên {len(TRUONG_HOP)} cặp (p, q), kể cả p = q và giá đỡ khác nhau (lệch lớn nhất {lech:.1e})")
    luoi = [(a, g) for a in (0.0, 0.2, 0.5, 0.8, 0.95, 1.0) for g in (0, 1, 2, 3, 4, 6, 8)]
    lech = max(abs(expected_tokens_per_round(a, g) - token_ly_thuyet(a, g)) for a, g in luoi)
    lech2 = max(abs(theoretical_speedup(a, g, c) - tang_toc_ly_thuyet(a, g, c)) for a, g in luoi for c in (0.05, 0.275, 0.702))
    kiem(lech < 1e-12 and lech2 < 1e-12, f"expected_tokens_per_round và theoretical_speedup của src trùng công thức viết riêng trên {len(luoi)} cặp (a, gamma) "
                                         f"(lệch lớn nhất {max(lech, lech2):.1e})")
    lg = torch.tensor([2.0, 0.5, -1.0, 0.5])
    kiem(torch.allclose(to_probs(lg, 0.7), torch.softmax(lg.double() / 0.7, -1)) and to_probs(lg, 0.0).tolist() == [1.0, 0.0, 0.0, 0.0],
         "to_probs: softmax(logits / T) khi T > 0; one-hot tại argmax khi T = 0")
    # chạy chính speculative_generate của src trên mô hình Markov ở phần G, so phân phối cả dãy với mô hình đích
    lm_t = FunctionLM(lambda ids: torch.log(torch.tensor(P_M[ids[-1]])))
    lm_d = FunctionLM(lambda ids: torch.log(torch.tensor(Q_M[ids[-1]])))
    N_SRC = 12_000
    for gamma in (2, 3):
        dem, xet, nhan = dict.fromkeys(khoa, 0), 0, 0
        for s in range(N_SRC):
            toks, st = speculative_generate(lm_t, lm_d, [0], L_M, gamma=gamma, temperature=1.0, seed=s)
            dem[tuple(toks)] += 1; xet += st.n_evaluated; nhan += st.n_accepted
        tk, bac, pv = khi_binh_phuong([dem[k] for k in khoa], [dung[k] for k in khoa], N_SRC)
        # cùng cấu hình bằng bản NumPy để so tỉ lệ chấp nhận
        xet2 = nhan2 = 0
        for _ in range(N_SRC):
            for g, n in sinh_day(B_M, 0, L_M, gamma, rng.random(40).tolist())[1]:
                xet2 += n + (n < g); nhan2 += n
        a1, a2 = nhan / xet, nhan2 / xet2
        zz = (a1 - a2) / math.sqrt(a1 * (1 - a1) / xet + a2 * (1 - a2) / xet2)
        kiem(pv > 1e-3 and abs(zz) < 4, f"speculative_generate của src, gamma = {gamma}, T = 1, {N_SRC} dãy {L_M} token: so với phân phối của mô hình đích chi2 = {tk:.1f}, "
                                        f"bậc tự do {bac}, p = {pv:.3f}; tỉ lệ chấp nhận {a1:.4f} so với {a2:.4f} của bản NumPy (lệch {zz:+.2f} sai số chuẩn)")
        RA.setdefault("src", {})[gamma] = dict(chi2=tk, bac=bac, p=pv, alpha_src=a1, alpha_numpy=a2, z=zz, n=N_SRC)
    # T = 0: phải trùng từng token với giải mã tham lam của mô hình đích (mô hình có cả vị trí nháp đoán đúng lẫn đoán sai)
    G_T = np.array([[0.1, 0.7, 0.2], [0.2, 0.1, 0.7], [0.6, 0.3, 0.1]])      # đích: 0 -> 1 -> 2 -> 0 ...
    G_D = np.array([[0.1, 0.8, 0.1], [0.5, 0.2, 0.3], [0.7, 0.2, 0.1]])      # nháp: đúng sau token 0 và 2, sai sau token 1
    gl_t = FunctionLM(lambda ids: torch.log(torch.tensor(G_T[ids[-1]])))
    gl_d = FunctionLM(lambda ids: torch.log(torch.tensor(G_D[ids[-1]])))
    tham_lam = [0]
    for _ in range(30):
        tham_lam.append(int(np.argmax(G_T[tham_lam[-1]])))
    kq_tl = {g: speculative_generate(gl_t, gl_d, [0], 30, gamma=g, temperature=0.0) for g in (0, 1, 2, 3, 5, 8)}
    kiem(all(toks == tham_lam[1:] for toks, _ in kq_tl.values()) and all(0 < st.n_accepted < st.n_evaluated for g, (_, st) in kq_tl.items() if g),
         "speculative_generate của src ở T = 0 trùng từng token với giải mã tham lam của mô hình đích (30 token, gamma = 0, 1, 2, 3, 5, 8; "
         + ", ".join(f"γ={g}: nhận {st.n_accepted}/{st.n_evaluated}" for g, (_, st) in kq_tl.items() if g) + ")")
    # mã của notebook: bản 2 trên Drive so với notebook trong repo
    goc = [(c["cell_type"], "".join(c["source"])) for c in doc_json(os.path.join(repo, "notebooks", "03_A4_speculative_decoding.ipynb"))["cells"]]
    b2 = [(c["cell_type"], "".join(c["source"])) for c in doc_json(os.path.join(dnb, "03_A4_speculative_decoding_v2.ipynb"))["cells"]]
    b1 = [(c["cell_type"], "".join(c["source"])) for c in doc_json(os.path.join(dnb, "03_A4_speculative_decoding.ipynb"))["cells"]]
    khac1 = [i for i, (x, y) in enumerate(zip(b1, b2)) if x != y and x[0] == "code"]
    kiem(goc == b2 and len(b1) == len(b2), f"notebook bản 2 trên Drive có mã và chữ trùng notebooks/03_A4_speculative_decoding.ipynb trong repo ({len(goc)} ô); "
                                           f"bản 1 khác bản 2 ở các ô mã số {khac1}")
    cau_mau = [json.loads(l) for l in open(os.path.join(repo, "data", "samples", "mcq_10.jsonl"), encoding="utf-8")]
    id_chinh = {json.loads(l)["id"] for l in open(os.path.join(repo, "data", "processed", "eval_main.jsonl"), encoding="utf-8")}
    kiem(len(cau_mau) == 10 and not {q["id"] for q in cau_mau} & id_chinh and all(q["id"].startswith("mau-") for q in cau_mau)
         and set(SD["cau_hinh"]["id_test"]) | set(SD["cau_hinh"]["id_val"]) <= id_chinh,
         f"data/samples/mcq_10.jsonl: {len(cau_mau)} câu mẫu (id mau-01 … mau-10), không câu nào thuộc eval_main.jsonl ({len(id_chinh)} câu); "
         f"9 câu của notebook 09 đều thuộc eval_main.jsonl")
else:
    print("\n== H. (bỏ qua: không có --repo=<repo>) đối chiếu src.specdec.core với bản NumPy và so mã notebook")

print()
print(f"TỔNG: {DAT[0]} phép kiểm ĐẠT, {len(LOI)} phép kiểm HỎNG")
if LOI:
    print("CÁC PHÉP KIỂM HỎNG:")
    for x in LOI:
        print("  -", x)
else:
    print("KHÔNG CÓ PHÉP KIỂM NÀO HỎNG")
if tep_ra:
    def gon(o):
        if isinstance(o, dict):
            return {str(k): gon(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [gon(v) for v in o]
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            o = o.item()
        if isinstance(o, float) and o != o:
            return None
        return o
    RA["tong"] = dict(dat=DAT[0], hong=len(LOI), co_phan_H=bool(repo))
    json.dump(gon(RA), open(tep_ra, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("đã ghi các số tính lại vào", tep_ra)
sys.exit(1 if LOI else 0)
