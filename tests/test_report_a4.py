"""Dò các con số ghi trong mục A4 của báo cáo (report/sections/A4_specdec.tex).

Số ĐO chép từ đầu ra của tools/soat_a4.py (30/11/2026), script tính lại từ runs_*.csv, check2_*.json, cost2_*.json
của notebook 03 (results/03_A4_speculative_decoding, Colab Tesla T4). Ở đây tính lại tỉ lệ chấp nhận từ số đếm,
số token lý thuyết mỗi vòng theo Định lý B3 bằng mã của dự án, giá trị p của kiểm định khi-bình phương từ thống
kê đã lưu, rồi dò bảng và lời văn. Số của phép thử trên mô hình Markov là số MÔ PHỎNG chạy trên máy.
Không cần torch. Nếu không có thư mục report thì các test tự bỏ qua.

Chạy:  python -m pytest tests/test_report_a4.py -q
"""

import re

from scipy.stats import chi2

from src.eval.specdec_speed import expected_tokens_per_round
from tests.test_part_c import tex, vn
from tests.test_report_d2 import body, cells, ng, table

# ---- Lượt chính, cặp FP16–FP16, T = 0 (10 câu mẫu, 40 token, 5 seed) ----
A4_BASE_MS = 64.28                              # gamma = 0: giải mã thường bằng cùng vòng lặp
A4_T0 = {       # gamma: (token được nhận, token được xét, token/vòng đo được, ms/token, tăng tốc TB, ĐLC qua 5 seed)
    1: (870, 1090, 1.770, 94.1, 0.683, 0.005),
    2: (1145, 1460, 2.339, 90.9, 0.707, 0.009),
    3: (1285, 1605, 2.797, 90.8, 0.708, 0.009),
    4: (1380, 1705, 3.226, 93.3, 0.689, 0.010),
    6: (1470, 1810, 3.774, 101.2, 0.635, 0.007),
}
A4_SPEEDUP_T1 = (0.683, 0.700, 0.665, 0.642, 0.592)     # cặp FP16–FP16, T = 1, gamma = 1, 2, 3, 4, 6
A4_SPEEDUP_INT8 = (1.283, 1.412, 1.228, 1.299)          # nháp FP16, đích INT8: (T = 0; gamma 2, 4), (T = 1; gamma 2, 4)
A4_COST_MODEL_GAP = (1.1, 4.0)                          # mô hình chi phí thấp hơn số đo (%), cặp FP16
A4_IDEAL_GAP = (23, 55)                                 # công thức lý tưởng cao hơn số đo (%), cặp FP16
A4_COST = dict(t1=61.47, tk=(86.37, 90.8), ratio_median=1.4697, c=(0.7018, 0.7387, 0.7448),
               snapshot_fp16=(5.24, 6.64), int8_slowdown=3.40)
# ---- Kiểm tính đúng ----
A4_GREEDY = dict(n=10, gamma0=10, gamma4=10, main_same=48, main_total=50, int8_gamma4=5)
A4_LOGIT_DIFF = dict(target_fp16=0.0387, target_int8=3.37109)
A4_CHI2 = dict(n=500, position=20, p_max=0.4005, vs_p=(7.0, 4, 0.136137), vs_q=(4398.76, 7), accepted=64, beta=0.1293)
A4_MARKOV = dict(n_seq=12000, n_outcomes=81, p_gamma2=0.898, p_gamma3=0.238)
A4_N_TESTS = 115
A4_D4 = ("0{,}737 \\pm 0{,}008", "1{,}484 \\pm 0{,}017")


def text_a4() -> str:
    return body(tex("A4_specdec.tex"))


def flat(t: str) -> str:
    return re.sub(r"\s+", " ", t)


def test_a4_table():
    rows = [cells(r) for r in table(text_a4(), "tab:A4") if re.match(r"\s*\$\d\$\s*&", r)]
    assert [r[0] for r in rows] == [f"${g}$" for g in A4_T0]
    for r, (gamma, (acc, seen, per_round, ms, speed, sd)) in zip(rows, A4_T0.items()):
        a = acc / seen
        assert r[1] == f"${vn(a, 3)}$"
        assert r[2] == f"${vn(per_round, 2)}$"
        assert r[3] == f"${vn(expected_tokens_per_round(a, gamma), 2)}$"
        assert r[4] == f"${vn(ms, 1)}$"
        assert r[5] == f"${vn(speed, 3)} \\pm {vn(sd, 3)}$"
        assert abs(A4_BASE_MS / ms - speed) < 0.006           # tăng tốc = ms/token của giải mã thường / của speculative
    assert f"${vn(A4_BASE_MS, 1)}$ ms/token" in flat(text_a4())


def test_a4_speed_text():
    t = flat(text_a4())
    fp16 = [v[4] for v in A4_T0.values()] + list(A4_SPEEDUP_T1)
    assert len(fp16) == 10 and f"${vn(min(fp16), 2)}$--${vn(max(fp16), 2)}$ ở cả mười cấu hình" in t
    assert f"là ${vn(min(A4_SPEEDUP_INT8), 2)}$--${vn(max(A4_SPEEDUP_INT8), 2)}$" in t
    c = A4_COST
    # ba lần đo cho c = 0,702; 0,739; 0,745: lời văn ghi khoảng 0,70–0,75 như mục B3
    assert all(0.70 <= x <= 0.75 for x in c["c"]) and "$c \\approx 0{,}70$--$0{,}75$" in t
    assert "$c \\approx 0{,}70$--$0{,}75$" in flat(body(tex("B3_tokens_per_round.tex")))
    assert f"tốn ${round(c['t1'])}$ ms" in t and f"${round(c['tk'][0])}$--${round(c['tk'][1])}$ ms (gấp ${vn(c['ratio_median'], 2)}$ lần)" in t
    assert f"${int(c['snapshot_fp16'][0])}$--${int(c['snapshot_fp16'][1]) + 1}$ ms mỗi lần" in t
    assert f"chậm hơn FP16 ${vn(c['int8_slowdown'], 1)}$ lần" in t
    assert f"${round(A4_COST_MODEL_GAP[0])}$--${round(A4_COST_MODEL_GAP[1])}\\%$" in t
    assert f"${A4_IDEAL_GAP[0]}$--${A4_IDEAL_GAP[1]}\\%$" in t
    gaps = [100 * (1 - v[2] / expected_tokens_per_round(v[0] / v[1], g)) for g, v in A4_T0.items()]
    assert round(min(gaps)) == 2 and round(max(gaps)) == 8 and "thấp hơn lý thuyết $2$--$8\\%$" in t
    accs = [v[0] / v[1] for v in A4_T0.values()]
    assert 0.78 < min(accs) and max(accs) < 0.82 and "khoảng $80\\%$ số token" in t
    assert "Lượt đo dùng $10$ câu mẫu tự đặt (không phải câu thi), $40$ token mỗi câu, lặp $5$ lần" in t
    assert "trên $2$ đến $17$ token" in t and "Với $160$ token mỗi câu ở D4, độ lệch dưới $1\\%$" in t
    assert "nhóm phân hóa (Mục~\\ref{sec:D1}), $160$ token mỗi câu" in t
    for s in A4_D4:
        assert s in t and s in flat(body(tex("D4_trien_khai.tex")))


def test_a4_correctness_text():
    t = flat(text_a4())
    g = A4_GREEDY
    assert f"trùng \\texttt{{generate}} của thư viện ${g['gamma0']}/{g['n']}$ câu, và $\\gamma = 4$ cũng trùng ${g['gamma4']}/{g['n']}$" in t
    assert f"${g['main_same']}/{g['main_total']}$ cặp" in t and f"chỉ ${g['int8_gamma4']}/{g['n']}$ câu" in t
    assert f"tới ${vn(A4_LOGIT_DIFF['target_fp16'], 2)}$ ở mô hình đích" in t
    assert f"lên tới ${vn(A4_LOGIT_DIFF['target_int8'], 1)}$" in t
    c = A4_CHI2
    stat, df, p_saved = c["vs_p"]
    assert abs(chi2.sf(stat, df) - p_saved) < 5e-4
    assert f"vị trí ${c['position']}$" in t and f"xác suất lớn nhất ${vn(c['p_max'], 2)}$" in t and f"${c['n']}$ lần lấy mẫu" in t
    assert f"($\\chi^2 = {vn(stat, 1)}$, ${df}$ bậc tự do, $p = {vn(p_saved, 3)}$)" in t
    stat_q, df_q = c["vs_q"]
    assert chi2.sf(stat_q, df_q) < 1e-300
    assert f"($\\chi^2 = {ng(round(stat_q))}$, ${df_q}$ bậc tự do, $p \\approx 0$)" in t
    assert f"${c['accepted']}/{c['n']} = {vn(c['accepted'] / c['n'], 3)}$" in t and f"= {vn(c['beta'], 3)}$ tính từ" in t
    m = A4_MARKOV
    assert m["n_outcomes"] == 3 ** 4
    assert f"${ng(m['n_seq'])}$ dãy bốn token" in t and f"cả ${m['n_outcomes']}$ dãy" in t
    assert f"$p = {vn(m['p_gamma2'], 2)}$ ($\\gamma = 2$) và ${vn(m['p_gamma3'], 2)}$ ($\\gamma = 3$)" in t
    assert f"có ${A4_N_TESTS}$ test" in t
