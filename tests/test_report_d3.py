"""Dò các con số ghi trong mục D3 của báo cáo (report/sections/D3_danh_gia.tex).

Số ĐO được chép vào đây từ results/06_D3_phan_tich/d3.json (notebook 06, Colab, 27/11/2026); ngày 30/11/2026 các
số đó đã được tính lại từ ba tệp bản ghi của lượt chấm chính bằng tools/soat_nb06.py. Số ĐẾM (số câu đúng theo
môn, bảng chéo của ba cặp mô hình) đủ để tính lại ở đây, bằng mã của dự án, mọi số SUY RA: độ chính xác, khoảng
Wilson, giá trị p chính xác của McNemar, khoảng tin cậy và sai số chuẩn của hiệu, độ phủ lý thuyết, dấu "phủ
thiếu". Các số của conformal (độ phủ, kích thước tập qua 5 lần chia) phụ thuộc xác suất của từng câu nên là số
chép. Không cần torch. Nếu không có thư mục report (ví dụ trên Drive) thì các test tự bỏ qua.

Chạy:  python -m pytest tests/test_report_d3.py -q
"""

import math

from src.eval.analysis import coverage_reference, wilson_interval
from src.eval.paired import mcnemar, paired_difference
from tests.test_part_c import tex, vn
from tests.test_report_d1 import D1_FLAGS, D1_MAIN, D1_SUBJECT_YEAR
from tests.test_report_d2 import MODELS, body, cells, ng, sg, table

N = 5713
ALPHAS = (0.05, 0.1)
N_CAL, N_TEST, N_SPLITS = 2856, 2857, 5

# ---- Độ chính xác: bảng do_chinh_xac, do_chinh_xac_theo_mon, do_chinh_xac_theo_muc_do của d3.json ----
D3_SUBJECT = {      # môn: (số câu, số câu đúng của Qwen3.5-0.8B, Qwen3.5-4B, Gemma 4 E2B); thứ tự dòng của bảng
    "Toán": (1235, 493, 756, 589),
    "Vật lí": (640, 313, 435, 336),
    "Hóa học": (693, 323, 451, 311),
    "Sinh học": (642, 297, 466, 365),
    "Lịch sử": (789, 384, 588, 515),
    "Địa lí": (419, 217, 319, 264),
    "Giáo dục công dân": (781, 519, 665, 625),
    "Tiếng Anh": (514, 305, 454, 418),
}
D3_K = (2851, 4134, 3423)                                      # số câu đúng trên cả bộ
D3_LEVEL = {        # (phạm vi, mức độ): (số câu, số câu đúng của ba mô hình)
    ("cả bộ", "CB"): (3099, 1752, 2545, 2072),
    ("cả bộ", "PH"): (1306, 456, 633, 549),
    ("cả bộ", "(để trống)"): (1308, 643, 956, 802),
    ("không có Địa lí", "CB"): (2913, 1635, 2387, 1937),
    ("không có Địa lí", "PH"): (1157, 403, 542, 477),
    ("không có Địa lí", "(để trống)"): (1224, 596, 886, 745),
}
D3_IDENTITY = (2657, 3989, 3326)                               # số câu đúng nếu chỉ chấm thứ tự phương án gốc
D3_LOW_MASS = dict(passes=(0, 0, 56), dropped_some=(0, 0, 15), unanswered=(0, 0, 8))
D3_PILOT = dict(n=100, k_rest=(2806, 4068, 3367), k_pilot=(45, 66, 56))        # bỏ 100 câu thử: số câu đúng trên 5 613 câu còn lại
D3_GEMMA_THRESHOLD = {0.0: 3426, 0.5: 3423, 0.9: 3419}         # ngưỡng khối xác suất: số câu đúng của Gemma 4 E2B

# ---- McNemar: bảng mcnemar của d3.json; (A, B): (n11, n10, n01, n00) ----
D3_PAIRS = {
    ("Qwen3.5-0.8B", "Qwen3.5-4B"): (2496, 355, 1638, 1224),
    ("Qwen3.5-0.8B", "Gemma 4 E2B"): (2293, 558, 1130, 1732),
    ("Qwen3.5-4B", "Gemma 4 E2B"): (3011, 1123, 412, 1167),
}

# ---- Conformal: bảng conformal của d3.json ----
D3_CP = {           # (mô hình, alpha, hàm điểm): (độ phủ TB, độ phủ std, kích thước TB, kích thước std,
                    #                               tỉ lệ tập rỗng, tỉ lệ tập một phương án, tỉ lệ tập bốn phương án)
    ("Qwen3.5-0.8B", 0.05, "lac"): (0.9479873994, 0.0070160831, 3.0537626881, 0.0460539775, 0.0, 0.1155057753, 0.4567028351),
    ("Qwen3.5-0.8B", 0.05, "aps"): (0.9507175359, 0.0040773659, 3.3089254463, 0.0198132785, 0.000840042, 0.0321316066, 0.4449422471),
    ("Qwen3.5-0.8B", 0.1, "lac"): (0.9003850193, 0.0066806596, 2.6902345117, 0.0295521333, 0.0, 0.1612880644, 0.2704235212),
    ("Qwen3.5-0.8B", 0.1, "aps"): (0.8968848442, 0.0078367973, 2.8603430172, 0.0341002204, 0.0028701435, 0.0682534127, 0.1676583829),
    ("Qwen3.5-4B", 0.05, "lac"): (0.9512075604, 0.0047517374, 1.992579629, 0.0128232579, 0.0, 0.4752537627, 0.1542177109),
    ("Qwen3.5-4B", 0.05, "aps"): (0.9495974799, 0.0041782766, 2.2591529576, 0.0348567174, 0.013440672, 0.3383269163, 0.1646482324),
    ("Qwen3.5-4B", 0.1, "lac"): (0.9033251663, 0.0122416088, 1.6858242912, 0.0355544394, 0.0, 0.5479173959, 0.0438921946),
    ("Qwen3.5-4B", 0.1, "aps"): (0.9033951698, 0.0057513744, 1.9321666083, 0.0265626158, 0.0329716486, 0.4101505075, 0.0638431922),
    ("Gemma 4 E2B", 0.05, "lac"): (0.9512775639, 0.0052233589, 2.6539026951, 0.0244541775, 0.0, 0.3090654533, 0.4247812391),
    ("Gemma 4 E2B", 0.05, "aps"): (0.9514175709, 0.0038214474, 2.6700735037, 0.0291993066, 0.000280014, 0.2936646832, 0.4038501925),
    ("Gemma 4 E2B", 0.1, "lac"): (0.8996849842, 0.007141558, 2.2709135457, 0.0236734512, 0.0, 0.3785789289, 0.2534826741),
    ("Gemma 4 E2B", 0.1, "aps"): (0.8968148407, 0.0068114161, 2.2737836892, 0.0182838502, 0.0027301365, 0.3705985299, 0.2340217011),
}
D3_CP_SUBJECT = {   # (alpha, môn): (số câu kiểm tra TB, độ phủ TB của ba mô hình), hàm điểm LAC; bảng conformal_theo_mon
    (0.05, "Toán"): (623.4, 0.9759133897, 0.956059201, 0.9698361607),
    (0.05, "Vật lí"): (315.6, 0.964315685, 0.9631633062, 0.979162717),
    (0.05, "Hóa học"): (354.8, 0.962175203, 0.9740991273, 0.9813477961),
    (0.05, "Sinh học"): (323.2, 0.9461904446, 0.9438735316, 0.9485693098),
    (0.05, "Lịch sử"): (387.6, 0.9115060314, 0.9073042077, 0.9066346236),
    (0.05, "Địa lí"): (212.2, 0.8893984712, 0.9197433045, 0.8698930488),
    (0.05, "Giáo dục công dân"): (386.4, 0.958957876, 0.9585360704, 0.9522711156),
    (0.05, "Tiếng Anh"): (253.8, 0.9303911158, 0.9833496708, 0.9665847423),
    (0.1, "Toán"): (623.4, 0.9327008987, 0.8922366847, 0.920174124),
    (0.1, "Vật lí"): (315.6, 0.9295823461, 0.903131981, 0.9113802915),
    (0.1, "Hóa học"): (354.8, 0.9300064355, 0.9145603, 0.9403187032),
    (0.1, "Sinh học"): (323.2, 0.8935638294, 0.9006273098, 0.9088509284),
    (0.1, "Lịch sử"): (387.6, 0.8386557497, 0.8715724514, 0.8324942647),
    (0.1, "Địa lí"): (212.2, 0.8107669868, 0.8708273745, 0.8095052443),
    (0.1, "Giáo dục công dân"): (386.4, 0.9237064429, 0.9243409982, 0.9005325819),
    (0.1, "Tiếng Anh"): (253.8, 0.8861546108, 0.9620445303, 0.9428070649),
}
D3_SIZE_08B_ALPHA_01 = {"Lịch sử": 2.51, "Toán": 3.23}        # kích thước tập LAC trung bình của Qwen3.5-0.8B, alpha = 0,1
D3_MAPIE = (17142, 17142)                                      # tập dự đoán trùng MAPIE / số câu kiểm tra của sáu cấu hình LAC


def flat_d3() -> str:
    return " ".join(body(tex("D3_danh_gia.tex")).split())


def sci(x: float) -> str:
    """Số rất nhỏ viết kiểu LaTeX: 6.92e-196 -> '6{,}9 \\times 10^{-196}'."""
    e = math.floor(math.log10(x))
    return f"{vn(x / 10 ** e, 1)} \\times 10^{{{e}}}"


def pair_stats(counts: tuple) -> dict:
    n11, n10, n01, n00 = counts
    n = n11 + n10 + n01 + n00
    d = paired_difference(n10, n01, n, confidence=1 - 0.05 / len(D3_PAIRS))    # khoảng tin cậy Bonferroni
    pa, pb = (n11 + n10) / n, (n11 + n01) / n
    return {"n": n, "diff": d["diff"], "ci_low": d["ci_low"], "ci_high": d["ci_high"], "se": d["se"],
            "p_bonf": min(1.0, len(D3_PAIRS) * mcnemar(n10, n01)["p_exact"]),
            "se_indep": math.sqrt(pa * (1 - pa) / n + pb * (1 - pb) / n),     # công thức thứ hai của Định lý B6var
            "k_a": n11 + n10, "k_b": n11 + n01}


def flagged(alpha: float, subject: str, i: int) -> bool:
    """Dấu "phủ thiếu": độ phủ trung bình thấp hơn mục tiêu quá hai sai số chuẩn của một lần chia."""
    n_test, *cov = D3_CP_SUBJECT[(alpha, subject)]
    return cov[i] < 1 - alpha - 2 * math.sqrt(alpha * (1 - alpha) / n_test)


def test_d3_counts_are_consistent():
    assert sum(v[0] for v in D3_SUBJECT.values()) == N == D1_MAIN
    assert tuple(sum(v[1 + i] for v in D3_SUBJECT.values()) for i in range(3)) == D3_K
    assert {s: v[0] for s, v in D3_SUBJECT.items()} == {s: sum(c) for s, c in D1_SUBJECT_YEAR.items()}        # số câu theo môn như ở D1
    for scope in ("cả bộ", "không có Địa lí"):
        rows = [v for (sc, _), v in D3_LEVEL.items() if sc == scope]
        geo = D3_SUBJECT["Địa lí"] if scope != "cả bộ" else (0, 0, 0, 0)
        assert tuple(sum(r[i] for r in rows) + geo[i] for i in range(4)) == (N,) + D3_K
    for (a, b), c in D3_PAIRS.items():
        s = pair_stats(c)
        assert (s["n"], s["k_a"], s["k_b"]) == (N, D3_K[MODELS.index(a)], D3_K[MODELS.index(b)])
    p = D3_PILOT
    assert all(kr + kp == k for kr, kp, k in zip(p["k_rest"], p["k_pilot"], D3_K))
    assert N_CAL + N_TEST == N and D3_MAPIE == (len(MODELS) * len(ALPHAS) * N_TEST,) * 2
    assert D3_GEMMA_THRESHOLD[0.5] == D3_K[2]


def test_d3_accuracy_table_and_intervals():
    flat = flat_d3()
    rows = [cells(l) for l in table(body(tex("D3_danh_gia.tex")), "tab:D3-acc") if l.count("&") == 4 and "Số câu" not in l]
    assert [r[0] for r in rows] == list(D3_SUBJECT) + ["Cả bộ"]
    for row, (subject, (n, *ks)) in zip(rows, D3_SUBJECT.items()):
        assert row[1:] == [f"${ng(n)}$"] + [f"${vn(k / n, 3)}$" for k in ks], row
    assert rows[-1][1:] == [f"${ng(N)}$"] + [f"${vn(k / N, 3)}$" for k in D3_K]
    intervals = [wilson_interval(k, N) for k in D3_K]
    assert ", ".join(f"$[{vn(lo, 3)};\\ {vn(hi, 3)}]$" for lo, hi in intervals[:2]) + f" và $[{vn(intervals[2][0], 3)};\\ {vn(intervals[2][1], 3)}]$" in flat
    assert f"trên tập đánh giá chính ${ng(N)}$ câu" in flat
    # xếp hạng theo môn nêu trong lời văn
    acc = {s: [k / n for k in ks] for s, (n, *ks) in D3_SUBJECT.items()}
    for i in range(3):
        best_two = sorted(acc, key=lambda s: -acc[s][i])[:2]
        assert set(best_two) == {"Giáo dục công dân", "Tiếng Anh"} and (min(acc, key=lambda s: acc[s][i]) == "Toán" or i == 2)
    assert min(acc, key=lambda s: acc[s][2]) == "Hóa học" and acc["Toán"][2] - acc["Hóa học"][2] < 0.03       # Gemma: Hóa học thấp nhất, sát Toán
    assert f"Gemma 4 E2B (${vn(acc['Hóa học'][2], 3)}$) không hơn Qwen3.5-0.8B (${vn(acc['Hóa học'][0], 3)}$)" in flat
    assert acc["Hóa học"][2] < acc["Hóa học"][0]


def test_d3_setup_debiasing_and_levels():
    flat = flat_d3()
    low = D3_LOW_MASS
    assert f"${low['passes'][2]}$ lượt bị loại, ${low['unanswered'][2]}$ câu không còn lượt nào" in flat and low["passes"][:2] == (0, 0)
    p = D3_PILOT
    shift = [kr / (N - p["n"]) - k / N for kr, k in zip(p["k_rest"], D3_K)]
    assert " / ".join(f"${sg(v, 4)}$" for v in shift) in flat and f"trên ${p['n']}$ câu thử" in flat
    assert " / ".join(f"${vn(k / N, 3)}$" for k in D3_IDENTITY) in flat and " / ".join(f"${vn(k / N, 3)}$" for k in D3_K) in flat
    gain = [100 * (k - ki) / N for k, ki in zip(D3_K, D3_IDENTITY)]
    assert f"thêm ${vn(min(gain), 1)}$ đến ${vn(max(gain), 1)}$ điểm phần trăm" in flat
    cb, ph = D3_LEVEL[("cả bộ", "CB")], D3_LEVEL[("cả bộ", "PH")]
    assert (f"tụt từ ${vn(cb[1] / cb[0], 3)}$ xuống ${vn(ph[1] / ph[0], 3)}$, từ ${vn(cb[2] / cb[0], 3)}$ xuống ${vn(ph[2] / ph[0], 3)}$ "
            f"và từ ${vn(cb[3] / cb[0], 3)}$ xuống ${vn(ph[3] / ph[0], 3)}$") in flat
    cb, ph = D3_LEVEL[("không có Địa lí", "CB")], D3_LEVEL[("không có Địa lí", "PH")]
    assert ", ".join(f"${vn(cb[i] / cb[0], 3)}$ và ${vn(ph[i] / ph[0], 3)}$" for i in (1, 2, 3)) in flat
    t = D3_GEMMA_THRESHOLD
    assert (f"không lọc thì độ chính xác là ${vn(t[0.0] / N, 4)}$, với ngưỡng $0{{,}}5$ là ${vn(t[0.5] / N, 4)}$, "
            f"với ngưỡng $0{{,}}9$ là ${vn(t[0.9] / N, 4)}$") in flat
    assert f"${D1_FLAGS['near_dup']}$ câu gần giống nhau nêu ở D1" in flat


def test_d3_mcnemar_table():
    flat = flat_d3()
    rows = table(body(tex("D3_danh_gia.tex")), "tab:D3-mcnemar")
    cut = []
    for (a, b), counts in D3_PAIRS.items():
        s = pair_stats(counts)
        expected = [a, b, f"${ng(counts[1])}$", f"${ng(counts[2])}$", f"${sg(s['diff'], 4)}$",
                    f"$[{sg(s['ci_low'], 4)};\\ {sg(s['ci_high'], 4)}]$", f"${sci(s['p_bonf'])}$", f"${vn(s['se'], 4)}$", f"${vn(s['se_indep'], 4)}$"]
        line = next(l for l in rows if l.startswith(f"{a} & {b} "))
        assert cells(line) == expected, (cells(line), expected)
        assert s["p_bonf"] < 0.05 and (s["ci_low"] > 0 or s["ci_high"] < 0)
        cut.append(100 * (1 - s["se"] / s["se_indep"]))
    assert f"từ ${min(cut):.0f}\\%$ đến ${max(cut):.0f}\\%$" in flat
    order = sorted(MODELS, key=lambda m: -D3_K[MODELS.index(m)])
    assert order == ["Qwen3.5-4B", "Gemma 4 E2B", "Qwen3.5-0.8B"] and "Qwen3.5-4B hơn Gemma 4 E2B, và Gemma 4 E2B hơn Qwen3.5-0.8B" in flat


def test_d3_conformal_table():
    flat = flat_d3()
    rows = [cells(l) for l in table(body(tex("D3_danh_gia.tex")), "tab:D3-cp") if l.count("&") == 6 and "Kích thước" not in l]
    assert len(rows) == len(MODELS) * len(ALPHAS)
    ref = {a: coverage_reference(N_CAL, N_TEST, a) for a in ALPHAS}
    for row, (m, a) in zip(rows, [(m, a) for m in MODELS for a in ALPHAS]):
        lac, aps = D3_CP[(m, a, "lac")], D3_CP[(m, a, "aps")]
        expected = [m, f"${vn(a, 2)}$", f"${vn(lac[0], 3)} \\pm {vn(lac[1], 3)}$", f"${vn(lac[2], 2)} \\pm {vn(lac[3], 2)}$",
                    f"${vn(100 * lac[5], 1)}\\%$", f"${vn(aps[0], 3)} \\pm {vn(aps[1], 3)}$", f"${vn(aps[2], 2)} \\pm {vn(aps[3], 2)}$"]
        assert row == expected, (row, expected)
        assert aps[2] >= lac[2] and lac[4] == 0.0                              # APS không nhỏ hơn LAC; LAC không có tập rỗng
    assert (f"là ${vn(ref[0.05]['expected'], 4)}$ với $\\alpha = 0{{,}}05$ và ${vn(ref[0.1]['expected'], 4)}$ với $\\alpha = 0{{,}}1$, "
            f"với độ lệch chuẩn ${vn(ref[0.05]['std_total'], 4)}$ và ${vn(ref[0.1]['std_total'], 4)}$") in flat
    worst = max(abs(v[0] - ref[a]["expected"]) for (m, a, _), v in D3_CP.items())
    assert worst < 0.0035 < min(r["std_total"] for r in ref.values()) and "không quá $0{,}0035$" in flat and f"Cả ${len(D3_CP)}$ độ phủ" in flat
    assert all(1 - a <= r["expected"] <= 1 - a + 1 / (N_CAL + 1) for a, r in ref.items())                     # cận của Định lý B1
    lac01 = [D3_CP[(m, 0.1, "lac")] for m in MODELS]
    assert " / ".join(f"${vn(v[2], 2)}$" for v in lac01) in flat and " / ".join(f"${vn(100 * v[5], 1)}\\%$" for v in lac01) in flat
    assert " / ".join(f"${vn(100 * v[6], 1)}\\%$" for v in lac01) in flat
    assert sorted(MODELS, key=lambda m: D3_CP[(m, 0.1, "lac")][2]) == sorted(MODELS, key=lambda m: -D3_K[MODELS.index(m)])    # chính xác hơn thì tập nhỏ hơn
    assert f"(nhiều nhất ${vn(100 * max(v[4] for v in D3_CP.values()), 1)}\\%$)" in flat
    assert f"cả ${ng(D3_MAPIE[0])}$ trên ${ng(D3_MAPIE[1])}$ câu kiểm tra" in flat
    assert f"thành ${ng(N_CAL)}$ câu hiệu chuẩn và ${ng(N_TEST)}$ câu kiểm tra" in flat and f"qua ${N_SPLITS}$ cách chia" in flat


def test_d3_coverage_by_subject_table():
    flat = flat_d3()
    rows = [cells(l) for l in table(body(tex("D3_danh_gia.tex")), "tab:D3-cp-mon") if l.count("&") == 6 and "0.8B" not in l]
    assert [r[0] for r in rows] == list(D3_SUBJECT)
    marks = {}
    for row in rows:
        expected = []
        for a in ALPHAS:
            for i in range(3):
                marks[(a, row[0], i)] = flagged(a, row[0], i)
                expected.append(f"${vn(D3_CP_SUBJECT[(a, row[0])][1 + i], 3)}" + ("^{\\ast}$" if marks[(a, row[0], i)] else "$"))
        assert row[1:] == expected, (row, expected)
    hit = [k for k, v in marks.items() if v]
    assert {k[1] for k in hit} == {"Lịch sử", "Địa lí"} and len(hit) == 10 and f"ở ${len(hit)}$ trên $12$ ô của hai môn này" in flat
    rest = [k for k in marks if k[1] in ("Lịch sử", "Địa lí") and k not in hit]
    assert {(a, i) for a, _, i in rest} == {(0.1, 1)}                         # hai ô còn lại: Qwen3.5-4B với alpha = 0,1
    assert f"(${vn(D3_CP_SUBJECT[(0.1, 'Lịch sử')][2], 3)}$ và ${vn(D3_CP_SUBJECT[(0.1, 'Địa lí')][2], 3)}$)" in flat
    over = [D3_CP_SUBJECT[(a, s)][1 + i] > 1 - a for a in ALPHAS for s in ("Toán", "Vật lí", "Hóa học") for i in range(3)]
    assert sum(over) == len(over) - 1                                          # "hầu hết các ô": 17 trên 18
    s = D3_SIZE_08B_ALPHA_01
    assert f"trung bình ${vn(s['Lịch sử'], 2)}$ phương án ở Lịch sử và ${vn(s['Toán'], 2)}$ ở Toán" in flat
    for a in ALPHAS:                                                           # trung bình có trọng số theo môn phải ra độ phủ của cả bộ
        for i, m in enumerate(MODELS):
            total = sum(D3_CP_SUBJECT[(a, sub)][0] * D3_CP_SUBJECT[(a, sub)][1 + i] for sub in D3_SUBJECT) / N_TEST
            assert abs(total - D3_CP[(m, a, "lac")][0]) < 0.002, (a, m, total)
