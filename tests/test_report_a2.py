"""Dò các con số ghi trong mục A2 của báo cáo (report/sections/A2_conformal.tex).

Số MÔ PHỎNG được chạy lại ngay ở đây bằng mã của dự án (đúng lệnh của mục B1). Số của phép đối chiếu MAPIE
(notebook 06, Colab 27/11/2026, mapie 1.6.0) và số đếm của tools/soat_a2.py (30/11/2026) là số chép; các số trên
dữ liệu thật lấy từ bảng D3_CP của tests/test_report_d3.py (chép từ d3.json, đã tính lại bằng tools/soat_nb06.py
và tools/soat_a2.py). Không cần torch. Nếu không có thư mục report thì các test tự bỏ qua.

Chạy:  python -m pytest tests/test_report_a2.py -q
"""

import math
import re
from fractions import Fraction

from src.conformal.simulate import coverage_experiment
from src.conformal.split import conformal_rank
from src.eval.analysis import coverage_reference
from tests.test_part_c import tex, vn
from tests.test_report_d2 import MODELS, body, ng
from tests.test_report_d3 import D3_CP, N_TEST

A2_SIM = dict(alpha=0.1, n_cal=100, n_test=200, n_trials=2000, seed=0)       # đúng lệnh của mục B1
A2_ENUM = dict(n_max=7, n_alpha=6)                                           # liệt kê hoán vị: n = 1..7, sáu mức alpha
A2_RANK_CHECK = dict(pairs=84000, float_wrong=411, example=(149, 0.18, 123)) # soat_a2.py, phần A
A2_MAPIE = dict(version="1.6.0", n_config=6, n_test=2857, same=17142)       # d3.json, bảng doi_chieu_mapie
A2_APS_INDEPENDENT = dict(random_sets=36561, real_sets_per_config=14285)     # soat_a2.py, phần B và E
A2_APS_DET_TIES = (17, 30)                                                   # cấu hình có ngưỡng đúng bằng 1
A2_N_TESTS = 62
A2_APS_EMPTY_MAX = 0.0329716486                                              # tỉ lệ tập rỗng lớn nhất của APS (D3_CP)


def text_a2() -> str:
    return body(tex("A2_conformal.tex"))


def flat(t: str) -> str:
    return re.sub(r"\s+", " ", t)


def test_a2_rank_and_enumeration():
    t = flat(text_a2())
    n, alpha, k = A2_RANK_CHECK["example"]
    assert conformal_rank(n, alpha) == k == math.ceil(Fraction(n + 1) * (1 - Fraction("0.18")))
    assert math.ceil((n + 1) * (1 - alpha)) == k + 1                     # phép làm tròn ngây thơ sai đúng như mục A2 nói
    assert f"${A2_RANK_CHECK['float_wrong']}$ trong ${ng(A2_RANK_CHECK['pairs'])}$ cặp" in t
    assert f"$n = {n}$, $\\alpha = {vn(alpha, 2)}$ nó cho ${k + 1}$ thay vì ${k}$" in t
    n_perm = A2_ENUM["n_alpha"] * sum(math.factorial(m + 1) for m in range(1, A2_ENUM["n_max"] + 1))
    assert f"cả ${ng(n_perm)}$ hoán vị" in t
    assert f"${A2_N_TESTS}$ test đơn vị" in t


def test_a2_simulation_numbers():
    t = flat(text_a2())
    s = A2_SIM
    k = conformal_rank(s["n_cal"], s["alpha"])
    assert f"thì $k = {k}$" in t and f"${k}/{s['n_cal'] + 1} \\approx {vn(k / (s['n_cal'] + 1), 4)}$" in t
    lac = coverage_experiment("lac", s["alpha"], s["n_cal"], n_test=s["n_test"], n_trials=s["n_trials"], seed=s["seed"])
    aps = coverage_experiment("aps", s["alpha"], s["n_cal"], n_test=s["n_test"], n_trials=s["n_trials"], seed=s["seed"])
    assert f"là ${vn(lac['coverage_mean'], 4)}$ (LAC) và ${vn(aps['coverage_mean'], 4)}$ (APS ngẫu nhiên hóa)" in t
    assert vn(lac["coverage_se"], 4) == vn(aps["coverage_se"], 4)
    assert f"sai số chuẩn ${vn(lac['coverage_se'], 4)}$" in t
    ref = coverage_reference(s["n_cal"], s["n_test"], s["alpha"])
    assert (f"là ${vn(lac['coverage_std'], 3)}$ và ${vn(aps['coverage_std'], 3)}$, so với "
            f"${vn(ref['std_total'], 3)}$ của lý thuyết") in t
    assert f"${s['n_trials']}$ lần lặp, mỗi lần ${s['n_test']}$ điểm kiểm tra" in t


def test_a2_library_comparison_and_real_data():
    t = flat(text_a2())
    m = A2_MAPIE
    assert m["n_test"] == N_TEST and m["same"] == m["n_config"] * m["n_test"] == len(MODELS) * 2 * N_TEST
    assert f"bản {m['version']}" in t and f"${ng(m['n_test'])}$ câu kiểm tra" in t and f"Cả ${ng(m['same'])}$ tập" in t
    a = A2_APS_INDEPENDENT
    assert a["real_sets_per_config"] == 5 * N_TEST
    assert f"${ng(a['random_sets'])}$ tập trên dữ liệu ngẫu nhiên và ${ng(a['real_sets_per_config'])}$ tập" in t
    for method, name in (("lac", "LAC đạt độ phủ"), ("aps", "APS ngẫu nhiên hóa đạt")):
        cov = "; ".join(f"${vn(D3_CP[(mo, 0.1, method)][0], 3)}$" for mo in MODELS)
        size = "; ".join(f"${vn(D3_CP[(mo, 0.1, method)][2], 2)}$" for mo in MODELS)
        assert f"{name} {cov} với tập" in t and size in t
    assert all(D3_CP[(mo, al, "aps")][2] >= D3_CP[(mo, al, "lac")][2] for mo in MODELS for al in (0.05, 0.1))
    worst = max(D3_CP[(mo, al, "aps")][4] for mo in MODELS for al in (0.05, 0.1))
    assert abs(worst - A2_APS_EMPTY_MAX) < 1e-9 and f"${vn(100 * worst, 1)}\\%$ số câu" in t
    assert max(D3_CP[(mo, al, "lac")][4] for mo in MODELS for al in (0.05, 0.1)) == 0.0
    ties, total = A2_APS_DET_TIES
    assert total == len(MODELS) * 2 * 5 and f"ở ${ties}$ trong ${total}$ cấu hình" in t
