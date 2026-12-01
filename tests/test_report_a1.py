"""Dò các con số ghi trong mục A1 của báo cáo (report/sections/A1_khung_danh_gia.tex).

Số ĐẾM dưới đây chép từ đầu ra của tools/soat_a1.py (ngày 30/11/2026), script tính lại từ bốn log-xác suất thô
của từng lượt trong ba tệp bản ghi của lượt chấm chính (results/04_cham_chinh, Colab 26/11/2026) và các tệp của
lượt thử 100 câu. Ở đây mọi số SUY RA (tỉ lệ, trung bình, độ lệch chuẩn qua bốn hoán vị, khi-bình phương, độ
chênh theo vị trí) được tính lại từ số đếm rồi dò trong tệp LaTeX. Khối xác suất trung bình là số chép.
Không cần torch. Nếu không có thư mục report (ví dụ trên Drive) thì các test tự bỏ qua.

Chạy:  python -m pytest tests/test_report_a1.py -q
"""

import statistics

from tests.test_part_c import tex, vn
from tests.test_report_d2 import MODELS, body, cells, ng, table
from tests.test_report_d3 import D3_IDENTITY, D3_K, D3_LOW_MASS

N = 5713
N_RUNS = 4 * N                                                  # 22 852 lượt mỗi mô hình

# ---- Lượt chấm chính; thứ tự Qwen3.5-0.8B, Qwen3.5-4B, Gemma 4 E2B ----
A1_K_PERM = ((2657, 2655, 2702, 2659), (3989, 3985, 3974, 3940), (3326, 3310, 3274, 3300))    # câu đúng ở ABCD, BCDA, CDAB, DABC
A1_K_DEBIASED = (2851, 4134, 3423)                              # khử thiên lệch, quy tắc MIN_MASS = 0,5 của D3
A1_K_NO_FILTER = (2851, 4134, 3426)                             # khử thiên lệch, không lọc khối xác suất
A1_K_CONSISTENT = (1618, 3390, 2817)                            # chọn cùng một nội dung ở cả bốn hoán vị
A1_PICKS = ((5570, 5416, 8716, 3150), (6653, 6737, 5323, 4139), (5905, 6632, 5860, 4455))     # lượt chọn vị trí A, B, C, D
A1_K_BY_GOLD = ((2639, 2627, 3576, 1831), (4272, 4306, 3882, 3428), (3351, 3583, 3390, 2886)) # lượt đúng theo vị trí đáp án
A1_MASS_MEAN = (0.9994178709, 0.9996986070, 0.9970594269)
A1_GEMMA_LOW = dict(passes=56, questions=23, one_digit_passes=49, one_digit_questions=317, unanswered=8)
A1_NB05 = dict(number=54, low=56, pilot_one_digit=7)

# ---- Lượt thử 100 câu (400 lượt mỗi ô); định dạng: không tiền tố, "Đáp án:", "Đáp án: **" ----
A1_PILOT_MASS = ((0.9350103307, 0.9966017720, 0.6823587246),
                 (0.8313594466, 0.7309326339, 0.9987699893),
                 (0.9994256622, 0.9997213886, 0.9997304222))
A1_PILOT_LOW = ((3, 0, 127), (31, 77, 0), (0, 0, 0))            # lượt có khối dưới 0,5
A1_PILOT_GENERATE = ((19, 20, 13), (16, 17, 20), (20, 20, 20))  # khớp generate trên 20 câu
A1_PILOT_GEMMA_BELOW_01 = 121
A1_SCIPY_MAX_DIFF = 4.440892098500626e-16
A1_RESCORED = (800, 200)
A1_TESTS = 18 + 6 + 9                                           # test_mcq, test_scorer, test_run


def text_a1() -> str:
    return body(tex("A1_khung_danh_gia.tex"))


def chi2(picks) -> float:
    e = sum(picks) / 4
    return sum((x - e) ** 2 / e for x in picks)


def test_a1_counts_are_consistent():
    for m in range(3):
        assert sum(A1_PICKS[m]) == N_RUNS
        assert sum(A1_K_BY_GOLD[m]) == sum(A1_K_PERM[m])
        assert A1_K_PERM[m][0] == D3_IDENTITY[m]
        assert A1_K_DEBIASED[m] == D3_K[m]
    assert A1_GEMMA_LOW["passes"] == D3_LOW_MASS["passes"][2]
    assert A1_GEMMA_LOW["unanswered"] == D3_LOW_MASS["unanswered"][2]


def test_a1_main_table():
    rows = [r for r in table(text_a1(), "tab:A1-vi-tri") if r.strip().startswith(MODELS)]
    assert len(rows) == 3
    for m, row in enumerate(rows):
        c = cells(row)
        assert c[0] == MODELS[m]
        accs = [k / N for k in A1_K_PERM[m]]
        assert c[1] == f"${vn(accs[0], 3)}$"
        assert c[2] == f"${vn(statistics.mean(accs), 3)} \\pm {vn(statistics.stdev(accs), 3)}$"
        assert c[3] == f"${vn(A1_K_DEBIASED[m] / N, 3)}$"
        assert c[4] == f"${vn(A1_K_CONSISTENT[m] / N, 3)}$"
        assert c[5] == "/".join(f"${vn(100 * x / N_RUNS, 1)}$" for x in A1_PICKS[m])
        by_gold = [k / N for k in A1_K_BY_GOLD[m]]
        assert c[6] == f"${vn(max(by_gold) - min(by_gold), 3)}$"
        assert c[7] == f"${ng(round(chi2(A1_PICKS[m])))}$"


def test_a1_pilot_table():
    lines = [l for l in table(text_a1(), "tab:A1-tien-to") if "&" in l]
    mass = [cells(l) for l in lines if "khối TB" in l]
    low = [cells(l) for l in lines if "lượt dưới" in l]
    gen = [cells(l) for l in lines if "khớp" in l]
    assert len(mass) == len(low) == len(gen) == 3
    for f in range(3):
        assert mass[f][2:] == [f"${vn(x, 3)}$" for x in A1_PILOT_MASS[f]]
        assert low[f][2:] == [f"${x}$" for x in A1_PILOT_LOW[f]]
        assert gen[f][2:] == [f"${x}/20$" for x in A1_PILOT_GENERATE[f]]


def test_a1_text_numbers():
    t = text_a1()
    assert f"${ng(N)}$ câu, mỗi mô hình ${ng(N_RUNS)}$ lượt" in t
    # thiên lệch của Qwen3.5-0.8B
    picks, by_gold = A1_PICKS[0], [k / N for k in A1_K_BY_GOLD[0]]
    assert f"chọn C ở ${vn(100 * picks[2] / N_RUNS, 1)}\\%$ số lượt và D chỉ ${vn(100 * picks[3] / N_RUNS, 1)}\\%$" in t
    assert f"là ${vn(by_gold[2], 3)}$ khi đáp án đúng nằm" in t and f"ở C và ${vn(by_gold[3], 3)}$ khi nằm" in t
    # độ chênh theo vị trí và lợi ích của khử thiên lệch
    gaps = [max(k) / N - min(k) / N for k in A1_K_BY_GOLD]
    assert f"chênh ${vn(min(gaps), 2)}$--${vn(max(gaps), 2)}$" in t
    gains = [100 * (A1_K_DEBIASED[m] - A1_K_PERM[m][0]) / N for m in range(3)]
    assert f"${vn(min(gains), 1)}$ đến\n        ${vn(max(gains), 1)}$ điểm phần trăm" in t
    assert f"${vn(100 * A1_K_CONSISTENT[0] / N, 1)}\\%$ số câu" in t
    sds = [statistics.stdev([k / N for k in A1_K_PERM[m]]) for m in range(3)]
    assert {vn(s, 3) for s in sds} == {"0{,}004"} and "\\pm 0{,}004$, vì" in t
    # khối xác suất và giới hạn của cách chấm
    assert "; ".join(f"${vn(x, 4)}$" for x in A1_MASS_MEAN) in t
    g = A1_GEMMA_LOW
    assert f"${g['passes']}$\nlượt khối dưới $0{{,}}5$, thuộc ${g['questions']}$ câu; ${g['one_digit_passes']}$ lượt" in t
    assert f"${g['one_digit_questions']}$ câu có bốn phương án" in t
    assert f"${A1_NB05['number']}/{A1_NB05['low']}$ lượt" in t
    assert f"(${g['unanswered']}$ câu của Gemma)" in t
    assert f"từ ${vn(A1_K_NO_FILTER[2] / N, 4)}$ thành ${vn(A1_K_DEBIASED[2] / N, 4)}$" in t
    # lượt thử và đối chiếu
    assert f"${A1_PILOT_GEMMA_BELOW_01}/400$ lượt khối dưới $0{{,}}1$" in t
    assert A1_SCIPY_MAX_DIFF < 4.5e-16 and "$4{,}5 \\times 10^{-16}$" in t
    assert f"${A1_RESCORED[1]}$ câu (${A1_RESCORED[0]}$ lượt)" in t
    assert f"${A1_TESTS}$ test đơn vị" in t
    assert "(i) Trên $20$ câu thử" in t and f"trên cả ${ng(N_RUNS)}$ lượt" in t
    assert f"mỗi vị trí đúng ${ng(N)}$ lần" in t and "chọn mỗi vị trí $25\\%$" in t
    assert f"bảy\ncâu dạng một chữ số trong $100$ câu thử đều có khối trên $0{{,}}97$" in t and A1_NB05["pilot_one_digit"] == 7
