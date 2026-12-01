"""Dò các con số ghi trong mục D2 của báo cáo (report/sections/D2_ghi_nho.tex).

Số ĐO (số đếm, hiệu D, khoảng tin cậy của D2a) được chép vào đây từ các tệp kết quả, kèm nguồn. Mọi số
SUY RA từ số đếm (độ chính xác, hiệu, khoảng tin cậy, giá trị p, cận Wilson, kappa, mức chặn, hiệu nhỏ
nhất phát hiện được) được tính lại ở đây bằng mã của dự án, rồi dò trong tệp LaTeX. Không cần torch.
Nếu không có thư mục report (ví dụ trên Drive) thì các test tự bỏ qua.

Chạy:  python -m pytest tests/test_report_d2.py -q
"""

from statistics import NormalDist

from src.eval.analysis import wilson_interval
from src.eval.cutoff_compare import READINGS as CUTOFF_READINGS
from src.eval.cutoff_compare import gap_contrast, stratified_contrast
from src.eval.cutoff_compare import reading as cutoff_reading
from src.eval.paired import mcnemar, paired_difference
from src.eval.paraphrase import fleiss_kappa
from src.eval.variant_compare import READINGS, invalid_drop_bounds, invalid_rate, reading
from tests.test_part_c import tex, vn

ND = NormalDist()
Z975, Z80 = ND.inv_cdf(0.975), ND.inv_cdf(0.8)
MODELS = ("Qwen3.5-0.8B", "Qwen3.5-4B", "Gemma 4 E2B")

# ---- D2(a): results/12_D2a_hoan_vi_phuong_an/d2a.json (Colab 28/11/2026), bảng tom_tat_loi_the, tong_quan ----
D2A = {
    "Qwen3.5-0.8B": dict(n=5713, spread=0.3054437248, d=-0.0034317178, ci_low=-0.0146431745, ci_high=0.0077797388,
                         p_bonf=1.0, z=0.5999259096, z_placebo=0.6931232644),
    "Qwen3.5-4B": dict(n=5713, spread=0.153684579, d=0.0017698494, ci_low=-0.0069759734, ci_high=0.0105156721,
                       p_bonf=1.0, z=0.3966283289, z_placebo=1.935436546),
    "Gemma 4 E2B": dict(n=5690, spread=0.1219683656, d=0.005598806, ci_low=-0.004207297, ci_high=0.0154049091,
                        p_bonf=0.7893644395, z=1.1190437388, z_placebo=1.4168071385),
}
D2A_SECONDARY = {"Qwen3.5-0.8B": (-0.0005540129, 1.0), "Qwen3.5-4B": (0.002990464, 0.3394414187),
                 "Gemma 4 E2B": (0.0054387168, 0.5093909787)}                  # (D trên xác suất, p Bonferroni)
D2A_ANCHOR = {"Qwen3.5-0.8B": (0.0050493382, 0.5597063714), "Qwen3.5-4B": (0.0031189523, 0.7198683932),
              "Gemma 4 E2B": (-0.0032835281, 0.8091206803)}                    # (mức bám chữ cái gốc, p Bonferroni)
D2A_SLOPE = {"Qwen3.5-0.8B": (-9.10669e-05, 0.9750231792), "Qwen3.5-4B": (0.0034263666, 0.128596),
             "Gemma 4 E2B": (-0.0030913343, 0.2252144083)}                     # (hệ số góc theo năm, p)
D2A_ONLY_CORRECT = {"Qwen3.5-0.8B": (374, (361, 384, 347)), "Qwen3.5-4B": (187, (175, 172, 153)),
                    "Gemma 4 E2B": (225, (215, 215, 205))}                     # chỉ đúng ở s = 0; ở s = 1, 2, 3

# ---- D2(b): results/16_D2b_so_goc_bien_the/d2b_so_sanh.json (Colab 29/11/2026) ----
D2B = {      # số câu, số câu đúng ở dạng gốc, số câu đúng thành sai, số câu sai thành đúng
    "Qwen3.5-0.8B": dict(n=1892, k_orig=969, n_loss=75, n_gain=100, d_p_gold=0.0006737425392746809,
                         ci_p_gold=(-0.0025267048131355566, 0.003874189891684918)),
    "Qwen3.5-4B": dict(n=1892, k_orig=1491, n_loss=63, n_gain=52, d_p_gold=-0.004700370251543123,
                       ci_p_gold=(-0.00886893727264759, -0.0005318032304386551)),
    "Gemma 4 E2B": dict(n=1892, k_orig=1155, n_loss=80, n_gain=81, d_p_gold=-0.003896913858929242,
                        ci_p_gold=(-0.01144077314270221, 0.0036469454248437266)),
}
D2B_VOTES = [(1, 1, 1)] * 94 + [(1, 1, 0)] * 2 + [(1, 0, 1)] * 1 + [(0, 0, 0)] * 3      # phiếu (SV1, SV2, SV3) của 100 dòng
# ---- results/15_D2b_tao_va_cham_bien_the/d2b_chinh.json (Colab 29/11/2026) ----
D2B_AUTO = dict(n_all=5713, n_eligible=4549, n_pilot=75, n_main=4474, n_ok=1892, unchanged=1213, nearly=913,
                question=(1092, 1839), completion=(800, 2635), toan=(367, 1145), su=(420, 776))
# ---- D2(c), dữ liệu: data/processed/sau_moc/stats.json (dựng trên máy 29/11/2026 bằng src/data/after_cutoff.py) ----
D2C_EXAMS = [      # (đề, đợt, số câu, tên trong bảng, tháng công bố)
    ("thpt-2025-tham_khao", 0, 211, "THPT 2025, đề tham khảo", "10/2024"),
    ("dgnl-dhqghcm-2025-minh_hoa", 0, 113, "ĐGNL ĐHQG-HCM 2025, đề minh họa", "11/2024"),
    ("dgnl-dhqghn-2025-tham_khao", 0, 186, "ĐGNL ĐHQGHN 2025, đề tham khảo", "8/2024"),
    ("thpt-2025-chinh_thuc", 1, 228, "THPT 2025, đề chính thức", "6/2025"),
    ("dgnl-dhqghcm-2026-minh_hoa", 1, 108, "ĐGNL ĐHQG-HCM 2026, đề minh họa", "1/2026"),
    ("thpt-2026-chinh_thuc", 2, 226, "THPT 2026, đề chính thức", "6/2026"),
]
D2C = dict(n_new=1168, n_eval=1072, n_image=96, key_thpt_ref=(77, 58, 40, 36))     # key_thpt_ref: số đáp án A, B, C, D
# ---- D2(c), kết quả: results/17_D2c_cau_sau_moc/d2c.json (notebook 17, Colab T4, 29/11/2026). Ngày 30/11/2026 mọi số của
#      tệp đó đã được tính lại từ bản ghi thô bằng tools/soat_nb17.py. Số đếm dưới đây rút từ mục ket_qua.theo_cau ----
D2C_COUNTS = {      # (đề, môn): (số câu, số câu đúng của Qwen3.5-0.8B, Qwen3.5-4B, Gemma 4 E2B)
    ("thpt-2025-tham_khao", "Công nghệ"): (35, 26, 32, 32),
    ("thpt-2025-tham_khao", "Giáo dục kinh tế và pháp luật"): (24, 14, 21, 21),
    ("thpt-2025-tham_khao", "Hóa học"): (16, 10, 14, 13), ("thpt-2025-tham_khao", "Lịch sử"): (24, 13, 20, 18),
    ("thpt-2025-tham_khao", "Sinh học"): (12, 7, 11, 7), ("thpt-2025-tham_khao", "Tin học"): (24, 17, 24, 22),
    ("thpt-2025-tham_khao", "Tiếng Anh"): (40, 21, 34, 30), ("thpt-2025-tham_khao", "Toán"): (9, 5, 8, 6),
    ("thpt-2025-tham_khao", "Vật lí"): (10, 5, 9, 7), ("thpt-2025-tham_khao", "Địa lí"): (17, 9, 15, 9),
    ("dgnl-dhqghcm-2025-minh_hoa", "Khoa học"): (13, 8, 13, 6), ("dgnl-dhqghcm-2025-minh_hoa", "Tiếng Anh"): (29, 12, 24, 20),
    ("dgnl-dhqghcm-2025-minh_hoa", "Tiếng Việt"): (29, 16, 20, 16), ("dgnl-dhqghcm-2025-minh_hoa", "Toán"): (30, 14, 11, 11),
    ("dgnl-dhqghcm-2025-minh_hoa", "Tư duy logic"): (12, 2, 2, 2),
    ("dgnl-dhqghn-2025-tham_khao", "Hóa học"): (10, 6, 6, 6), ("dgnl-dhqghn-2025-tham_khao", "Lịch sử"): (17, 14, 15, 16),
    ("dgnl-dhqghn-2025-tham_khao", "Sinh học"): (16, 6, 10, 10), ("dgnl-dhqghn-2025-tham_khao", "Tiếng Anh"): (49, 31, 45, 37),
    ("dgnl-dhqghn-2025-tham_khao", "Tiếng Việt"): (47, 21, 38, 32), ("dgnl-dhqghn-2025-tham_khao", "Toán"): (29, 11, 12, 11),
    ("dgnl-dhqghn-2025-tham_khao", "Vật lí"): (6, 1, 3, 4), ("dgnl-dhqghn-2025-tham_khao", "Địa lí"): (12, 6, 9, 8),
    ("thpt-2025-chinh_thuc", "Công nghệ"): (40, 23, 35, 28),
    ("thpt-2025-chinh_thuc", "Giáo dục kinh tế và pháp luật"): (24, 19, 22, 23),
    ("thpt-2025-chinh_thuc", "Hóa học"): (17, 10, 13, 10), ("thpt-2025-chinh_thuc", "Lịch sử"): (24, 17, 23, 21),
    ("thpt-2025-chinh_thuc", "Sinh học"): (15, 12, 13, 12), ("thpt-2025-chinh_thuc", "Tin học"): (24, 19, 23, 21),
    ("thpt-2025-chinh_thuc", "Tiếng Anh"): (40, 23, 34, 32), ("thpt-2025-chinh_thuc", "Toán"): (9, 6, 7, 5),
    ("thpt-2025-chinh_thuc", "Vật lí"): (18, 15, 17, 15), ("thpt-2025-chinh_thuc", "Địa lí"): (17, 11, 16, 15),
    ("dgnl-dhqghcm-2026-minh_hoa", "Khoa học"): (17, 9, 15, 13), ("dgnl-dhqghcm-2026-minh_hoa", "Tiếng Anh"): (29, 22, 27, 26),
    ("dgnl-dhqghcm-2026-minh_hoa", "Tiếng Việt"): (28, 17, 22, 22), ("dgnl-dhqghcm-2026-minh_hoa", "Toán"): (26, 10, 12, 8),
    ("dgnl-dhqghcm-2026-minh_hoa", "Tư duy logic"): (8, 4, 1, 2),
    ("thpt-2026-chinh_thuc", "Công nghệ"): (41, 32, 38, 40),
    ("thpt-2026-chinh_thuc", "Giáo dục kinh tế và pháp luật"): (24, 12, 19, 19),
    ("thpt-2026-chinh_thuc", "Hóa học"): (16, 11, 15, 14), ("thpt-2026-chinh_thuc", "Lịch sử"): (24, 17, 22, 21),
    ("thpt-2026-chinh_thuc", "Sinh học"): (12, 9, 12, 12), ("thpt-2026-chinh_thuc", "Tin học"): (24, 12, 19, 18),
    ("thpt-2026-chinh_thuc", "Tiếng Anh"): (40, 19, 37, 31), ("thpt-2026-chinh_thuc", "Toán"): (10, 4, 8, 7),
    ("thpt-2026-chinh_thuc", "Vật lí"): (18, 9, 15, 10), ("thpt-2026-chinh_thuc", "Địa lí"): (17, 12, 14, 11),
}
D2C_PAIRS = {      # (mô hình a, môn): số câu (cả hai đúng, chỉ a đúng, chỉ Gemma 4 E2B đúng, cả hai sai) trên X, rồi trên Y;
                   # X = đề chính thức THPT 2025, Y = đề chính thức THPT 2026
    ("Qwen3.5-0.8B", "Công nghệ"): ((21, 2, 7, 10), (31, 1, 9, 0)),
    ("Qwen3.5-0.8B", "Giáo dục kinh tế và pháp luật"): ((19, 0, 4, 1), (11, 1, 8, 4)),
    ("Qwen3.5-0.8B", "Hóa học"): ((9, 1, 1, 6), (11, 0, 3, 2)), ("Qwen3.5-0.8B", "Lịch sử"): ((17, 0, 4, 3), (17, 0, 4, 3)),
    ("Qwen3.5-0.8B", "Sinh học"): ((10, 2, 2, 1), (9, 0, 3, 0)), ("Qwen3.5-0.8B", "Tin học"): ((18, 1, 3, 2), (12, 0, 6, 6)),
    ("Qwen3.5-0.8B", "Tiếng Anh"): ((22, 1, 10, 7), (18, 1, 13, 8)), ("Qwen3.5-0.8B", "Toán"): ((4, 2, 1, 2), (4, 0, 3, 3)),
    ("Qwen3.5-0.8B", "Vật lí"): ((13, 2, 2, 1), (6, 3, 4, 5)), ("Qwen3.5-0.8B", "Địa lí"): ((11, 0, 4, 2), (8, 4, 3, 2)),
    ("Qwen3.5-4B", "Công nghệ"): ((27, 8, 1, 4), (37, 1, 3, 0)),
    ("Qwen3.5-4B", "Giáo dục kinh tế và pháp luật"): ((22, 0, 1, 1), (16, 3, 3, 2)),
    ("Qwen3.5-4B", "Hóa học"): ((10, 3, 0, 4), (14, 1, 0, 1)), ("Qwen3.5-4B", "Lịch sử"): ((20, 3, 1, 0), (21, 1, 0, 2)),
    ("Qwen3.5-4B", "Sinh học"): ((11, 2, 1, 1), (12, 0, 0, 0)), ("Qwen3.5-4B", "Tin học"): ((21, 2, 0, 1), (17, 2, 1, 4)),
    ("Qwen3.5-4B", "Tiếng Anh"): ((31, 3, 1, 5), (30, 7, 1, 2)), ("Qwen3.5-4B", "Toán"): ((4, 3, 1, 1), (7, 1, 0, 2)),
    ("Qwen3.5-4B", "Vật lí"): ((15, 2, 0, 1), (10, 5, 0, 3)), ("Qwen3.5-4B", "Địa lí"): ((14, 2, 1, 0), (10, 4, 1, 2)),
}
D2C_OLD = dict(n=5713, k=(2851, 4134, 3423))          # lượt chấm chính trên bộ đề 2017–2023: số câu, số câu đúng của ba mô hình
# p Monte Carlo của phép xáo nhãn (100 000 lần xáo, seed 12). Là số đo: nó phụ thuộc thứ tự câu của lượt chạy nên không dựng
# lại được từ số đếm. Thứ tự: ba mô hình (phép so A, phép so chung); Qwen3.5-0.8B, Qwen3.5-4B (phép so B)
D2C_P_PERM = {"A": (1.0, 0.8534714652853471, 0.05787942120578794), "chung": (1.0, 0.8534714652853471, 0.4772152278477215),
              "B": (0.07107928920710793, 0.6221137788622114)}
D2C_P_GOLD = ((0.024480618332442312, 0.3257109547817905), (0.0101207340721166, 0.6817888838093793),
              (0.047039056139986365, 0.049742567659979586))      # phép so A trên xác suất đặt lên đáp án đúng: (Δ, p)
D2C_RUN = dict(n_passes=800, n_changed=(0, 0, 0), low_mass=(0, 0, 3), unanswered=(0, 0, 0))    # kiểm môi trường; khối xác suất
ALPHA, N_MODELS = 0.05, 3


def body(text: str) -> str:
    """Phần thân của tệp LaTeX, bỏ các dòng chú thích."""
    return "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("%"))


def cells(line: str) -> list:
    return [c.strip().rstrip("\\").strip() for c in line.split("&")]


def table(text: str, label: str) -> list:
    """Các dòng của bảng mang nhãn `label`."""
    blocks = [b for b in text.split("\\begin{table}") if f"\\label{{{label}}}" in b]
    assert len(blocks) == 1, f"Không tìm thấy đúng một bảng {label}"
    return blocks[0].split("\\end{table}")[0].splitlines()


def sg(x: float, digits: int) -> str:
    """Số có dấu: 0.0132 -> '+0{,}0132'."""
    return f"{x:+.{digits}f}".replace(".", "{,}")


def ng(n: int) -> str:
    """Số nguyên có dấu tách hàng nghìn kiểu LaTeX: 1892 -> '1\\,892'."""
    return f"{n:,}".replace(",", "\\,")


def text_d2() -> str:
    return body(tex("D2_ghi_nho.tex"))


# --------------------------------------------------------------------------------------
# D2(a)
# --------------------------------------------------------------------------------------

def test_d2a_table():
    rows = table(text_d2(), "tab:D2a")
    for name, m in D2A.items():
        se = (m["ci_high"] - m["ci_low"]) / (2 * Z975)
        expected = [name, f"${ng(m['n'])}$", f"${vn(m['spread'], 3)}$", f"${sg(m['d'], 4)}$",
                    f"$[{vn(m['ci_low'], 4)};\\ {vn(m['ci_high'], 4)}]$", f"${vn(m['p_bonf'], 2)}$", f"${vn(m['z'], 2)}$",
                    f"${vn(m['z_placebo'], 2)}$", f"${vn((Z975 + Z80) * se, 3)}$"]
        line = next(l for l in rows if l.startswith(name + " "))
        assert cells(line) == expected, (cells(line), expected)
        assert abs(m["d"] / se) == __import__("pytest").approx(m["z"], abs=1e-6)          # z ghi trong tệp khớp D và khoảng tin cậy
        assert m["z"] < m["z_placebo"]                                                     # không D nào nổi hơn giả dược


def test_d2a_numbers_in_the_text():
    text = text_d2()
    for label, values, digits in (("phụ", [D2A_SECONDARY[m][0] for m in MODELS], 4), ("bám", [D2A_ANCHOR[m][0] for m in MODELS], 4),
                                  ("góc", [D2A_SLOPE[m][0] for m in MODELS], 4)):
        expected = " / ".join(f"${sg(v, digits)}$" for v in values)
        assert expected in " ".join(text.split()), (label, expected)
    for values in ([D2A_SECONDARY[m][1] for m in MODELS], [D2A_ANCHOR[m][1] for m in MODELS], [D2A_SLOPE[m][1] for m in MODELS]):
        expected = " / ".join(f"${vn(v, 2)}$" for v in values)
        assert expected in " ".join(text.split()), expected
    flat = " ".join(text.split())
    assert " / ".join(f"${D2A_ONLY_CORRECT[m][0]}$" for m in MODELS) in flat
    assert " / ".join(f"${min(D2A_ONLY_CORRECT[m][1])}$--${max(D2A_ONLY_CORRECT[m][1])}$" for m in MODELS) in flat
    # Cận trên 95% của D, tính bằng phần trăm
    assert " / ".join(f"${vn(100 * D2A[m]['ci_high'], 1)}\\%$" for m in MODELS) in flat
    assert max(abs(D2A[m]["d"]) for m in MODELS) < 0.006 and f"${vn(min(D2A[m]['spread'] for m in MODELS), 2)}$" in flat
    assert f"${vn(max(D2A[m]['spread'] for m in MODELS), 2)}$" in flat


# --------------------------------------------------------------------------------------
# D2(b)
# --------------------------------------------------------------------------------------

def d2b_stats(m: dict) -> dict:
    n = m["n"]
    pd = paired_difference(m["n_gain"], m["n_loss"], n)                        # A = biến thể, B = gốc
    p = mcnemar(m["n_gain"], m["n_loss"])["p_exact"]
    return {"acc_orig": m["k_orig"] / n, "acc_var": (m["k_orig"] - m["n_loss"] + m["n_gain"]) / n, "delta": pd["diff"],
            "ci_low": pd["ci_low"], "ci_high": pd["ci_high"], "p": p, "p_bonf": min(1.0, N_MODELS * p),
            "mde": (ND.inv_cdf(1 - ALPHA / N_MODELS / 2) + Z80) * pd["se"]}


def test_d2b_table():
    rows = table(text_d2(), "tab:D2b")
    for name, m in D2B.items():
        s = d2b_stats(m)
        expected = [f"${vn(s['acc_orig'], 4)}$", f"${vn(s['acc_var'], 4)}$", f"${sg(s['delta'], 4)}$",
                    f"$[{sg(s['ci_low'], 4)};\\ {sg(s['ci_high'], 4)}]$", f"${m['n_loss']}$", f"${m['n_gain']}$",
                    f"${vn(s['p'], 3)}$", f"${vn(s['p_bonf'], 3)}$", f"${vn(s['mde'], 4)}$"]
        line = next(l for l in rows if l.startswith(name))
        assert cells(line)[1:] == expected, (cells(line), expected)


def test_d2b_invalid_variants_and_reading():
    flat = " ".join(text_d2().split())
    r = invalid_rate(D2B_VOTES)
    assert (r["n_invalid"], r["n"]) == (3, 100) and (r["lower"], r["upper"]) == wilson_interval(3, 100)
    assert f"${vn(100 * r['lower'], 2)}\\%$ đến ${vn(100 * r['upper'], 2)}\\%$" in flat
    assert f"r_U = {vn(r['upper'], 4)}" in flat
    assert f"kappa Fleiss ${vn(fleiss_kappa(D2B_VOTES)['kappa'], 3)}$" in flat
    assert sum(sum(v) == 3 for v in D2B_VOTES) + sum(sum(v) == 0 for v in D2B_VOTES) == 97 and "nhất trí ở $97$ dòng" in flat
    stats = {name: d2b_stats(m) for name, m in D2B.items()}
    bounds = [invalid_drop_bounds(r["upper"], stats[name]["acc_orig"])["even"] for name in MODELS]
    assert " / ".join(f"${vn(b, 4)}$" for b in bounds) in flat
    for name in MODELS:                                                        # cách đọc đã chốt: cả ba "không khác có ý nghĩa"
        assert reading(stats[name]["delta"], stats[name]["p"], r["upper"], stats[name]["acc_orig"], ALPHA, N_MODELS)["label"] == READINGS[2]
    assert "``không khác có ý nghĩa''" in flat
    assert stats["Qwen3.5-0.8B"]["delta"] >= 0 and stats["Gemma 4 E2B"]["delta"] >= 0


def test_d2b_sensitivity_remark():
    flat = " ".join(text_d2().split())
    stats = {name: d2b_stats(m) for name, m in D2B.items()}
    mdes = [100 * s["mde"] for s in stats.values()]
    assert f"${vn(min(mdes), 1)}$ đến ${vn(max(mdes), 1)}$ điểm phần trăm" in flat
    assert f"${vn(stats['Qwen3.5-0.8B']['ci_low'], 4)}$ ở Qwen3.5-0.8B" in flat
    assert f"${vn(stats['Gemma 4 E2B']['ci_low'], 4)}$ ở Gemma 4 E2B" in flat
    assert f"${vn(-100 * stats['Gemma 4 E2B']['ci_low'], 1)}$ điểm phần trăm" in flat


def test_d2b_probability_on_the_gold_answer():
    flat = " ".join(text_d2().split())
    assert " / ".join(f"${sg(D2B[m]['d_p_gold'], 4)}$" for m in MODELS) in flat
    low, high = D2B["Qwen3.5-4B"]["ci_p_gold"]
    assert f"(${vn(low, 4)}$ đến ${vn(high, 4)}$)" in flat
    assert [m for m in MODELS if D2B[m]["ci_p_gold"][1] < 0 or D2B[m]["ci_p_gold"][0] > 0] == ["Qwen3.5-4B"]


def test_d2b_automatic_check_numbers():
    flat = " ".join(text_d2().split())
    a = D2B_AUTO
    assert a["n_eligible"] - a["n_pilot"] == a["n_main"] and a["question"][1] + a["completion"][1] == a["n_main"]
    assert a["question"][0] + a["completion"][0] == a["n_ok"] == D2B["Gemma 4 E2B"]["n"]
    low, high = wilson_interval(a["n_ok"], a["n_main"])
    assert f"${ng(a['n_ok'])}$ trên ${ng(a['n_main'])}$ biến thể đạt, tức ${vn(100 * a['n_ok'] / a['n_main'], 1)}\\%$" in flat
    assert f"${vn(100 * low, 1)}\\%$ đến ${vn(100 * high, 1)}\\%$" in flat
    assert f"``không đổi'' ${ng(a['unchanged'])}$ câu" in flat and f"``gần như không đổi'' ${a['nearly']}$ câu" in flat
    assert f"${ng(a['n_eligible'])}$ trên ${ng(a['n_all'])}$ câu đủ điều kiện" in flat and f"${ng(a['n_main'])}$ câu, gọi là" in flat
    for key, word in (("question", "Câu hỏi đạt"), ("completion", "câu bỏ lửng chỉ đạt")):
        k, n = a[key]
        assert f"{word} ${vn(100 * k / n, 1)}\\%$ (${ng(k)}$ trên ${ng(n)}$)" in flat
    assert f"${vn(100 * a['toan'][0] / a['toan'][1], 1)}\\%$ (Toán)" in flat and f"${vn(100 * a['su'][0] / a['su'][1], 1)}\\%$ (Lịch sử)" in flat


# --------------------------------------------------------------------------------------
# D2(c): dữ liệu và độ nhạy biết trước
# --------------------------------------------------------------------------------------

def d2c_counts():
    n = {name: k for name, _, k, _, _ in D2C_EXAMS}
    period = {p: sum(k for _, q, k, _, _ in D2C_EXAMS if q == p) for p in (0, 1, 2)}
    gemma = (n["thpt-2025-tham_khao"] + n["dgnl-dhqghcm-2025-minh_hoa"], period[1] + period[2])     # trước, sau
    qwen = (n["thpt-2025-tham_khao"], n["thpt-2026-chinh_thuc"])
    return n, period, gemma, qwen


def test_d2c_data_table_and_counts():
    text = text_d2()
    flat = " ".join(text.split())
    n, period, gemma, qwen = d2c_counts()
    assert sum(period.values()) == D2C["n_eval"] == D2C["n_new"] - D2C["n_image"]
    assert f"${ng(D2C['n_new'])}$ bản ghi mới; loại ${D2C['n_image']}$ câu cần hình, còn ${ng(D2C['n_eval'])}$ câu" in flat
    assert f"${period[1] + period[2]}$ câu của đợt 1 và đợt 2 là tập sau mốc; ${period[0]}$ câu của đợt 0" in flat
    rows = [cells(l) for l in table(text, "tab:D2c-du-lieu") if l.count("&") == 5 and "Số câu" not in l]
    assert len(rows) == len(D2C_EXAMS)
    for row, (_, p, k, name, month) in zip(rows, D2C_EXAMS):
        assert row[:4] == [str(p), name, f"${month}$", f"${k}$"], row
        assert row[4] == ("trước mốc" if p == 0 else "sau mốc")                                    # Gemma 4 E2B: mốc 1/2025
        assert row[5] == {0: "trước mốc$^{\\dagger}$", 1: "không rõ", 2: "sau mốc"}[p]             # Qwen3.5: cận trên 3/2026
    a, b, c, d = D2C["key_thpt_ref"]
    assert a + b + c + d == n["thpt-2025-tham_khao"]
    assert f"${a}$ trên ${n['thpt-2025-tham_khao']}$ câu (B ${b}$, C ${c}$, D ${d}$)" in flat
    assert f"(${gemma[0]}$ câu), phía sau là đề chính thức THPT 2025, 2026 và đề minh họa ĐHQG-HCM 2026 (${gemma[1]}$ câu)" in flat
    assert f"2025 (${qwen[0]}$ câu), phía sau là đề chính thức THPT 2026 (${qwen[1]}$ câu)" in flat
    assert "[CHỜ CHẠY" not in flat                                                              # kết quả đã điền 30/11/2026


def test_d2c_expected_sensitivity():
    flat = " ".join(text_d2().split())
    _, _, gemma, qwen = d2c_counts()
    k = ND.inv_cdf(1 - ALPHA / (2 * N_MODELS)) + Z80
    se_q, se_g = (0.25 * (1 / qwen[0] + 1 / qwen[1])) ** 0.5, (0.25 * (1 / gemma[0] + 1 / gemma[1])) ** 0.5
    assert f"khoảng ${vn(se_q, 3)}$ với hai mô hình Qwen3.5 và ${vn(se_g, 3)}$ với Gemma 4 E2B" in flat
    assert f"vào khoảng ${vn(k * se_q, 3)}$ và ${vn(k * se_g, 3)}$" in flat
    # "kém nhạy hơn khoảng năm đến tám lần": so với hiệu nhỏ nhất phát hiện được của phần (b)
    mde_b = [(ND.inv_cdf(1 - ALPHA / (2 * N_MODELS)) + Z80) * paired_difference(D2B[m]["n_loss"], D2B[m]["n_gain"], D2B[m]["n"])["se"]
             for m in MODELS]
    assert 4.5 < k * se_g / max(mde_b) < 5.5 and 8 < k * se_q / min(mde_b) < 9


def test_d2c_counts_match_built_data():
    """Nếu máy có tệp dữ liệu đã dựng thì các số chép ở trên phải trùng tệp đó."""
    import json
    from pathlib import Path

    import pytest
    path = Path(__file__).resolve().parents[1] / "data" / "processed" / "sau_moc" / "stats.json"
    if not path.exists():
        pytest.skip(f"Không có {path}")
    stats = json.loads(path.read_text(encoding="utf-8"))
    assert {name: (d["period"], d["n"]) for name, d in stats["by_exam"].items()} == {name: (p, k) for name, p, k, _, _ in D2C_EXAMS}
    assert (stats["n_new_records"], stats["n_new_eval"], stats["excluded"]["has_image"]) == (D2C["n_new"], D2C["n_eval"], D2C["n_image"])
    assert (stats["n_after"], stats["n_control"], stats["n_near_dup"], stats["excluded"]["dup_of"]) == (562, 510, 0, 0)
    assert {m: d["n"] for m, d in stats["after_cutoff"].items()} == {"gemma-4-E2B": 562, "qwen3.5": 226}
    for (_, p, _, _, month), d in ((e, stats["by_exam"][e[0]]) for e in D2C_EXAMS):
        mm, yyyy = month.split("/")
        assert all(day.startswith(f"{yyyy}-{int(mm):02d}") for day in d["published"]), (month, d["published"])
    # Phân bố đáp án của đề tham khảo THPT 2025, đếm lại từ tệp đối chứng
    groups = json.loads((path.parent / "nhom.json").read_text(encoding="utf-8"))["questions"]
    keys = [json.loads(l)["answer"] for l in (path.parent / "eval_doi_chung.jsonl").read_text(encoding="utf-8").splitlines()
            if groups[json.loads(l)["id"]]["exam"] == "thpt-2025-tham_khao"]
    assert tuple(keys.count(c) for c in "ABCD") == D2C["key_thpt_ref"]


# --------------------------------------------------------------------------------------
# D2(c): kết quả của notebook 17
# --------------------------------------------------------------------------------------

D2C_PERIOD = {name: p for name, p, _, _, _ in D2C_EXAMS}
D2C_BEFORE = tuple(e for e, p in D2C_PERIOD.items() if p == 0)
D2C_AFTER = {"Qwen3.5-0.8B": tuple(e for e, p in D2C_PERIOD.items() if p == 2),       # cận trên 3/2026: đợt 1 là "không rõ"
             "Qwen3.5-4B": tuple(e for e, p in D2C_PERIOD.items() if p == 2),
             "Gemma 4 E2B": tuple(e for e, p in D2C_PERIOD.items() if p >= 1)}         # mốc công bố 1/2025
K_A = ND.inv_cdf(1 - ALPHA / (2 * N_MODELS)) + Z80                                    # hệ số của hiệu nhỏ nhất phát hiện được, 3 phép thử
K_B = ND.inv_cdf(1 - ALPHA / (2 * 2)) + Z80                                           # phép so B: 2 phép thử


def family(exam: str) -> str:
    """"thpt-2025-tham_khao" -> "thpt"; "dgnl-dhqghcm-2026-minh_hoa" -> "dgnl-dhqghcm"."""
    return exam.rsplit("-", 2)[0]


def d2c_exam(exam: str) -> tuple:
    """(số câu, số câu đúng của ba mô hình) của một đề."""
    rows = [r for (e, _), r in D2C_COUNTS.items() if e == exam]
    return tuple(sum(r[i] for r in rows) for i in range(4))


def d2c_contrast(model: str, before: tuple, after: tuple) -> dict:
    """Phép so có phân tầng theo (kỳ thi, môn), dựng lại dãy đúng/sai từ số đếm. p xáo nhãn không tính ở đây."""
    m = MODELS.index(model)
    values, group, strata = [], [], []
    for (exam, subject), row in D2C_COUNTS.items():
        if exam in before or exam in after:
            n, k = row[0], row[1 + m]
            values += [1] * k + [0] * (n - k)
            group += [exam in after] * n
            strata += [f"{family(exam)} | {subject}"] * n
    return stratified_contrast(values, group, strata, n_perm=0)


def d2c_gap(model: str, n_perm: int = 0) -> dict:
    """Phép so B của `model` với Gemma 4 E2B, dựng lại từ số đếm chung theo môn."""
    ca, cb, x, strata = [], [], [], []
    for (a, subject), sides in D2C_PAIRS.items():
        if a == model:
            for in_x, (n11, n10, n01, n00) in zip((True, False), sides):
                ca += [1] * (n11 + n10) + [0] * (n01 + n00)
                cb += [1] * n11 + [0] * n10 + [1] * n01 + [0] * n00
                x += [in_x] * (n11 + n10 + n01 + n00)
                strata += [subject] * (n11 + n10 + n01 + n00)
    return gap_contrast(ca, cb, x, [not v for v in x], strata, n_perm=n_perm)


def test_d2c_result_counts_are_consistent():
    for exam, _, n, _, _ in D2C_EXAMS:
        assert d2c_exam(exam)[0] == n, exam
    assert sum(r[0] for r in D2C_COUNTS.values()) == D2C["n_eval"] and all(max(r[1:]) <= r[0] for r in D2C_COUNTS.values())
    for (model, subject), (cx, cy) in D2C_PAIRS.items():                    # số đếm chung khớp số đếm theo đề
        m = MODELS.index(model)
        for exam, (n11, n10, n01, n00) in (("thpt-2025-chinh_thuc", cx), ("thpt-2026-chinh_thuc", cy)):
            row = D2C_COUNTS[(exam, subject)]
            assert (n11 + n10 + n01 + n00, n11 + n10, n11 + n01) == (row[0], row[1 + m], row[3]), (model, subject, exam)
    assert len(D2C_PAIRS) == 2 * 10 and len(D2C_COUNTS) == 3 * 10 + 2 * 5 + 8


def test_d2c_accuracy_table():
    rows = [cells(l) for l in table(text_d2(), "tab:D2c-acc") if l.count("&") == 5 and "Số câu" not in l]
    old = ["cũ", "THPT 2017--2023 (lượt chấm chính)", f"${ng(D2C_OLD['n'])}$"] + [f"${vn(k / D2C_OLD['n'], 3)}$" for k in D2C_OLD["k"]]
    assert rows[0] == old, (rows[0], old)
    assert len(rows) == 1 + len(D2C_EXAMS)
    for row, (exam, p, n, name, _) in zip(rows[1:], D2C_EXAMS):
        c = d2c_exam(exam)
        assert row == [str(p), name, f"${n}$"] + [f"${vn(k / n, 3)}$" for k in c[1:]], row


def test_d2c_contrast_a_table_and_reading():
    rows = table(text_d2(), "tab:D2c")
    for name, p_perm in zip(MODELS, D2C_P_PERM["A"]):
        r = d2c_contrast(name, D2C_BEFORE, D2C_AFTER[name])
        p_used = max(r["p"], p_perm)                                        # p dùng để đọc: số lớn hơn trong hai p
        read = cutoff_reading(r["delta"], p_used, ALPHA, N_MODELS)
        expected = [f"${r['n_b']}$", f"${r['n_a']}$", f"${vn(r['mean_b'], 4)}$", f"${vn(r['mean_a'], 4)}$", f"${sg(r['delta'], 4)}$",
                    f"$[{sg(r['ci_low'], 4)};\\ {sg(r['ci_high'], 4)}]$", f"${vn(p_used, 3)}$", f"${vn(read['p_adjusted'], 3)}$",
                    f"${vn(K_A * r['se'], 3)}$"]
        line = next(l for l in rows if l.startswith(name + " "))
        assert cells(line)[1:] == expected, (cells(line), expected)
        assert read["label"] == CUTOFF_READINGS[1] and abs(r["p"] - p_perm) < 0.01          # "không khác có ý nghĩa"; hai p sát nhau
    q, g = d2c_contrast("Qwen3.5-4B", D2C_BEFORE, D2C_AFTER["Qwen3.5-4B"]), d2c_contrast("Gemma 4 E2B", D2C_BEFORE, D2C_AFTER["Gemma 4 E2B"])
    _, _, gemma, qwen = d2c_counts()
    assert (q["n_b"], q["n_a"], q["n_strata"]) == (qwen[0], qwen[1], 10) and (g["n_b"], g["n_a"], g["n_strata"]) == (gemma[0], gemma[1], 15)
    assert "``không khác có ý nghĩa''" in " ".join(text_d2().split())


def test_d2c_gemma_increase_is_explained_in_the_text():
    flat = " ".join(text_d2().split())
    g = d2c_contrast("Gemma 4 E2B", D2C_BEFORE, D2C_AFTER["Gemma 4 E2B"])
    assert g["delta"] > 0 and g["ci_low"] > 0                                # tăng; khoảng chưa hiệu chỉnh không chứa 0
    p_used = max(g["p"], D2C_P_PERM["A"][2])
    assert f"giá trị $p$ dùng để đọc là ${vn(p_used, 3)}$, sau Bonferroni là ${vn(3 * p_used, 3)}$" in flat
    assert f"Hiệu thô giữa hai phía là ${sg(g['raw_delta'], 4)}$" in flat
    thpt_after = sum(d2c_exam(e)[0] for e in D2C_AFTER["Gemma 4 E2B"] if family(e) == "thpt")
    assert f"(${thpt_after}/{g['n_a']}$ so với ${d2c_exam('thpt-2025-tham_khao')[0]}/{g['n_b']}$)" in flat
    hcm = [s for s in g["strata"] if s["stratum"].startswith("dgnl-dhqghcm")]
    assert len(hcm) == 5
    assert f"đóng góp ${sg(sum(s['weight'] * s['diff'] for s in hcm), 4)}$" in flat
    assert f"${vn(100 * sum(s['weight'] for s in hcm), 1)}\\%$ trọng số" in flat
    a, b = d2c_exam("dgnl-dhqghcm-2026-minh_hoa"), d2c_exam("dgnl-dhqghcm-2025-minh_hoa")
    raw = [a[i] / a[0] - b[i] / b[0] for i in (1, 2, 3)]
    assert min(raw) > 0 and " / ".join(f"${sg(v, 3)}$" for v in raw) in flat      # đề 2026 dễ hơn với cả ba mô hình


def test_d2c_common_contrast_and_contrast_b():
    flat = " ".join(text_d2().split())
    common = [d2c_contrast(m, ("thpt-2025-tham_khao",), ("thpt-2026-chinh_thuc",)) for m in MODELS]
    assert " / ".join(f"${sg(r['delta'], 4)}$" for r in common) in flat
    assert " / ".join(f"${vn(max(r['p'], p), 2)}$" for r, p in zip(common, D2C_P_PERM["chung"])) in flat
    for m in MODELS[:2]:                                                     # với Qwen3.5, phép so chung trùng phép so A
        assert common[MODELS.index(m)]["delta"] == d2c_contrast(m, D2C_BEFORE, D2C_AFTER[m])["delta"]
    gaps = [d2c_gap(m) for m in MODELS[:2]]
    for r, p_perm, word in zip(gaps, D2C_P_PERM["B"], ("Qwen3.5-0.8B", "Qwen3.5-4B")):
        p_used = max(r["p"], p_perm)
        assert (r["n_a"], r["n_b"], r["n_strata"]) == (228, 226, 10) and abs(r["p"] - p_perm) < 0.01
        assert (f"${sg(r['delta'], 4)}$ với {word} (khoảng tin cậy $95\\%$ từ ${sg(r['ci_low'], 4)}$ đến ${sg(r['ci_high'], 4)}$, "
                f"$p = {vn(p_used, 3)}$, sau Bonferroni cho hai phép thử ${vn(min(1.0, 2 * p_used), 3)}$)") in flat, (word, r["delta"], p_used)
        assert min(1.0, 2 * p_used) >= ALPHA                                 # không cái nào có ý nghĩa
    assert f"là ${vn(K_B * gaps[0]['se'], 3)}$ và ${vn(K_B * gaps[1]['se'], 3)}$" in flat
    x, y = d2c_exam("thpt-2025-chinh_thuc"), d2c_exam("thpt-2026-chinh_thuc")
    for r, i in zip(gaps, (1, 2)):                                           # bốn độ chính xác thành phần khớp số đếm theo đề
        assert [r["acc_a_x"], r["acc_b_x"], r["acc_a_y"], r["acc_b_y"]] == __import__("pytest").approx(
            [x[i] / x[0], x[3] / x[0], y[i] / y[0], y[3] / y[0]], abs=1e-12)


def test_d2c_sensitivity_and_other_numbers_in_the_text():
    flat = " ".join(text_d2().split())
    res = [d2c_contrast(m, D2C_BEFORE, D2C_AFTER[m]) for m in MODELS]
    mdes = [K_A * r["se"] for r in res]
    assert " / ".join(f"${vn(v, 3)}$" for v in mdes) in flat
    _, _, gemma, qwen = d2c_counts()                                         # mức tính trước khi chấm là trường hợp xấu nhất
    assert max(mdes[:2]) <= K_A * (0.25 * (1 / qwen[0] + 1 / qwen[1])) ** 0.5 and mdes[2] <= K_A * (0.25 * (1 / gemma[0] + 1 / gemma[1])) ** 0.5
    assert f"${vn(res[0]['ci_low'], 4)}$ ở Qwen3.5-0.8B và ${vn(res[1]['ci_low'], 4)}$ ở Qwen3.5-4B" in flat
    assert f"chừng ${-100 * res[0]['ci_low']:.0f}$ và ${-100 * res[1]['ci_low']:.0f}$ điểm phần trăm" in flat
    assert f"từ khoảng ${vn(min(mdes), 2)}$ đến ${vn(max(mdes), 2)}$" in flat
    # xác suất đặt lên đáp án đúng (số đo)
    assert " / ".join(f"${sg(d, 4)}$" for d, _ in D2C_P_GOLD) in flat and " / ".join(f"${vn(p, 3)}$" for _, p in D2C_P_GOLD) in flat
    # độ chính xác trên tập chắc chắn chưa gặp
    after = [sum(d2c_exam(e)[1 + i] for e in D2C_AFTER[m]) / sum(d2c_exam(e)[0] for e in D2C_AFTER[m]) for i, m in enumerate(MODELS)]
    assert " / ".join(f"${vn(v, 3)}$" for v in after) in flat
    # đề cũ so với đề THPT mới
    for i, m in enumerate(MODELS):
        new = [d2c_exam(e)[1 + i] / d2c_exam(e)[0] for e in D2C_PERIOD if family(e) == "thpt"]
        assert f"${vn(min(new), 2)}$--${vn(max(new), 2)}$ so với ${vn(D2C_OLD['k'][i] / D2C_OLD['n'], 3)}$" in flat, m
        assert min(new) > D2C_OLD["k"][i] / D2C_OLD["n"]
    # điều kiện của lượt chấm
    assert D2C_RUN["n_changed"] == (0, 0, 0) and f"$0$ trên ${D2C_RUN['n_passes']}$ lượt đổi lựa chọn ở cả ba mô hình" in flat
    assert D2C_RUN["low_mass"] == (0, 0, 3) and "Gemma 4 E2B có $3$ lượt" in flat and D2C_RUN["unanswered"] == (0, 0, 0)


def test_d2c_recorded_permutation_p_matches_a_fresh_run():
    """p Monte Carlo chép từ lượt chạy phải nằm trong sai số lấy mẫu của một lượt xáo mới trên dãy dựng lại từ số đếm."""
    m = "Gemma 4 E2B"
    values, group, strata = [], [], []
    for (exam, subject), row in D2C_COUNTS.items():
        if exam in D2C_BEFORE or exam in D2C_AFTER[m]:
            values += [1] * row[3] + [0] * (row[0] - row[3])
            group += [exam in D2C_AFTER[m]] * row[0]
            strata += [f"{family(exam)} | {subject}"] * row[0]
    fresh = stratified_contrast(values, group, strata, n_perm=20000, seed=7)
    assert abs(fresh["p_perm"] - D2C_P_PERM["A"][2]) < 0.01, fresh["p_perm"]
    assert abs(d2c_gap("Qwen3.5-0.8B", n_perm=20000)["p_perm"] - D2C_P_PERM["B"][0]) < 0.012


# D2(b), bước chọn mô hình sinh: mức độ độc lập của ba người chấm (nhóm trả lời 30/11/2026: SV2 và SV3 chấm cùng nhau).
# Số chép từ bảng do_vung và ghi_chu_trung của results/14_D2b_chon_mo_hinh_sinh/d2b_chon.json (đọc lại 30/11/2026):
# (hợp lệ, đạt kiểm tự động) của Qwen3.5-4B theo quy tắc "ít nhất 2 trong 3" và khi chỉ dùng phiếu của riêng SV1.
D2B_STEP1 = {"hien_hanh": {"quy_tac": (32, 34), "chi_SV1": (32, 34)}, "truoc_khi_siet": {"quy_tac": (32, 37), "chi_SV1": (32, 37)},
             "ghi_chu_trung_SV2_SV3": (10, 10)}


def test_d2b_step1_reviewers_were_not_independent():
    from src.eval.paraphrase import MIN_VALID_VOTES
    flat = " ".join(text_d2().split())
    assert "[NHÓM ĐIỀN" not in flat
    a, b = D2B_STEP1["ghi_chu_trung_SV2_SV3"]
    assert f"SV2 và SV3 ngồi chấm cùng nhau và ghi chung nhận xét: ghi chú của hai cột trùng nguyên văn ở ${a}/{b}$ dòng" in flat
    assert MIN_VALID_VOTES == 2 and "theo quy tắc ``ít nhất hai trên ba phiếu'' thì ý kiến chung của SV2 và SV3 đã đủ quyết định" in flat
    now, old = D2B_STEP1["hien_hanh"], D2B_STEP1["truoc_khi_siet"]
    assert now["chi_SV1"] == now["quy_tac"] and old["chi_SV1"] == old["quy_tac"]          # chỉ phiếu SV1 cho cùng kết quả
    assert (f"chỉ dùng phiếu của riêng SV1 thì Qwen3.5-4B vẫn đạt ${now['chi_SV1'][0]}/{now['chi_SV1'][1]}$ "
            f"(và ${old['chi_SV1'][0]}/{old['chi_SV1'][1]}$ với phép kiểm cũ)") in flat
    # khớp với hai tỉ lệ đã ghi ở gạch đầu dòng "giữ từ cuối"
    assert f"đạt ${old['quy_tac'][0]}/{old['quy_tac'][1]}$, tức ${vn(100 * old['quy_tac'][0] / old['quy_tac'][1], 1)}\\%$" in flat
    assert f"đạt ${now['quy_tac'][0]}/{now['quy_tac'][1]}$, tức ${vn(100 * now['quy_tac'][0] / now['quy_tac'][1], 1)}\\%$" in flat
