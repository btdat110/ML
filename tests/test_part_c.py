"""Kiểm lại các con số của Phần C (bài tính tay) bằng mã của Phần A.

Mỗi bài có hai loại test:
  - tính lại từng con số từ giả thiết, dùng hàm của Phần A khi có (ví dụ `kv_cache_bytes`);
  - dò trong tệp LaTeX của bài (report/sections/C*.tex) xem con số đang ghi có đúng là con số vừa
    tính không, để lời giải và mã không lệch nhau. Nếu không có thư mục report (ví dụ khi chỉ chép
    src/ và tests/ lên Drive) thì loại test này tự bỏ qua.

Chạy:  python -m pytest tests/test_part_c.py -q
"""

import math
import re
from fractions import Fraction as F
from pathlib import Path

import pytest

from src.utils.kvcache import kv_cache_bytes

SECTIONS = Path(__file__).resolve().parent.parent / "report" / "sections"
GB, GIB, MIB = 10 ** 9, 2 ** 30, 2 ** 20


def vn(x: float, digits: int) -> str:
    """Số thập phân viết kiểu LaTeX tiếng Việt: 16.147 -> '16{,}147'."""
    return f"{x:.{digits}f}".replace(".", "{,}")


def tex(name: str) -> str:
    """Nội dung một mục của báo cáo: tệp ở sections/ nối với tệp cùng tên ở appendix/ (nếu có).

    Từ 30/11/2026 báo cáo được rút gọn: phần chi tiết của mỗi mục được chuyển NGUYÊN VĂN sang
    report/appendix/<cùng tên>. Các test dò số vì thế đọc cả hai tệp như một văn bản.
    """
    path = SECTIONS / name
    if not path.exists():
        pytest.skip(f"Không có {path}: bỏ qua phần dò tệp LaTeX")
    text = path.read_text(encoding="utf-8")
    extra = SECTIONS.parent / "appendix" / name
    if extra.exists():
        text += "\n" + extra.read_text(encoding="utf-8")
    return text


# --------------------------------------------------------------------------------------
# C1. Bộ nhớ trọng số và KV cache của mô hình 7B
# --------------------------------------------------------------------------------------
# Giả thiết của lời giải (xem report/sections/C1_bo_nho.tex). Đổi giả thiết thì đổi ở đây trước.
C1 = dict(n_params=7 * 10 ** 9, n_layer=32, d_model=4096, n_ctx=4096, n_head=32, bytes_kv=2, gpu=16 * GB)
C1_BITS = {"FP16": 16, "INT8": 8, "INT4": 4}


def c1_numbers() -> dict:
    d_head = C1["d_model"] // C1["n_head"]
    kv = kv_cache_bytes(C1["n_layer"], C1["n_ctx"], C1["n_head"], d_head, C1["bytes_kv"])
    out = {"d_head": d_head, "kv": kv,
           "per_token": kv_cache_bytes(C1["n_layer"], 1, C1["n_head"], d_head, C1["bytes_kv"])}
    for name, bits in C1_BITS.items():
        w = C1["n_params"] * bits // 8
        out[name] = {"weights": w, "total": w + kv, "share": kv / (w + kv), "left": C1["gpu"] - (w + kv)}
    return out


def test_c1_weights():
    n = c1_numbers()
    assert n["FP16"]["weights"] == 14 * GB
    assert n["INT8"]["weights"] == 7 * GB
    assert n["INT4"]["weights"] == 3.5 * GB


def test_c1_kv_cache_follows_theorem_b5():
    n = c1_numbers()
    assert n["d_head"] == 128
    assert n["kv"] == 2 * 32 * 4096 * 32 * 128 * 2 == 2 ** 31 == 2 * GIB
    assert n["per_token"] == 2 ** 19 == 524_288 == MIB // 2
    assert n["kv"] == C1["n_ctx"] * n["per_token"]
    # MHA với d_head = d_model / n_head: công thức rút gọn 2 · n_layer · n_ctx · d_model · b
    assert n["kv"] == 2 * C1["n_layer"] * C1["n_ctx"] * C1["d_model"] * C1["bytes_kv"]


def test_c1_totals_against_16_gb():
    n = c1_numbers()
    assert n["FP16"]["total"] == 16_147_483_648 and n["FP16"]["left"] < 0        # không vừa 16 GB
    assert n["INT8"]["total"] == 9_147_483_648 and n["INT8"]["left"] > 0
    assert n["INT4"]["total"] == 5_647_483_648 and n["INT4"]["left"] > 0
    assert round((16 * GIB - n["FP16"]["total"]) / GIB, 3) == 0.961              # nếu hiểu là 16 GiB
    # ngữ cảnh dài nhất mà FP16 còn vừa 16 GB
    longest = (C1["gpu"] - n["FP16"]["weights"]) // n["per_token"]
    assert longest == 3814
    assert n["FP16"]["weights"] + longest * n["per_token"] <= C1["gpu"] < n["FP16"]["weights"] + (longest + 1) * n["per_token"]
    # số chuỗi dài 4096 token chứa được trong phần còn lại sau trọng số
    assert (C1["gpu"] - n["INT4"]["weights"]) // n["kv"] == 5
    assert (C1["gpu"] - n["INT8"]["weights"]) // n["kv"] == 4


def test_c1_remarks():
    n = c1_numbers()
    gqa = kv_cache_bytes(C1["n_layer"], C1["n_ctx"], 8, n["d_head"], C1["bytes_kv"])
    assert gqa == 2 ** 29 == 512 * MIB and gqa * 4 == n["kv"]
    assert n["FP16"]["weights"] + gqa < C1["gpu"]
    assert C1["n_params"] * (4 + 16 / 64) / 8 == 3.71875 * GB                    # 4,25 bit mỗi trọng số
    # tỉ lệ đo trên Qwen3.5-4B (notebook 08, phiên ee23e50a), tính từ số byte đã ghi
    footprint = {"FP16": 9_078_531_456, "INT8": 5_180_188_032, "INT4": 3_231_016_320}    # get_memory_footprint
    allocated = {"FP16": 9_078_560_768, "INT8": 5_205_204_992, "INT4": 3_536_342_016}    # cấp phát sau khi tải
    assert [round(footprint[m] / footprint["FP16"], 3) for m in ("INT8", "INT4")] == [0.571, 0.356]
    assert [round(allocated[m] / allocated["FP16"], 3) for m in ("INT8", "INT4")] == [0.573, 0.390]


def test_c1_numbers_in_the_latex_file():
    text, n = tex("C1_bo_nho.tex"), c1_numbers()
    for name in C1_BITS:
        e = n[name]
        dong = [vn(e["weights"] / GB, 3), vn(n["kv"] / GB, 3), vn(e["total"] / GB, 3), vn(e["total"] / GIB, 3),
                vn(100 * e["share"], 1) + r"\%", f"{e['left'] / GB:+.3f}".replace(".", "{,}")]
        hang = next((l for l in text.splitlines() if l.startswith(name + " &")), None)
        assert hang is not None, f"Không thấy dòng {name} trong bảng"
        o = [c.strip().strip("$ \\") for c in hang.split("&")[1:]]
        assert o == dong, (name, o, dong)
    for chuoi in ("2^{31}", "2^{19} = 524\\,288", "= 3814$ token", vn(0.961, 3), vn(gb(14 * GB + 2 ** 29), 3),
                  vn(3.71875, 3), vn(0.571, 3), vn(0.356, 3), vn(0.573, 3), vn(0.390, 3), "$5$ chuỗi", "là $4$ chuỗi"):
        assert chuoi in text, f"Không thấy {chuoi!r} trong C1_bo_nho.tex"


def gb(n_bytes: int) -> float:
    return n_bytes / GB


# --------------------------------------------------------------------------------------
# C2. Lượng tử hóa tay w = (0,12; −0,5; 0,31; 2,4) ở 4 bit đối xứng theo absmax
# --------------------------------------------------------------------------------------
# Tính bằng phân số để không có sai số làm tròn nào xen vào các con số của lời giải.
C2_W = (F(12, 100), F(-1, 2), F(31, 100), F(24, 10))
C2_BITS = 4
C2_OUTLIER = 3                       # vị trí (từ 0) của phần tử ngoại lai 2,4


def sym_quantize(ws, bits):
    """Lượng tử hóa đối xứng theo absmax như A3: Δ = max|w| / Q, q = round(w/Δ), ŵ = Δ·q.
    round() của Fraction làm tròn về số nguyên gần nhất, trường hợp .5 về số chẵn, như torch.round."""
    q_max = 2 ** (bits - 1) - 1
    delta = max(abs(x) for x in ws) / q_max
    codes = [round(x / delta) for x in ws]
    assert all(-q_max <= k <= q_max for k in codes)
    return delta, codes, [delta * k for k in codes]


def errors(ws, w_hat) -> dict:
    e = [a - b for a, b in zip(ws, w_hat)]
    sq = sum(x * x for x in e)
    return {"e": e, "sum_sq": sq, "mse": sq / len(ws), "max_abs": max(abs(x) for x in e),
            "rel": math.sqrt(sq / sum(x * x for x in ws))}


def c2_numbers() -> dict:
    delta, q, w_hat = sym_quantize(C2_W, C2_BITS)
    small = [x for i, x in enumerate(C2_W) if i != C2_OUTLIER]
    delta2, q2, w_hat2 = sym_quantize(small, C2_BITS)
    w_hat_split = w_hat2[:C2_OUTLIER] + [C2_W[C2_OUTLIER]] + w_hat2[C2_OUTLIER:]
    norm_small = math.sqrt(sum(x * x for x in small))
    before, after = errors(C2_W, w_hat), errors(C2_W, w_hat_split)
    return {"delta": delta, "q": q, "w_hat": w_hat, "before": before,
            "delta2": delta2, "q2": q2, "w_hat2": w_hat_split, "after": after,
            "rel_small_before": math.sqrt(before["sum_sq"]) / norm_small,
            "rel_small_after": math.sqrt(after["sum_sq"]) / norm_small}


def test_c2_whole_vector():
    n = c2_numbers()
    assert n["delta"] == F(12, 35)
    assert n["q"] == [0, -1, 1, 7]
    assert n["w_hat"] == [0, F(-12, 35), F(12, 35), F(24, 10)]
    assert n["before"]["e"] == [F(3, 25), F(-11, 70), F(-23, 700), 0]
    assert n["before"]["max_abs"] <= n["delta"] / 2                                   # không vượt nửa bước (B4)
    assert float(n["before"]["mse"]) == pytest.approx(0.0100433673, abs=1e-10)
    assert n["before"]["rel"] == pytest.approx(0.081017, abs=1e-6)
    assert n["rel_small_before"] == pytest.approx(0.333824, abs=1e-6)
    assert n["w_hat"][0] == 0                                                         # 0,12 bị làm tròn về 0
    assert len(set(n["q"][:3])) == 3 and set(n["q"][:3]) == {-1, 0, 1}                # ba phần tử nhỏ dùng 3 trong 15 mức


def test_c2_after_separating_the_outlier():
    n = c2_numbers()
    assert n["delta2"] == F(1, 14) and n["delta"] / n["delta2"] == F(24, 5)           # bước nhỏ đi 4,8 lần
    assert n["q2"] == [2, -7, 4]
    assert n["w_hat2"] == [F(1, 7), F(-1, 2), F(2, 7), F(24, 10)]
    assert n["after"]["e"] == [F(-4, 175), 0, F(17, 700), 0]
    assert n["after"]["max_abs"] <= n["delta2"] / 2
    assert float(n["after"]["mse"]) == pytest.approx(0.0002780612, abs=1e-10)
    assert n["after"]["rel"] == pytest.approx(0.013481, abs=1e-6)
    assert n["rel_small_after"] == pytest.approx(0.055545, abs=1e-6)
    assert float(n["before"]["mse"] / n["after"]["mse"]) == pytest.approx(36.119, abs=1e-3)


def test_c2_remarks():
    n = c2_numbers()
    # mức sai số dự đoán Δ²/12 của B4, và tỉ số của hai bước
    assert float(n["delta"] ** 2 / 12) == pytest.approx(0.009796, abs=5e-7)
    assert float(n["delta2"] ** 2 / 12) == pytest.approx(0.000425, abs=5e-7)
    assert float((n["delta"] / n["delta2"]) ** 2) == pytest.approx(23.04)
    # dung lượng: mã 4 bit, tham số nhóm và giá trị giữ nguyên 16 bit, thêm số bit ghi vị trí
    assert 4 * 4 + 16 == 32 and 3 * 4 + 16 + 16 + math.ceil(math.log2(4)) == 46
    assert 64 * 4 + 16 == 272 and 63 * 4 + 16 + 16 + math.ceil(math.log2(64)) == 290
    assert 272 / 64 == 4.25 and round(290 / 64, 2) == 4.53 and round(290 / 272 - 1, 2) == 0.07
    # cắt thay vì tách: ép 2,4 về mức lớn nhất 0,5 của bước Δ'
    clipped = n["w_hat2"][:C2_OUTLIER] + [n["delta2"] * 7]
    c = errors(C2_W, clipped)
    assert c["e"][C2_OUTLIER] == F(19, 10)
    assert float(c["mse"]) == pytest.approx(0.902778, abs=1e-6)
    assert round(float(c["mse"] / n["before"]["mse"])) == 90


def test_c2_against_part_a_code():
    torch = pytest.importorskip("torch")
    from src.quant.ptq import error_stats, quantize

    n = c2_numbers()
    w = torch.tensor([float(x) for x in C2_W])
    qt = quantize(w, C2_BITS, "sym", group="tensor")
    assert qt.q.flatten().tolist() == n["q"]
    assert float(qt.scale) == pytest.approx(float(n["delta"]), rel=1e-6)
    assert qt.storage_bits() == 32
    st = error_stats(w, qt.dequantize(), qt.step())
    assert st["mse"] == pytest.approx(float(n["before"]["mse"]), rel=1e-5)
    assert st["max_abs"] == pytest.approx(float(n["before"]["max_abs"]), rel=1e-5)
    assert st["rel_fro"] == pytest.approx(n["before"]["rel"], rel=1e-5)
    assert st["max_over_half_step"] <= 1 + 1e-6
    small = torch.tensor([float(x) for i, x in enumerate(C2_W) if i != C2_OUTLIER])
    qt2 = quantize(small, C2_BITS, "sym", group="tensor")
    assert qt2.q.flatten().tolist() == n["q2"]
    assert float(qt2.scale) == pytest.approx(float(n["delta2"]), rel=1e-6)


def _so(x, digits: int) -> str:
    """Số trong bảng của C2: số 0 viết là 0, còn lại viết với `digits` chữ số thập phân."""
    return "0" if x == 0 else vn(float(x), digits)


def test_c2_numbers_in_the_latex_file():
    text, n = tex("C2_luong_tu_hoa_tay.tex"), c2_numbers()
    truoc, sau = text.split(r"\paragraph{Tách giá trị ngoại lai.}")

    def hang(phan, i):
        dong = next(l for l in phan.splitlines() if l.startswith(f"${i}$ &"))
        return [c.strip().strip("$ \\") for c in dong.split("&")[1:]]

    def mong_doi(w, delta, q, w_hat, e):
        return [vn(float(w), 2), vn(float(w / delta), 3), str(q), _so(w_hat, 4), _so(e, 4),
                vn(100 * float(abs(e) / abs(w)), 1) + r"\%"]

    for i in range(4):
        w = C2_W[i]
        assert hang(truoc, i + 1) == mong_doi(w, n["delta"], n["q"][i], n["w_hat"][i], n["before"]["e"][i])
    for j, i in enumerate(k for k in range(4) if k != C2_OUTLIER):
        w = C2_W[i]
        assert hang(sau, i + 1) == mong_doi(w, n["delta2"], n["q2"][j], n["w_hat2"][i], n["after"]["e"][i])
    assert r"\multicolumn{2}{c}{giữ nguyên} & $2{,}4000$ & $0$ & $0{,}0\%$" in sau

    b, a = n["before"], n["after"]
    for chuoi in ("12/35", "1/14", vn(float(n["delta"]), 4), vn(float(n["delta2"]), 4),
                  vn(float(b["max_abs"]), 4), vn(float(n["delta"] / 2), 4), vn(float(b["sum_sq"]), 6), vn(float(b["mse"]), 6),
                  vn(100 * b["rel"], 1) + r"\%", vn(100 * n["rel_small_before"], 1) + r"\%",
                  vn(float(a["max_abs"]), 4), vn(float(n["delta2"] / 2), 4), vn(float(a["sum_sq"]), 6), vn(float(a["mse"]), 6),
                  vn(100 * a["rel"], 1) + r"\%", vn(100 * n["rel_small_after"], 1) + r"\%",
                  vn(float(b["mse"] / a["mse"]), 1), vn(float(n["delta"] / n["delta2"]), 1),
                  vn(float(n["delta"] ** 2 / 12), 6), vn(float(n["delta2"] ** 2 / 12), 6),
                  "= 32$ bit", "= 46$ bit", "= 272$ bit", "= 290$ bit", vn(4.25, 2), vn(290 / 64, 2), vn(0.902778, 4), vn(1.9, 1)):
        assert chuoi in text, f"Không thấy {chuoi!r} trong C2_luong_tu_hoa_tay.tex"
    # Hai câu kết luận: dò đúng vị trí, vì con số của chúng còn xuất hiện ở chỗ khác trong tệp
    ti_so = vn(float(b["mse"] / a["mse"]), 1)
    assert re.findall(r"MSE giảm \$([^$]+)\$ lần", text) == [ti_so]
    assert re.findall(r"Tỉ số đo được ở đây là \$([^$]+)\$", text) == [ti_so]
    assert re.findall(r"giảm từ \$([^$]+)\$ xuống \$([^$]+)\$", text) == \
        [(vn(100 * n["rel_small_before"], 1) + r"\%", vn(100 * n["rel_small_after"], 1) + r"\%")]


# --------------------------------------------------------------------------------------
# C3. Số token kỳ vọng mỗi lượt và hệ số tăng tốc lý thuyết (a = 0,8; gamma = 2, 4, 8; c = 0,05)
# --------------------------------------------------------------------------------------
C3_A, C3_C, C3_GAMMAS = F(8, 10), F(5, 100), (2, 4, 8)
# Số đo của notebook 09 (phiên ce6ae20f, tệp ly_thuyet.csv và tang_toc.csv): gamma đã chọn, tỉ lệ chấp
# nhận, c = (ms một lượt gọi mô hình nháp) / (ms một token của giải mã thường), tăng tốc đo được ± độ lệch chuẩn
C3_MEASURED = {
    "FP16": dict(gamma=3, a=0.8235294117647058, c=0.8282893540642285, speedup=0.7369867740698381, std=0.008388399935656978),
    "INT4": dict(gamma=2, a=0.8091168091168092, c=0.6808494238437915, speedup=0.865016970017968, std=0.010298325747924648),
    "INT8": dict(gamma=3, a=0.8203821656050956, c=0.24422747016044438, speedup=1.4836514382219153, std=0.016574535391556844),
}


def c3_tokens(a, gamma):
    """E[T] = 1 + a + … + a^gamma (Định lý B3), tính thẳng từ tổng chứ không dùng công thức rút gọn."""
    return sum(a ** j for j in range(gamma + 1))


def c3_speedup(a, gamma, c):
    return c3_tokens(a, gamma) / (gamma * c + 1)


def test_c3_expected_tokens_per_round():
    assert [c3_tokens(C3_A, g) for g in C3_GAMMAS] == [F(61, 25), F(2101, 625), F(1690981, 390625)]
    for g in C3_GAMMAS:
        assert c3_tokens(C3_A, g) == (1 - C3_A ** (g + 1)) / (1 - C3_A)             # công thức rút gọn của B3
        assert c3_tokens(C3_A, g) < 1 / (1 - C3_A) == 5                             # bị chặn bởi 1/(1 − a)
    assert [float(C3_A ** (g + 1)) for g in C3_GAMMAS] == pytest.approx([0.512, 0.32768, 0.134217728])
    assert float(c3_tokens(C3_A, 4) - c3_tokens(C3_A, 2)) == pytest.approx(0.9216)
    assert float(c3_tokens(C3_A, 8) - c3_tokens(C3_A, 4)) == pytest.approx(0.96731136)


def test_c3_theoretical_speedup():
    s = [c3_speedup(C3_A, g, C3_C) for g in C3_GAMMAS]
    assert s == [F(122, 55), F(2101, 750), F(1690981, 546875)]
    assert [round(float(x), 3) for x in s] == [2.218, 2.801, 3.092]
    assert [float(g * C3_C + 1) for g in C3_GAMMAS] == [1.1, 1.2, 1.4]
    # gamma tốt nhất với a = 0,8, c = 0,05 là 8; tăng tốc về 0 khi gamma lớn
    cac_gamma = range(0, 200)
    assert max(cac_gamma, key=lambda g: c3_speedup(C3_A, g, C3_C)) == 8
    assert [round(float(c3_speedup(C3_A, g, C3_C)), 3) for g in (7, 9)] == [3.082, 3.078]
    assert c3_speedup(C3_A, 199, C3_C) < F(1, 2)
    # ngưỡng hòa vốn của c: tăng tốc > 1  ⇔  c < (E[T] − 1) / gamma
    nguong = [(c3_tokens(C3_A, g) - 1) / g for g in C3_GAMMAS]
    assert [round(float(x), 4) for x in nguong] == [0.72, 0.5904, 0.4161]
    for g, x in zip(C3_GAMMAS, nguong):
        assert c3_speedup(C3_A, g, x) == 1
        assert c3_speedup(C3_A, g, x - F(1, 1000)) > 1 > c3_speedup(C3_A, g, x + F(1, 1000))
    assert (c3_tokens(C3_A, 1) - 1) / 1 == C3_A                                     # gamma = 1: ngưỡng chính là a
    assert all(c3_speedup(C3_A, g, C3_A) <= 1 for g in range(1, 50))                # c ≥ a: không gamma nào có lợi


def test_c3_against_project_code():
    from src.eval.specdec_speed import expected_tokens_per_round, predicted_speedup

    for g in C3_GAMMAS:
        assert expected_tokens_per_round(0.8, g) == pytest.approx(float(c3_tokens(C3_A, g)), rel=1e-12)
        assert predicted_speedup(0.8, g, 0.05) == pytest.approx(float(c3_speedup(C3_A, g, C3_C)), rel=1e-12)
    # công thức của bài áp vào tỉ lệ chấp nhận và c đo được ở notebook 09
    lt = {m: predicted_speedup(e["a"], e["gamma"], e["c"]) for m, e in C3_MEASURED.items()}
    assert {m: round(x, 3) for m, x in lt.items()} == {"FP16": 0.878, "INT4": 1.043, "INT8": 1.758}
    thieu = {m: 1 - C3_MEASURED[m]["speedup"] / lt[m] for m in lt}
    assert all(0.155 < x < 0.175 for x in thieu.values())                           # đo được thấp hơn công thức 16–17%
    assert C3_MEASURED["FP16"]["c"] >= C3_MEASURED["FP16"]["a"]                     # FP16: c ≥ a nên không gamma nào có lợi
    assert all(predicted_speedup(C3_MEASURED["FP16"]["a"], g, C3_MEASURED["FP16"]["c"]) <= 1 for g in range(1, 30))


def test_c3_against_part_a_code():
    pytest.importorskip("torch")
    from src.specdec.core import best_gamma, expected_tokens_per_round, theoretical_speedup

    for g in C3_GAMMAS:
        assert expected_tokens_per_round(0.8, g) == pytest.approx(float(c3_tokens(C3_A, g)), rel=1e-12)
        assert theoretical_speedup(0.8, g, 0.05) == pytest.approx(float(c3_speedup(C3_A, g, C3_C)), rel=1e-12)
    tot_nhat, tang_toc = best_gamma(0.8, 0.05)
    assert tot_nhat == 8 and tang_toc == pytest.approx(3.092080, abs=1e-6)


def test_c3_numbers_in_the_latex_file():
    text = tex("C3_tang_toc.tex")

    def hang(dau):
        dong = next(l for l in text.splitlines() if l.startswith(dau + " &"))
        return [c.strip().strip("$ \\") for c in dong.split("&")[1:]]

    for g in C3_GAMMAS:
        assert hang(f"${g}$") == [vn(float(C3_A ** (g + 1)), 6), vn(float(c3_tokens(C3_A, g)), 4),
                                  vn(float(g * C3_C + 1), 2), vn(float(c3_speedup(C3_A, g, C3_C)), 3)]
    for m, e in C3_MEASURED.items():
        lt = c3_speedup(e["a"], e["gamma"], e["c"])
        assert hang(m) == [str(e["gamma"]), vn(e["a"], 3), vn(e["c"], 3), vn(lt, 3),
                           vn(e["speedup"], 3) + r" \pm " + vn(e["std"], 3)]
    for chuoi in ("122/55", "2101/750", "1690981/546875", "= 2{,}44$", vn(0.9216, 2), vn(0.96731136, 2),
                  "$\\gamma = 8$ ($S = 3{,}092$", "$3{,}082$ ở $\\gamma = 7$", "$3{,}078$ ở $\\gamma = 9$",
                  "$0{,}7200$; $0{,}5904$;", "$0{,}4161$", "$16$--$17\\%$", "$0{,}81$--$0{,}82$",
                  "$0{,}83$ lần", "$0{,}68$ lần", "$0{,}24$ lần"):
        assert chuoi in text, f"Không thấy {chuoi!r} trong C3_tang_toc.tex"


# --------------------------------------------------------------------------------------
# C4. Ngưỡng conformal từ 20 điểm không phù hợp (alpha = 0,1) và tập dự đoán cho câu hỏi mới
# --------------------------------------------------------------------------------------
# Dữ kiện của bài: 20 câu THẬT, lấy từ kết quả chấm của Qwen3.5-4B (FP16, lượt chấm chính). Xếp cả bộ
# theo fixed_order(seed = 12), bỏ 100 câu thử đầu, lấy vị trí 101–120 làm tập hiệu chuẩn và 121–125
# làm câu hỏi mới. Điểm s = 1 − p̄(đáp án đúng) và xác suất p̄ được làm tròn 4 chữ số; các số đã làm
# tròn là dữ kiện. Chỉ ghi id, môn và số, không ghi nội dung đề.
C4_ALPHA, C4_SEED, C4_SKIP = 0.1, 12, 100
C4_RUN = "dich__fp16__cyclic__dapan_dam"
C4_CAL = [            # (id, môn, điểm không phù hợp của đáp án đúng)
    ("thpt-2021-chinhthuc-toan-102-q023", "Toán", 0.0097),
    ("thpt-2019-chinhthuc-vatli-201-q030", "Vật lí", 0.8572),
    ("thpt-2020r2-chinhthuc-toan-102-q042", "Toán", 0.5275),
    ("thpt-2018-chinhthuc-gdcd-301-q023", "Giáo dục công dân", 0.4149),
    ("thpt-2017-minhhoa-vatli-x-q027", "Vật lí", 0.7514),
    ("thpt-2017-thamkhao-lichsu-x-q022", "Lịch sử", 0.0271),
    ("thpt-2022-chinhthuc-toan-102-q027", "Toán", 0.0007),
    ("thpt-2020-thamkhao-diali-x-q002", "Địa lí", 0.0064),
    ("thpt-2019-thamkhao-sinhhoc-x-q015", "Sinh học", 0.0017),
    ("thpt-2022-chinhthuc-toan-104-q048", "Toán", 0.5963),
    ("thpt-2020-thamkhao-tienganh-x-q049", "Tiếng Anh", 0.0505),
    ("thpt-2020-thamkhao-vatli-x-q039", "Vật lí", 0.6948),
    ("thpt-2020-chinhthuc-tienganh-402-q050", "Tiếng Anh", 0.0786),
    ("thpt-2021-thamkhao-toan-x-q034", "Toán", 0.3824),
    ("thpt-2019-thamkhao-gdcd-x-q021", "Giáo dục công dân", 0.2472),
    ("thpt-2021-thamkhao-tienganh-x-q048", "Tiếng Anh", 0.0132),
    ("thpt-2021-chinhthuc-toan-104-q003", "Toán", 0.6878),
    ("thpt-2017-thamkhao-hoahoc-x-q035", "Hóa học", 0.9283),
    ("thpt-2020-thamkhao-toan-x-q011", "Toán", 0.3798),
    ("thpt-2020-chinhthuc-tienganh-402-q019", "Tiếng Anh", 0.7338),
]
C4_NEW = [            # (id, môn, chỉ số đáp án đúng, p̄ trên A, B, C, D)
    ("thpt-2021r1-chinhthuc-hoahoc-201-q017", "Hóa học", 3, (0.0323, 0.0158, 0.0031, 0.9487)),
    ("thpt-2021-thamkhao-lichsu-x-q013", "Lịch sử", 2, (0.0121, 0.0196, 0.9513, 0.0170)),
    ("thpt-2017-thamkhao-vatli-x-q036", "Vật lí", 2, (0.1304, 0.1934, 0.3193, 0.3569)),
    ("thpt-2023-chinhthuc-sinhhoc-209-q020", "Sinh học", 2, (0.3305, 0.0465, 0.4458, 0.1772)),
    ("thpt-2019-thamkhao-toan-x-q010", "Toán", 1, (0.1410, 0.7176, 0.0240, 0.1174)),
]
C4_SCORES = [s for _, _, s in C4_CAL]
C4_SHORT = {"Giáo dục công dân": "GDCD"}          # tên môn viết gọn trong bảng


def c4_sets(q_hat):
    """Tập dự đoán của các câu mới: phương án y thuộc tập khi 1 − p̄(y) ≤ q̂ (dùng predict_sets của A2)."""
    import numpy as np
    from src.conformal.split import predict_sets

    scores = np.round(1 - np.array([p for *_, p in C4_NEW]), 4)
    return [[y for y in range(4) if row[y]] for row in predict_sets(scores, q_hat)]


def test_c4_threshold():
    from src.conformal.split import conformal_quantile, conformal_rank

    n = len(C4_SCORES)
    assert n == 20 and len(set(C4_SCORES)) == 20                     # không có điểm trùng nhau
    k = conformal_rank(n, C4_ALPHA)
    assert k == math.ceil(21 * 0.9 - 1e-9) == 19
    q_hat = conformal_quantile(C4_SCORES, C4_ALPHA)
    assert q_hat == sorted(C4_SCORES)[18] == 0.8572                  # nhỏ thứ 19, tức lớn thứ hai
    assert sorted(C4_SCORES, reverse=True)[1] == q_hat
    assert round(1 - q_hat, 4) == 0.1428
    assert sorted(C4_SCORES)[17] == 0.7514                           # nếu dùng hạng ⌈n(1 − α)⌉ = 18
    assert math.ceil(20 * 0.9 - 1e-9) == 18 and round(18 / 21, 3) == 0.857 and round(19 / 21, 3) == 0.905
    # alpha = 0,05: k = 20, ngưỡng là điểm lớn nhất; số điểm tối thiểu để ngưỡng hữu hạn
    assert conformal_rank(n, 0.05) == 20 and conformal_quantile(C4_SCORES, 0.05) == max(C4_SCORES) == 0.9283
    assert next(m for m in range(1, 100) if conformal_rank(m, 0.1) <= m) == 9
    assert next(m for m in range(1, 100) if conformal_rank(m, 0.05) <= m) == 19
    assert conformal_quantile(C4_SCORES[:8], 0.1) == math.inf


def test_c4_prediction_sets():
    from src.conformal.split import conformal_quantile

    q_hat = conformal_quantile(C4_SCORES, C4_ALPHA)
    sets = c4_sets(q_hat)
    assert sets == [[3], [2], [1, 2, 3], [0, 2, 3], [1]]             # {D}, {C}, {B, C, D}, {A, C, D}, {B}
    assert all(gold in s for (_, _, gold, _), s in zip(C4_NEW, sets))
    # câu hỏi mới của bài (câu đầu): điểm của bốn phương án và tập {D}
    p = C4_NEW[0][3]
    assert [round(1 - x, 4) for x in p] == [0.9677, 0.9842, 0.9969, 0.0513]
    assert [y for y in range(4) if p[y] >= round(1 - q_hat, 4)] == sets[0] == [3]
    # câu 3: phương án xác suất cao nhất (D) sai, nhưng tập vẫn chứa đáp án đúng (C)
    p3, gold3 = C4_NEW[2][3], C4_NEW[2][2]
    assert max(range(4), key=lambda y: p3[y]) == 3 != gold3 == 2 and gold3 in sets[2]
    # câu 5: phương án A bị loại sát nút
    assert C4_NEW[4][3][0] == 0.1410 < round(1 - q_hat, 4)
    for *_, p in C4_NEW:
        assert abs(sum(p) - 1) <= 2e-4                               # tổng lệch 1 chỉ do làm tròn


def test_c4_coverage_theory():
    import numpy as np
    from src.eval.analysis import coverage_reference

    ref = coverage_reference(20, 1, C4_ALPHA)
    assert ref["k"] == 19 and ref["expected"] == pytest.approx(19 / 21)
    assert ref["lower_bound"] == pytest.approx(0.9) and ref["upper_bound"] == pytest.approx(0.9 + 1 / 21)
    assert round(ref["std_calibration"], 3) == 0.063                 # độ lệch chuẩn của Beta(19, 2)
    # Hàm phân phối của Beta(a, 2) là x^a (a + 1 − a x); đối chiếu với tích phân số của mật độ a(a+1) x^(a−1)(1 − x)
    cdf = lambda x, a=19: x ** a * (a + 1 - a * x)
    for x in (0.8, 0.85):
        t = np.linspace(0.0, x, 200_001)
        f = 19 * 20 * t ** 18 * (1 - t)
        assert float(((f[:-1] + f[1:]) / 2 * np.diff(t)).sum()) == pytest.approx(cdf(x), abs=1e-8)
    assert round(100 * cdf(0.85), 1) == 17.6 and round(100 * cdf(0.8), 1) == 6.9
    # ở D3 mỗi lần chia có 2 856 câu hiệu chuẩn
    assert round(coverage_reference(2856, 2857, C4_ALPHA)["std_calibration"], 3) == 0.006


def _c4_base():
    """Thư mục gốc có cả tệp câu hỏi lẫn tệp chấm của mô hình đích (Drive của nhóm); None nếu không có."""
    for base in (Path(__file__).resolve().parent.parent, Path.cwd()):
        if (base / "data" / "processed" / "eval_main.jsonl").exists() and \
                (base / "results" / "04_cham_chinh" / f"{C4_RUN}.jsonl").exists():
            return base
    return None


def test_c4_scores_come_from_the_real_scoring_run():
    base = _c4_base()
    if base is None:
        pytest.skip("Không có tệp chấm gốc (results/04_cham_chinh): bỏ qua phần dựng lại 20 điểm")
    from src.eval.analysis import model_table
    from src.eval.mcq import load_jsonl, read_records
    from src.eval.run import fixed_order

    questions = sorted(load_jsonl(base / "data" / "processed" / "eval_main.jsonl"), key=lambda q: q.id)
    table = model_table(questions, read_records(base / "results" / "04_cham_chinh" / f"{C4_RUN}.jsonl"), min_mass=0.5)
    row = {q.id: i for i, q in enumerate(questions)}
    order = fixed_order(questions, seed=C4_SEED)
    cal, new = order[C4_SKIP:C4_SKIP + 20], order[C4_SKIP + 20:C4_SKIP + 25]
    assert [(q.id, q.subject) for q in cal] == [(i, m) for i, m, _ in C4_CAL]
    assert [round(float(1 - table["probs"][row[q.id]][q.answer]), 4) for q in cal] == C4_SCORES
    assert [(q.id, q.subject, q.answer) for q in new] == [(i, m, g) for i, m, g, _ in C4_NEW]
    for q, (_, _, _, p) in zip(new, C4_NEW):
        assert [round(float(x), 4) for x in table["probs"][row[q.id]]] == list(p)


def test_c4_numbers_in_the_latex_file():
    from src.conformal.split import conformal_quantile

    text = tex("C4_conformal_tay.tex")
    q_hat = conformal_quantile(C4_SCORES, C4_ALPHA)
    rank = {i: r + 1 for r, i in enumerate(sorted(range(20), key=lambda i: C4_SCORES[i]))}

    def o(dong):
        return [c.strip().rstrip("\\").strip() for c in dong.split("&")]

    def so(x, dam=False):
        return f"$\\mathbf{{{x}}}$" if dam else f"${x}$"

    # Bảng 20 điểm: mỗi dòng hai câu (i và i + 10), mỗi câu bốn ô: số thứ tự, môn, điểm, hạng
    for a in range(10):
        dong = next(l for l in text.splitlines() if l.startswith(f"${a + 1}$ & ") and l.count("&") == 7)
        mong = []
        for i in (a, a + 10):
            _, mon, s = C4_CAL[i]
            dam = rank[i] == 19
            mong += [f"${i + 1}$", C4_SHORT.get(mon, mon), so(vn(s, 4), dam), so(rank[i], dam)]
        assert o(dong) == mong, (a + 1, o(dong), mong)
    # Dãy đã xếp tăng dần
    xep = ";\\ ".join(vn(s, 4) for s in sorted(C4_SCORES)).replace(vn(q_hat, 4), f"\\mathbf{{{vn(q_hat, 4)}}}")
    assert xep == " ".join(l.strip() for l in text.split(r"\begin{gathered}")[1].split(r"\end{gathered}")[0].splitlines()) \
        .replace(";\\\\ ", ";\\ ").replace(" .", "").strip()
    # Bảng năm câu mới
    sets = c4_sets(q_hat)
    for j, ((_, mon, gold, p), s) in enumerate(zip(C4_NEW, sets)):
        dong = next(l for l in text.splitlines() if l.startswith(f"${j + 1}$ & ") and l.count("&") == 8)
        mong = [f"${j + 1}$", C4_SHORT.get(mon, mon)] + [so(vn(x, 4)) for x in p] + \
               ["$\\{" + ", ".join("ABCD"[y] for y in s) + "\\}$", "ABCD"[gold], "có" if gold in s else "không"]
        assert o(dong) == mong, (j + 1, o(dong), mong)
    for chuoi in (r"\lceil 18{,}9 \rceil = 19", r"\hat q = 0{,}8572$", "1 - \\hat q = 0{,}1428", "= \\{\\text{D}\\}",
                  "(0{,}0323;\\ 0{,}0158;\\ 0{,}0031;\\ 0{,}9487)", "(0{,}9677;\\ 0{,}9842;\\ 0{,}9969;\\ 0{,}0513)",
                  "thì ngưỡng là $0{,}7514$", "85{,}7\\%", "90{,}5\\%", "$0{,}063$", "$17{,}6\\%$", "$6{,}9\\%$",
                  "$0{,}006$", "$0{,}2016$", "cần $n \\ge 9$", "$n \\ge 19$", "nhất, $0{,}9283$", "$0{,}1410 < 0{,}1428$"):
        assert chuoi in text, f"Không thấy {chuoi!r} trong C4_conformal_tay.tex"
    # Ngưỡng được nhắc nhiều lần: MỌI chỗ ghi q̂ và 1 − q̂ đều phải đúng (phần chú thích đầu tệp không tính)
    than = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("%"))
    q_ghi = re.findall(r"(?<!1 - )\\hat q = ([0-9{},]+)", than)
    bu_ghi = re.findall(r"1 - \\hat q = ([0-9{},]+)", than)
    assert len(q_ghi) >= 2 and set(q_ghi) == {vn(q_hat, 4)}, q_ghi
    assert len(bu_ghi) >= 2 and set(bu_ghi) == {vn(1 - q_hat, 4)}, bu_ghi
