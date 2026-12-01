"""Dò các con số ghi trong mục A3 của báo cáo (report/sections/A3_luong_tu_hoa.tex).

Số ĐO chép từ đầu ra của tools/soat_a3.py (30/11/2026), script tính lại từ các tệp theo từng lớp của notebook 02
(results/02_A3_luong_tu_hoa, Colab 17/11/2026). Ở đây tính lại những gì suy ra được: số bit mỗi trọng số, tỉ lệ
tham số được lượng tử hóa, tỉ số của bước, giá trị (g−1)/g và (g−2)/g; rồi dò bảng và lời văn.
Không cần torch. Nếu không có thư mục report thì các test tự bỏ qua.

Phần đo trên câu hỏi thật (notebook 18, Colab 30/11/2026): số lấy từ tools/tham_chieu_a3_cau_that.json, tệp do
tools/tao_tham_chieu_a3.py ghi từ thư mục results/18_A3_dau_ra_cau_that sau khi tools/soat_nb18.py tính lại độc lập.
Test dò từng ô của hai bảng ở phụ lục, các số trong lời văn (thân bài, phụ lục A3, phụ lục B4, phần mở đầu) và
tính lại những gì suy ra được (ngưỡng Bonferroni, nửa độ rộng khoảng Wilson, số câu đổi lựa chọn).

Chạy:  python -m pytest tests/test_report_a3.py -q
"""

import json
import math
import re
from pathlib import Path

import pytest

from tests.test_part_c import tex, vn
from tests.test_report_d2 import body, cells, ng, table

G = 64
PARAM_BITS = 16
# (số bit, số tham số của một nhóm): đối xứng lưu Δ, bất đối xứng lưu Δ và w_min
A3_CONFIGS = {"8 bit đối xứng": (8, 1), "8 bit bất đối xứng": (8, 2), "4 bit đối xứng": (4, 1), "4 bit bất đối xứng": (4, 2)}

# Thứ tự Qwen3.5-0.8B, Qwen3.5-4B, Gemma 4 E2B
A3_PARAMS = ((852985920, 595132416), (4539265536, 3898343424), (5104297504, 2336555008))   # (tổng, trong lớp tuyến tính)
A3_LAYERS_ALL = (236, 346, 525)
A3_LAYERS_LANGUAGE = (186, 248, 276)
A3_REL = {      # trung vị rel_fro (%) qua các lớp của tháp ngôn ngữ, nhóm 64
    "8 bit đối xứng": (0.6210, 0.6090, 0.6321),
    "8 bit bất đối xứng": (0.5447, 0.5365, 0.5512),
    "4 bit đối xứng": (11.2562, 11.0384, 11.4372),
    "4 bit bất đối xứng": (9.2592, 9.1205, 9.3703),
}
A3_RATIO = {    # trung vị MSE / (trung bình Δ²/12) qua các lớp của tháp ngôn ngữ
    "8 bit đối xứng": (0.9855, 0.9857, 0.9855),
    "8 bit bất đối xứng": (0.9690, 0.9689, 0.9690),
    "4 bit đối xứng": (0.9843, 0.9845, 0.9842),
    "4 bit bất đối xứng": (0.9690, 0.9691, 0.9691),
}
A3_STEP_GROWTH = dict(sym=(18.127, 18.125, 18.093), asym=(16.998, 17.001, 17.000))   # sai số 4 bit / 8 bit
A3_SYM4_G32 = (10.042, 9.887, 10.159)
A3_SYM4_G16 = (8.729, 8.635, 8.813)
A3_SYM4_ROW = dict(rel=(17.310, 18.453, 17.311), bits=(4.0132, 4.0054, 4.0155))
A3_DEPTH_RATIO = (1.096, 1.059, 1.177)
A3_INT8_MIN = dict(qwen_and_gemma_language=99.9626, gemma_vision=99.9181, gemma_audio=86.2342)
A3_NF4_MAX_DIFF = (3.17e-4, 3.26e-4, 3.43e-4)
A3_NF4_MSE_RATIO = dict(sym=(1.4536, 1.4185, 1.4839), asym=(0.9829, 0.9668, 0.9946))
A3_NUMPY_CASES = 240
A3_N_TESTS = 91


def text_a3() -> str:
    return body(tex("A3_luong_tu_hoa.tex"))


def flat(t: str) -> str:
    return re.sub(r"\s+", " ", t)


def trim(s: str) -> str:
    """8.50 -> '8{,}5', 8.25 -> '8{,}25'."""
    return f"{s:.2f}".rstrip("0").replace(".", "{,}")


def test_a3_table():
    rows = [cells(r) for r in table(text_a3(), "tab:A3") if r.split("&")[0].strip() in A3_CONFIGS]
    assert [r[0] for r in rows] == list(A3_CONFIGS)
    for r in rows:
        bits, n_par = A3_CONFIGS[r[0]]
        assert r[1] == f"${trim(bits + n_par * PARAM_BITS / G)}$"
        digits = 2 if bits == 8 else 1
        assert r[2:5] == [f"${vn(x, digits)}$" for x in A3_REL[r[0]]]
        measured = {vn(x, 2) for x in A3_RATIO[r[0]]}
        assert len(measured) == 1 and r[5] == f"${measured.pop()}$"
        assert r[6] == f"${G - n_par}/{G}$"
        assert all(abs(x - (G - n_par) / G) < 0.002 for x in A3_RATIO[r[0]])


def test_a3_text_numbers():
    t = flat(text_a3())
    assert "; ".join(f"${vn(100 * q / total, 1)}\\%$" for total, q in A3_PARAMS) in t
    assert "; ".join(f"${n}$" for n in A3_LAYERS_LANGUAGE) + " lớp" in t
    assert f"cả ${ng(sum(A3_LAYERS_ALL))}$ lớp" in t
    # sai số tỉ lệ với bước
    assert {vn(x, 1) for x in A3_STEP_GROWTH["sym"]} == {"18{,}1"} and {vn(x, 1) for x in A3_STEP_GROWTH["asym"]} == {"17{,}0"}
    assert "khoảng $18{,}1$ lần ở kiểu đối xứng và $17{,}0$ lần ở kiểu bất đối xứng" in t
    assert "Ở cùng $4{,}5$ bit mỗi trọng số, $4$ bit bất đối xứng nhóm $64$" in t and "$4$ bit đối xứng nhóm $32$" in t
    assert "Với $4$ bit đối xứng, nhóm $16$ cho sai số" in t
    q8, q4 = 2 ** 7 - 1, 2 ** 3 - 1
    assert f"${q8}/{q4} \\approx {vn(q8 / q4, 1)}$" in t and f"${2 ** 8 - 1}/{2 ** 4 - 1} = {(2 ** 8 - 1) // (2 ** 4 - 1)}$" in t
    lo = min(min(v) for v in A3_RATIO.values()); hi = max(max(v) for v in A3_RATIO.values())
    assert f"nằm trong ${vn(lo, 2)}$--${vn(hi, 2)}$" in t
    # cùng dung lượng, cỡ nhóm, độ sâu
    assert 4 + 2 * PARAM_BITS / 64 == 4 + PARAM_BITS / 32 == 4.5
    asym = A3_REL["4 bit bất đối xứng"]
    assert f"(sai số ${vn(asym[0], 1)}$; ${vn(asym[1], 1)}$; ${vn(asym[2], 1)}\\%$)" in t
    assert f"(${vn(A3_SYM4_G32[0], 1)}$; ${vn(A3_SYM4_G32[1], 1)}$; ${vn(A3_SYM4_G32[2], 1)}\\%$)" in t
    assert all(a < s for a, s in zip(asym, A3_SYM4_G32))
    assert f"${vn(A3_SYM4_G16[0], 1)}$; ${vn(A3_SYM4_G16[1], 1)}$; ${vn(A3_SYM4_G16[2], 1)}\\%$ nhưng tốn ${4 + PARAM_BITS // 16}$ bit" in t
    assert {vn(x, 2) for x in A3_SYM4_ROW["bits"]} <= {"4{,}01", "4{,}02"} and "khoảng $4{,}01$ bit" in t
    assert "; ".join(f"${vn(x, 1)}$" for x in A3_SYM4_ROW["rel"][:2]) in t and f"${vn(A3_SYM4_ROW['rel'][2], 1)}\\%$" in t
    assert "; ".join(f"${vn(x, 2)}$" for x in A3_DEPTH_RATIO[:2]) in t and f"${vn(A3_DEPTH_RATIO[2], 2)}$ lần khối nhỏ nhất" in t
    # đối chiếu thư viện
    m = A3_INT8_MIN
    assert m["qwen_and_gemma_language"] >= 99.96 and "ít nhất $99{,}96\\%$" in t
    assert f"(thấp nhất ${vn(m['gemma_vision'], 2)}\\%$)" in t and f"(thấp nhất ${vn(m['gemma_audio'], 1)}\\%$)" in t
    assert max(A3_NF4_MAX_DIFF) < 3.5e-4 and "$3{,}5 \\times 10^{-4}$" in t
    for key in ("sym", "asym"):
        assert "; ".join(f"${vn(x, 2)}$" for x in A3_NF4_MSE_RATIO[key]) in t
    assert f"cả ${A3_NUMPY_CASES}$ trường hợp thử" in t and f"có ${A3_N_TESTS}$ test" in t
    assert "CHỜ" not in t                                   # hai mục chưa đo đã có số của notebook 18


def test_a3_matches_b4_and_c1():
    """B4 và C1 đã trích quy ước và số của A3: phải khớp."""
    b4 = flat(body(tex("B4_quant_error.tex")))
    assert "CHỜ" not in b4 and "còn chờ" not in b4 and "$0{,}97$--$0{,}99$" in b4
    c1 = flat(body(tex("C1_bo_nho.tex")))
    assert "$4 + 16/64 = 4{,}25$ bit" in c1


# --------------------------------------------------------------------------------------
# Đo trên câu hỏi thật (notebook 18): sai số đầu ra của lớp và ảnh hưởng lên cả mô hình
# --------------------------------------------------------------------------------------
REAL_PATH = Path(__file__).resolve().parents[1] / "tools" / "tham_chieu_a3_cau_that.json"
REAL_MODELS = ("Qwen3.5-0.8B", "Qwen3.5-4B", "Gemma 4 E2B")
REAL_ROLES = ("nhap", "dich", "thu_ba")
REAL_OWN = {"8 bit đối xứng": "int8-sym-g64", "8 bit bất đối xứng": "int8-asym-g64",
            "4 bit đối xứng": "int4-sym-g64", "4 bit bất đối xứng": "int4-asym-g64"}
REAL_BNB = {"bitsandbytes INT8": "bnb-int8", "bitsandbytes INT4": "bnb-int4"}
REAL_ALL = {**REAL_OWN, **REAL_BNB}
N_REAL, N_PROBE = 500, 16


def real() -> dict:
    if not REAL_PATH.exists():
        pytest.skip(f"Không có {REAL_PATH}")
    ref = json.loads(REAL_PATH.read_text(encoding="utf-8"))
    out = {"layer": {(r["mo_hinh"], r["cau_hinh"]): r for r in ref["bang"]["sai_so_dau_ra"] if r["thap"] == "language"},
           "model": {(r["mo_hinh"], r["cau_hinh"]): r for r in ref["bang"]["ca_mo_hinh"]},
           "fp16": {r["mo_hinh"]: r for r in ref["bang"]["tham_chieu"]},
           "extra": ref["bo_sung"], "info": ref["thong_tin"]}
    assert len(out["layer"]) == 12 and len(out["model"]) == 18 and len(out["fp16"]) == 3
    return out


def three(values, digits: int, unit: str = "") -> str:
    """Ba số của ba mô hình viết liền, đơn vị (nếu có) đứng sau số cuối: '$a$; $b$; $c$'."""
    v = [vn(x, digits) if digits >= 0 else str(x) for x in values]
    return f"${v[0]}$; ${v[1]}$; ${v[2]}{unit}$"


def span(values, digits: int, scale: float = 1.0) -> str:
    return f"${vn(scale * min(values), digits)}$--${vn(scale * max(values), digits)}"


def test_a3_real_setup_matches_the_run():
    r = real()
    info = r["info"]
    assert info["chay_thu"] is False and info["n_e2e"] == N_REAL and info["n_probe"] == N_PROBE and info["n_skip"] == 100
    assert info["seed"] == 12 and info["perm"] == [0, 1, 2, 3] and info["main_configs"] == list(REAL_OWN.values())
    assert [f"bnb-{m}" for m in info["bnb_modes"]] == list(REAL_BNB.values())
    t = flat(text_a3())
    assert f"${N_REAL}$ câu ở vị trí ${info['n_skip'] + 1}$--${info['n_skip'] + N_REAL}$ của thứ tự xáo cố định (seed ${info['seed']}$)" in t
    assert f"${info['n_skip']}$ câu đầu là câu thử" in t and f"Trên ${N_PROBE}$ câu đầu trong ${N_REAL}$ câu" in t
    for m, layers in zip(REAL_MODELS, A3_LAYERS_LANGUAGE):
        for key in REAL_OWN.values():
            row = r["layer"][m, key]
            assert row["so_lop"] == row["so_lop_co_sai_so_trong_so"] == layers and row["so_cau"] == N_PROBE
            assert row["so_lop_vuot_can"] == 0 and row["bound_ratio_max"] <= 1
        for key in REAL_ALL.values():
            assert r["model"][m, key]["so_cau"] == N_REAL


def test_a3_real_layer_table():
    r = real()
    rows = [cells(x) for x in table(text_a3(), "tab:A3-dau-ra") if x.split("&")[0].strip() in REAL_OWN]
    assert [x[0] for x in rows] == list(REAL_OWN)
    for x in rows:
        key = REAL_OWN[x[0]]
        digits = 2 if key.startswith("int8") else 1
        got = [r["layer"][m, key] for m in REAL_MODELS]
        assert x[1:4] == [f"${vn(100 * g['out_rel_err_trung_vi'], digits)}$" for g in got]
        assert x[4:7] == [f"${vn(100 * g['out_rel_err_max'], digits)}$" for g in got]
        assert x[7:10] == [f"${vn(g['ti_so_dau_ra_tren_trong_so'], 2)}$" for g in got]
    cap = flat(text_a3())
    assert "; ".join(f"${n}$" for n in A3_LAYERS_LANGUAGE) + " lớp), đo trên $16$ câu" in cap


def test_a3_real_model_table():
    r = real()
    lines = [x for x in table(text_a3(), "tab:A3-ca-mo-hinh") if x.count("&") == 8 and "KL trung bình" not in x]
    assert len(lines) == 3 * (1 + len(REAL_ALL))
    it = iter(cells(x) for x in lines)
    for m in REAL_MODELS:
        head = next(it)
        assert head == [m, "FP16", "--", "--", "--", f"${r['fp16'][m]['cau_dung_fp16']}$", "--", "--", "--"]
        for name, key in REAL_ALL.items():
            x, g = next(it), r["model"][m, key]
            assert x[:2] == ["", name]
            assert x[2:4] == [f"${vn(1000 * g['kl_trung_binh'], 2)}$", f"${vn(1000 * g['kl_trung_vi'], 2)}$"]
            assert x[4] == f"${vn(100 * g['cung_chu_cai'], 1)}$" and x[5] == f"${g['cau_dung']}$"
            assert x[6:8] == [f"${g['fp16_dung_ban_nay_sai']}$", f"${g['fp16_sai_ban_nay_dung']}$"]
            assert x[8] == f"${vn(g['p_mcnemar'], 3)}$"
            # nhất quán bên trong dòng
            assert g["cau_dung"] == r["fp16"][m]["cau_dung_fp16"] - g["fp16_dung_ban_nay_sai"] + g["fp16_sai_ban_nay_dung"]
            assert abs(g["acc"] - g["cau_dung"] / N_REAL) < 1e-12 and 0 <= g["kl_trung_vi"] and g["kl_trung_binh"] <= g["kl_max"]


def test_a3_real_text_numbers():
    r = real()
    t = flat(text_a3())
    L = lambda key, col: [r["layer"][m, key][col] for m in REAL_MODELS]
    M = lambda keys, col: [r["model"][m, k][col] for m in REAL_MODELS for k in keys]
    own8, own4 = [k for k in REAL_OWN.values() if "int8" in k], [k for k in REAL_OWN.values() if "int4" in k]
    fp16 = {m: r["fp16"][m]["cau_dung_fp16"] for m in REAL_MODELS}
    lost = lambda keys: [fp16[m] - r["model"][m, k]["cau_dung"] for m in REAL_MODELS for k in keys]

    # --- thân bài ---
    med8 = three([100 * x for x in L("int8-sym-g64", "out_rel_err_trung_vi")], 2, "\\%")
    med4 = three([100 * x for x in L("int4-sym-g64", "out_rel_err_trung_vi")], 1, "\\%")
    assert f"Trên ${N_PROBE}$ câu, sai số tương đối trung vị trên \\emph{{đầu ra}} của lớp là {med8} ở $8$ bit đối xứng và {med4} ở $4$ bit đối xứng" in t
    keep8, keep4 = span(M(own8, "cung_chu_cai"), 1, 100), span(M(own4, "cung_chu_cai"), 1, 100)
    assert max(abs(x) for x in lost(own8)) == 2 and (min(lost(own4)), max(lost(own4))) == (9, 32)
    assert (f"Trên ${N_REAL}$ câu, so với FP16, $8$ bit giữ nguyên lựa chọn ở {keep8}\\%$ số câu và đổi số câu đúng không quá $2$ câu; "
            f"$4$ bit chỉ giữ {keep4}\\%$ và mất $9$ đến $32$ câu đúng") in t

    # --- phụ lục: sai số đầu ra ---
    ratio = {m: [r["layer"][m, k]["ti_so_dau_ra_tren_trong_so"] for k in REAL_OWN.values()] for m in REAL_MODELS}
    assert {vn(x, 2) for x in ratio[REAL_MODELS[0]]} == {"0{,}66"}
    others = ratio[REAL_MODELS[1]] + ratio[REAL_MODELS[2]]
    assert f"$0{{,}}66$ ở Qwen3.5-0.8B, {span(others, 2)}$ ở hai mô hình kia" in t
    growth = [r["layer"][m, f"int4-{s}-g64"]["out_rel_err_trung_vi"] / r["layer"][m, f"int8-{s}-g64"]["out_rel_err_trung_vi"]
              for m in REAL_MODELS for s in ("sym", "asym")]
    assert {round(x) for x in growth} == {17, 18} and "cũng tăng $17$--$18$ lần" in t
    assert f"sai số đầu ra lớn nhất là {three([100 * x for x in L('int4-sym-g64', 'out_rel_err_max')], 1, chr(92) + '%')}" in t

    # --- phụ lục: cả mô hình ---
    kl8 = [1000 * x for x in M(own8, "kl_trung_binh")]
    assert f"KL trung bình từ ${vn(min(kl8), 2)}$ đến ${vn(max(kl8), 2)}$" in t and f"{keep8}\\%$ số câu giữ nguyên lựa chọn" in t
    assert min(M(own8, "p_mcnemar")) >= 0.62 and "không quá $2$ câu ($p \\ge 0{,}62$)" in t
    assert f"Chỉ {keep4}\\%$ số câu giữ nguyên lựa chọn; số câu đúng giảm $9$ đến $32$ câu" in t
    for m in REAL_MODELS:                       # bất đối xứng: KL thấp hơn, giữ lựa chọn nhiều hơn, ở cả ba mô hình
        sym, asym = r["model"][m, "int4-sym-g64"], r["model"][m, "int4-asym-g64"]
        assert asym["kl_trung_binh"] < sym["kl_trung_binh"] and asym["cung_chu_cai"] > sym["cung_chu_cai"]
    order = [r["model"][m, "int4-asym-g64"]["cau_dung"] > r["model"][m, "int4-sym-g64"]["cau_dung"] for m in REAL_MODELS]
    assert order == [True, False, False] and "không theo thứ tự đó ở Qwen3.5-4B và Gemma 4 E2B" in t
    p4 = {(m, k): r["model"][m, k]["p_mcnemar"] for m in REAL_MODELS for k in own4}
    assert sum(p < 0.05 for p in p4.values()) == 4 and len(p4) == 6 and "Bốn trong sáu phép so có $p < 0{,}05$" in t
    all_p = {(m, k): r["model"][m, k]["p_mcnemar"] for m in REAL_MODELS for k in REAL_ALL.values()}
    survive = [mk for mk, p in all_p.items() if p < 0.05 / len(all_p)]
    assert len(all_p) == 18 and survive == [("Qwen3.5-0.8B", "int4-sym-g64")]
    assert f"cả $18$ phép so của bảng thì chỉ còn Qwen3.5-0.8B ở $4$ bit đối xứng ($p = {vn(all_p[survive[0]], 3)}$)" in t
    b8, b4 = ["bnb-int8"], ["bnb-int4"]
    assert f"KL trung bình {three([1000 * x for x in M(b8, 'kl_trung_binh')], 2)}, giữ lựa chọn ở {span(M(b8, 'cung_chu_cai'), 1, 100)}\\%$ số câu" in t
    assert set(lost(b8)) == {4} and min(M(b8, "p_mcnemar")) >= 0.50 and "mỗi mô hình mất $4$ câu đúng ($p \\ge 0{,}50$)" in t
    assert all(a > 5 * b for a, b in zip(M(b8, "kl_trung_binh"), M(["int8-sym-g64"], "kl_trung_binh")))   # "lệch FP16 nhiều hơn"
    assert f"giữ lựa chọn ở {span(M(b4, 'cung_chu_cai'), 1, 100)}\\%$ số câu, mất ${min(lost(b4))}$ đến ${max(lost(b4))}$ câu đúng" in t
    g = REAL_MODELS[2]
    mean4 = sorted(1000 * r["model"][g, k]["kl_trung_binh"] for k in own4)
    med4kl = sorted(1000 * r["model"][g, k]["kl_trung_vi"] for k in own4)
    assert f"KL trung bình (${vn(mean4[0], 2)}$ và ${vn(mean4[1], 2)}$) lớn gấp hàng chục lần KL trung vị (${vn(med4kl[0], 2)}$ và ${vn(med4kl[1], 2)}$)" in t
    assert all(10 <= r["model"][g, k]["kl_trung_binh"] / r["model"][g, k]["kl_trung_vi"] < 100 for k in own4)

    # --- phụ lục: kiểm môi trường và giới hạn ---
    env = [r["extra"][role]["kiem_moi_truong"] for role in REAL_ROLES]
    for e, m in zip(env, REAL_MODELS):
        f = r["fp16"][m]
        assert e["n_cau"] == f["n_cau_so"] == N_REAL and e["n_doi_lua_chon"] == f["n_doi_lua_chon"]
        assert abs(e["lech_lon_nhat"] - f["lech_logp_lon_nhat"]) < 1e-9
    assert env[2]["lech_lon_nhat"] <= 1.1e-6 and "không quá $1{,}1 \\times 10^{-6}$" in t
    assert env[2]["n_doi_lua_chon"] == 1 and env[2]["khoang_cach_dan_dau_lon_nhat_o_cau_doi"] < 1e-7 and "cách nhau dưới $10^{-7}$ nat" in t
    assert f"độ lệch lớn nhất là ${vn(env[0]['lech_lon_nhat'], 3)}$ và ${vn(env[1]['lech_lon_nhat'], 3)}$ nat" in t
    assert f"chỉ ${env[0]['n_lech_duoi_1e-5']}$ và ${env[1]['n_lech_duoi_1e-5']}$ câu lệch dưới $10^{{-5}}$" in t
    assert [e["n_doi_lua_chon"] for e in env[:2]] == [3, 3] and "mỗi mô hình có $3$ câu đổi lựa chọn. Cả sáu câu này" in t
    assert all(e["khoang_cach_dan_dau_lon_nhat_o_cau_doi"] <= 1 / 64 for e in env[:2]) and "không quá $1/64$ nat" in t
    assert f"theo lượt chấm chính là {three([e['cau_dung_theo_luot_cham_chinh'] for e in env], -1)}" in t
    assert f"theo lần chấm này là {three([fp16[m] for m in REAL_MODELS], -1)}" in t
    dich_asym8 = r["model"]["Qwen3.5-4B", "int8-asym-g64"]
    assert round(N_REAL * (1 - dich_asym8["cung_chu_cai"])) == 3 and "$3$ trên $500$ câu là mức nền" in t
    half = [100 * (f["wilson_tren"] - f["wilson_duoi"]) / 2 for f in r["fp16"].values()]
    assert all(round(h) == 4 for h in half) and "rộng khoảng $\\pm 4$ điểm phần trăm" in t
    # --- đơn vị, số câu và cỡ nhóm trong chú thích bảng và lời văn ---
    assert G == 64 and "bốn cấu hình nhóm $64$ và hai chế độ của bitsandbytes" in t and "đầu ra của lớp, nhóm $64$, qua các lớp" in t
    assert f"trên ${N_REAL}$ câu, so với FP16 chấm trong cùng phiên. KL tính bằng $10^{{-3}}$ nat" in t and "(đơn vị $10^{-3}$ nat)" in t
    assert f"Notebook chấm lại FP16 trên ${N_REAL}$ câu này" in t
    assert f"${N_REAL}$ câu, một thứ tự phương án: khoảng tin cậy Wilson $95\\%$" in t
    assert f"Sai số đầu ra của lớp chỉ đo trên ${N_PROBE}$ câu." in t
    assert "khi đi từ $8$ bit xuống $4$ bit. Lớp xấu nhất lệch xa trung vị: ở $4$ bit đối xứng, sai số đầu ra lớn nhất" in t
    assert "(như $8$ bit bất đối xứng ở Qwen3.5-4B)" in t and "Ở $4$ bit, KL trung bình" in t
    assert "INT8 của thư viện lệch FP16 nhiều hơn $8$ bit tự cài" in t and "INT4 của thư viện ở cùng cỡ với $4$ bit tự cài" in t
    assert "\\emph{$8$ bit tự cài gần như không đổi mô hình.}" in t and "\\emph{$4$ bit tự cài đổi mô hình rõ rệt.}" in t
    for m in REAL_MODELS:                       # khoảng Wilson trong tệp tham chiếu tính lại được
        f = r["fp16"][m]
        ph, z = f["cau_dung_fp16"] / N_REAL, 1.959963984540054
        mid = (ph + z * z / (2 * N_REAL)) / (1 + z * z / N_REAL)
        rad = z * math.sqrt(ph * (1 - ph) / N_REAL + z * z / (4 * N_REAL ** 2)) / (1 + z * z / N_REAL)
        assert abs(f["wilson_duoi"] - (mid - rad)) < 1e-9 and abs(f["wilson_tren"] - (mid + rad)) < 1e-9


def test_a3_real_numbers_in_b4_and_frame():
    """Phụ lục B4 trích kết quả kiểm cận trên mô hình thật; phần mở đầu trích mức lệch khi chấm lại."""
    r = real()
    b4 = flat(body(tex("B4_quant_error.tex")))
    ex = [r["extra"][role]["can_b4"] for role in REAL_ROLES]
    assert [e["n_dong"] for e in ex] == [4 * n for n in A3_LAYERS_LANGUAGE] and all(e["n_dong_vuot_can"] == 0 for e in ex)
    assert f"Đo trên ${N_PROBE}$ câu của bộ chính" in b4
    assert "với cả bốn cấu hình nhóm $64$." in b4 and len(REAL_OWN) == 4
    assert "cận đúng ở cả " + "; ".join(f"${n}$" for n in A3_LAYERS_LANGUAGE) + " lớp của ba mô hình" in b4
    top = [e["ti_so_lon_nhat"] for e in ex]
    for e, m in zip(ex, REAL_MODELS):
        assert abs(e["ti_so_lon_nhat"] - max(r["layer"][m, k]["bound_ratio_max"] for k in REAL_OWN.values())) < 1e-9     # bảng tổng hợp làm tròn 10 chữ số
    assert f"là ${vn(top[0], 2)}$; ${vn(top[1], 2)}$; ${vn(top[2], 4)}$" in b4 and top[2] < 1
    assert [e["n_dong_ti_so_tren_0.9"] for e in ex[:2]] == [0, 0]
    assert f"(${ex[2]['n_dong_ti_so_tren_0.9']}$ trên ${ng(ex[2]['n_dong'])}$ cặp lớp--cấu hình có tỉ số trên $0{{,}}9$)" in b4
    tight = [r["layer"][m, k]["bound_tightness_trung_vi"] for m in REAL_MODELS for k in REAL_OWN.values()]
    assert f"chỉ bằng {span(tight, 3)}$ lần trung bình của cận" in b4
    peak = [{round(r["layer"][m, k]["x_peak_over_rms_trung_vi"]) for k in REAL_OWN.values()} for m in REAL_MODELS]
    assert all(len(p) == 1 for p in peak) and "gấp " + "; ".join(f"${p.pop()}$" for p in peak) + " lần căn trung bình bình phương" in b4
    intro = flat(body(tex("00_mo_dau.tex")))
    assert "hai mô hình Qwen đổi lựa chọn ở $3$ trên $500$ câu, đều là thế gần hòa" in intro
