"""Dò các con số ghi trong mục D4 của báo cáo (report/sections/D4_trien_khai.tex).

Số ĐO được chép vào đây từ các tệp kết quả của notebook 07–10 (Colab T4, 27/11/2026); ngày 30/11/2026 mọi số đó
đã được tính lại từ số đo thô (ba tệp bản ghi chấm của Qwen3.5-4B và mười một tệp do__*.json) bằng
tools/soat_d4.py. Ở đây chép hai loại số:
  - số ĐẾM (số câu đúng, bảng chéo của ba cặp chế độ, số câu đổi dự đoán theo khoảng tự tin, bộ đếm của vòng
    lặp speculative decoding, số byte bộ nhớ);
  - số đo THỜI GIAN theo từng lượt (ms, làm tròn 4 chữ số), và vài đại lượng phụ thuộc xác suất của từng câu
    (ECE, độ tự tin trung bình, TV, khoảng bootstrap).
Mọi số SUY RA được tính lại bằng mã của dự án: khoảng Wilson, giá trị p chính xác của McNemar, khoảng tin cậy
của hiệu, trung bình ± độ lệch chuẩn, tỉ số kèm sai số chuẩn, độ trôi, tăng tốc ghép cặp, lựa chọn gamma, công
thức của B3 và B5. Không cần torch. Nếu không có thư mục report (ví dụ trên Drive) thì các test tự bỏ qua.

Chạy:  python -m pytest tests/test_report_d4.py -q
"""

from src.eval.analysis import wilson_interval
from src.eval.latency import ratio_with_se, relative_change, summarize
from src.eval.paired import mcnemar, paired_difference
from src.eval.specdec_speed import choose_gamma, expected_tokens_per_round, paired_speedup
from src.utils.kvcache import kv_cache_bytes
from tests.test_part_c import GIB, MIB, tex, vn
from tests.test_report_d2 import body, cells, ng, sg, table
from tests.test_report_d3 import D3_K, D3_PAIRS, N

MODES = ("FP16", "INT4", "INT8")

# ---- Notebook 07: results/07_D4_luong_tu_hoa/d4_cham.json (bảng so_sanh, mcnemar) ----
D4_K = {"FP16": 4134, "INT4": 4067, "INT8": 4118}                # số câu đúng trên 5 713 câu
D4_CAL = {          # chế độ: (ECE 10 khoảng, độ tự tin trung bình, TV trung bình so với FP16); số chép
    "FP16": (0.026858198, 0.699339297, 0.0),
    "INT4": (0.0135402846, 0.7042024387, 0.0642212877),
    "INT8": (0.0367036452, 0.6894242598, 0.028138617),
}
D4_LOW_MASS = (0, 0, 0)                                           # lượt có khối xác suất dưới 0,5
D4_PAIRS = {        # (A, B): (n11, n10, n01, n00)
    ("FP16", "INT4"): (3908, 226, 159, 1420),
    ("FP16", "INT8"): (4032, 102, 86, 1493),
    ("INT4", "INT8"): (3879, 188, 239, 1407),
}

# ---- Notebook 08, phân tích bổ sung: d4_bo_sung.json ----
D4_FLIPS = {"INT4": (226, 159, 177), "INT8": (102, 86, 102)}     # đúng thành sai, sai thành đúng, sai thành sai khác
D4_FLIP_BY_CONF = {  # (độ tự tin FP16 trên, đến): (số câu, số câu INT4 đổi, số câu INT8 đổi)
    (0.0, 0.4): (1159, 349, 204), (0.4, 0.5): (650, 114, 66), (0.5, 0.6): (471, 55, 17), (0.6, 0.7): (386, 32, 2),
    (0.7, 0.8): (396, 9, 1), (0.8, 0.9): (517, 0, 0), (0.9, 1.0): (2134, 3, 0),
}
D4_ECE_DIFF = {     # hiệu ECE so với FP16 và khoảng bootstrap ghép cặp 95% (2 000 lần, seed 12); số chép
    "INT4": (-0.0133179134, -0.0197206252, -0.0046711594),
    "INT8": (0.0098454472, 0.0029172606, 0.0147940882),
}

# ---- Notebook 08, phiên ee23e50a: số đo theo từng lượt (ms) và bộ nhớ (byte) ----
D4_SETUP = dict(n_score=100, tokens_per_prompt=152.83, n_gen=4, n_new=96, n_passes=5, quantized=346, kept=377, tensors=723, n_bins=10)
D4_LAT = {          # nhãn: một lượt chấm (trung bình 100 câu), TTFT (trung bình 4 câu), ms mỗi bước giải mã
    "FP16": dict(score=[163.3523, 166.8849, 168.4335, 171.5541, 172.5924], ttft=[152.8643, 157.425, 157.5231, 154.838, 153.6205],
                 decode=[63.6572, 64.1187, 63.6901, 64.2291, 61.5868]),
    "INT4": dict(score=[231.1709, 224.6816, 224.1547, 226.4692, 226.8368], ttft=[207.919, 207.5206, 208.8411, 205.877, 209.7357],
                 decode=[82.7706, 81.0497, 81.2591, 83.4944, 83.9036]),
    "INT8": dict(score=[361.2738, 351.3394, 352.5038, 353.2056, 353.1862], ttft=[340.7981, 326.943, 343.8072, 365.2169, 347.7531],
                 decode=[216.3676, 216.453, 218.0727, 215.1096, 216.761]),
    "FP16, đo lại cuối phiên": dict(score=[172.4544, 168.9368, 169.1447, 168.9722, 171.1056], ttft=[152.982, 151.73, 152.262, 152.4803, 153.159],
                                    decode=[62.192, 63.1386, 60.5437, 62.0189, 62.1932]),
}
D4_MEM = {          # nhãn: (bộ nhớ GPU đã cấp phát sau khi tải, đỉnh khi sinh), byte
    "FP16": (9078560768, 9844652032), "INT4": (3536342016, 4364057600), "INT8": (5205204992, 5880205312),
    "FP16, đo lại cuối phiên": (9087080448, 9925949440),
}
D4_CACHE = dict(per_token=32768, fixed=51904512, n_ctx=309, measured=62029824)     # cache đo được, như nhau ở ba chế độ

# ---- Notebook 09, phiên ce6ae20f: speculative decoding ----
D4_SPEC = {         # đích: gamma đã chọn; ms/token từng lượt; bộ đếm và thời gian (giây) gộp 5 lượt × 6 câu
    "FP16": dict(gamma=3, base=[65.408, 64.4962, 64.2668, 64.9146, 63.5469], spec=[88.3866, 86.9116, 88.4018, 86.9683, 87.1197],
                 S=dict(n_new=4800, rounds=1580, target_calls=1625, draft_calls=4670, n_evaluated=3910, n_accepted=3220,
                        time_draft=249.5956, time_target=168.4796), B=dict(n_new=4800, target_calls=4800, time_total=309.7271, time_target=306.7329),
                 val={0: 66.2744, 1: 97.1889, 2: 91.5697, 3: 90.8091, 4: 95.8244, 6: 108.7722, 8: 119.6479},
                 prefix=[160, 160, 160, 160, 160, 160], mem_draft=1705995776, mem_both=10784949760,
                 alpha_subject=(0.8884462151, 0.8075471698, 0.7781954887)),
    "INT4": dict(gamma=2, base=[84.6873, 84.2302, 84.7046, 84.468, 83.9564], spec=[99.8479, 97.554, 97.2728, 96.5554, 96.7361],
                 S=dict(n_new=4800, rounds=1960, target_calls=1990, draft_calls=3870, n_evaluated=3510, n_accepted=2840,
                        time_draft=222.409, time_target=243.5006), B=dict(n_new=4800, target_calls=4800, time_total=405.1647, time_target=401.8937),
                 val={0: 84.0422, 1: 110.0075, 2: 99.2437, 3: 100.8499, 4: 104.1154, 6: 115.5071, 8: 128.5429},
                 prefix=[160, 14, 160, 160, 160, 160], mem_draft=1714515456, mem_both=5241616896,
                 alpha_subject=(0.8558951965, 0.8268398268, 0.7479338843)),
    "INT8": dict(gamma=3, base=[219.4938, 216.7547, 217.9256, 218.7009, 218.4018], spec=[146.8016, 148.7655, 145.9489, 146.275, 147.7923],
                 S=dict(n_new=4800, rounds=1580, target_calls=1625, draft_calls=4680, n_evaluated=3925, n_accepted=3220,
                        time_draft=249.4625, time_target=454.2092), B=dict(n_new=4800, target_calls=4800, time_total=1047.6258, time_target=1043.1944),
                 val={0: 221.1743, 1: 198.0222, 2: 175.7846, 3: 160.2857, 4: 167.702, 6: 166.7835, 8: 176.5494},
                 prefix=[146, 49, 33, 14, 9, 13], mem_draft=1714515456, mem_both=6912773632,
                 alpha_subject=(0.8884462151, 0.8212927757, 0.7564575646)),
}
D4_SPEC_SETUP = dict(n_val=3, n_test=6, n_new=160, gammas=(1, 2, 3, 4, 6, 8))

# ---- Notebook 10, phiên 9a6cdfd8: logit theo hai cách chia lượt gọi ----
D4_CHUNK = {        # cấu hình: (số vị trí, số vị trí đổi token, xê dịch trung vị, xê dịch lớn nhất)
    "FP16": (960, 0, 0.0, 0.046875), "INT4": (960, 0, 0.0, 0.0625), "INT8": (960, 14, 0.21875, 3.453125),
    "INT8 tắt cột ngoại lai": (960, 34, 0.375, 3.84375),
}
D4_CHUNK_SIZE = 4                                                 # cách chia thứ hai: mỗi lượt gọi bốn token
D4_INT4_TIE = 0.0                                                 # hiệu logit giữa hai token ở vị trí lệch của INT4, giải mã thường
D4_INT8_THRESHOLD = 6.0


def flat_d4() -> str:
    return " ".join(body(tex("D4_trien_khai.tex")).split())


def pm(mean: float, std: float, digits: int = 1) -> str:
    return f"${vn(mean, digits)} \\pm {vn(std, digits)}$"


def pair_stats(counts: tuple) -> dict:
    n11, n10, n01, n00 = counts
    d = paired_difference(n10, n01, n11 + n10 + n01 + n00, confidence=1 - 0.05 / len(D4_PAIRS))
    return {"n": n11 + n10 + n01 + n00, "k_a": n11 + n10, "k_b": n11 + n01, **d,
            "p_bonf": min(1.0, len(D4_PAIRS) * mcnemar(n10, n01)["p_exact"])}


def p_text(p: float) -> str:
    return vn(p, 4) if p < 0.01 else vn(p, 3) if p < 0.1 else vn(p, 2)


def lat(label: str, key: str) -> dict:
    return summarize(D4_LAT[label][key])


def ratio(label: str, key: str) -> dict:
    a, b = lat(label, key), lat("FP16", key)
    return ratio_with_se(a["mean"], a["std"], a["n"], b["mean"], b["std"], b["n"])


def spec_stats(mode: str) -> dict:
    d = D4_SPEC[mode]
    s, b = d["S"], d["B"]
    base_ms = 1000 * b["time_total"] / b["n_new"]
    draft_ms = 1000 * s["time_draft"] / s["draft_calls"]
    return {"alpha": s["n_accepted"] / s["n_evaluated"], "tokens": s["n_new"] / s["rounds"], "draft_ms": draft_ms, "c": draft_ms / base_ms,
            "verify_ratio": (s["time_target"] / s["target_calls"]) / (b["time_target"] / b["target_calls"]),
            "base": summarize(d["base"]), "spec": summarize(d["spec"]), "speedup": paired_speedup(d["base"], d["spec"]),
            "match": sum(p == D4_SPEC_SETUP["n_new"] for p in d["prefix"])}


def test_d4_counts_are_consistent():
    assert D4_K["FP16"] == D3_K[1]                                  # cùng lượt chấm FP16 của Qwen3.5-4B như ở D3
    for (a, b), c in D4_PAIRS.items():
        s = pair_stats(c)
        assert (s["n"], s["k_a"], s["k_b"]) == (N, D4_K[a], D4_K[b])
    for i, mode in enumerate(("INT4", "INT8")):
        rw, wr, ww = D4_FLIPS[mode]
        assert (rw, wr) == D4_PAIRS[("FP16", mode)][1:3]             # hai loại đầu chính là n10, n01 của McNemar
        assert rw + wr + ww == sum(v[1 + i] for v in D4_FLIP_BY_CONF.values())
        assert abs(D4_CAL[mode][0] - D4_CAL["FP16"][0] - D4_ECE_DIFF[mode][0]) < 1e-9
    assert sum(v[0] for v in D4_FLIP_BY_CONF.values()) == N
    assert D4_SETUP["quantized"] + D4_SETUP["kept"] == D4_SETUP["tensors"]
    c = D4_CACHE
    assert c["per_token"] * c["n_ctx"] + c["fixed"] == c["measured"]
    assert kv_cache_bytes(n_layer=8, n_ctx=1, n_kv=4, d_head=256) == c["per_token"]       # 8 lớp attention của Qwen3.5-4B (B5)
    for mode, d in D4_SPEC.items():
        assert d["S"]["n_new"] == d["B"]["n_new"] == 5 * D4_SPEC_SETUP["n_test"] * D4_SPEC_SETUP["n_new"]
        assert len(d["base"]) == len(d["spec"]) == D4_SETUP["n_passes"] and set(d["val"]) == {0, *D4_SPEC_SETUP["gammas"]}
    assert all(v[0] == D4_SPEC_SETUP["n_test"] * D4_SPEC_SETUP["n_new"] for v in D4_CHUNK.values())


def test_d4_setup_numbers():
    flat = flat_d4()
    s = D4_SETUP
    assert f"lượng tử hóa ${s['quantized']}$ ma trận trọng số của các lớp tuyến tính và giữ ${s['kept']}$ tensor tham số còn lại" in flat
    assert f"(ngưỡng cột ngoại lai ${vn(D4_INT8_THRESHOLD, 1)}$)" in flat
    assert f"Chấm lại đúng ${ng(N)}$ câu với $4$ phép dịch vòng" in flat and D4_LOW_MASS == (0, 0, 0) and "không lượt nào của ba chế độ dưới ngưỡng" in flat
    assert f"ECE tính với ${s['n_bins']}$ khoảng đều" in flat
    assert (f"qua ${s['n_passes']}$ lượt. Một lượt chấm đo trên ${s['n_score']}$ câu (trung bình ${vn(s['tokens_per_prompt'], 1)}$ token mỗi prompt); "
            f"giải mã đo trên ${s['n_gen']}$ câu, mỗi câu sinh đúng ${s['n_new']}$ token") in flat
    assert all(len(v[k]) == s["n_passes"] for v in D4_LAT.values() for k in v)


def test_d4_accuracy_table():
    rows = [cells(l) for l in table(body(tex("D4_trien_khai.tex")), "tab:D4-acc") if l.count("&") == 7 and "Câu đúng" not in l]
    assert [r[0] for r in rows] == list(MODES)
    for row, mode in zip(rows, MODES):
        k = D4_K[mode]
        ece, conf, tv = D4_CAL[mode]
        lo, hi = wilson_interval(k, N)
        flips = sum(D4_FLIPS[mode]) if mode != "FP16" else 0
        expected = [mode, f"${ng(k)}$", f"${vn(k / N, 4)}$", f"$[{vn(lo, 3)};\\ {vn(hi, 3)}]$", f"${vn(ece, 4)}$", f"${sg(k / N - conf, 4)}$",
                    "--" if mode == "FP16" else f"${vn(100 * flips / N, 1)}\\%$", "--" if mode == "FP16" else f"${vn(tv, 3)}$"]
        assert row == expected, (row, expected)
        assert k / N - conf > 0                                      # cả ba chế độ đều thiếu tự tin
    assert f"ở ba chế độ trên ${ng(N)}$ câu" in flat_d4()


def test_d4_paired_comparison_and_flips():
    flat = flat_d4()
    stats = {pair: pair_stats(c) for pair, c in D4_PAIRS.items()}
    for (a, b), s in stats.items():
        assert f"{a} $-$ {b} $= {sg(s['diff'], 4)}$ $[{sg(s['ci_low'], 4)};\\ {sg(s['ci_high'], 4)}]$, $p = {p_text(s['p_bonf'])}$" in flat, (a, b)
    assert f"khoảng tin cậy ở mức $1 - 0{{,}}05/{len(D4_PAIRS)}$, $p$ đã nhân ba" in flat and len(D4_PAIRS) == 3
    sig = {pair: s["p_bonf"] < 0.05 for pair, s in stats.items()}
    assert sig == {("FP16", "INT4"): True, ("FP16", "INT8"): False, ("INT4", "INT8"): True}
    gap = D3_PAIRS[("Qwen3.5-4B", "Gemma 4 E2B")]
    gap = (gap[1] - gap[2]) / N
    assert stats[("FP16", "INT4")]["diff"] < gap / 10 and f"ở D3 (${vn(gap, 4)}$)" in flat
    rw, wr, ww = D4_FLIPS["INT4"]
    assert (f"INT4 đổi phương án ở ${rw + wr + ww}$ câu: ${rw}$ câu đúng thành sai, ${wr}$ câu sai thành đúng, ${ww}$ câu sai thành sai khác; "
            f"hiệu ròng chỉ là ${wr - rw}$ câu") in flat
    rw, wr, ww = D4_FLIPS["INT8"]
    assert f"đổi ${rw + wr + ww}$ câu (${rw}$, ${wr}$, ${ww}$), hiệu ròng ${wr - rw}$" in flat
    low = [sum(v[1 + i] for (lo, hi), v in D4_FLIP_BY_CONF.items() if hi <= 0.5) / sum(D4_FLIPS[m]) for i, m in enumerate(("INT4", "INT8"))]
    assert f"${vn(100 * low[0], 1)}\\%$ số câu bị đổi của INT4 và ${vn(100 * low[1], 1)}\\%$ của INT8 có độ tự tin FP16 không quá $0{{,}}5$" in flat
    first, last = D4_FLIP_BY_CONF[(0.0, 0.4)], D4_FLIP_BY_CONF[(0.9, 1.0)]
    assert (f"Trong ${ng(first[0])}$ câu FP16 tự tin không quá $0{{,}}4$, INT4 đổi ${vn(100 * first[1] / first[0], 1)}\\%$ và INT8 đổi "
            f"${vn(100 * first[2] / first[0], 1)}\\%$; trong ${ng(last[0])}$ câu FP16 tự tin trên $0{{,}}9$, INT4 đổi ${last[1]}$ câu và INT8 không đổi câu nào") in flat
    assert last[2] == 0
    rates = [[v[1 + i] / v[0] for v in D4_FLIP_BY_CONF.values()] for i in range(2)]
    assert all(r[0] == max(r) and r[0] > 10 * max(r[4:]) for r in rates)                  # câu bị đổi dồn vào khoảng tự tin thấp


def test_d4_calibration_text():
    flat = flat_d4()
    assert max(v[0] for v in D4_CAL.values()) < 0.04 and "có ECE dưới $0{,}04$" in flat
    d4, d8 = D4_ECE_DIFF["INT4"], D4_ECE_DIFF["INT8"]
    assert (f"ECE của INT4 thấp hơn ${vn(-d4[0], 4)}$ (khoảng bootstrap ghép cặp $95\\%$: $[{sg(d4[1], 4)};\\ {sg(d4[2], 4)}]$), "
            f"của INT8 cao hơn ${vn(d8[0], 4)}$ ($[{sg(d8[1], 4)};\\ {sg(d8[2], 4)}]$)") in flat
    assert d4[2] < 0 < d8[1]                                         # hai khoảng đều không chứa 0
    assert f"nhích từ ${vn(D4_CAL['FP16'][1], 3)}$ lên ${vn(D4_CAL['INT4'][1], 3)}$" in flat and D4_K["INT4"] < D4_K["FP16"]


def test_d4_latency_table():
    rows = [cells(l) for l in table(body(tex("D4_trien_khai.tex")), "tab:D4-do") if l.count("&") == 6 and "Một lượt chấm" not in l]
    assert [r[0] for r in rows] == list(D4_LAT)
    for row in rows:
        label = row[0]
        s, t, d = lat(label, "score"), lat(label, "ttft"), lat(label, "decode")
        r = ratio(label, "decode")
        load, peak = D4_MEM[label]
        expected = [label, pm(s["mean"], s["std"]), pm(t["mean"], t["std"]), pm(d["mean"], d["std"]),
                    "$1$" if label == "FP16" else pm(r["ratio"], r["se"], 3), f"${vn(load / GIB, 3)}$", f"${vn(peak / GIB, 3)}$"]
        assert row == expected, (row, expected)


def test_d4_latency_and_memory_text():
    flat = flat_d4()
    m = {k: v[0] for k, v in D4_MEM.items()}
    assert (f"Bộ nhớ sau khi tải còn ${vn(m['INT4'] / m['FP16'], 3)}$ (INT4) và ${vn(m['INT8'] / m['FP16'], 3)}$ (INT8) lần FP16, nhưng giải mã chậm đi "
            f"${vn(ratio('INT4', 'decode')['ratio'], 2)}$ và ${vn(ratio('INT8', 'decode')['ratio'], 2)}$ lần, một lượt chấm chậm đi "
            f"${vn(ratio('INT4', 'score')['ratio'], 2)}$ và ${vn(ratio('INT8', 'score')['ratio'], 2)}$ lần") in flat
    gap = pair_stats(D4_PAIRS[("INT4", "INT8")])["diff"]
    assert f"INT8 chỉ hơn ở độ chính xác (${vn(-100 * gap, 1)}$ điểm phần trăm)" in flat
    assert all(D4_MEM["INT4"][i] < D4_MEM["INT8"][i] < D4_MEM["FP16"][i] for i in range(2))
    assert all(lat("INT4", k)["mean"] < lat("INT8", k)["mean"] for k in ("score", "ttft", "decode"))    # INT4 hơn INT8 ở cả bộ nhớ lẫn tốc độ
    c = D4_CACHE
    assert (f"${ng(c['per_token'])}\\, n_{{\\text{{ctx}}}} + {ng(c['fixed'])}$ byte, tức ${vn(c['measured'] / MIB, 1)}$ MiB ở ${c['n_ctx']}$ token") in flat
    extra = [(D4_MEM[mode][1] - D4_MEM[mode][0]) / MIB for mode in MODES]
    assert f"từ ${min(extra):.0f}$ đến ${max(extra):.0f}$ MiB" in flat
    drift = {k: relative_change(lat("FP16", k)["mean"], lat("FP16, đo lại cuối phiên", k)["mean"]) for k in ("score", "ttft", "decode")}
    assert (f"lệch nhau ${sg(100 * drift['score'], 1)}\\%$ (một lượt chấm), ${sg(100 * drift['ttft'], 1)}\\%$ (TTFT) và "
            f"${sg(100 * drift['decode'], 1)}\\%$ (giải mã)") in flat
    steps = [ratio(a, k)["ratio"] / ratio(b, k)["ratio"] for a, b in (("INT4", "FP16"), ("INT8", "INT4")) for k in ("score", "ttft", "decode")]
    assert min(steps) > 1.2995 > 10 * max(abs(v) for v in drift.values()) and "đều từ $30\\%$ trở lên" in flat


def test_d4_specdec_table():
    rows = [cells(l) for l in table(body(tex("D4_trien_khai.tex")), "tab:D4-spec") if l.count("&") == 8 and "Token mỗi vòng" not in l]
    assert [r[0] for r in rows] == list(MODES)
    for row, mode in zip(rows, MODES):
        s, g = spec_stats(mode), D4_SPEC[mode]["gamma"]
        expected = [mode, f"${g}$", f"${vn(s['alpha'], 3)}$", f"${vn(s['tokens'], 2)}$", f"${vn(s['c'], 2)}$", pm(s["base"]["mean"], s["base"]["std"]),
                    pm(s["spec"]["mean"], s["spec"]["std"]), pm(s["speedup"]["mean"], s["speedup"]["std"], 3), f"${s['match']}/{D4_SPEC_SETUP['n_test']}$"]
        assert row == expected, (row, expected)
        theory = expected_tokens_per_round(s["alpha"], g)
        assert abs(s["tokens"] - theory) / theory < 0.01             # số token mỗi vòng khớp Định lý B3
        chosen = choose_gamma(D4_SPEC[mode]["val"])
        assert chosen["gamma"] == g and chosen["helps"] == (s["speedup"]["mean"] > 1)       # validation và tập kiểm tra cùng kết luận
    flat = flat_d4()
    u = D4_SPEC_SETUP
    assert (f"mỗi câu sinh ${u['n_new']}$ token ở nhiệt độ $0$. Số token nháp mỗi vòng $\\gamma$ được chọn trong $\\{{{', '.join(map(str, u['gammas']))}\\}}$ "
            f"trên ${u['n_val']}$ câu validation, rồi đo trên ${u['n_test']}$ câu khác: ${D4_SETUP['n_passes']}$ lượt") in flat


def test_d4_specdec_text():
    flat = flat_d4()
    s = {mode: spec_stats(mode) for mode in MODES}
    best = {mode: choose_gamma(D4_SPEC[mode]["val"])["speedup"] for mode in MODES}
    assert f"(tốt nhất ${vn(best['FP16'], 3)}$ và ${vn(best['INT4'], 3)}$)" in flat and best["FP16"] < 1 and best["INT4"] < 1 < best["INT8"]
    assert [s[m]["speedup"]["mean"] > 1 for m in MODES] == [False, False, True]             # chỉ đích INT8 được tăng tốc
    alphas = [s[m]["alpha"] for m in MODES]
    assert f"$\\hat a$ quanh ${vn(min(alphas), 2)}$--${vn(max(alphas), 2)}$" in flat
    assert f"một lượt gọi nó tốn ${s['FP16']['draft_ms']:.0f}$ ms, bằng ${vn(s['FP16']['c'], 2)}$ lần một token của đích FP16" in flat
    assert s["FP16"]["c"] >= s["FP16"]["alpha"] and s["INT4"]["c"] < s["INT4"]["alpha"] and s["INT8"]["c"] < s["INT8"]["alpha"]
    assert f"${vn(s['INT4']['c'], 2)}$ với INT4, ${vn(s['INT8']['c'], 2)}$ với INT8" in flat
    assert f"tốn gấp ${vn(s['INT4']['verify_ratio'], 2)}$ lần một bước giải mã thường" in flat
    assert (f"đạt ${vn(s['INT8']['spec']['mean'], 1)}$ ms/token, vẫn chậm hơn giải mã thường của FP16 (${vn(s['FP16']['base']['mean'], 1)}$) "
            f"và của INT4 (${vn(s['INT4']['base']['mean'], 1)}$)") in flat
    assert s["INT8"]["spec"]["mean"] > s["INT4"]["base"]["mean"] > s["FP16"]["base"]["mean"]
    assert " / ".join(f"${vn(D4_SPEC[m]['mem_both'] / GIB, 2)}$" for m in MODES) + " GiB (đích FP16 / INT4 / INT8)" in flat
    assert {vn(D4_SPEC[m]["mem_draft"] / GIB, 1) for m in MODES} == {"1{,}6"} and "mô hình nháp chiếm $1{,}6$ GiB" in flat
    by_subject = [a for m in MODES for a in D4_SPEC[m]["alpha_subject"]]
    assert f"dao động từ ${vn(min(by_subject), 2)}$ đến ${vn(max(by_subject), 2)}$" in flat


def test_d4_correctness_and_chunking_text():
    flat = flat_d4()
    u = D4_SPEC_SETUP
    s = {mode: spec_stats(mode) for mode in MODES}
    assert [s[m]["match"] for m in MODES] == [6, 5, 0]
    assert f"đích FP16: ${s['FP16']['match']}$ trên ${u['n_test']}$ câu, ${u['n_test'] * u['n_new']}$ token" in flat
    int4_break = [p for p in D4_SPEC["INT4"]["prefix"] if p < u["n_new"]]
    assert len(int4_break) == 1 and f"lệch sau ${int4_break[0]}$ token đầu, tại một thế hòa" in flat and D4_INT4_TIE == 0.0
    assert f"cả ${u['n_test']}$ câu đều lệch, sớm nhất sau ${min(D4_SPEC['INT8']['prefix'])}$ token đầu" in flat
    c = D4_CHUNK
    assert D4_CHUNK_SIZE == D4_SPEC["INT8"]["gamma"] + 1            # lượt chấm với gamma token nháp đọc gamma + 1 token
    assert f"mỗi lượt một token và mỗi lượt bốn token (như lượt chấm với $\\gamma = {D4_CHUNK_SIZE - 1}$)" in flat
    assert (c["FP16"][1], c["INT4"][1]) == (0, 0)
    assert (f"$0$ trên ${c['FP16'][0]}$ vị trí đổi token; khoảng cách giữa hai logit dẫn đầu xê dịch nhiều nhất ${vn(c['FP16'][3], 2)}$ và "
            f"${vn(c['INT4'][3], 2)}$") in flat
    assert (f"${c['INT8'][1]}$ trên ${c['INT8'][0]}$ vị trí đổi token; mức xê dịch có trung vị ${vn(c['INT8'][2], 3)}$ và lớn nhất "
            f"${vn(c['INT8'][3], 2)}$") in flat
    off = c["INT8 tắt cột ngoại lai"]
    assert off[1] > c["INT8"][1] and off[2] > c["INT8"][2] and f"không mất mà tăng: ${off[1]}$ trên ${off[0]}$ vị trí đổi token" in flat
    assert "chưa được xác định" in flat and "chưa được kiểm chứng" in flat          # không được viết thành một kết luận về nguyên nhân


def test_d4_conclusion_numbers():
    flat = flat_d4()
    m = {k: v[0] for k, v in D4_MEM.items()}
    drop = pair_stats(D4_PAIRS[("FP16", "INT4")])["diff"]
    dinh = {k: v[1] for k, v in D4_MEM.items()}
    assert (f"FP16 vừa bộ nhớ (${vn(m['FP16'] / GIB, 1)}$ GiB sau khi tải, đỉnh ${vn(dinh['FP16'] / GIB, 1)}$ GiB khi sinh)" in flat
            and max(dinh.values()) < 16 * 10 ** 9)
    assert (f"INT4 tiết kiệm ${100 * (1 - m['INT4'] / m['FP16']):.0f}\\%$ bộ nhớ, đổi lấy ${vn(100 * drop, 1)}$ điểm phần trăm độ chính xác và giải mã chậm "
            f"${vn(ratio('INT4', 'decode')['ratio'], 1)}$ lần") in flat
    assert f"nhưng chậm ${vn(ratio('INT8', 'decode')['ratio'], 1)}$ lần và tốn bộ nhớ hơn INT4" in flat
    assert max(D4_SPEC[mode]["mem_both"] for mode in MODES) < 16 * 10 ** 9                  # cả hai mô hình cùng lúc vẫn vừa GPU 16 GB
