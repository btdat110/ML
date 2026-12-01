"""Dò các con số ĐO và con số TÍNH TỪ CẤU HÌNH đang ghi trong hai mục B5 và B3 của báo cáo.

Hai mục này được cập nhật ngày 28/11/2026 sau các phép đo ở notebook 08 (KV cache) và notebook 09
(speculative decoding). Test tính lại từng con số từ mã của dự án và từ số đo đã ghi, rồi kiểm rằng
tệp LaTeX đang ghi đúng con số đó. Không cần torch. Nếu không có thư mục report (ví dụ trên Drive)
thì các test tự bỏ qua.

Chạy:  python -m pytest tests/test_report_numbers.py -q
"""

import ast
from pathlib import Path

from src.eval.specdec_speed import expected_tokens_per_round, predicted_speedup
from src.utils.kvcache import kv_cache_bytes, predict_cache_bytes
from tests.test_part_c import C3_MEASURED, tex, vn

MIB = 2 ** 20
N_CTX = 4096


def kvcache_constants() -> dict:
    """Cấu hình ba mô hình và số đo cache của Qwen3.5-4B, lấy từ tests/test_kvcache.py.
    Tệp đó cần torch khi import, nên ở đây chỉ đọc cây cú pháp và chạy các phép gán hằng số."""
    source = (Path(__file__).resolve().parent / "test_kvcache.py").read_text(encoding="utf-8")
    wanted = {"_QWEN_PATTERN", "QWEN_08B", "QWEN_4B", "GEMMA_E2B", "QWEN_4B_MEASURED"}
    ns = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") in wanted:
            exec(compile(ast.Module([node], []), "<test_kvcache>", "exec"), ns)
    assert wanted <= set(ns)
    return ns


def body(text: str) -> str:
    """Phần thân của tệp LaTeX, bỏ các dòng chú thích."""
    return "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("%"))


def cells(line: str) -> list:
    return [c.strip().rstrip("\\").strip() for c in line.split("&")]


# --------------------------------------------------------------------------------------
# B5. Bảng kích thước KV cache của ba mô hình
# --------------------------------------------------------------------------------------

def test_b5_table_matches_predict_cache_bytes():
    text, k = body(tex("B5_kv_cache.tex")), kvcache_constants()
    models = {"Qwen3.5-0.8B": k["QWEN_08B"], "Qwen3.5-4B": k["QWEN_4B"], "Gemma 4 E2B": k["GEMMA_E2B"]}
    for name, cfg in models.items():
        p = predict_cache_bytes(cfg, N_CTX)
        with_kv = p["layers"]["full"] + p["layers"]["sliding"]            # số lớp có khóa, giá trị riêng
        all_mha = kv_cache_bytes(cfg["num_hidden_layers"], N_CTX, cfg["num_attention_heads"], 256)
        state = "$0$" if p["state_bytes"] == 0 else f"${vn(p['state_bytes'] / MIB, 1)}$"
        expected = [name, f"${with_kv}$ / ${cfg['num_hidden_layers']}$", f"${vn(p['kv_bytes'] / MIB, 1)}$", state,
                    f"${vn(p['total_bytes'] / MIB, 1)}$", f"${all_mha // MIB}$"]
        line = next(l for l in text.splitlines() if l.startswith(name + " "))
        assert cells(line) == expected, (cells(line), expected)
        assert all_mha % MIB == 0


def test_b5_text_matches_prediction_and_measurement():
    text, k = body(tex("B5_kv_cache.tex")), kvcache_constants()
    p08, p4, pg = (predict_cache_bytes(k[n], N_CTX) for n in ("QWEN_08B", "QWEN_4B", "GEMMA_E2B"))
    # mỗi token thêm bao nhiêu byte
    per_token = [predict_cache_bytes(k[n], N_CTX + 1)["total_bytes"] - predict_cache_bytes(k[n], N_CTX)["total_bytes"]
                 for n in ("QWEN_08B", "QWEN_4B", "GEMMA_E2B")]
    assert per_token == [12_288, 32_768, 6_144]
    for s in ("$12\\,288$ byte", "$32\\,768$ byte", "$6\\,144$ byte"):
        assert s in text
    # so với áp thẳng công thức của đề bài (mọi lớp là MHA, d_head = 256)
    ratios = [kv_cache_bytes(c["num_hidden_layers"], N_CTX, c["num_attention_heads"], 256) / p["total_bytes"]
              for c, p in ((k["QWEN_08B"], p08), (k["QWEN_4B"], p4), (k["GEMMA_E2B"], pg))]
    assert [round(r, 1) for r in ratios[:2]] == [11.5, 11.5] and round(ratios[2]) == 37
    assert "khoảng $11{,}5$ lần ở Qwen3.5 và $37$ lần ở Gemma 4" in text
    # số đo của notebook 08 trên Qwen3.5-4B: 8 độ dài ngữ cảnh, trùng công thức đến từng byte
    measured = k["QWEN_4B_MEASURED"]
    assert len(measured) == 8 and (min(measured), max(measured)) == (84, 309)
    assert all(v == 32_768 * n + 51_904_512 == predict_cache_bytes(k["QWEN_4B"], n)["total_bytes"] for n, v in measured.items())
    assert "$32\\,768\\, n_{\\text{ctx}} + 51\\,904\\,512$ byte" in text
    assert "$84$ đến $309$ token" in text and text.count("$84$ đến $309$ token") == 2
    assert p4["state_bytes"] == 51_904_512 and vn(p4["state_bytes"] / MIB, 1) == "49{,}5" and "phần cố định $49{,}5$ MiB" in text
    # bản đầu của bảng (trạng thái hồi quy 16 bit) thiếu đúng 24 MiB cho Qwen3.5-4B
    old = predict_cache_bytes(k["QWEN_4B"], N_CTX, recurrent_bytes_per_value=2)["total_bytes"]
    assert p4["total_bytes"] - old == 24 * MIB and "thiếu đúng $24$ MiB" in text
    assert "CHỜ" not in text                                             # không còn chỗ giữ chỗ nào


# --------------------------------------------------------------------------------------
# B3. Nhận xét cuối: số đo chính thức của notebook 09
# --------------------------------------------------------------------------------------
# Số đo của notebook 09 (phiên ce6ae20f) ngoài những số đã có ở C3_MEASURED: số token mỗi lượt, chi phí
# mỗi lượt (đơn vị: một token của giải mã thường), thời gian một lượt gọi mô hình đích khi chấm và khi
# giải mã thường (ms). Lấy từ ly_thuyet.csv và thanh_phan_thoi_gian.csv.
NB09 = {
    "FP16": dict(tokens=3.037974683544304, cost=4.122302844321553, verify_ms=103.67973515199733, plain_ms=63.90268918208281),
    "INT4": dict(tokens=2.4489795918367347, cost=2.8314863711877987, verify_ms=122.36212565627677, plain_ms=83.72785412958365),
    "INT8": dict(tokens=3.037974683544304, cost=2.0477693370856818, verify_ms=279.51334504246273, plain_ms=217.33216826978995),
}
NB09_FP16_FULL_ROUNDS = dict(n=309, all_accepted=172, expected_rate=0.5583640011777219)     # phan_bo_token_nhan.csv
ORDER = ("FP16", "INT4", "INT8")                                         # thứ tự các bộ ba số trong nhận xét


def triple(values, digits: int) -> str:
    return "; ".join(f"${vn(v, digits)}$" for v in values)


def one_line(text: str) -> str:
    return " ".join(text.split())


def test_b3_official_measurement_numbers():
    text = one_line(body(tex("B3_tokens_per_round.tex")))
    m = {name: {**C3_MEASURED[name], **NB09[name]} for name in ORDER}
    assert [m[n]["gamma"] for n in ORDER] == [3, 2, 3] and "$\\gamma = 3, 2, 3$" in text
    assert "\\hat a = " + triple([m[n]["a"] for n in ORDER], 3).replace("$", "", 1) in text
    # số token mỗi lượt: đo và theo Định lý B3
    theory = [expected_tokens_per_round(m[n]["a"], m[n]["gamma"]) for n in ORDER]
    assert "Đo được " + triple([m[n]["tokens"] for n in ORDER], 2) + " token" in text
    assert "cho " + triple(theory, 2) + ", lệch dưới $1\\%$" in text
    assert all(abs(1 - m[n]["tokens"] / t) < 0.01 for n, t in zip(ORDER, theory))
    # phân bố: tỉ lệ lượt nhận cả ba token
    d = NB09_FP16_FULL_ROUNDS
    assert f"trong ${d['n']}$ lượt nháp" in text
    assert f"${vn(100 * d['all_accepted'] / d['n'], 1)}\\%$ số lượt nhận cả ba token, công thức cho ${vn(100 * d['expected_rate'], 1)}\\%$" in text
    # chi phí
    assert "$c = " + triple([m[n]["c"] for n in ORDER], 2).replace("$", "", 1) in text
    assert "đo được là " + triple([m[n]["cost"] for n in ORDER], 2) + ", so với" in text
    assert "$\\gamma c + 1 = " + triple([m[n]["gamma"] * m[n]["c"] + 1 for n in ORDER], 2).replace("$", "", 1) in text
    assert "tốn gấp " + triple([m[n]["verify_ms"] / m[n]["plain_ms"] for n in ORDER], 2) + " lần" in text
    # hệ số tăng tốc: đo được ± độ lệch chuẩn, và theo công thức
    do = "; ".join(f"${vn(m[n]['speedup'], 3)} \\pm {vn(m[n]['std'], 3)}$" for n in ORDER)
    assert "đo được là " + do in text
    assert "so với " + triple([predicted_speedup(m[n]["a"], m[n]["gamma"], m[n]["c"]) for n in ORDER], 3) + " của công thức" in text
    assert m["FP16"]["c"] >= m["FP16"]["a"]                              # câu "c ≥ â nên không gamma nào có lợi"
    assert "CHỜ" not in text
