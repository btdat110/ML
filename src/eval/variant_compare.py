"""D2(b) bước 3: so độ chính xác trên câu gốc với độ chính xác trên biến thể diễn đạt lại.

Mỗi câu được chấm hai lần bằng cùng một mô hình và cùng cách chấm: một lần với đề bài gốc, một lần
với đề bài do mô hình sinh viết lại (phương án và đáp án giữ nguyên). Hai dãy đúng/sai vì vậy ghép
cặp theo câu, và phép so là phép so ghép cặp như ở D3 (src/eval/paired.py), chỉ khác là hai "mô hình"
ở đây là hai DẠNG của cùng một câu.

Phép so đã được chốt ở Mục 11 của notebook 15, trước khi chấm biến thể:

    Δ = acc_biến thể − acc_gốc            trên cùng các câu
    McNemar chính xác hai phía, khoảng tin cậy 95% của hiệu ghép cặp, Bonferroni cho ba mô hình
    r_U = cận trên Wilson 95% của tỉ lệ biến thể hỏng đo trên mẫu soát
    có dấu hiệu ghi nhớ theo câu chữ khi Δ < 0, có ý nghĩa sau hiệu chỉnh, VÀ |Δ| > r_U · acc_gốc

Vì sao so |Δ| với r_U · acc_gốc. Gọi r là tỉ lệ biến thể hỏng (đổi nghĩa câu hỏi). Giả sử xấu nhất
rằng mọi biến thể hỏng đều bị trả lời sai. Biến thể hỏng chỉ làm mất điểm ở những câu mô hình vốn
làm đúng, nên nếu biến thể hỏng rơi đều trên câu vốn đúng và câu vốn sai thì mức tụt do chúng gây ra
là r · acc_gốc. Không có giả thiết "rơi đều" thì chỉ còn chặn r (mọi biến thể hỏng đều rơi vào câu
vốn đúng). Mô-đun trả về cả hai mức.

Không cần torch.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Optional, Sequence

import numpy as np

from src.eval.analysis import model_table, wilson_interval
from src.eval.paired import compare_models

READINGS = ("dấu hiệu ghi nhớ", "tụt, không tách được khỏi biến thể hỏng", "không khác có ý nghĩa", "tăng có ý nghĩa")


def paired_form_table(questions: Sequence, records_orig: Sequence[dict], records_var: Sequence[dict],
                      min_mass: float = 0.5) -> dict:
    """Bảng ghép cặp của MỘT mô hình trên `questions` (câu GỐC; biến thể mang cùng id, phương án, đáp án).

    Xác suất theo câu tính như D3, riêng cho từng dạng: trung bình qua các phép hoán vị trong không gian
    phương án gốc, bỏ lượt có khối xác suất dưới `min_mass`; câu không còn lượt nào là không trả lời và
    tính SAI. Trả về dict các mảng cùng độ dài, đúng thứ tự `questions`:
      ids, labels
      correct_orig, correct_var       đúng/sai ở từng dạng
      answered_orig, answered_var     còn ít nhất một lượt đạt ngưỡng
      p_gold_orig, p_gold_var         xác suất đặt lên đáp án đúng (câu không trả lời: 1/4)
    Báo lỗi nếu thiếu bản ghi của câu nào, hoặc bản ghi mang đáp án khác đáp án của câu.
    """
    questions = list(questions)
    ids = {q.id for q in questions}
    answer = {q.id: q.answer for q in questions}
    tables = {}
    for name, records in (("orig", records_orig), ("var", records_var)):
        records = [r for r in records if r["id"] in ids]
        bad = [r["id"] for r in records if r["gold_orig"] != answer[r["id"]]]
        if bad:
            raise ValueError(f"{len(bad)} bản ghi ({name}) mang đáp án khác đáp án của câu, ví dụ: {bad[:3]}")
        tables[name] = model_table(questions, records, min_mass)
    o, v = tables["orig"], tables["var"]
    rows = np.arange(len(questions))
    return {"ids": o["ids"], "labels": o["labels"],
            "correct_orig": o["correct"], "correct_var": v["correct"],
            "answered_orig": o["answered"], "answered_var": v["answered"],
            "p_gold_orig": o["probs"][rows, o["labels"]], "p_gold_var": v["probs"][rows, v["labels"]]}


def compare_forms(table: dict, mask: Optional[Sequence] = None, confidence: float = 0.95,
                  alpha: float = 0.05, power: float = 0.8) -> dict:
    """So hai dạng trên các câu của `table` (hoặc trên phần được chọn bởi `mask`).

    Trả về:
      n, acc_orig, acc_var
      delta = acc_var − acc_orig, se, ci_low, ci_high      hiệu ghép cặp và khoảng tin cậy Wald
      n_gain   số câu sai ở dạng gốc, đúng ở biến thể      n_loss   số câu đúng ở dạng gốc, sai ở biến thể
      p_exact  McNemar chính xác hai phía trên n_gain + n_loss câu lệch nhau
      mde      hiệu thật nhỏ nhất mà kiểm định mức `alpha` phát hiện được với xác suất `power`
      d_p_gold, se_p_gold, ci_low_p_gold, ci_high_p_gold   hiệu của xác suất trung bình trên đáp án đúng
    """
    m = np.ones(len(table["ids"]), dtype=bool) if mask is None else np.asarray(mask).astype(bool)
    if m.shape != (len(table["ids"]),):
        raise ValueError("mask phải cùng độ dài với bảng")
    n = int(m.sum())
    if n == 0:
        raise ValueError("Không có câu nào được chọn")
    c = compare_models(table["correct_var"][m], table["correct_orig"][m], confidence)     # A = biến thể, B = gốc
    nd = NormalDist()
    z = nd.inv_cdf(0.5 + confidence / 2)
    d = table["p_gold_var"][m] - table["p_gold_orig"][m]
    se_p = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return {"n": n, "acc_orig": c["acc_b"], "acc_var": c["acc_a"],
            "delta": c["diff"], "se": c["se"], "ci_low": c["ci_low"], "ci_high": c["ci_high"],
            "n_gain": c["n10"], "n_loss": c["n01"], "p_exact": c["p_exact"],
            "mde": (nd.inv_cdf(1 - alpha / 2) + nd.inv_cdf(power)) * c["se"],
            "d_p_gold": float(d.mean()), "se_p_gold": se_p,
            "ci_low_p_gold": float(d.mean()) - z * se_p, "ci_high_p_gold": float(d.mean()) + z * se_p}


def compare_by_group(table: dict, groups: Sequence, confidence: float = 0.95) -> dict:
    """`compare_forms` theo từng nhóm (môn, năm, dạng câu): {nhóm: kết quả}. Các nhóm phủ kín bảng."""
    g = np.asarray(groups)
    if g.shape != (len(table["ids"]),):
        raise ValueError("groups phải cùng độ dài với bảng")
    return {key: compare_forms(table, g == key, confidence) for key in sorted(set(g.tolist()), key=str)}


def invalid_rate(votes: Sequence[Sequence], min_votes: int = 2, confidence: float = 0.95) -> dict:
    """Tỉ lệ biến thể hỏng trên mẫu soát. `votes`: mỗi dòng một bộ phiếu 0/1 của các người chấm; một
    biến thể hỏng khi có ít hơn `min_votes` phiếu hợp lệ. `upper` là cận trên của khoảng Wilson hai phía."""
    n = len(votes)
    if n == 0:
        raise ValueError("Mẫu soát rỗng")
    k = sum(sum(v) < min_votes for v in votes)
    low, high = wilson_interval(k, n, confidence)
    return {"n": n, "n_invalid": k, "rate": k / n, "lower": low, "upper": high}


def invalid_drop_bounds(r_upper: float, acc_orig: float) -> dict:
    """Mức tụt lớn nhất mà biến thể hỏng có thể gây ra, khi mọi biến thể hỏng đều bị trả lời sai:
    `even` = r_U · acc_gốc nếu biến thể hỏng rơi đều trên câu vốn đúng và câu vốn sai; `free` = r_U nếu
    không giả thiết gì (mọi biến thể hỏng đều rơi vào câu vốn đúng)."""
    if not (0 <= r_upper <= 1 and 0 <= acc_orig <= 1):
        raise ValueError("r_upper và acc_orig phải nằm trong [0, 1]")
    return {"even": r_upper * acc_orig, "free": r_upper}


def reading(delta: float, p_exact: float, r_upper: float, acc_orig: float, alpha: float = 0.05,
            n_tests: int = 3) -> dict:
    """Áp cách đọc đã chốt trước cho một mô hình. Trả về dict(significant, p_adjusted, bound_even,
    bound_free, exceeds_even, exceeds_free, label), với `label` là một trong READINGS:
      "dấu hiệu ghi nhớ"                           Δ < 0, có ý nghĩa sau Bonferroni, |Δ| > r_U · acc_gốc
      "tụt, không tách được khỏi biến thể hỏng"    Δ < 0, có ý nghĩa, nhưng |Δ| không vượt mức đó
      "không khác có ý nghĩa"                      p sau hiệu chỉnh không dưới alpha
      "tăng có ý nghĩa"                            Δ > 0 và có ý nghĩa
    """
    b = invalid_drop_bounds(r_upper, acc_orig)
    p_adj = min(1.0, p_exact * n_tests)
    sig = p_adj < alpha
    if not sig:
        label = READINGS[2]
    elif delta > 0:
        label = READINGS[3]
    else:
        label = READINGS[0] if abs(delta) > b["even"] else READINGS[1]
    return {"significant": sig, "p_adjusted": p_adj, "bound_even": b["even"], "bound_free": b["free"],
            "exceeds_even": delta < 0 and abs(delta) > b["even"], "exceeds_free": delta < 0 and abs(delta) > b["free"],
            "label": label}
