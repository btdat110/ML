"""D3 – Từ bản ghi chấm điểm đến các bảng của báo cáo.

Mọi thứ ở đây tính trên XÁC SUẤT KHỬ THIÊN LỆCH của từng câu: trung bình của p̂ qua các hoán vị,
trong không gian phương án gốc (xem src/eval/mcq.py). Tệp gồm ba phần:

  1. Bảng theo câu của một mô hình, có quy tắc cho lượt khối xác suất thấp.
  2. Độ chính xác kèm khoảng tin cậy Wilson; so sánh ghép cặp mọi cặp mô hình bằng McNemar,
     hiệu chỉnh Bonferroni; sai số hiệu chuẩn kỳ vọng (ECE, dùng ở D4).
  3. Conformal qua nhiều lần chia hiệu chuẩn/kiểm tra: độ phủ biên, kích thước tập, độ phủ theo
     nhóm, và mức dao động mà lý thuyết (mệnh đề B1) dự đoán.

Quy tắc khối xác suất thấp. Mỗi lượt chấm (câu, hoán vị) có `mass` = tổng xác suất mô hình đặt lên
bốn chữ cái A–D ở vị trí token kế tiếp. Khi mass gần 0, mô hình không định trả lời bằng chữ cái (ví
dụ nó viết thẳng con số), và bốn xác suất sau chuẩn hóa chỉ là nhiễu. Vì vậy:
  - lượt có mass < min_mass bị loại khỏi trung bình qua hoán vị;
  - câu không còn lượt nào được coi là mô hình KHÔNG TRẢ LỜI: tính là sai khi đo độ chính xác, và
    nhận phân phối đều trên bốn phương án khi làm conformal (mô hình không cho thông tin gì).
Quy tắc được áp như nhau cho điểm hiệu chuẩn và điểm kiểm tra, nên không phá tính hoán đổi được mà
bảo đảm phủ của conformal dựa vào.

Chỉ dùng NumPy và thư viện chuẩn; đối chiếu với statsmodels ở tests/test_analysis.py.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from statistics import NormalDist
from typing import Optional, Sequence

import numpy as np

from src.conformal.split import (conformal_predict, conformal_rank, coverage, coverage_by_group,
                                 random_split, set_sizes)
from src.eval.mcq import LETTERS, p_original
from src.eval.paired import compare_models, paired_difference


# --------------------------------------------------------------------------------------
# 1. Bảng theo câu của một mô hình
# --------------------------------------------------------------------------------------

def question_probs(records: Sequence[dict], min_mass: float = 0.0) -> dict:
    """Xác suất khử thiên lệch của từng câu, bỏ các lượt có mass < min_mass.

    Trả về {id: {"p": ndarray(4) hoặc None, "n_records": số lượt của câu, "n_used": số lượt được dùng}}.
    p = None nghĩa là không còn lượt nào đạt ngưỡng: mô hình không trả lời câu này.
    Với min_mass = 0 kết quả trùng với `debiased_probs` của src/eval/mcq.py.
    """
    by_q = defaultdict(list)
    for r in records:
        by_q[r["id"]].append(r)
    out = {}
    for qid, rs in by_q.items():
        used = [p_original(r) for r in rs if r["mass"] >= min_mass]
        out[qid] = {"p": np.mean(used, axis=0) if used else None, "n_records": len(rs), "n_used": len(used)}
    return out


def model_table(questions: Sequence, records: Sequence[dict], min_mass: float = 0.0) -> dict:
    """Bảng theo câu của MỘT mô hình, xếp đúng thứ tự của `questions` để các mô hình ghép cặp được.

    Trả về dict các mảng cùng độ dài n = số câu:
      ids        id câu hỏi
      labels     chỉ số (0..3) của đáp án đúng
      probs      (n, 4) xác suất khử thiên lệch; câu không trả lời nhận phân phối đều
      answered   True nếu còn ít nhất một lượt đạt ngưỡng
      pred       phương án có xác suất cao nhất; -1 nếu không trả lời
      correct    answered và pred == labels (câu không trả lời luôn tính là sai)
      n_used, n_records   số lượt được dùng và số lượt đã chấm của câu
    """
    info = question_probs(records, min_mass)
    missing = [q.id for q in questions if q.id not in info]
    if missing:
        raise ValueError(f"{len(missing)} câu chưa có bản ghi chấm điểm, ví dụ: {missing[:3]}")
    n, k = len(questions), len(LETTERS)
    probs = np.full((n, k), 1.0 / k)
    answered = np.zeros(n, dtype=bool)
    pred = np.full(n, -1, dtype=np.int64)
    n_used = np.zeros(n, dtype=np.int64)
    n_records = np.zeros(n, dtype=np.int64)
    for i, q in enumerate(questions):
        e = info[q.id]
        n_used[i], n_records[i] = e["n_used"], e["n_records"]
        if e["p"] is not None:
            probs[i] = e["p"]
            answered[i] = True
            pred[i] = int(np.argmax(e["p"]))
    labels = np.array([q.answer for q in questions], dtype=np.int64)
    return {"ids": [q.id for q in questions], "labels": labels, "probs": probs, "answered": answered,
            "pred": pred, "correct": answered & (pred == labels), "n_used": n_used, "n_records": n_records}


# --------------------------------------------------------------------------------------
# 2. Độ chính xác và so sánh ghép cặp
# --------------------------------------------------------------------------------------

def wilson_interval(k: int, n: int, confidence: float = 0.95) -> tuple:
    """Khoảng tin cậy Wilson cho một tỉ lệ, từ k lần đúng trong n lần.

    Với p̂ = k/n và z là phân vị chuẩn ứng với mức tin cậy:
        tâm      = (p̂ + z²/2n) / (1 + z²/n)
        nửa rộng = z · √(p̂(1 − p̂)/n + z²/4n²) / (1 + z²/n)
    Khác khoảng Wald (p̂ ± z·√(p̂(1 − p̂)/n)), khoảng Wilson không tràn ra ngoài [0, 1] và vẫn có độ
    phủ gần đúng mức danh nghĩa khi n nhỏ hoặc p̂ gần 0 hay 1, là tình huống gặp ở các môn ít câu.
    """
    if n <= 0:
        raise ValueError("Cần n > 0")
    if not 0 <= k <= n:
        raise ValueError("Cần 0 <= k <= n")
    if not 0 < confidence < 1:
        raise ValueError("confidence phải nằm trong (0, 1)")
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    p = k / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    # Ở hai đầu mút, công thức cho ĐÚNG 0 (khi k = 0) và ĐÚNG 1 (khi k = n). Gán thẳng hai giá trị đó:
    # nếu để máy tính tâm − nửa rộng thì sai số làm tròn cỡ 1e-17, khác nhau giữa các máy, có thể làm
    # cận dưới nhỉnh hơn p̂ = 0 hoặc cận trên tụt dưới p̂ = 1.
    low = 0.0 if k == 0 else max(0.0, center - half)
    high = 1.0 if k == n else min(1.0, center + half)
    return low, high


def accuracy_summary(correct: Sequence, confidence: float = 0.95) -> dict:
    """Độ chính xác kèm khoảng tin cậy Wilson, từ dãy đúng/sai theo câu."""
    c = np.asarray(correct).astype(bool)
    n, k = int(c.size), int(c.sum())
    low, high = wilson_interval(k, n, confidence)
    return {"n": n, "k": k, "acc": k / n, "ci_low": low, "ci_high": high}


def accuracy_by_group(correct: Sequence, groups: Sequence, confidence: float = 0.95) -> dict:
    """Độ chính xác kèm khoảng tin cậy theo từng nhóm (môn, năm, mức độ): {nhóm: accuracy_summary}."""
    c = np.asarray(correct).astype(bool)
    g = np.asarray(groups)
    if c.shape != g.shape:
        raise ValueError("correct và groups phải cùng độ dài")
    return {key: accuracy_summary(c[g == key], confidence) for key in sorted(set(g.tolist()))}


def pairwise_mcnemar(correct: dict, alpha: float = 0.05) -> list:
    """So sánh ghép cặp MỌI cặp mô hình trên cùng bộ câu hỏi. `correct` là {tên mô hình: dãy đúng/sai}.

    Có m cặp thì có m kiểm định. Hiệu chỉnh Bonferroni giữ xác suất bác bỏ nhầm ÍT NHẤT MỘT giả
    thuyết đúng không quá alpha: mỗi kiểm định dùng mức alpha/m, tương đương so p_bonferroni =
    min(1, m·p) với alpha. Khoảng tin cậy của hiệu (ci_low, ci_high) cũng lấy ở mức 1 − alpha/m, để
    cả m khoảng cùng chứa giá trị thật với xác suất ít nhất 1 − alpha; khoảng chưa hiệu chỉnh nằm
    ở ci_low_unadjusted, ci_high_unadjusted.
    """
    pairs = list(itertools.combinations(list(correct), 2))
    m = len(pairs)
    if m == 0:
        raise ValueError("Cần ít nhất hai mô hình")
    out = []
    for a, b in pairs:
        res = compare_models(correct[a], correct[b], confidence=1 - alpha / m)
        plain = paired_difference(res["n10"], res["n01"], res["n"], confidence=1 - alpha)
        p_adj = min(1.0, m * res["p_exact"])
        out.append({"a": a, "b": b, **res,
                    "ci_low_unadjusted": plain["ci_low"], "ci_high_unadjusted": plain["ci_high"],
                    "n_comparisons": m, "p_bonferroni": p_adj, "significant": p_adj < alpha})
    return out


def expected_calibration_error(confidence: Sequence[float], correct: Sequence, n_bins: int = 10) -> dict:
    """Sai số hiệu chuẩn kỳ vọng (ECE) của độ tự tin so với độ chính xác.

    `confidence` là xác suất mô hình gán cho phương án nó chọn (max của p̂), `correct` là đúng/sai.
    Chia [0, 1] thành `n_bins` khoảng đều, đóng bên phải: khoảng thứ m là ((m − 1)/M, m/M]. Trong
    mỗi khoảng B_m tính độ tự tin trung bình conf(B_m) và độ chính xác acc(B_m), rồi

        ECE = Σ_m (|B_m| / n) · |acc(B_m) − conf(B_m)|,      MCE = max_m |acc(B_m) − conf(B_m)|.

    Mô hình hiệu chuẩn tốt thì trong số các câu nó tự tin 80%, nó đúng khoảng 80%, và ECE gần 0.
    ECE phụ thuộc số khoảng: phải ghi `n_bins` kèm con số, và chỉ so các ECE tính cùng `n_bins`.

    Trả về ece, mce, n, n_bins, accuracy, mean_confidence và `bins` (mỗi khoảng: low, high, n,
    confidence, accuracy, gap = accuracy − confidence; khoảng rỗng có n = 0 và ba giá trị kia None).
    gap âm nghĩa là mô hình tự tin quá mức ở khoảng đó.
    """
    conf = np.asarray(confidence, dtype=np.float64)
    c = np.asarray(correct).astype(bool)
    if conf.ndim != 1 or conf.shape != c.shape:
        raise ValueError("confidence và correct phải là hai dãy một chiều cùng độ dài")
    if conf.size == 0:
        raise ValueError("Không có điểm nào")
    if n_bins < 1:
        raise ValueError("Cần n_bins >= 1")
    if (conf < 0).any() or (conf > 1).any():
        raise ValueError("confidence phải nằm trong [0, 1]")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # searchsorted bên trái trên các mốc trong: giá trị đúng bằng một mốc thuộc khoảng phía dưới,
    # tức khoảng đóng bên phải; confidence = 0 rơi vào khoảng đầu tiên
    idx = np.searchsorted(edges[1:-1], conf, side="left")
    bins, ece, mce = [], 0.0, 0.0
    for m in range(n_bins):
        mask = idx == m
        count = int(mask.sum())
        row = {"low": float(edges[m]), "high": float(edges[m + 1]), "n": count,
               "confidence": None, "accuracy": None, "gap": None}
        if count:
            f, a = float(conf[mask].mean()), float(c[mask].mean())
            row.update({"confidence": f, "accuracy": a, "gap": a - f})
            ece += count / conf.size * abs(a - f)
            mce = max(mce, abs(a - f))
        bins.append(row)
    return {"ece": ece, "mce": mce, "n": int(conf.size), "n_bins": n_bins,
            "accuracy": float(c.mean()), "mean_confidence": float(conf.mean()), "bins": bins}


# --------------------------------------------------------------------------------------
# 3. Conformal qua nhiều lần chia
# --------------------------------------------------------------------------------------

def split_indices(n: int, n_splits: int = 5, cal_fraction: float = 0.5, seed: int = 12) -> list:
    """`n_splits` cách chia ngẫu nhiên n câu thành (hiệu chuẩn, kiểm tra), tái lập theo seed.

    Cách chia chỉ phụ thuộc (n, seed, số thứ tự lần chia), không phụ thuộc mô hình: mọi mô hình
    được đánh giá trên cùng các tập kiểm tra, nên so sánh giữa chúng vẫn là so sánh ghép cặp.
    """
    return [random_split(n, cal_fraction, np.random.default_rng([seed, s])) for s in range(n_splits)]


def _mean_std(values) -> tuple:
    v = np.asarray(values, dtype=np.float64)
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0


def conformal_trials(probs, labels: Sequence[int], alpha: float, method: str = "lac",
                     groups: Optional[Sequence] = None, correct: Optional[Sequence] = None,
                     n_splits: int = 5, cal_fraction: float = 0.5, seed: int = 12) -> dict:
    """Chạy split conformal `n_splits` lần, mỗi lần một cách chia hiệu chuẩn/kiểm tra.

    Mỗi lần: tính ngưỡng q̂ trên phần hiệu chuẩn, dựng tập dự đoán cho phần kiểm tra, rồi đo
    độ phủ, kích thước tập trung bình, phân bố kích thước tập (0..4 phương án) và, nếu có `groups`,
    độ phủ theo từng nhóm. Nếu có `correct` thì ghi thêm độ chính xác trên phần kiểm tra.

    Trả về dict gồm `trials` (kết quả từng lần) và trung bình ± độ lệch chuẩn (ddof = 1) qua các lần.
    Độ lệch chuẩn này đo dao động do CÁCH CHIA, không phải do mô hình: mô hình được chấm tất định.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    n, k = probs.shape
    if labels.shape != (n,):
        raise ValueError("labels phải có dạng (n,)")
    groups = None if groups is None else np.asarray(groups)
    correct = None if correct is None else np.asarray(correct).astype(bool)

    trials = []
    for s, (cal, test) in enumerate(split_indices(n, n_splits, cal_fraction, seed)):
        rng = np.random.default_rng([seed, s, 1])        # chỉ dùng cho APS ngẫu nhiên hóa
        sets, qhat = conformal_predict(probs[cal], labels[cal], probs[test], alpha, method, rng)
        sizes = set_sizes(sets)
        t = {"split": s, "n_cal": int(len(cal)), "n_test": int(len(test)), "qhat": float(qhat),
             "coverage": coverage(sets, labels[test]), "mean_size": float(sizes.mean()),
             "size_dist": [float((sizes == j).mean()) for j in range(k + 1)]}
        if correct is not None:
            t["test_accuracy"] = float(correct[test].mean())
        if groups is not None:
            t["by_group"] = coverage_by_group(sets, labels[test], groups[test])
        trials.append(t)

    out = {"alpha": alpha, "method": method, "n_splits": n_splits, "cal_fraction": cal_fraction,
           "seed": seed, "trials": trials}
    out["coverage_mean"], out["coverage_std"] = _mean_std([t["coverage"] for t in trials])
    out["mean_size_mean"], out["mean_size_std"] = _mean_std([t["mean_size"] for t in trials])
    out["size_dist_mean"] = np.mean([t["size_dist"] for t in trials], axis=0).tolist()
    if correct is not None:
        out["test_accuracy_mean"], out["test_accuracy_std"] = _mean_std([t["test_accuracy"] for t in trials])
    if groups is not None:
        by_group = {}
        for g in sorted(set(groups.tolist())):
            rows = [t["by_group"][g] for t in trials if g in t["by_group"]]
            cov_mean, cov_std = _mean_std([r["coverage"] for r in rows])
            by_group[g] = {"n_test_mean": float(np.mean([r["n"] for r in rows])),
                           "coverage_mean": cov_mean, "coverage_std": cov_std,
                           "mean_size_mean": float(np.mean([r["mean_size"] for r in rows]))}
        out["by_group"] = by_group
    return out


def coverage_reference(n_cal: int, n_test: int, alpha: float) -> dict:
    """Độ phủ mà lý thuyết dự đoán cho MỘT lần chia, để biết con số đo được lệch bao nhiêu là bình thường.

    Giả thiết như ở cận trên của B1: các điểm hoán đổi được và điểm không phù hợp không trùng nhau.
    Với k = ⌈(n + 1)(1 − α)⌉ và n = n_cal, độ phủ có điều kiện theo tập hiệu chuẩn là giá trị của
    hàm phân phối tại thống kê thứ tự thứ k, có phân phối Beta(k, n + 1 − k). Do đó:
      expected         = k/(n + 1), nằm trong [1 − α, 1 − α + 1/(n + 1)]
      std_calibration  = độ lệch chuẩn của Beta đó: dao động do tập hiệu chuẩn hữu hạn
      std_total        = thêm nhiễu nhị thức do chỉ đo trên n_test điểm:
                         Var = Var_Beta + E[c(1 − c)]/n_test
    Dùng std_total để so với độ lệch của độ phủ đo được qua các lần chia.
    """
    k = conformal_rank(n_cal, alpha)
    if k > n_cal:      # q̂ = +∞: tập dự đoán gồm mọi nhãn, độ phủ luôn bằng 1
        return {"k": k, "expected": 1.0, "lower_bound": 1 - alpha, "upper_bound": 1.0,
                "std_calibration": 0.0, "std_total": 0.0}
    a, b = k, n_cal + 1 - k
    mean = a / (a + b)
    var_beta = a * b / ((a + b) ** 2 * (a + b + 1))
    var_total = var_beta + (mean * (1 - mean) - var_beta) / n_test
    return {"k": k, "expected": mean, "lower_bound": 1 - alpha, "upper_bound": 1 - alpha + 1 / (n_cal + 1),
            "std_calibration": math.sqrt(var_beta), "std_total": math.sqrt(var_total)}
