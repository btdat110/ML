"""D5 – Độ bất định theo nhóm câu hỏi và quy tắc từ chối trả lời dựa trên kích thước tập dự đoán.

Đầu vào giống D3 (src/eval/analysis.py): xác suất khử thiên lệch (n, 4) của từng câu, đáp án đúng,
và dãy đúng/sai của dự đoán. Chỉ dùng NumPy.

Quy tắc từ chối. Dựng tập dự đoán conformal C(x) ở mức α rồi:
    trả lời (bằng phương án có xác suất cao nhất)  nếu  1 ≤ |C(x)| ≤ max_size,
    từ chối                                        nếu  tập rỗng hoặc lớn hơn max_size.
Tập càng lớn thì mô hình càng không phân biệt được các phương án, nên kích thước tập là thước đo độ
bất định có sẵn bảo đảm phủ đi kèm.

Bảo đảm suy ra được cho max_size = 1. Khi tập chỉ có một phương án thì đó chính là phương án có
xác suất cao nhất (đúng với LAC và APS), nên "trả lời và sai" kéo theo "đáp án đúng nằm ngoài tập":
    {trả lời ∧ sai} ⊆ {Y ∉ C(X)}   ⇒   Pr(trả lời ∧ sai) ≤ Pr(Y ∉ C(X)) ≤ α.
Tức trên TOÀN BỘ câu hỏi, tỉ lệ câu mà hệ thống trả lời sai không vượt α (cùng giả thiết hoán đổi
được như mệnh đề B1, xác suất lấy trên cả tập hiệu chuẩn lẫn câu kiểm tra). Chia hai vế cho tỉ lệ
trả lời được cận cho sai số trong các câu được trả lời: không quá α / Pr(trả lời).
Bảo đảm này là BIÊN: không đúng riêng cho từng môn, và không có khi max_size ≥ 2 (tập hai phương
án chứa đáp án đúng thì phương án được chọn vẫn có thể sai).

Hiệu chuẩn theo tầng (Mondrian). Truyền `strata` (ví dụ môn học) thì mỗi tầng có ngưỡng q̂ riêng,
tính trên các điểm hiệu chuẩn của tầng đó. Khi đó bảo đảm phủ, và bảo đảm trên, đúng cho TỪNG tầng,
đổi lại mỗi ngưỡng được ước lượng từ ít điểm hơn nên dao động nhiều hơn.
"""

from __future__ import annotations

import math
import re
from typing import Optional, Sequence

import numpy as np

from src.conformal.split import (calibrate, conformal_quantile, coverage, predict_sets, score_matrix,
                                 set_sizes, true_label_scores)
from src.eval.analysis import split_indices

# --------------------------------------------------------------------------------------
# Đặc trưng của câu hỏi
# --------------------------------------------------------------------------------------

_NUMBER = re.compile(r"^\$?\s*[-+−]?\d+(?:[.,]\d+)?\s*\$?\.?$")
_ONE_DIGIT = re.compile(r"^\$?\s*\d\s*\$?\.?$")

OPTION_FORMATS = ("một chữ số", "số khác", "không phải số")


def option_format(options: Sequence[str]) -> str:
    """Dạng của bốn phương án: "một chữ số" (cả bốn là một chữ số, như 1, 2, 3, 4), "số khác" (cả bốn
    là số nguyên hay số thập phân, có thể nằm trong $…$), hoặc "không phải số".

    Phân loại này có từ lúc phân tích các lượt khối xác suất thấp của Gemma: câu có phương án là con
    số dễ khiến mô hình viết thẳng giá trị thay vì chữ cái.
    """
    opts = [str(o).strip() for o in options]
    if all(_ONE_DIGIT.match(o) for o in opts):
        return OPTION_FORMATS[0]
    if all(_NUMBER.match(o) for o in opts):
        return OPTION_FORMATS[1]
    return OPTION_FORMATS[2]


def entropy_bits(probs) -> np.ndarray:
    """Entropy Shannon (bit) của từng hàng xác suất: H = −Σ p log₂ p, quy ước 0·log 0 = 0.
    Với 4 phương án: 0 khi dồn hết vào một phương án, 2 khi chia đều. Không phụ thuộc cách chia
    hiệu chuẩn/kiểm tra, nên dùng để đối chiếu với kích thước tập dự đoán."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError("probs phải có dạng (n, K)")
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * np.log2(p), 0.0)
    return -terms.sum(axis=1)


# --------------------------------------------------------------------------------------
# Quy tắc từ chối và thước đo
# --------------------------------------------------------------------------------------

def answer_mask(sets: np.ndarray, max_size: int = 1) -> np.ndarray:
    """True ở câu được trả lời: tập dự đoán không rỗng và có không quá max_size phương án."""
    if max_size < 1:
        raise ValueError("max_size phải >= 1")
    sizes = set_sizes(np.asarray(sets, dtype=bool))
    return (sizes >= 1) & (sizes <= max_size)


def abstention_metrics(answered: Sequence, correct: Sequence) -> dict:
    """Thước đo của một quy tắc từ chối trên một tập câu.

    `correct[i]` là đúng/sai của dự đoán NẾU câu i được trả lời. Trả về:
      n, n_answered
      answer_rate           tỉ lệ câu được trả lời
      selective_accuracy    độ chính xác trong các câu được trả lời (None nếu không trả lời câu nào)
      answered_wrong_rate   số câu vừa được trả lời vừa sai, chia cho TỔNG số câu. Đây là đại lượng
                            mà bảo đảm conformal chặn trên bởi α khi max_size = 1.
      errors_avoided        trong các câu mà dự đoán sai, bao nhiêu phần được từ chối (None nếu không
                            có câu sai)
      correct_lost          trong các câu mà dự đoán đúng, bao nhiêu phần bị từ chối oan (None nếu
                            không có câu đúng)
    """
    a = np.asarray(answered).astype(bool)
    c = np.asarray(correct).astype(bool)
    if a.ndim != 1 or a.shape != c.shape:
        raise ValueError("answered và correct phải là hai dãy một chiều cùng độ dài")
    if a.size == 0:
        raise ValueError("Không có câu nào")
    n, n_answered = int(a.size), int(a.sum())
    n_wrong, n_correct = int((~c).sum()), int(c.sum())
    return {
        "n": n, "n_answered": n_answered, "answer_rate": n_answered / n,
        "selective_accuracy": float(c[a].mean()) if n_answered else None,
        "answered_wrong_rate": int((a & ~c).sum()) / n,
        "errors_avoided": int((~a & ~c).sum()) / n_wrong if n_wrong else None,
        "correct_lost": int((~a & c).sum()) / n_correct if n_correct else None,
    }


def accuracy_of_most_confident(confidence: Sequence[float], correct: Sequence, m: int) -> Optional[float]:
    """Mốc so sánh: nếu chỉ trả lời m câu có độ tự tin cao nhất thì độ chính xác là bao nhiêu.

    `confidence` thường là xác suất của phương án được chọn. Các câu có độ tự tin bằng đúng giá trị ở
    ranh giới được tính theo kỳ vọng khi chọn ngẫu nhiên trong nhóm bằng nhau đó, để kết quả không
    phụ thuộc thứ tự câu. m = 0 trả về None.
    """
    conf = np.asarray(confidence, dtype=np.float64)
    c = np.asarray(correct).astype(bool)
    if conf.ndim != 1 or conf.shape != c.shape:
        raise ValueError("confidence và correct phải là hai dãy một chiều cùng độ dài")
    if not 0 <= m <= conf.size:
        raise ValueError("Cần 0 <= m <= số câu")
    if m == 0:
        return None
    cutoff = np.sort(conf)[::-1][m - 1]              # độ tự tin của câu thứ m
    above, tie = conf > cutoff, conf == cutoff
    n_above = int(above.sum())
    expected = c[above].sum() + (m - n_above) * c[tie].mean()
    return float(expected / m)


# --------------------------------------------------------------------------------------
# Tập dự đoán, có thể hiệu chuẩn theo tầng
# --------------------------------------------------------------------------------------

def conformal_sets(probs, labels, cal, test, alpha: float, method: str = "lac",
                   rng: Optional[np.random.Generator] = None, strata: Optional[Sequence] = None):
    """Tập dự đoán cho các câu `test`, hiệu chuẩn trên các câu `cal`. Trả về (sets, qhat).

    strata = None: một ngưỡng chung, kết quả trùng `src.conformal.split.conformal_predict`.
    strata = dãy nhãn tầng của MỌI câu: mỗi tầng một ngưỡng (qhat là dict tầng -> ngưỡng). Tầng không
    có điểm hiệu chuẩn nào nhận ngưỡng +∞, tức tập gồm mọi phương án: cách duy nhất giữ được độ phủ.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    s_cal = score_matrix(probs[cal], method, rng)          # thứ tự gọi rng giống conformal_predict
    s_test = score_matrix(probs[test], method, rng)
    if strata is None:
        qhat = calibrate(s_cal, labels[cal], alpha)
        return predict_sets(s_test, qhat), qhat
    strata = np.asarray(strata)
    if strata.shape != (len(probs),):
        raise ValueError("strata phải có một nhãn cho mỗi câu")
    true_cal = true_label_scores(s_cal, labels[cal])
    sets = np.zeros(s_test.shape, dtype=bool)
    qhat = {}
    for g in sorted(set(strata[test].tolist())):
        in_cal = strata[cal] == g
        q = conformal_quantile(true_cal[in_cal], alpha) if in_cal.any() else math.inf
        in_test = strata[test] == g
        sets[in_test] = s_test[in_test] <= q
        qhat[g] = q
    return sets, qhat


def group_stats(sets: np.ndarray, labels: Sequence[int], correct: Sequence, answered: Sequence,
                groups: Sequence) -> dict:
    """Theo từng nhóm: số câu, độ chính xác, độ phủ, kích thước tập trung bình, tỉ lệ tập một phương
    án (share_size_1), tỉ lệ tập gồm mọi phương án (share_full), và các thước đo của quy tắc từ chối."""
    sets = np.asarray(sets, dtype=bool)
    labels = np.asarray(labels, dtype=np.int64)
    correct = np.asarray(correct).astype(bool)
    answered = np.asarray(answered).astype(bool)
    groups = np.asarray(groups)
    hit = sets[np.arange(len(labels)), labels]
    sizes = set_sizes(sets)
    k = sets.shape[1]
    out = {}
    for g in sorted(set(groups.tolist())):
        m = groups == g
        am = abstention_metrics(answered[m], correct[m])
        out[g] = {"n": int(m.sum()), "accuracy": float(correct[m].mean()), "coverage": float(hit[m].mean()),
                  "mean_size": float(sizes[m].mean()), "share_size_1": float((sizes[m] == 1).mean()),
                  "share_full": float((sizes[m] == k).mean()), "answer_rate": am["answer_rate"],
                  "selective_accuracy": am["selective_accuracy"], "answered_wrong_rate": am["answered_wrong_rate"]}
    return out


# --------------------------------------------------------------------------------------
# Lặp qua nhiều lần chia
# --------------------------------------------------------------------------------------

_OVERALL = ("coverage", "mean_size", "test_accuracy", "answer_rate", "selective_accuracy", "answered_wrong_rate",
            "errors_avoided", "correct_lost", "baseline_accuracy")
_PER_GROUP = ("accuracy", "coverage", "mean_size", "share_size_1", "share_full", "answer_rate",
              "selective_accuracy", "answered_wrong_rate")


def _mean_std(values) -> tuple:
    """Trung bình và độ lệch chuẩn (ddof = 1) của các giá trị khác None; (None, None) nếu không còn giá trị nào."""
    v = np.asarray([x for x in values if x is not None], dtype=np.float64)
    if v.size == 0:
        return None, None
    return float(v.mean()), float(v.std(ddof=1)) if v.size > 1 else 0.0


def abstention_trials(probs, labels: Sequence[int], correct: Sequence, alpha: float, method: str = "lac",
                      max_size: int = 1, groups: Optional[dict] = None, strata: Optional[Sequence] = None,
                      n_splits: int = 5, cal_fraction: float = 0.5, seed: int = 12) -> dict:
    """Chạy quy tắc từ chối `n_splits` lần, mỗi lần một cách chia hiệu chuẩn/kiểm tra.

    Cách chia và số ngẫu nhiên của APS giống hệt `conformal_trials` ở D3, nên với strata = None các
    tập dự đoán ở đây chính là các tập của D3. Mỗi lần: tính ngưỡng trên phần hiệu chuẩn, dựng tập cho
    phần kiểm tra, áp quy tắc "trả lời khi 1 ≤ |C| ≤ max_size", rồi đo trên phần kiểm tra.

    groups: {tên cách chia nhóm: dãy nhãn nhóm của mọi câu}, ví dụ {"môn": [...], "mức độ": [...]}.
    strata: nếu có, hiệu chuẩn riêng từng tầng (xem `conformal_sets`).

    Trả về `trials` (từng lần) và trung bình ± độ lệch chuẩn qua các lần cho: coverage, mean_size,
    test_accuracy, answer_rate, selective_accuracy, answered_wrong_rate, errors_avoided, correct_lost,
    baseline_accuracy (độ chính xác nếu trả lời đúng bấy nhiêu câu nhưng chọn theo độ tự tin cao nhất,
    xem `accuracy_of_most_confident`). `by_group[tên][nhóm]` cho trung bình theo từng nhóm.
    Thước đo không xác định ở một lần chia (ví dụ không câu nào được trả lời) bị bỏ khỏi trung bình;
    `selective_n_splits` cho biết còn bao nhiêu lần chia.
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    correct = np.asarray(correct).astype(bool)
    n, k = probs.shape
    if labels.shape != (n,) or correct.shape != (n,):
        raise ValueError("labels và correct phải có dạng (n,)")
    groups = {name: np.asarray(g) for name, g in (groups or {}).items()}
    for name, g in groups.items():
        if g.shape != (n,):
            raise ValueError(f"Nhóm {name!r} phải có một nhãn cho mỗi câu")
    confidence = probs.max(axis=1)

    trials = []
    for s, (cal, test) in enumerate(split_indices(n, n_splits, cal_fraction, seed)):
        rng = np.random.default_rng([seed, s, 1])        # giống conformal_trials: chỉ dùng cho APS ngẫu nhiên hóa
        sets, qhat = conformal_sets(probs, labels, cal, test, alpha, method, rng, strata)
        sizes = set_sizes(sets)
        answered = answer_mask(sets, max_size)
        c = correct[test]
        m = abstention_metrics(answered, c)
        t = {"split": s, "n_cal": int(len(cal)), "n_test": int(len(test)),
             "coverage": coverage(sets, labels[test]), "mean_size": float(sizes.mean()),
             "size_dist": [float((sizes == j).mean()) for j in range(k + 1)],
             "test_accuracy": float(c.mean()), **m,
             "baseline_accuracy": accuracy_of_most_confident(confidence[test], c, m["n_answered"])}
        if strata is None:
            t["qhat"] = None if math.isinf(qhat) else float(qhat)
        else:
            t["qhat"] = {str(g): (None if math.isinf(q) else float(q)) for g, q in qhat.items()}
        if groups:
            t["by_group"] = {name: group_stats(sets, labels[test], c, answered, g[test]) for name, g in groups.items()}
        trials.append(t)

    out = {"alpha": alpha, "method": method, "max_size": max_size, "stratified": strata is not None,
           "n_splits": n_splits, "cal_fraction": cal_fraction, "seed": seed, "trials": trials,
           "size_dist_mean": np.mean([t["size_dist"] for t in trials], axis=0).tolist(),
           "selective_n_splits": sum(t["selective_accuracy"] is not None for t in trials)}
    for key in _OVERALL:
        out[f"{key}_mean"], out[f"{key}_std"] = _mean_std([t[key] for t in trials])
    if groups:
        out["by_group"] = {}
        for name in groups:
            table = {}
            for g in sorted({g for t in trials for g in t["by_group"][name]}):
                rows = [t["by_group"][name][g] for t in trials if g in t["by_group"][name]]
                e = {"n_test_mean": float(np.mean([r["n"] for r in rows])),
                     "selective_n_splits": sum(r["selective_accuracy"] is not None for r in rows)}
                for key in _PER_GROUP:
                    e[f"{key}_mean"], e[f"{key}_std"] = _mean_std([r[key] for r in rows])
                table[g] = e
            out["by_group"][name] = table
    return out
