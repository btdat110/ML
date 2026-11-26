"""A2 – Dự đoán phù hợp tách (split conformal prediction) và biến thể thích nghi APS.

Cài đặt từ đầu bằng NumPy.

Khung chung. Cho một hàm điểm không phù hợp s(x, y): điểm càng lớn thì nhãn y càng
"không hợp" với đầu vào x theo mô hình.
  1. Hiệu chuẩn: tính s_i = s(X_i, Y_i) trên n điểm hiệu chuẩn có nhãn thật.
  2. Ngưỡng: q̂ là giá trị nhỏ thứ k = ⌈(n + 1)(1 − α)⌉ trong các s_i.
  3. Dự đoán: C(x) = { y : s(x, y) ≤ q̂ }.
Nếu dữ liệu hiệu chuẩn và điểm kiểm tra hoán đổi được thì Pr(Y ∈ C(X)) ≥ 1 − α (mệnh đề B1).

Hai hàm điểm:
  - LAC (đề bài):  s(x, y) = 1 − p̂(y | x).
  - APS:           s(x, y) = tổng xác suất của các nhãn được mô hình xếp TRÊN y,
                   cộng U · p̂(y | x) với U ~ Uniform(0, 1) (bản ngẫu nhiên hóa),
                   hoặc cộng cả p̂(y | x) (bản tất định, U = 1).

Cả hai được biểu diễn bằng "ma trận điểm" S kích thước (n, K) với S[i, y] = s(x_i, y),
nên bước hiệu chuẩn và bước dự đoán dùng chung một đoạn mã.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np


# --------------------------------------------------------------------------------------
# Ngưỡng phù hợp
# --------------------------------------------------------------------------------------

def conformal_rank(n: int, alpha: float) -> int:
    """Thứ hạng k = ⌈(n + 1)(1 − α)⌉ của ngưỡng trong n điểm hiệu chuẩn đã sắp tăng.

    Trừ 1e-9 trước khi làm tròn lên để tránh sai số dấu phẩy động khi (n + 1)(1 − α) là số nguyên:
    ví dụ n = 149, α = 0,18 thì 150 × 0,82 tính ra 123,00000000000001 và ⌈·⌉ sẽ cho 124 thay vì 123.
    """
    if n < 1:
        raise ValueError("Cần ít nhất một điểm hiệu chuẩn")
    if not 0 < alpha < 1:
        raise ValueError("alpha phải nằm trong (0, 1)")
    return int(math.ceil((n + 1) * (1 - alpha) - 1e-9))


def conformal_quantile(scores: Sequence[float], alpha: float) -> float:
    """Ngưỡng q̂: giá trị nhỏ thứ k = ⌈(n + 1)(1 − α)⌉ trong các điểm hiệu chuẩn.

    Nếu k > n (tập hiệu chuẩn quá nhỏ so với α) thì trả về +∞: tập dự đoán sẽ gồm mọi nhãn,
    đó là cách duy nhất để vẫn giữ được bảo đảm phủ.
    """
    scores = np.asarray(scores, dtype=np.float64)
    k = conformal_rank(scores.size, alpha)
    if k > scores.size:
        return math.inf
    return float(np.sort(scores)[k - 1])


# --------------------------------------------------------------------------------------
# Ma trận điểm không phù hợp
# --------------------------------------------------------------------------------------

def _check_probs(probs) -> np.ndarray:
    probs = np.asarray(probs, dtype=np.float64)
    if probs.ndim != 2:
        raise ValueError("probs phải có dạng (n, K)")
    if not np.allclose(probs.sum(axis=1), 1.0, atol=1e-6):
        raise ValueError("Mỗi hàng của probs phải có tổng bằng 1")
    return probs


def lac_score_matrix(probs) -> np.ndarray:
    """Điểm LAC cho mọi nhãn: S[i, y] = 1 − p̂(y | x_i)."""
    return 1.0 - _check_probs(probs)


def aps_score_matrix(probs, u: Optional[Sequence[float]] = None) -> np.ndarray:
    """Điểm APS cho mọi nhãn.

    Với mỗi hàng, sắp các nhãn theo xác suất giảm dần. Điểm của nhãn y là
        (tổng xác suất các nhãn xếp trên y) + u · p̂(y | x).
    - u = None: bản tất định, tương đương u = 1 (điểm = tổng tích lũy kể cả y). Vẫn đạt bảo đảm
      phủ, nhưng tập dự đoán lớn hơn bản ngẫu nhiên hóa; nhãn xếp cuối luôn có điểm bằng 1 nên
      dễ sinh điểm trùng nhau, khi đó độ phủ vượt 1 − α.
    - u là vector (n,) lấy từ Uniform(0, 1): bản ngẫu nhiên hóa. Nếu p̂ đúng bằng phân phối thật
      thì điểm của nhãn thật có phân phối đều trên [0, 1] với MỌI x, nên tập dự đoán nhỏ hơn và
      độ phủ gần 1 − α cả theo từng mức độ khó của câu hỏi.
    """
    probs = _check_probs(probs)
    n, _ = probs.shape
    u = np.ones(n) if u is None else np.asarray(u, dtype=np.float64)
    if u.shape != (n,):
        raise ValueError("u phải có dạng (n,)")

    order = np.argsort(-probs, axis=1, kind="stable")          # thứ tự nhãn theo xác suất giảm dần
    p_sorted = np.take_along_axis(probs, order, axis=1)
    above = np.cumsum(p_sorted, axis=1) - p_sorted               # tổng xác suất các nhãn xếp trên
    s_sorted = above + u[:, None] * p_sorted

    scores = np.empty_like(probs)
    np.put_along_axis(scores, order, s_sorted, axis=1)           # trả điểm về đúng cột nhãn
    return scores


def score_matrix(probs, method: str = "lac", rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Ma trận điểm theo tên phương pháp: "lac", "aps" (ngẫu nhiên hóa) hoặc "aps_det" (tất định)."""
    if method == "lac":
        return lac_score_matrix(probs)
    if method == "aps_det":
        return aps_score_matrix(probs)
    if method == "aps":
        if rng is None:
            raise ValueError("APS ngẫu nhiên hóa cần rng để tái lập được")
        return aps_score_matrix(probs, u=rng.random(len(probs)))
    raise ValueError(f"Không biết phương pháp: {method}")


# --------------------------------------------------------------------------------------
# Hiệu chuẩn và dự đoán
# --------------------------------------------------------------------------------------

def true_label_scores(scores: np.ndarray, labels: Sequence[int]) -> np.ndarray:
    """Điểm không phù hợp của nhãn thật: s_i = S[i, y_i]."""
    labels = np.asarray(labels, dtype=np.int64)
    return scores[np.arange(len(labels)), labels]


def calibrate(cal_scores: np.ndarray, cal_labels: Sequence[int], alpha: float) -> float:
    """Tính ngưỡng q̂ từ ma trận điểm và nhãn thật của tập hiệu chuẩn."""
    return conformal_quantile(true_label_scores(cal_scores, cal_labels), alpha)


def predict_sets(test_scores: np.ndarray, qhat: float) -> np.ndarray:
    """Tập dự đoán dưới dạng ma trận bool (n, K): sets[i, y] = True nếu y ∈ C(x_i),
    tức s(x_i, y) ≤ q̂."""
    return np.asarray(test_scores) <= qhat


def conformal_predict(cal_probs, cal_labels, test_probs, alpha: float, method: str = "lac",
                      rng: Optional[np.random.Generator] = None):
    """Chạy trọn quy trình: trả về (sets, qhat)."""
    qhat = calibrate(score_matrix(cal_probs, method, rng), cal_labels, alpha)
    return predict_sets(score_matrix(test_probs, method, rng), qhat), qhat


# --------------------------------------------------------------------------------------
# Thước đo
# --------------------------------------------------------------------------------------

def coverage(sets: np.ndarray, labels: Sequence[int]) -> float:
    """Độ phủ thực nghiệm: tỉ lệ điểm kiểm tra có nhãn thật nằm trong tập dự đoán."""
    labels = np.asarray(labels, dtype=np.int64)
    return float(sets[np.arange(len(labels)), labels].mean())


def set_sizes(sets: np.ndarray) -> np.ndarray:
    return sets.sum(axis=1)


def mean_set_size(sets: np.ndarray) -> float:
    """Kích thước tập trung bình: càng nhỏ thì dự đoán càng hữu ích (với cùng độ phủ)."""
    return float(set_sizes(sets).mean())


def coverage_by_group(sets: np.ndarray, labels: Sequence[int], groups: Sequence) -> dict:
    """Độ phủ và kích thước tập theo từng nhóm (ví dụ theo môn học ở D3).

    Bảo đảm của conformal là biên (trung bình trên toàn bộ dữ liệu), KHÔNG bảo đảm cho
    từng nhóm, nên hàm này dùng để kiểm tra nhóm nào bị phủ thiếu.
    """
    labels = np.asarray(labels, dtype=np.int64)
    groups = np.asarray(groups)
    hit = sets[np.arange(len(labels)), labels]
    sizes = set_sizes(sets)
    out = {}
    for g in sorted(set(groups.tolist())):
        m = groups == g
        out[g] = {"n": int(m.sum()), "coverage": float(hit[m].mean()), "mean_size": float(sizes[m].mean())}
    return out


def coverage_by_size(sets: np.ndarray, labels: Sequence[int]) -> dict:
    """Độ phủ theo kích thước tập dự đoán. Dùng cho quy tắc từ chối trả lời ở D5:
    tập càng lớn thì mô hình càng bất định."""
    labels = np.asarray(labels, dtype=np.int64)
    hit = sets[np.arange(len(labels)), labels]
    sizes = set_sizes(sets)
    return {
        int(k): {"n": int((sizes == k).sum()), "coverage": float(hit[sizes == k].mean())}
        for k in sorted(set(sizes.tolist()))
    }


def random_split(n: int, cal_fraction: float, rng: np.random.Generator):
    """Chia ngẫu nhiên n chỉ số thành (hiệu chuẩn, kiểm tra). Gọi 5 lần với 5 seed để có
    trung bình ± độ lệch chuẩn theo yêu cầu tái lập."""
    perm = rng.permutation(n)
    n_cal = int(round(n * cal_fraction))
    return perm[:n_cal], perm[n_cal:]
