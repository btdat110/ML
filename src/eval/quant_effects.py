"""D4 – Lượng tử hóa làm đổi câu trả lời ở đâu, và hiệu về hiệu chuẩn có vượt nhiễu lấy mẫu không.

Bảng so sánh ở notebook 07 cho biết ĐỘ LỚN của thay đổi (độ chính xác, ECE, tỉ lệ đổi dự đoán).
Tệp này trả lời ba câu hỏi tiếp theo, đều trên bảng theo câu của hai chế độ chấm cùng bộ câu hỏi
(`model_table` ở src/eval/analysis.py), trong đó `ref` là chế độ gốc (FP16) và `new` là chế độ
lượng tử hóa:

  1. `flip_breakdown`: trong số câu đổi dự đoán, bao nhiêu câu đúng thành sai, sai thành đúng, sai
     thành sai khác. Hiệu độ chính xác chỉ là phần RÒNG của các dòng này.
  2. `flip_rate_by_confidence`: câu bị đổi là câu mô hình gốc tự tin hay không tự tin.
  3. `bootstrap_ece_difference`, `paired_mean_difference`: hiệu ECE và hiệu (độ chính xác − độ tự
     tin) giữa hai chế độ, kèm khoảng tin cậy ghép cặp.

Chỉ dùng NumPy và thư viện chuẩn.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Sequence

import numpy as np


def _pair(a, b, name_a: str, name_b: str) -> None:
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError(f"{name_a} và {name_b} phải là hai dãy một chiều cùng độ dài")
    if a.size == 0:
        raise ValueError("Không có câu nào")


def flip_breakdown(pred_ref: Sequence[int], correct_ref: Sequence, pred_new: Sequence[int],
                   correct_new: Sequence) -> dict:
    """Phân loại các câu mà chế độ mới chọn phương án khác chế độ gốc.

    Một câu đổi dự đoán thuộc đúng một trong ba loại:
      right_to_wrong   gốc đúng, mới sai   (là n10 của kiểm định McNemar gốc – mới)
      wrong_to_right   gốc sai, mới đúng   (là n01)
      wrong_to_wrong   cả hai sai, nhưng chọn hai phương án sai khác nhau
    Hiệu số câu đúng (mới − gốc) = wrong_to_right − right_to_wrong: hai loại đầu triệt tiêu nhau,
    loại thứ ba không hiện trong độ chính xác. Vì vậy tỉ lệ đổi dự đoán luôn lớn hơn hoặc bằng trị
    tuyệt đối của hiệu độ chính xác, và thường lớn hơn nhiều.

    Báo lỗi nếu đầu vào mâu thuẫn: cùng phương án mà một bên đúng một bên sai, hoặc khác phương án
    mà cả hai cùng đúng (mỗi câu chỉ có một đáp án đúng).
    """
    pr, pn = np.asarray(pred_ref), np.asarray(pred_new)
    cr, cn = np.asarray(correct_ref).astype(bool), np.asarray(correct_new).astype(bool)
    _pair(pr, pn, "pred_ref", "pred_new")
    _pair(pr, cr, "pred_ref", "correct_ref")
    _pair(pn, cn, "pred_new", "correct_new")
    flipped = pr != pn
    if (~flipped & (cr != cn)).any():
        raise ValueError("Có câu cùng phương án được chọn nhưng một bên đúng, một bên sai")
    if (flipped & cr & cn).any():
        raise ValueError("Có câu hai bên chọn hai phương án khác nhau mà cùng được tính là đúng")
    n = int(pr.size)
    rw, wr, ww = int((flipped & cr & ~cn).sum()), int((flipped & ~cr & cn).sum()), int((flipped & ~cr & ~cn).sum())
    n_flip = int(flipped.sum())
    return {"n": n, "n_flip": n_flip, "flip_rate": n_flip / n, "right_to_wrong": rw, "wrong_to_right": wr,
            "wrong_to_wrong": ww, "net_correct_change": wr - rw}


def flip_rate_by_confidence(conf_ref: Sequence[float], flipped: Sequence, edges: Sequence[float]) -> list:
    """Tỉ lệ câu đổi dự đoán theo khoảng độ tự tin của chế độ GỐC.

    `edges` là các mốc tăng dần; khoảng thứ m là (edges[m], edges[m+1]], riêng khoảng đầu gồm cả
    mốc trái (cùng quy ước đóng bên phải như ECE). Mọi độ tự tin phải nằm trong [edges[0], edges[-1]].

    Ý nghĩa: lượng tử hóa cộng một nhiễu nhỏ vào logit. Nhiễu đó chỉ đổi được phương án đứng đầu khi
    hai phương án dẫn đầu sát nhau, tức khi độ tự tin thấp. Nếu câu đổi dự đoán dồn vào các khoảng
    tự tin thấp thì lượng tử hóa không phá kiến thức của mô hình, nó chỉ lật các câu vốn gần hòa.

    Trả về danh sách dict: low, high, n, n_flip, rate (None nếu khoảng không có câu nào).
    """
    conf = np.asarray(conf_ref, dtype=np.float64)
    f = np.asarray(flipped).astype(bool)
    _pair(conf, f, "conf_ref", "flipped")
    e = np.asarray(list(edges), dtype=np.float64)
    if e.size < 2 or (np.diff(e) <= 0).any():
        raise ValueError("edges phải có ít nhất hai mốc và tăng dần")
    if (conf < e[0]).any() or (conf > e[-1]).any():
        raise ValueError("Có độ tự tin nằm ngoài [edges[0], edges[-1]]")
    idx = np.searchsorted(e[1:-1], conf, side="left")
    out = []
    for m in range(e.size - 1):
        mask = idx == m
        count, k = int(mask.sum()), int(f[mask].sum())
        out.append({"low": float(e[m]), "high": float(e[m + 1]), "n": count, "n_flip": k,
                    "rate": k / count if count else None})
    return out


def paired_mean_difference(x_ref: Sequence[float], x_new: Sequence[float], confidence: float = 0.95) -> dict:
    """Hiệu trung bình (mới − gốc) của một đại lượng đo trên CÙNG các câu, kèm khoảng tin cậy.

    Với d_i = x_new,i − x_ref,i:  hiệu = trung bình của d,  SE = s_d / √n,  khoảng = hiệu ± z·SE.
    Ghép cặp nên phương sai tính trên d_i, không phải tổng phương sai của hai dãy; hai dãy càng
    tương quan thì khoảng càng hẹp (cùng lý do như McNemar so với kiểm định hai tỉ lệ độc lập).

    Dùng cho "độ chính xác − độ tự tin": đặt x_i = đúng_i − tự_tin_i thì trung bình của x chính là
    acc − độ tự tin trung bình, dương nghĩa là mô hình thiếu tự tin.
    """
    a, b = np.asarray(x_ref, dtype=np.float64), np.asarray(x_new, dtype=np.float64)
    _pair(a, b, "x_ref", "x_new")
    if a.size < 2:
        raise ValueError("Cần ít nhất hai câu")
    if not 0 < confidence < 1:
        raise ValueError("confidence phải nằm trong (0, 1)")
    d = b - a
    diff = float(d.mean())
    se = float(d.std(ddof=1) / math.sqrt(d.size))
    z = NormalDist().inv_cdf(0.5 + confidence / 2)
    return {"n": int(d.size), "mean_ref": float(a.mean()), "mean_new": float(b.mean()), "diff": diff,
            "se": se, "ci_low": diff - z * se, "ci_high": diff + z * se, "confidence": confidence}


def ece_value(confidence, correct, n_bins: int = 10) -> float:
    """ECE với n_bins khoảng đều đóng bên phải; cùng định nghĩa với `expected_calibration_error`
    ở src/eval/analysis.py (test kiểm hai hàm cho cùng một số), viết gọn để gọi hàng nghìn lần.

    Dùng đẳng thức  Σ_m (|B_m|/n)·|acc(B_m) − conf(B_m)| = (1/n)·Σ_m |Σ_{i∈B_m} (đúng_i − tự_tin_i)|.
    """
    conf = np.asarray(confidence, dtype=np.float64)
    c = np.asarray(correct, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.searchsorted(edges[1:-1], conf, side="left")
    return float(np.abs(np.bincount(idx, weights=c - conf, minlength=n_bins)).sum() / conf.size)


def bootstrap_ece_difference(conf_ref: Sequence[float], correct_ref: Sequence, conf_new: Sequence[float],
                             correct_new: Sequence, n_boot: int = 2000, n_bins: int = 10,
                             confidence: float = 0.95, seed: int = 12) -> dict:
    """Hiệu ECE (mới − gốc) kèm khoảng tin cậy bootstrap ghép cặp.

    ECE không phải trung bình của một đại lượng theo câu (có trị tuyệt đối theo từng khoảng), nên
    không có công thức sai số chuẩn đơn giản. Bootstrap: lấy lại n câu CÓ HOÀN LẠI, dùng CÙNG bộ
    chỉ số cho cả hai chế độ (ghép cặp), tính hiệu ECE; lặp n_boot lần; khoảng tin cậy là hai phân
    vị (1 − confidence)/2 và 1 − (1 − confidence)/2 của các hiệu đó.

    Lưu ý khi đọc: ECE trên mẫu hữu hạn bị chệch dương, và trên mẫu bootstrap chệch thêm một chút.
    Phần chệch này phần lớn triệt tiêu trong HIỆU vì hai chế độ dùng chung chỉ số; `boot_mean` được
    trả về để so với `diff` và thấy phần còn lại.

    Trả về ece_ref, ece_new, diff, ci_low, ci_high, boot_mean, boot_std, excludes_zero và tham số.
    """
    cr, cn = np.asarray(conf_ref, dtype=np.float64), np.asarray(conf_new, dtype=np.float64)
    kr, kn = np.asarray(correct_ref).astype(np.float64), np.asarray(correct_new).astype(np.float64)
    _pair(cr, cn, "conf_ref", "conf_new")
    _pair(cr, kr, "conf_ref", "correct_ref")
    _pair(cn, kn, "conf_new", "correct_new")
    if n_boot < 1:
        raise ValueError("Cần n_boot >= 1")
    if not 0 < confidence < 1:
        raise ValueError("confidence phải nằm trong (0, 1)")
    for c in (cr, cn):
        if (c < 0).any() or (c > 1).any():
            raise ValueError("Độ tự tin phải nằm trong [0, 1]")
    n = cr.size
    e_ref, e_new = ece_value(cr, kr, n_bins), ece_value(cn, kn, n_bins)
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        ix = rng.integers(0, n, n)
        diffs[b] = ece_value(cn[ix], kn[ix], n_bins) - ece_value(cr[ix], kr[ix], n_bins)
    tail = (1 - confidence) / 2
    low, high = (float(v) for v in np.quantile(diffs, [tail, 1 - tail]))
    return {"n": int(n), "ece_ref": e_ref, "ece_new": e_new, "diff": e_new - e_ref, "ci_low": low, "ci_high": high,
            "boot_mean": float(diffs.mean()), "boot_std": float(diffs.std(ddof=1)) if n_boot > 1 else None,
            "excludes_zero": bool(low > 0 or high < 0), "n_boot": n_boot, "n_bins": n_bins,
            "confidence": confidence, "seed": seed}
