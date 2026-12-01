"""D4 – Logit của một mô hình có phụ thuộc cách chia dãy token thành các lượt gọi hay không.

Tệp này KHÔNG phụ thuộc torch: chỉ lập kế hoạch chia lượt gọi và so hai bộ logit (mảng numpy).

Bối cảnh. Giải mã thường đưa cho mô hình đích MỖI LƯỢT MỘT token; lượt chấm của speculative
decoding đưa NHIỀU token một lượt. Về mặt toán học hai cách cho cùng logit ở mọi vị trí (mô hình
nhân quả, có cache), nên ở nhiệt độ 0 hai cách giải mã phải ra cùng dãy token. Trên máy thật điều
đó chỉ đúng nếu phép tính của mô hình không phụ thuộc việc những token nào đi chung một lượt gọi.
Notebook 09 thấy đích INT8 không thỏa (dãy token lệch ở cả 6 câu); notebook 10 đo trực tiếp:
cùng một dãy token, đưa vào theo hai cách chia, logit lệch nhau bao nhiêu.

Quy ước chỉ số. Dãy đầy đủ gồm n_prompt token của prompt rồi n_new token đã sinh. Đọc token ở vị
trí i cho logit dự đoán token ở vị trí i + 1. Vì vậy logit dự đoán token sinh thứ j (j = 0 …
n_new − 1) nằm ở hàng của token có vị trí n_prompt − 1 + j, và token sinh cuối cùng không cần đọc.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def call_plan(n_prompt: int, n_new: int, chunk: int) -> list:
    """Chia các token cần đọc (vị trí 0 … n_prompt + n_new − 2) thành các lượt gọi liên tiếp.

    Trả về danh sách (start, stop), stop không tính; mô hình có cache nên mỗi lượt chỉ đọc phần mới.

    chunk = 1   như GIẢI MÃ THƯỜNG trong `speculative_generate` (gamma = 0): lượt đầu đọc cả prompt,
                sau đó mỗi lượt một token.
    chunk >= 2  như LƯỢT CHẤM của speculative decoding với gamma = chunk − 1 khi mọi token nháp đều
                được nhận: lượt đầu đọc prompt trừ token cuối (bước đọc trước), sau đó mỗi lượt
                `chunk` token, bắt đầu từ token cuối của prompt. Lượt cuối có thể ngắn hơn.
    """
    if n_prompt < 1 or n_new < 1:
        raise ValueError("Cần n_prompt >= 1 và n_new >= 1")
    if chunk < 1:
        raise ValueError("chunk phải >= 1")
    last = n_prompt + n_new - 1                    # vị trí kế sau token cuối cùng cần đọc
    if chunk == 1:
        return [(0, n_prompt)] + [(i, i + 1) for i in range(n_prompt, last)]
    plan = [(0, n_prompt - 1)] if n_prompt > 1 else []
    start = n_prompt - 1
    while start < last:
        stop = min(start + chunk, last)
        plan.append((start, stop))
        start = stop
    return plan


def prediction_rows(plan: Sequence, n_prompt: int, n_new: int) -> list:
    """Với mỗi token sinh thứ j: (số thứ tự lượt gọi, hàng trong lượt gọi đó) chứa logit dự đoán nó."""
    rows = []
    for j in range(n_new):
        pos = n_prompt - 1 + j
        for c, (start, stop) in enumerate(plan):
            if start <= pos < stop:
                rows.append((c, pos - start))
                break
        else:
            raise ValueError(f"Kế hoạch không đọc token ở vị trí {pos}")
    return rows


def common_prefix(a: Sequence, b: Sequence) -> int:
    """Số phần tử đầu giống nhau của hai dãy."""
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    e = np.exp(x - x.max())
    return e / e.sum()


def compare_logits(la, lb, forced: Optional[Sequence[int]] = None) -> dict:
    """So hai bộ logit [n, V] của CÙNG n vị trí, tính theo hai cách chia lượt gọi A và B.

    Mọi đại lượng không đổi khi cộng một hằng số vào cả một hàng logit (softmax cũng không đổi).
    Trả về dict các danh sách dài n:
      top1_a, top2_a   hai token có logit lớn nhất theo cách A
      top1_b           token có logit lớn nhất theo cách B
      margin_a         logit_A[top1_a] − logit_A[top2_a]  (>= 0): token được chọn hơn token kế bao nhiêu
      margin_b         logit_B[top1_a] − logit_B[top2_a]: cùng cặp token đó, tính theo cách B.
                       Âm nghĩa là riêng trong cặp này thứ tự đã đảo.
      flip             top1_b != top1_a: ở nhiệt độ 0, hai cách chia chọn hai token khác nhau
      tv               khoảng cách biến phân toàn phần giữa hai phân phối softmax, thuộc [0, 1].
                       Hai phân phối trùng nhau thì bằng 0.
      forced_is_top1_a (chỉ khi có forced) token thật sự đứng kế trong dãy có đúng là top1_a không
    """
    la = np.asarray(la)
    lb = np.asarray(lb)
    if la.ndim != 2 or la.shape != lb.shape:
        raise ValueError("Hai bộ logit phải cùng hình dạng [n, V]")
    if la.shape[1] < 2:
        raise ValueError("Từ vựng phải có ít nhất 2 token")
    if forced is not None and len(forced) != la.shape[0]:
        raise ValueError("forced phải dài bằng số vị trí")
    out = {k: [] for k in ("top1_a", "top2_a", "top1_b", "margin_a", "margin_b", "flip", "tv")}
    for ra, rb in zip(la, lb):
        t1 = int(np.argmax(ra))
        rest = ra.astype(np.float64)
        rest[t1] = -np.inf
        t2 = int(np.argmax(rest))
        b1 = int(np.argmax(rb))
        out["top1_a"].append(t1)
        out["top2_a"].append(t2)
        out["top1_b"].append(b1)
        out["margin_a"].append(float(ra[t1]) - float(ra[t2]))
        out["margin_b"].append(float(rb[t1]) - float(rb[t2]))
        out["flip"].append(bool(b1 != t1))
        out["tv"].append(float(0.5 * np.abs(_softmax(ra) - _softmax(rb)).sum()))
    if forced is not None:
        out["forced_is_top1_a"] = [bool(int(f) == t) for f, t in zip(forced, out["top1_a"])]
    return out


def _quantile(values, q: float):
    return float(np.quantile(np.asarray(values, dtype=np.float64), q)) if len(values) else None


def summarize_comparison(parts: Sequence[dict]) -> dict:
    """Gộp kết quả `compare_logits` của nhiều câu (mỗi câu một dict) thành một dòng số liệu.

      n, flips, flip_rate     số vị trí; số vị trí hai cách chia chọn token khác nhau; tỉ lệ
      first_flip              với từng câu: vị trí đầu tiên bị đổi token (None nếu không có)
      tv_median, tv_p90, tv_max
      shift_median, shift_p90, shift_max   của |margin_b − margin_a|: cách chia làm khoảng cách
                              giữa hai token dẫn đầu xê dịch bao nhiêu (đơn vị logit)
      margin_median, margin_p10            của margin_a: khoảng cách vốn có giữa hai token dẫn đầu
      flip_margin_max         margin_a lớn nhất trong các vị trí bị đổi token (None nếu không có).
                              Token chỉ đổi được ở nơi margin_a nhỏ hơn mức xê dịch do cách chia.
    """
    if not parts:
        raise ValueError("Không có câu nào")
    tv, shift, margin, flip_margin, first = [], [], [], [], []
    for p in parts:
        n = len(p["flip"])
        if not (len(p["tv"]) == len(p["margin_a"]) == len(p["margin_b"]) == n):
            raise ValueError("Các danh sách của một câu phải cùng độ dài")
        tv.extend(p["tv"])
        margin.extend(p["margin_a"])
        shift.extend(abs(b - a) for a, b in zip(p["margin_a"], p["margin_b"]))
        flip_margin.extend(a for a, f in zip(p["margin_a"], p["flip"]) if f)
        first.append(next((i for i, f in enumerate(p["flip"]) if f), None))
    n = len(tv)
    if n == 0:
        raise ValueError("Không có vị trí nào")
    return {
        "n": n, "flips": len(flip_margin), "flip_rate": len(flip_margin) / n, "first_flip": first,
        "tv_median": _quantile(tv, 0.5), "tv_p90": _quantile(tv, 0.9), "tv_max": float(max(tv)),
        "shift_median": _quantile(shift, 0.5), "shift_p90": _quantile(shift, 0.9), "shift_max": float(max(shift)),
        "margin_median": _quantile(margin, 0.5), "margin_p10": _quantile(margin, 0.1),
        "flip_margin_max": float(max(flip_margin)) if flip_margin else None,
    }
