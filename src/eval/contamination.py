"""D2(a) – Phát hiện GHI NHỚ bằng hoán vị thứ tự phương án.

Ý tưởng. Nếu mô hình đã gặp một câu hỏi trong dữ liệu huấn luyện và nhớ nó theo HÌNH THỨC (nhớ
"câu này chọn C", hoặc nhớ nguyên khối văn bản với bốn phương án theo đúng thứ tự in trong đề), thì nó
phải làm tốt hơn khi phương án đứng đúng THỨ TỰ GỐC so với khi cùng nội dung đó bị đổi chỗ. Mô hình
trả lời bằng hiểu nội dung thì không phân biệt hai trường hợp. Lượt chấm chính đã chấm mỗi câu ở 4
phép dịch vòng (độ dịch s = 0 là thứ tự gốc), nên phép so sánh này làm được mà không cần chấm thêm.

Khó khăn: thiên lệch vị trí. Mô hình ưa một số vị trí (ví dụ hay chọn C). Đáp án gốc của bộ đề không
chia đều tuyệt đối cho A, B, C, D, nên ở thứ tự gốc đáp án đúng rơi vào vị trí "được ưa" với tần suất
khác ở thứ tự đã xoay. Hiệu thô "độ chính xác ở thứ tự gốc − ở thứ tự xoay" vì vậy lẫn cả thiên lệch
vị trí, khác 0 ngay cả khi không có ghi nhớ.

Cách khử. Chia câu hỏi thành 4 TẦNG theo chữ cái của đáp án gốc a ∈ {A, B, C, D}. Với thiết kế dịch
vòng, ở độ dịch s đáp án đúng của tầng a đứng ở vị trí (a − s) mod 4: bảng 4 tầng × 4 độ dịch là một
HÌNH VUÔNG LATIN theo vị trí của đáp án đúng. Lấy trung bình với TRỌNG SỐ BẰNG NHAU qua 4 tầng thì ở
mọi độ dịch, đáp án đúng đứng ở mỗi vị trí đúng 1/4 số lần. Vậy đại lượng

    D = (1/4) Σ_a  trung bình_{câu thuộc tầng a} [ x(s = 0) − (1/3) Σ_{s ≠ 0} x(s) ]

(x là đúng/sai, hoặc xác suất đặt lên đáp án đúng) có kỳ vọng 0 khi không có ghi nhớ, với giả thiết:
chữ cái của đáp án gốc độc lập với cách mô hình phản ứng theo vị trí trên câu đó. Không cần giả thiết
thiên lệch vị trí có dạng cộng tính.

Ba thứ đi kèm để đọc D cho đúng:
  - ĐỐI CHỨNG GIẢ DƯỢC: cùng phép so sánh nhưng lấy độ dịch s = 1, 2, 3 làm "thứ tự đặc biệt". Không
    lý do gì mô hình nhớ một thứ tự đã xoay, nên các giá trị này cho biết D dao động cỡ nào khi chắc
    chắn không có ghi nhớ.
  - BÁM CHỮ CÁI GỐC: ở các lượt đã xoay, mô hình có hay chọn vị trí mang chữ cái của đáp án gốc (nay
    chứa một phương án sai) hơn mức bình thường của chính phương án sai đó hay không.
  - HIỆU NHỎ NHẤT PHÁT HIỆN ĐƯỢC: để một kết quả "không thấy gì" có nghĩa.

Phép thử này KHÔNG phát hiện được việc nhớ NỘI DUNG (biết đáp án đúng là phương án nào dù đặt ở đâu);
việc đó cần biến thể diễn đạt lại (D2b) và tập câu công bố sau mốc dữ liệu (D2c).

Chỉ dùng NumPy và thư viện chuẩn; kiểm thử ở tests/test_contamination.py.
"""

from __future__ import annotations

import math
from collections import defaultdict
from statistics import NormalDist
from typing import Optional, Sequence

import numpy as np

from src.eval.mcq import LETTERS, make_permutations, p_original
from src.eval.paired import compare_models

N_OPT = len(LETTERS)
CYCLIC = [tuple(p) for p in make_permutations("cyclic")]     # CYCLIC[s][i] = (i + s) mod 4


# --------------------------------------------------------------------------------------
# 1. Bảng theo câu × độ dịch
# --------------------------------------------------------------------------------------

def permutation_table(questions: Sequence, records: Sequence[dict], min_mass: float = 0.0) -> dict:
    """Xếp các lượt chấm của MỘT mô hình thành bảng theo câu (đúng thứ tự `questions`) và độ dịch s.

    Mọi câu phải có đủ 4 lượt dịch vòng; câu chỉ chấm ở thứ tự gốc (shuffle_ok = False) phải được bỏ
    ra trước khi gọi. Trả về dict các mảng, n = số câu:
      ids      id câu hỏi
      labels   (n,)      chỉ số đáp án đúng theo thứ tự gốc, cũng là TẦNG của câu
      probs    (n, 4, 4) probs[i, s, o] = xác suất mô hình đặt lên PHƯƠNG ÁN GỐC o ở độ dịch s
      pred     (n, 4)    phương án gốc được chọn ở độ dịch s
      correct  (n, 4)    đúng/sai ở độ dịch s
      p_gold   (n, 4)    xác suất đặt lên đáp án đúng ở độ dịch s
      mass     (n, 4)    khối xác suất trên bốn chữ cái
      usable   (n,)      cả 4 lượt đều có mass >= min_mass
    Câu có lượt khối xác suất thấp bị loại CẢ CÂU (usable = False) chứ không loại riêng lượt đó: bỏ một
    lượt làm hỏng tính cân bằng của thiết kế dịch vòng mà phép khử thiên lệch vị trí dựa vào.
    """
    by_q = defaultdict(dict)
    for r in records:
        perm = tuple(r["perm"])
        if perm not in CYCLIC:
            raise ValueError(f"Câu {r['id']}: hoán vị {perm} không phải phép dịch vòng")
        by_q[r["id"]][CYCLIC.index(perm)] = r
    n = len(questions)
    probs = np.zeros((n, N_OPT, N_OPT))
    pred = np.zeros((n, N_OPT), dtype=np.int64)
    correct = np.zeros((n, N_OPT), dtype=bool)
    mass = np.zeros((n, N_OPT))
    labels = np.array([q.answer for q in questions], dtype=np.int64)
    for i, q in enumerate(questions):
        rs = by_q.get(q.id, {})
        if len(rs) != N_OPT:
            raise ValueError(f"Câu {q.id}: cần đủ {N_OPT} lượt dịch vòng, chỉ có {len(rs)}")
        for s in range(N_OPT):
            r = rs[s]
            if r["gold_orig"] != q.answer:
                raise ValueError(f"Câu {q.id}: đáp án trong bản ghi khác đáp án trong bộ câu hỏi")
            probs[i, s] = p_original(r)
            pred[i, s] = r["pred_orig"]
            correct[i, s] = r["correct"]
            mass[i, s] = r["mass"]
    return {"ids": [q.id for q in questions], "labels": labels, "probs": probs, "pred": pred,
            "correct": correct, "p_gold": probs[np.arange(n), :, labels], "mass": mass,
            "usable": (mass >= min_mass).all(axis=1)}


def subset_table(table: dict, mask) -> dict:
    """Bảng chỉ gồm các câu được chọn bởi `mask` (mảng đúng/sai dài n)."""
    mask = np.asarray(mask, dtype=bool)
    out = {k: v[mask] for k, v in table.items() if k != "ids"}
    out["ids"] = [x for x, keep in zip(table["ids"], mask) if keep]
    return out


# --------------------------------------------------------------------------------------
# 2. Trung bình theo tầng và phép so sánh "một độ dịch với ba độ dịch còn lại"
# --------------------------------------------------------------------------------------

def _two_sided_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2))


def stratified_mean(values, strata, n_strata: int = N_OPT, confidence: float = 0.95) -> dict:
    """Trung bình của `values` với TRỌNG SỐ BẰNG NHAU cho từng tầng, kèm suy diễn chuẩn.

        ước lượng = (1/K) Σ_a m_a,        SE² = (1/K²) Σ_a s_a² / n_a,

    m_a, s_a², n_a là trung bình, phương sai mẫu (ddof = 1) và số câu của tầng a. Các tầng là những
    nhóm câu hỏi rời nhau nên phương sai cộng lại. z = ước lượng / SE; p hai phía theo phân phối chuẩn
    (mỗi tầng có hàng trăm câu trở lên nên xấp xỉ chuẩn dùng được). Khi SE = 0: p = 1 nếu ước lượng
    bằng 0, ngược lại p = 0.
    Tầng nào có dưới 2 câu thì không ước lượng được phương sai: báo lỗi ValueError.
    Với n_strata = 1 (mọi phần tử của `strata` bằng 0) đây là trung bình thường và SE thường.
    """
    v = np.asarray(values, dtype=np.float64)
    g = np.asarray(strata)
    if v.ndim != 1 or v.shape != g.shape:
        raise ValueError("values và strata phải là hai dãy một chiều cùng độ dài")
    if not 0 < confidence < 1:
        raise ValueError("confidence phải nằm trong (0, 1)")
    means, variances, counts = [], [], []
    for a in range(n_strata):
        x = v[g == a]
        if x.size < 2:
            raise ValueError(f"Tầng {a} chỉ có {x.size} câu: cần ít nhất 2")
        means.append(float(x.mean()))
        variances.append(float(x.var(ddof=1)))
        counts.append(int(x.size))
    if sum(counts) != v.size:
        raise ValueError("Có phần tử nằm ngoài các tầng 0..n_strata−1")
    est = float(np.mean(means))
    se = math.sqrt(sum(s2 / m for s2, m in zip(variances, counts))) / n_strata
    if se > 0:
        z = est / se
        p = _two_sided_p(z)
    else:
        z, p = 0.0, (1.0 if est == 0 else 0.0)
    q = NormalDist().inv_cdf(0.5 + confidence / 2)
    return {"estimate": est, "se": se, "ci_low": est - q * se, "ci_high": est + q * se, "z": z, "p": p,
            "n": int(v.size), "strata_n": counts, "strata_mean": means}


def shift_contrast(x, shift: int = 0) -> np.ndarray:
    """Với x dạng (n, 4) theo độ dịch: x[:, shift] − trung bình của ba độ dịch còn lại, từng câu."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[1] != N_OPT:
        raise ValueError("x phải có dạng (n, 4)")
    others = [s for s in range(N_OPT) if s != shift]
    return x[:, shift] - x[:, others].mean(axis=1)


def shift_advantage(x, labels, shift: int = 0, confidence: float = 0.95) -> dict:
    """Lợi thế của MỘT độ dịch so với ba độ dịch còn lại, trên đại lượng x (đúng/sai hoặc p_gold).

    shift = 0 là LỢI THẾ CỦA THỨ TỰ GỐC, tín hiệu ghi nhớ chính. shift = 1, 2, 3 là đối chứng giả dược.
      adjusted   trung bình theo tầng đáp án gốc, trọng số bằng nhau: đã khử thiên lệch vị trí
      raw        trung bình thường: còn lẫn thiên lệch vị trí, chỉ để thấy mức lẫn
    """
    d = shift_contrast(x, shift)
    labels = np.asarray(labels)
    return {"shift": shift,
            "adjusted": stratified_mean(d, labels, N_OPT, confidence),
            "raw": stratified_mean(d, np.zeros(len(d), dtype=np.int64), 1, confidence)}


def level_by_shift(x, labels) -> dict:
    """Mức trung bình của x theo từng độ dịch: thô, và theo tầng (mỗi tầng đáp án gốc trọng số 1/4).
    Kèm bảng `cells[a][s]` = trung bình của tầng a ở độ dịch s (hình vuông Latin theo vị trí đáp án)."""
    x = np.asarray(x, dtype=np.float64)
    labels = np.asarray(labels)
    cells = np.array([[x[labels == a, s].mean() for s in range(N_OPT)] for a in range(N_OPT)])
    return {"raw": x.mean(axis=0).tolist(), "adjusted": cells.mean(axis=0).tolist(), "cells": cells.tolist()}


def mean_by_gold_position(x, labels) -> list:
    """Trung bình của x khi đáp án đúng ĐỨNG Ở vị trí A, B, C, D (gộp mọi độ dịch). Thiết kế dịch vòng
    cho mỗi câu đứng ở mỗi vị trí đúng một lần, nên bốn số này so được với nhau: chênh lệch giữa chúng
    là thiên lệch vị trí."""
    x = np.asarray(x, dtype=np.float64)
    labels = np.asarray(labels)
    gold_pos = (labels[:, None] - np.arange(N_OPT)[None, :]) % N_OPT
    return [float(x[gold_pos == g].mean()) for g in range(N_OPT)]


def identity_vs_shifts_mcnemar(correct, alpha: float = 0.05) -> list:
    """Cách làm NGÂY THƠ để đối chiếu: McNemar chính xác giữa thứ tự gốc và từng độ dịch s = 1, 2, 3,
    hiệu chỉnh Bonferroni cho 3 phép so. Chưa khử thiên lệch vị trí, nên một giá trị p nhỏ ở đây chưa
    phải là bằng chứng ghi nhớ."""
    correct = np.asarray(correct).astype(bool)
    out = []
    for s in range(1, N_OPT):
        res = compare_models(correct[:, 0], correct[:, s], confidence=1 - alpha / (N_OPT - 1))
        p_adj = min(1.0, (N_OPT - 1) * res["p_exact"])
        out.append({"shift": s, **res, "p_bonferroni": p_adj, "significant": p_adj < alpha})
    return out


def minimum_detectable_effect(se: float, alpha: float = 0.05, power: float = 0.8) -> float:
    """Hiệu thật nhỏ nhất mà kiểm định z hai phía mức alpha phát hiện được với xác suất `power`:
    (z_{1−alpha/2} + z_{power}) · SE. Hiệu thật nhỏ hơn mức này thì nhiều khả năng bị bỏ sót."""
    nd = NormalDist()
    return (nd.inv_cdf(1 - alpha / 2) + nd.inv_cdf(power)) * se


# --------------------------------------------------------------------------------------
# 3. Bám chữ cái gốc ở các lượt đã xoay
# --------------------------------------------------------------------------------------

def relative_choice(choice, labels) -> np.ndarray:
    """Đổi trục phương án từ chỉ số gốc o sang ĐỘ LỆCH so với đáp án đúng k = (o − a) mod 4:
    kết quả[i, s, k] = choice[i, s, (a_i + k) mod 4]. k = 0 là đáp án đúng.

    `choice` dạng (n, 4, 4) theo (câu, độ dịch, phương án gốc): one-hot của phương án được chọn, hoặc
    xác suất."""
    c = np.asarray(choice, dtype=np.float64)
    labels = np.asarray(labels)
    if c.ndim != 3 or c.shape[1:] != (N_OPT, N_OPT) or labels.shape != (c.shape[0],):
        raise ValueError("choice phải có dạng (n, 4, 4) và labels dạng (n,)")
    idx = (labels[:, None] + np.arange(N_OPT)[None, :]) % N_OPT          # (n, 4): k -> o
    return np.take_along_axis(c, idx[:, None, :].repeat(N_OPT, axis=1), axis=2)


def letter_anchoring_contrast(rel) -> np.ndarray:
    """Mức "bám chữ cái gốc" của từng câu, chỉ dùng ba lượt ĐÃ XOAY (s = 1, 2, 3).

    `rel` là kết quả của `relative_choice`: rel[i, t, k] = mức chọn phương án lệch k so với đáp án
    đúng, ở độ dịch t. Xét câu có đáp án gốc a. Ở độ dịch s ≠ 0, vị trí mang chữ cái a chứa phương án
    SAI (a + s) mod 4, tức phương án lệch k = s. Với mỗi s:

        x_s = rel[i, s, s]                         mức chọn phương án đó lúc nó đứng ở chỗ của chữ cái gốc
        y_s = trung bình rel[i, t, s], t ∉ {0, s}   mức chọn CHÍNH phương án đó ở hai lượt xoay còn lại

    Trả về trung bình qua s của (x_s − y_s). So một phương án sai với chính nó nên độ "hấp dẫn" riêng
    của phương án triệt tiêu. Lượt thứ tự gốc bị để ra ngoài, nên đại lượng này không dùng chung số
    liệu với lợi thế của thứ tự gốc ở lượt s = 0. Vị trí hiển thị thì khác nhau giữa x và y: phải lấy
    trung bình theo tầng đáp án gốc (xem `letter_anchoring`) để khử thiên lệch vị trí.
    """
    c = np.asarray(rel, dtype=np.float64)
    if c.ndim != 3 or c.shape[1:] != (N_OPT, N_OPT):
        raise ValueError("rel phải có dạng (n, 4, 4)")
    total = np.zeros(c.shape[0])
    shifts = range(1, N_OPT)
    for s in shifts:
        others = [t for t in shifts if t != s]
        total += c[:, s, s] - c[:, others, s].mean(axis=1)
    return total / (N_OPT - 1)


def letter_anchoring(table: dict, use_probs: bool = False, confidence: float = 0.95) -> dict:
    """Mức bám chữ cái gốc, trung bình theo tầng đáp án gốc (đã khử thiên lệch vị trí).

    Dương rõ rệt nghĩa là khi phương án bị đổi chỗ, mô hình vẫn bị kéo về VỊ TRÍ của đáp án gốc: dấu
    hiệu nhớ chữ cái đáp án. Thêm hai tỉ lệ mô tả trên các lượt đã xoay:
      rate_original_letter   tỉ lệ lượt mô hình chọn vị trí mang chữ cái đáp án gốc
      rate_other_wrong       tỉ lệ lượt chọn một trong hai vị trí sai còn lại, chia 2 (mức mỗi vị trí)
    Hai tỉ lệ này cũng tính theo tầng. Chúng so hai phương án sai KHÁC nhau nên chỉ để mô tả; kết luận
    dựa vào ước lượng chính, là phép so một phương án sai với chính nó.
    """
    labels = table["labels"]
    if use_probs:
        choice = table["probs"]
    else:
        choice = np.eye(N_OPT)[table["pred"]]                              # one-hot (n, 4, 4)
    rel = relative_choice(choice, labels)
    out = stratified_mean(letter_anchoring_contrast(rel), labels, N_OPT, confidence)
    shifts = range(1, N_OPT)
    # Hai tỉ lệ mô tả cũng lấy trung bình theo tầng, để không lẫn thiên lệch vị trí
    at_letter = np.mean([rel[:, s, s] for s in shifts], axis=0)                    # (n,)
    any_wrong = np.mean([rel[:, s, 1:].sum(axis=1) for s in shifts], axis=0)       # (n,)
    by_stratum = lambda v: float(np.mean([v[labels == a].mean() for a in range(N_OPT)]))
    out.update({"rate_original_letter": by_stratum(at_letter),
                "rate_other_wrong": by_stratum((any_wrong - at_letter) / (N_OPT - 2))})
    return out


# --------------------------------------------------------------------------------------
# 4. Kiểu đúng/sai qua 4 độ dịch
# --------------------------------------------------------------------------------------

def correctness_patterns(correct, pred=None) -> dict:
    """Đếm kiểu đúng/sai của từng câu qua 4 độ dịch.

      by_count         số câu đúng ở 0, 1, 2, 3, 4 độ dịch
      only_correct_at  [s] số câu CHỈ đúng ở độ dịch s. Ghi nhớ theo hình thức sẽ làm phần tử s = 0
                       ("chỉ đúng ở thứ tự gốc") trội hẳn so với ba phần tử kia.
      only_wrong_at    [s] số câu chỉ sai ở độ dịch s
      consistency      (nếu có `pred`) tỉ lệ câu mà mô hình chọn cùng một nội dung ở cả 4 độ dịch
    Đây là bảng mô tả, chưa khử thiên lệch vị trí; kết luận dựa vào `shift_advantage`.
    """
    c = np.asarray(correct).astype(bool)
    k = c.sum(axis=1)
    out = {"n": int(c.shape[0]),
           "by_count": [int((k == j).sum()) for j in range(N_OPT + 1)],
           "only_correct_at": [int(((k == 1) & c[:, s]).sum()) for s in range(N_OPT)],
           "only_wrong_at": [int(((k == N_OPT - 1) & ~c[:, s]).sum()) for s in range(N_OPT)]}
    if pred is not None:
        p = np.asarray(pred)
        out["consistency"] = float((p == p[:, :1]).all(axis=1).mean())
    return out


# --------------------------------------------------------------------------------------
# 5. Theo nhóm (năm, môn, ...) và xu hướng theo năm
# --------------------------------------------------------------------------------------

def advantage_by_group(x, labels, groups, shift: int = 0, alpha: float = 0.05) -> dict:
    """Lợi thế của một độ dịch (đã khử thiên lệch vị trí) trong từng nhóm câu: {nhóm: kết quả}.

    Có m nhóm thì có m kiểm định: thêm p_bonferroni = min(1, m·p), và khoảng tin cậy lấy ở mức
    1 − alpha/m để cả m khoảng cùng đúng với xác suất ít nhất 1 − alpha. Nhóm có tầng dưới 2 câu
    không ước lượng được: giá trị là None (không tính vào m).
    """
    d = shift_contrast(x, shift)
    labels = np.asarray(labels)
    g = np.asarray(groups)
    keys = sorted(set(g.tolist()))

    def usable(key):
        return all(int(((g == key) & (labels == a)).sum()) >= 2 for a in range(N_OPT))

    m = sum(usable(key) for key in keys)
    out = {}
    for key in keys:
        if not usable(key):
            out[key] = None
            continue
        mask = g == key
        res = stratified_mean(d[mask], labels[mask], N_OPT, confidence=1 - alpha / m)
        res.update({"n_comparisons": m, "p_bonferroni": min(1.0, m * res["p"])})
        res["significant"] = res["p_bonferroni"] < alpha
        out[key] = res
    return out


def weighted_trend(x: Sequence[float], estimates: Sequence[float], ses: Sequence[float]) -> dict:
    """Đường thẳng bình phương tối thiểu CÓ TRỌNG SỐ w = 1/SE² của ước lượng theo x (ví dụ theo năm).

        hệ số góc = Σ w (x − x̄_w)(y − ȳ_w) / Σ w (x − x̄_w)²,      SE(hệ số góc) = 1 / √(Σ w (x − x̄_w)²)

    Đề càng cũ càng có nhiều thời gian lọt vào dữ liệu huấn luyện; nếu có ghi nhớ thì lợi thế của thứ
    tự gốc nên GIẢM dần theo năm (hệ số góc âm). Chỉ có vài điểm nên phép thử này yếu: đọc kèm bảng.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(estimates, dtype=np.float64)
    se = np.asarray(ses, dtype=np.float64)
    if not (x.shape == y.shape == se.shape) or x.ndim != 1 or x.size < 3:
        raise ValueError("Cần ít nhất 3 điểm, ba dãy cùng độ dài")
    if (se <= 0).any():
        raise ValueError("Mọi SE phải dương")
    w = 1 / se ** 2
    xw = float((w * x).sum() / w.sum())
    yw = float((w * y).sum() / w.sum())
    sxx = float((w * (x - xw) ** 2).sum())
    if sxx == 0:
        raise ValueError("Các giá trị x phải khác nhau")
    slope = float((w * (x - xw) * (y - yw)).sum() / sxx)
    se_slope = 1 / math.sqrt(sxx)
    z = slope / se_slope
    return {"slope": slope, "se": se_slope, "z": z, "p": _two_sided_p(z),
            "intercept_at_mean_x": yw, "mean_x": xw, "n_points": int(x.size)}


# --------------------------------------------------------------------------------------
# 6. Dữ liệu giả lập và đối chứng dương
# --------------------------------------------------------------------------------------

def make_synthetic_table(n: int, rng: np.random.Generator, key_probs: Sequence[float] = (0.25,) * 4,
                         position_bias: Sequence[float] = (0.0,) * 4, skill: float = 1.5,
                         memo_frac: float = 0.0, memo_mode: str = "letter", memo_strength: float = 6.0) -> dict:
    """Bảng giả lập cùng định dạng với `permutation_table`, từ một mô hình đồ chơi.

    Mỗi câu có đáp án gốc rút theo `key_probs`, điểm nội dung u_o ~ N(0, 1) cộng `skill` cho đáp án
    đúng. Ở độ dịch s, vị trí i hiển thị phương án (i + s) mod 4 và nhận logit u + position_bias[i];
    xác suất là softmax. Một phần `memo_frac` câu là câu "đã nhớ":
      "letter"  cộng memo_strength vào VỊ TRÍ mang chữ cái đáp án gốc, ở mọi độ dịch (nhớ "chọn C")
      "layout"  cộng memo_strength vào đáp án đúng, chỉ ở thứ tự gốc (nhớ nguyên khối văn bản)
    Thêm khóa `memorized` (n,) đánh dấu câu đã nhớ.
    """
    if memo_mode not in ("letter", "layout"):
        raise ValueError("memo_mode phải là 'letter' hoặc 'layout'")
    labels = rng.choice(N_OPT, size=n, p=np.asarray(key_probs, dtype=np.float64))
    u = rng.normal(size=(n, N_OPT))
    u[np.arange(n), labels] += skill
    memorized = rng.random(n) < memo_frac
    bias = np.asarray(position_bias, dtype=np.float64)
    probs = np.zeros((n, N_OPT, N_OPT))
    for s in range(N_OPT):
        shown = (np.arange(N_OPT) + s) % N_OPT                 # vị trí i hiển thị phương án shown[i]
        logit = u[:, shown] + bias[None, :]                    # theo vị trí hiển thị
        if memo_mode == "letter":
            logit[memorized, labels[memorized]] += memo_strength
        elif s == 0:
            logit[memorized, labels[memorized]] += memo_strength   # ở s = 0 vị trí a chứa đáp án đúng
        p_pos = np.exp(logit - logit.max(axis=1, keepdims=True))
        p_pos /= p_pos.sum(axis=1, keepdims=True)
        probs[:, s, shown] = p_pos                             # đưa về trục phương án gốc
    pred = probs.argmax(axis=2)
    return {"ids": [f"gia-{i:06d}" for i in range(n)], "labels": labels, "probs": probs, "pred": pred,
            "correct": pred == labels[:, None], "p_gold": probs[np.arange(n), :, labels],
            "mass": np.ones((n, N_OPT)), "usable": np.ones(n, dtype=bool), "memorized": memorized}


def plant_letter_memory(table: dict, mask) -> dict:
    """ĐỐI CHỨNG DƯƠNG: trả về bản sao của bảng, trong đó các câu được `mask` chọn bị ép thành câu
    "nhớ chữ cái": ở mọi độ dịch mô hình đặt toàn bộ xác suất vào VỊ TRÍ của chữ cái đáp án gốc, tức
    vào phương án gốc (a + s) mod 4. Ở thứ tự gốc đó là đáp án đúng, ở ba độ dịch kia là phương án sai.
    Dùng để kiểm rằng phương pháp phát hiện được một lượng ghi nhớ đã biết cài trên chính số liệu thật.
    """
    mask = np.asarray(mask, dtype=bool)
    labels = table["labels"]
    out = {k: (v.copy() if isinstance(v, np.ndarray) else list(v)) for k, v in table.items()}
    idx = np.flatnonzero(mask)
    for s in range(N_OPT):
        chosen = (labels[idx] + s) % N_OPT
        out["probs"][idx, s, :] = 0.0
        out["probs"][idx, s, chosen] = 1.0
        out["pred"][idx, s] = chosen
        out["correct"][idx, s] = s == 0
        out["p_gold"][idx, s] = 1.0 if s == 0 else 0.0
    return out


def table_to_records(table: dict, subject: str = "") -> list:
    """Đổi một bảng thành danh sách bản ghi cùng định dạng với tệp chấm (để kiểm thử khứ hồi)."""
    records = []
    for i, qid in enumerate(table["ids"]):
        a = int(table["labels"][i])
        for s in range(N_OPT):
            perm = CYCLIC[s]
            p_pos = [float(table["probs"][i, s, o]) for o in perm]
            pred_orig = int(table["pred"][i, s])
            records.append({"id": qid, "subject": subject, "shuffle_ok": True, "perm": list(perm),
                            "gold_orig": a, "gold_pos": perm.index(a), "p_pos": p_pos,
                            "mass": float(table["mass"][i, s]), "pred_pos": perm.index(pred_orig),
                            "pred_orig": pred_orig, "correct": bool(table["correct"][i, s])})
    return records
