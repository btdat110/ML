"""D2(c): so độ chính xác trên câu công bố SAU mốc dữ liệu của mô hình với câu công bố TRƯỚC mốc.

Ý tưởng. Câu công bố sau mốc dữ liệu thì mô hình không thể đã gặp khi huấn luyện. Nếu điểm của mô hình
có phần do nhớ đề, thì trên câu sau mốc nó phải làm kém hơn trên câu trước mốc CÙNG kỳ thi, cùng định
dạng, cùng môn.

Khác D2(b) ở một điểm căn bản: ở D2(b) cùng một câu được chấm ở hai dạng nên so ghép cặp được; ở đây hai
phía là hai ĐỀ KHÁC NHAU, nên (i) phép so là so hai mẫu độc lập, kém nhạy hơn nhiều, và (ii) chênh lệch
quan sát được gồm cả chênh lệch ĐỘ KHÓ giữa hai đề, không tách ra được bằng thống kê. Mô-đun vì vậy có
hai phép so:

  A. Trước mốc so với sau mốc, cho từng mô hình (`cutoff_contrast`):
         Δ = acc_sau − acc_trước, phân tầng theo (kỳ thi, môn).
     Δ < 0 phù hợp với ghi nhớ, nhưng cũng phù hợp với "đề sau khó hơn".

  B. Hiệu của hiệu giữa hai mô hình (`gap_contrast`): trên một tập X mà mô hình a CÓ THỂ đã gặp còn mô
     hình b chắc chắn chưa, và một tập Y mà cả hai chắc chắn chưa gặp,
         Δ_B = [acc_a(X) − acc_b(X)] − [acc_a(Y) − acc_b(Y)].
     Độ khó của X và Y tác động lên cả hai mô hình nên triệt tiêu trong hiệu của hiệu, với giả thiết nó
     tác động như nhau (cộng tính) lên hai mô hình. Δ_B > 0 là dấu hiệu mô hình a được lợi nhờ đã gặp X.

Trạng thái của một câu đối với một mô hình (`exposure`) suy từ ĐỢT công bố của câu (số mốc mà câu chắc
chắn đứng sau, xem src/data/after_cutoff.py) và thứ hạng của mốc mô hình:
  "sau"        chắc chắn công bố sau mốc của mô hình;
  "truoc"      công bố trước mốc;
  "khong_ro"   chỉ biết CẬN TRÊN của mốc (tháng phát hành mô hình): câu công bố trước cận trên nhưng sau
               mốc sớm nhất đã biết thì có thể nằm trước hoặc sau mốc thật, nên không dùng ở phép so A.

Phép so có phân tầng (`stratified_contrast`). Trong tầng s có n_as giá trị nhóm a và n_bs giá trị nhóm b:
    d_s = trung bình nhóm a − trung bình nhóm b
    h_s = n_as · n_bs / (n_as + n_bs)                 trọng số Mantel–Haenszel
    Δ   = Σ h_s d_s / Σ h_s
    SE² = Σ (h_s / Σh)² · (s²_as / n_as + s²_bs / n_bs)          cho khoảng tin cậy
Kiểm định: dưới giả thuyết "trong mỗi tầng, câu thuộc nhóm nào không liên quan tới giá trị", xáo nhãn
nhóm trong từng tầng không đổi phân phối của T = Σ h_s d_s. Phân phối xáo nhãn đó có kỳ vọng 0 và phương sai
    V = Σ_s n_as n_bs / N_s · S²_s,   S²_s = phương sai (chia N_s − 1) của mọi giá trị trong tầng,
nên T / √V xấp xỉ chuẩn. Khi mọi giá trị là số nguyên (đúng/sai 0/1, hoặc hiệu đúng/sai −1, 0, 1 của
hai mô hình) thì T chỉ nhận các giá trị cách nhau đúng 1 đơn vị, và xấp xỉ chuẩn cần HIỆU CHỈNH LIÊN TỤC:
    z = dấu(T) · max(|T| − 1/2, 0) / √V.
Với giá trị 0/1 đây chính là kiểm định Cochran–Mantel–Haenszel có hiệu chỉnh liên tục. Không hiệu chỉnh
thì p nhỏ hơn p thật của phép xáo nhãn (ở lượt chạy thử, lệch tới 0,05 khi p quanh 0,4). `p_perm` là p
của chính phép xáo nhãn, ước lượng bằng Monte Carlo, để kiểm lại xấp xỉ chuẩn.

Chỉ dùng NumPy và thư viện chuẩn; đối chiếu với statsmodels ở tests/test_cutoff_compare.py.
"""

from __future__ import annotations

import math
from statistics import NormalDist
from typing import Optional, Sequence

import numpy as np

STATUSES = ("truoc", "khong_ro", "sau")
READINGS = ("tụt sau mốc", "không khác có ý nghĩa", "tăng sau mốc")


def exposure(period: int, cutoff_rank: int, upper_bound: bool = False) -> str:
    """Trạng thái của một câu thuộc đợt `period` đối với mô hình có mốc đứng thứ `cutoff_rank`
    (0 = mốc sớm nhất) trong danh sách mốc đã xếp theo thời gian.

    - period > cutoff_rank: câu chắc chắn sau mốc của mô hình -> "sau".
    - Mốc là mốc công bố (`upper_bound=False`): mọi câu còn lại -> "truoc".
    - Mốc chỉ là cận trên (`upper_bound=True`): câu trước MỌI mốc đã biết (period = 0) -> "truoc", với
      giả định mốc thật của mô hình không sớm hơn mốc sớm nhất đã biết; câu ở giữa -> "khong_ro".
    """
    if period < 0 or cutoff_rank < 0:
        raise ValueError("period và cutoff_rank phải không âm")
    if period > cutoff_rank:
        return "sau"
    if upper_bound and period > 0:
        return "khong_ro"
    return "truoc"


def stratified_contrast(values: Sequence, group: Sequence, strata: Sequence, confidence: float = 0.95,
                        n_perm: int = 10000, seed: int = 12, min_per_side: int = 2,
                        continuity: Optional[float] = None) -> dict:
    """Hiệu trung bình của `values` giữa nhóm a (`group` = True) và nhóm b (False), phân tầng theo `strata`.

    Tầng nào có dưới `min_per_side` giá trị ở một phía thì bị bỏ (liệt kê ở `dropped`): tầng đó không
    cho phép so trong cùng điều kiện. Báo lỗi nếu không còn tầng nào.

    Trả về dict:
      n_a, n_b, mean_a, mean_b   số giá trị và trung bình gộp của hai nhóm, trên các tầng được dùng
      raw_delta                  mean_a − mean_b (không phân tầng; chỉ để tham khảo)
      delta, se, ci_low, ci_high hiệu có phân tầng, sai số chuẩn và khoảng tin cậy chuẩn
      z, p                       kiểm định xáo nhãn theo tầng, xấp xỉ chuẩn, hai phía (= CMH với giá trị 0/1)
      z_raw, continuity          thống kê chưa hiệu chỉnh liên tục, và mức hiệu chỉnh đã dùng. `continuity=None`
                                 (mặc định): 1/2 nếu mọi giá trị là số nguyên, 0 nếu không; đưa số vào để ép
      p_perm, n_perm             p Monte Carlo của chính phép xáo nhãn đó, hai phía = gấp đôi đuôi nhỏ hơn, mỗi đuôi
                                 ước lượng bằng (1 + số lần xáo đạt hoặc vượt T quan sát) / (n_perm + 1); None nếu
                                 n_perm = 0. Lưới giá trị của T* không đối xứng quanh 0, nên "gấp đôi một đuôi" mới
                                 là đại lượng mà xấp xỉ chuẩn có hiệu chỉnh liên tục ước lượng
      n_strata, strata           các tầng được dùng: stratum, n_a, n_b, mean_a, mean_b, diff, weight
      dropped                    các tầng bị bỏ: stratum, n_a, n_b
    """
    v = np.asarray(values, dtype=np.float64)
    g = np.asarray(group).astype(bool)
    s = np.asarray([str(x) for x in strata])
    if v.ndim != 1 or v.shape != g.shape or v.shape != s.shape:
        raise ValueError("values, group và strata phải là ba dãy một chiều cùng độ dài")
    if not 0 < confidence < 1:
        raise ValueError("confidence phải nằm trong (0, 1)")
    if min_per_side < 2:
        raise ValueError("min_per_side phải từ 2 trở lên (cần ước lượng phương sai trong từng phía)")

    rows, dropped, blocks = [], [], []
    for key in sorted(set(s.tolist())):
        m = s == key
        a, b = v[m & g], v[m & ~g]
        if a.size < min_per_side or b.size < min_per_side:
            dropped.append({"stratum": key, "n_a": int(a.size), "n_b": int(b.size)})
            continue
        both = v[m]
        n = both.size
        rows.append({"stratum": key, "n_a": int(a.size), "n_b": int(b.size),
                     "mean_a": float(a.mean()), "mean_b": float(b.mean()), "diff": float(a.mean() - b.mean()),
                     "h": a.size * b.size / n,
                     "var_term": float(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size),
                     "sum_a": float(a.sum()), "sum_b": float(b.sum()),
                     "v_rand": a.size * b.size / n * float(both.var(ddof=1))})
        blocks.append((both, int(a.size)))
    if not rows:
        raise ValueError("Không tầng nào có đủ giá trị ở cả hai phía")

    h_sum = sum(r["h"] for r in rows)
    delta = sum(r["h"] * r["diff"] for r in rows) / h_sum
    se = math.sqrt(sum((r["h"] / h_sum) ** 2 * r["var_term"] for r in rows))
    t_obs = sum(r["h"] * r["diff"] for r in rows)           # = Σ (tổng nhóm a − kỳ vọng của nó khi xáo nhãn)
    v_rand = sum(r["v_rand"] for r in rows)
    if continuity is None:                                   # giá trị nguyên: T nằm trên lưới bước 1
        continuity = 0.5 if np.all(v == np.round(v)) else 0.0
    if v_rand > 0:
        z_raw = t_obs / math.sqrt(v_rand)
        z = math.copysign(max(abs(t_obs) - continuity, 0.0), t_obs) / math.sqrt(v_rand)
        p = math.erfc(abs(z) / math.sqrt(2))
    else:                                                    # mọi giá trị trong từng tầng bằng nhau: hiệu đúng bằng 0
        z_raw, z, p = 0.0, 0.0, 1.0

    p_perm = None
    if n_perm > 0:
        rng = np.random.default_rng(seed)
        t_perm = np.zeros(n_perm)
        for both, n_a in blocks:
            chunk = max(1, min(n_perm, 2_000_000 // both.size))       # giới hạn bộ nhớ của một khối xáo
            center = n_a * float(both.mean())
            for start in range(0, n_perm, chunk):
                k = min(chunk, n_perm - start)
                shuffled = rng.permuted(np.tile(both, (k, 1)), axis=1)
                t_perm[start:start + k] += shuffled[:, :n_a].sum(axis=1) - center
        tol = 1e-9 * max(1.0, abs(t_obs))                    # sai số làm tròn không được làm hụt các lần bằng nhau
        upper = (1 + np.sum(t_perm >= t_obs - tol)) / (n_perm + 1)      # P(T* >= T quan sát)
        lower = (1 + np.sum(t_perm <= t_obs + tol)) / (n_perm + 1)      # P(T* <= T quan sát)
        p_perm = float(min(1.0, 2 * min(upper, lower)))      # hai phía = gấp đôi đuôi nhỏ hơn

    n_a, n_b = sum(r["n_a"] for r in rows), sum(r["n_b"] for r in rows)
    mean_a = sum(r["sum_a"] for r in rows) / n_a
    mean_b = sum(r["sum_b"] for r in rows) / n_b
    q = NormalDist().inv_cdf(0.5 + confidence / 2)
    return {"n_a": n_a, "n_b": n_b, "mean_a": mean_a, "mean_b": mean_b, "raw_delta": mean_a - mean_b,
            "delta": delta, "se": se, "ci_low": delta - q * se, "ci_high": delta + q * se,
            "z": z, "p": p, "z_raw": z_raw, "continuity": float(continuity), "p_perm": p_perm, "n_perm": int(n_perm),
            "n_strata": len(rows),
            "strata": [{"stratum": r["stratum"], "n_a": r["n_a"], "n_b": r["n_b"], "mean_a": r["mean_a"],
                        "mean_b": r["mean_b"], "diff": r["diff"], "weight": r["h"] / h_sum} for r in rows],
            "dropped": dropped}


def cutoff_contrast(correct: Sequence, status: Sequence, strata: Sequence, **kwargs) -> dict:
    """Phép so A cho MỘT mô hình: nhóm a = câu "sau" mốc, nhóm b = câu "truoc" mốc; câu "khong_ro" bị bỏ.

    `correct`: đúng/sai theo câu; `status`: kết quả của `exposure` cho từng câu; `strata`: tầng của từng
    câu (kỳ thi và môn). Trả về kết quả của `stratified_contrast` (delta = acc_sau − acc_trước), thêm
    `n_unknown` = số câu "khong_ro" không tham gia."""
    c = np.asarray(correct, dtype=np.float64)
    st = np.asarray(status)
    sg = np.asarray([str(x) for x in strata])
    if c.shape != st.shape or c.shape != sg.shape:
        raise ValueError("correct, status và strata phải cùng độ dài")
    bad = sorted(set(st.tolist()) - set(STATUSES))
    if bad:
        raise ValueError(f"Trạng thái không hợp lệ: {bad}")
    use = st != "khong_ro"
    out = stratified_contrast(c[use], st[use] == "sau", sg[use], **kwargs)
    out["n_unknown"] = int((~use).sum())
    return out


def gap_contrast(correct_a: Sequence, correct_b: Sequence, in_x: Sequence, in_y: Sequence, strata: Sequence,
                 **kwargs) -> dict:
    """Phép so B: lợi thế của mô hình a so với mô hình b trên tập X, trừ đi lợi thế đó trên tập Y.

    Hai mô hình trả lời CÙNG các câu nên lợi thế tính ghép cặp theo câu: g_i = đúng_a(i) − đúng_b(i),
    nhận giá trị −1, 0, 1. Kết quả là `stratified_contrast` của g với nhóm a = X, nhóm b = Y:
    delta = trung bình g trên X − trung bình g trên Y. Câu không thuộc X hay Y bị bỏ. Thêm bốn độ chính
    xác thành phần (trên các tầng được dùng): acc_a_x, acc_b_x, acc_a_y, acc_b_y."""
    ca, cb = np.asarray(correct_a, dtype=np.float64), np.asarray(correct_b, dtype=np.float64)
    x, y = np.asarray(in_x).astype(bool), np.asarray(in_y).astype(bool)
    sg = np.asarray([str(v) for v in strata])
    if not (ca.shape == cb.shape == x.shape == y.shape == sg.shape):
        raise ValueError("Mọi dãy đưa vào phải cùng độ dài")
    if (x & y).any():
        raise ValueError("Tập X và tập Y phải rời nhau")
    use = x | y
    out = stratified_contrast((ca - cb)[use], x[use], sg[use], **kwargs)
    kept = {r["stratum"] for r in out["strata"]}
    in_kept = np.array([k in kept for k in sg])
    for name, c, m in (("acc_a_x", ca, x), ("acc_b_x", cb, x), ("acc_a_y", ca, y), ("acc_b_y", cb, y)):
        out[name] = float(c[m & in_kept].mean())
    return out


def reading(delta: float, p: float, alpha: float = 0.05, n_tests: int = 3) -> dict:
    """Cách đọc đã chốt trước cho phép so A của một mô hình. Trả về dict(significant, p_adjusted, label):
      "tụt sau mốc"              Δ < 0 và có ý nghĩa sau hiệu chỉnh Bonferroni cho `n_tests` phép thử
      "không khác có ý nghĩa"    p sau hiệu chỉnh không dưới alpha
      "tăng sau mốc"             Δ > 0 và có ý nghĩa
    "Tụt sau mốc" phù hợp với ghi nhớ nhưng CHƯA tách được khỏi chênh lệch độ khó giữa hai đề."""
    p_adj = min(1.0, p * n_tests)
    sig = p_adj < alpha
    label = READINGS[1] if not sig else (READINGS[0] if delta < 0 else READINGS[2])
    return {"significant": sig, "p_adjusted": p_adj, "label": label}
