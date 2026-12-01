"""D4 – Tăng tốc của speculative decoding: gộp số đo, tăng tốc ghép cặp, đối chiếu với lý thuyết.

Tệp này KHÔNG phụ thuộc torch. Đầu vào là các dict `SpecStats.as_dict()` do
`speculative_generate` (src/specdec/core.py) trả về, mỗi dict là một lần sinh cho một prompt.

Một đẳng thức dùng xuyên suốt, đúng với mọi số đo (không phải giả định):

    tăng tốc = (ms/token của giải mã thường) / (ms/token của speculative decoding)
             = (số token mỗi vòng) / (chi phí mỗi vòng, tính bằng đơn vị "một token của giải mã thường")

Lý thuyết (Leviathan và cộng sự 2023, mệnh đề B3) dự đoán HAI thừa số đó:
    số token mỗi vòng   = (1 − α^(γ+1)) / (1 − α)     nếu các lần chấp nhận độc lập, cùng xác suất α
    chi phí mỗi vòng    = γ·c + 1                      nếu một lượt chấm của mô hình đích tốn đúng bằng
                                                       một bước giải mã thường, và ngoài hai mô hình
                                                       không còn chi phí nào khác
với c = (thời gian một lượt gọi mô hình nháp) / (thời gian một token của giải mã thường).
So từng thừa số đo được với dự đoán của nó cho biết lý thuyết lệch thực tế ở đâu: ở giả định về
tỉ lệ chấp nhận hay ở giả định về chi phí.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

# Các bộ đếm và thời gian (giây) được CỘNG qua các prompt trước khi chia
COUNT_KEYS = ("n_new", "rounds", "target_calls", "target_prefill_calls", "target_commit_calls",
              "target_tokens_fed", "draft_calls", "draft_tokens_fed", "n_drafted", "n_evaluated", "n_accepted")
TIME_KEYS = ("time_draft", "time_target", "time_snapshot", "time_verify", "time_total")


def pool_runs(runs: Sequence[dict]) -> dict:
    """Gộp các lần sinh của MỘT lượt đo (mỗi prompt một lần sinh) thành một dòng số liệu.

    Mọi tỉ số được tính là tổng chia tổng (không lấy trung bình của các tỉ số), để mỗi token có
    trọng số như nhau dù các prompt sinh ra số token khác nhau.

    Thêm vào các tổng:
      ms_per_token            1000 · time_total / n_new. Gồm cả thời gian đọc prompt.
      alpha_hat               n_accepted / n_evaluated (None nếu không có token nháp nào được xét)
      alpha_beta              beta_sum / n_evaluated. Ở nhiệt độ 0 nó phải bằng alpha_hat.
      tokens_per_round        n_new / rounds
      tokens_per_target_call  n_new / target_calls
      ms_per_round            1000 · time_total / rounds
      ms_per_draft_call       1000 · time_draft / draft_calls (None nếu không dùng mô hình nháp)
      ms_per_target_call      1000 · time_target / target_calls
      time_other              time_total − time_draft − time_target − time_verify: phần Python
                              giữa các đoạn bấm giờ
      share_draft, share_target, share_verify, share_other   bốn phần cộng lại bằng 1
      share_snapshot          phần sao chép trạng thái. Nó NẰM TRONG share_draft và share_target
                              (đồng hồ của hai đoạn đó bao cả lúc sao chép), không cộng thêm vào.
    """
    if not runs:
        raise ValueError("Không có lần sinh nào")
    out = {"n_prompts": len(runs)}
    for k in COUNT_KEYS:
        out[k] = int(sum(int(r[k]) for r in runs))
    for k in TIME_KEYS:
        out[k] = float(sum(float(r[k]) for r in runs))
    out["beta_sum"] = float(sum(float(r["beta_sum"]) for r in runs))
    if out["n_new"] <= 0 or out["rounds"] <= 0 or out["target_calls"] <= 0 or out["time_total"] <= 0:
        raise ValueError("Lượt đo không sinh token nào hoặc không có thời gian")

    out["ms_per_token"] = 1000.0 * out["time_total"] / out["n_new"]
    out["alpha_hat"] = out["n_accepted"] / out["n_evaluated"] if out["n_evaluated"] else None
    out["alpha_beta"] = out["beta_sum"] / out["n_evaluated"] if out["n_evaluated"] else None
    out["tokens_per_round"] = out["n_new"] / out["rounds"]
    out["tokens_per_target_call"] = out["n_new"] / out["target_calls"]
    out["ms_per_round"] = 1000.0 * out["time_total"] / out["rounds"]
    out["ms_per_draft_call"] = 1000.0 * out["time_draft"] / out["draft_calls"] if out["draft_calls"] else None
    out["ms_per_target_call"] = 1000.0 * out["time_target"] / out["target_calls"]
    out["time_other"] = out["time_total"] - out["time_draft"] - out["time_target"] - out["time_verify"]
    for name in ("draft", "target", "verify", "other", "snapshot"):
        out[f"share_{name}"] = out[f"time_{name}"] / out["time_total"]
    return out


def expected_tokens_per_round(alpha: float, gamma: int) -> float:
    """Số token kỳ vọng mỗi vòng, (1 − α^(γ+1)) / (1 − α) = 1 + α + … + α^γ (mệnh đề B3).

    Cùng công thức với `src.specdec.core.expected_tokens_per_round`; viết lại ở đây để tệp này không
    cần torch. tests/test_specdec_speed.py đối chiếu hai bản khi máy có torch.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha phải thuộc [0, 1]")
    if gamma < 0:
        raise ValueError("gamma phải >= 0")
    if alpha >= 1.0:
        return float(gamma + 1)
    return (1.0 - alpha ** (gamma + 1)) / (1.0 - alpha)


def predicted_speedup(alpha: float, gamma: int, c_draft: float, c_target: float = 1.0) -> float:
    """Tăng tốc dự đoán = (số token kỳ vọng mỗi vòng) / (γ · c_draft + c_target).

    c_draft   thời gian một lượt gọi mô hình nháp, chia cho thời gian một token của giải mã thường
    c_target  chi phí còn lại của một vòng (lượt chấm của mô hình đích, sao chép trạng thái, bước
              chấp nhận/từ chối), cùng đơn vị. Bằng 1 là giả định của lý thuyết; khi đó hàm này
              trùng `src.specdec.core.theoretical_speedup`.
    """
    if c_draft < 0 or c_target <= 0:
        raise ValueError("Cần c_draft >= 0 và c_target > 0")
    return expected_tokens_per_round(alpha, gamma) / (gamma * c_draft + c_target)


def paired_speedup(base_ms: Sequence[float], spec_ms: Sequence[float]) -> dict:
    """Tăng tốc theo từng lượt đo ghép cặp: lượt thứ i của giải mã thường với lượt thứ i của
    speculative decoding (hai lượt được đo sát nhau, nên máy trôi chậm thì cả hai cùng chịu).

    Trả về n, mean, std (độ lệch chuẩn mẫu của các tỉ số, None nếu n = 1), min, max, và
    ratio_of_means = trung bình(base) / trung bình(spec) để đối chiếu.
    """
    b = np.asarray(list(base_ms), dtype=np.float64)
    s = np.asarray(list(spec_ms), dtype=np.float64)
    if b.size == 0 or b.size != s.size:
        raise ValueError("Hai dãy phải cùng độ dài và không rỗng")
    if (b <= 0).any() or (s <= 0).any():
        raise ValueError("Thời gian phải dương")
    r = b / s
    return {"n": int(r.size), "mean": float(r.mean()), "std": float(r.std(ddof=1)) if r.size > 1 else None,
            "min": float(r.min()), "max": float(r.max()), "ratio_of_means": float(b.mean() / s.mean())}


def accepted_count_distribution(accepted_per_round: Sequence[int], drafted_per_round: Sequence[int],
                                gamma: int, alpha: Optional[float] = None) -> list:
    """Phân bố số token nháp được nhận trong một vòng, so với mô hình "chấp nhận độc lập".

    Chỉ xét các vòng nháp ĐỦ gamma token (vòng cuối của mỗi lần sinh thường bị cắt ngắn).
    Nếu các lần chấp nhận độc lập với cùng xác suất α thì số token được nhận K có phân bố hình học
    bị chặn:  P(K = k) = α^k (1 − α) với k < γ,  và  P(K = γ) = α^γ.
    alpha=None: dùng tỉ lệ chấp nhận của chính các vòng này (số được nhận / số được xét).

    Trả về danh sách γ + 1 dict: k, observed (số vòng), observed_rate, expected_rate.
    Nếu thực tế có nhiều vòng "nhận hết" và nhiều vòng "nhận 0" hơn dự đoán thì các lần chấp nhận
    đi thành chuỗi (đoạn dễ đoán nối nhau), tức giả định độc lập của B3 không đúng hẳn.
    """
    if gamma < 1:
        raise ValueError("Cần gamma >= 1")
    if len(accepted_per_round) != len(drafted_per_round):
        raise ValueError("Hai dãy phải cùng độ dài")
    full = [int(n) for n, g in zip(accepted_per_round, drafted_per_round) if int(g) == gamma]
    if any(n < 0 or n > gamma for n in full):
        raise ValueError("Số token được nhận phải nằm trong [0, gamma]")
    n_rounds = len(full)
    counts = np.bincount(np.asarray(full, dtype=np.int64), minlength=gamma + 1) if n_rounds else np.zeros(gamma + 1, int)
    if alpha is None:
        evaluated = sum(n + (1 if n < gamma else 0) for n in full)
        alpha = sum(full) / evaluated if evaluated else 0.0
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha phải thuộc [0, 1]")
    rows = []
    for k in range(gamma + 1):
        expected = alpha ** k * (1.0 - alpha) if k < gamma else alpha ** gamma
        rows.append({"k": k, "observed": int(counts[k]),
                     "observed_rate": float(counts[k] / n_rounds) if n_rounds else None,
                     "expected_rate": float(expected)})
    return rows


def choose_gamma(ms_per_token_by_gamma: dict) -> dict:
    """Chọn γ trên tập validation: γ >= 1 có ms/token nhỏ nhất (hòa thì lấy γ nhỏ hơn).

    ms_per_token_by_gamma: {γ: ms/token}, phải có γ = 0 (giải mã thường) làm mốc.
    Trả về gamma, ms_per_token, baseline_ms_per_token, speedup, và helps = (speedup > 1).
    helps = False nghĩa là trên tập validation không γ nào nhanh hơn giải mã thường; γ trả về khi đó
    là γ "ít chậm nhất", vẫn được đo trên tập kiểm tra để báo cáo trung thực mức chậm đi.
    """
    table = {int(g): float(v) for g, v in ms_per_token_by_gamma.items()}
    if 0 not in table:
        raise ValueError("Thiếu gamma = 0 (giải mã thường) để làm mốc")
    candidates = sorted(g for g in table if g >= 1)
    if not candidates:
        raise ValueError("Không có gamma >= 1 nào để chọn")
    if any(v <= 0 for v in table.values()):
        raise ValueError("ms/token phải dương")
    best = min(candidates, key=lambda g: (table[g], g))
    speedup = table[0] / table[best]
    return {"gamma": best, "ms_per_token": table[best], "baseline_ms_per_token": table[0],
            "speedup": speedup, "helps": bool(speedup > 1.0)}
