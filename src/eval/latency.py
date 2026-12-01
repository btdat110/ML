"""D4 – Đo độ trễ: chấm trắc nghiệm (một lượt truyền thẳng) và sinh văn bản có cache.

Tệp này KHÔNG phụ thuộc torch. Mô hình được đưa vào qua một "phiên" có `reset()` và `feed(tokens)`
(ví dụ `HFCachedLM` ở src/specdec/hf.py), hoặc qua một hàm bất kỳ cần đo. Đồng hồ và hàm đồng bộ GPU
là tham số, nên test thay bằng đồng hồ giả và kiểm được từng con số (tests/test_latency.py).

Ba điều phải nhớ khi đo thời gian trên GPU:

  1. Lệnh CUDA chạy BẤT ĐỒNG BỘ: hàm Python trả về khi lệnh mới được xếp hàng, GPU có thể chưa tính
     xong. Phải gọi `torch.cuda.synchronize()` ngay trước khi bấm giờ và ngay trước khi dừng giờ,
     nếu không con số đo được là thời gian xếp hàng chứ không phải thời gian tính. Đó là tham số
     `sync` ở các hàm dưới đây.
  2. Lượt gọi đầu tiên chậm bất thường (cấp phát bộ nhớ, biên dịch nhân). Luôn có lượt làm nóng
     không tính giờ trước khi đo.
  3. Sinh văn bản có hai giai đoạn giá rất khác nhau:
       - đọc cả prompt một lượt rồi ra token đầu tiên (prefill). Thời gian này gọi là TTFT
         (time to first token) và tăng theo độ dài prompt;
       - mỗi token sau đó chỉ đưa MỘT token mới qua mô hình, phần còn lại lấy từ cache. Thời gian
         mỗi bước gần như không phụ thuộc độ dài prompt, và là "ms/token" quen thuộc.
     Gộp hai giai đoạn vào một con số thì kết quả phụ thuộc tỉ lệ prompt dài/đầu ra ngắn, nên ở đây
     hai giai đoạn được đo riêng.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Optional, Sequence

import numpy as np


def summarize(values: Sequence[float]) -> dict:
    """Thống kê mô tả của một dãy số đo: n, mean, std, median, min, max.

    std là độ lệch chuẩn MẪU (chia cho n − 1), vì các lần đo là một mẫu của mọi lần đo có thể có.
    Chỉ có một số đo thì std = None: một điểm không cho biết gì về độ dao động.
    """
    v = np.asarray(list(values), dtype=np.float64)
    if v.size == 0:
        raise ValueError("Không có số đo nào")
    return {"n": int(v.size), "mean": float(v.mean()),
            "std": float(v.std(ddof=1)) if v.size > 1 else None,
            "median": float(np.median(v)), "min": float(v.min()), "max": float(v.max())}


def time_calls(fn: Callable, items: Sequence, clock: Callable[[], float] = time.perf_counter,
               sync: Optional[Callable[[], None]] = None) -> tuple:
    """Gọi fn(x) cho từng x trong items và đo riêng thời gian mỗi lượt gọi.

    Trả về (seconds, outputs): hai danh sách cùng độ dài với items. Đầu ra được giữ lại để người gọi
    kiểm tra rằng thứ được đo tốc độ đúng là thứ đã được dùng để chấm điểm.
    """
    sync = sync or (lambda: None)
    seconds, outputs = [], []
    for x in items:
        sync()
        t0 = clock()
        out = fn(x)
        sync()
        seconds.append(clock() - t0)
        outputs.append(out)
    return seconds, outputs


def greedy_decode_timed(lm, prompt_ids: Sequence[int], n_new: int, banned_ids: Sequence[int] = (),
                        clock: Callable[[], float] = time.perf_counter,
                        sync: Optional[Callable[[], None]] = None,
                        probe: Optional[Callable] = None) -> dict:
    """Sinh tham lam ĐÚNG n_new token và đo riêng từng giai đoạn.

    lm          phiên có reset() và feed(tokens) -> logits [số token đưa vào, V] (tensor hoặc ndarray)
    banned_ids  các token không được chọn. Truyền id của token kết thúc để mô hình không dừng sớm:
                mọi chế độ khi đó sinh cùng số token, nên các con số ms/token so được với nhau.
                Đây cũng là cách `generate(min_new_tokens=...)` của thư viện làm.
    probe       hàm tùy chọn probe(lm), được gọi sau khi đọc xong prompt và sau khi sinh xong, NGOÀI
                các đoạn bấm giờ. Dùng để đo kích thước cache mà không làm bẩn số đo thời gian.

    Trả về dict:
      tokens         n_new token đã sinh
      n_prompt       số token của prompt
      prefill_s      giây từ lúc bắt đầu đọc prompt đến khi có token đầu tiên (TTFT)
      step_s         n_new − 1 số, mỗi số là giây của một bước sinh có cache
      n_ctx_end      số token đã nằm trong cache khi kết thúc (prompt + n_new − 1; token cuối cùng
                     được chọn nhưng chưa được đưa vào mô hình)
      probe_prefill, probe_end   giá trị probe trả về (None nếu không có probe)
    """
    prompt_ids = [int(t) for t in prompt_ids]
    if not prompt_ids:
        raise ValueError("Prompt rỗng")
    if n_new < 1:
        raise ValueError("Cần n_new >= 1")
    sync = sync or (lambda: None)
    banned = [int(t) for t in banned_ids]

    def pick(logits) -> int:
        row = logits[-1]                                   # phân phối của token kế tiếp
        if banned:
            # Sao chép trước khi sửa: không đụng vào logits của phiên
            row = row.clone() if hasattr(row, "clone") else np.array(row, dtype=np.float64)
            row[banned] = -math.inf
        return int(row.argmax())

    lm.reset()
    sync()
    t0 = clock()
    tok = pick(lm.feed(prompt_ids))                        # đọc cả prompt, chọn token đầu tiên
    sync()
    prefill = clock() - t0
    tokens = [tok]
    probe_prefill = probe(lm) if probe is not None else None

    steps = []
    for _ in range(n_new - 1):
        sync()
        t0 = clock()
        tok = pick(lm.feed([tok]))                         # mỗi bước chỉ đưa một token mới
        sync()
        steps.append(clock() - t0)
        tokens.append(tok)
    probe_end = probe(lm) if probe is not None else None

    return {"tokens": tokens, "n_prompt": len(prompt_ids), "prefill_s": prefill, "step_s": steps,
            "n_ctx_end": len(prompt_ids) + n_new - 1, "probe_prefill": probe_prefill, "probe_end": probe_end}


def generation_pass_stats(results: Sequence[dict]) -> dict:
    """Gộp các kết quả `greedy_decode_timed` của MỘT lượt đo (mỗi prompt một kết quả).

      ttft_ms               TTFT trung bình qua các prompt
      decode_ms_per_token   tổng thời gian các bước sinh / tổng số bước. Chia tổng cho tổng (không
                            lấy trung bình của trung bình) để mỗi token có trọng số như nhau.
      tokens_per_s          1000 / decode_ms_per_token
      total_ms_per_token    (prefill + mọi bước) / số token sinh ra: con số gộp, so được với thời
                            gian của hàm generate trong thư viện, vốn không tách hai giai đoạn
    """
    if not results:
        raise ValueError("Không có kết quả nào")
    n_steps = sum(len(r["step_s"]) for r in results)
    n_tokens = sum(len(r["tokens"]) for r in results)
    step_total = sum(sum(r["step_s"]) for r in results)
    prefill_total = sum(r["prefill_s"] for r in results)
    decode = 1000.0 * step_total / n_steps if n_steps else None
    return {"n_prompts": len(results), "n_tokens": n_tokens, "n_steps": n_steps,
            "ttft_ms": 1000.0 * prefill_total / len(results),
            "decode_ms_per_token": decode,
            "tokens_per_s": 1000.0 / decode if decode else None,
            "total_ms_per_token": 1000.0 * (prefill_total + step_total) / n_tokens}


def ratio_with_se(mean_num: float, std_num: Optional[float], n_num: int,
                  mean_den: float, std_den: Optional[float], n_den: int) -> dict:
    """Tỉ số hai trung bình (ví dụ độ trễ INT8 / độ trễ FP16) kèm sai số chuẩn.

    Với R = a/b, hai trung bình độc lập, phương pháp delta cho
        SE(R) ≈ R · √( s_a² / (n_a · a²) + s_b² / (n_b · b²) ).
    Sai số này chỉ phản ánh dao động GIỮA CÁC LẦN ĐO trong cùng một phiên; nó không gồm khác biệt
    giữa các phiên Colab hay giữa các GPU.
    """
    if mean_den == 0:
        raise ValueError("Mẫu số bằng 0")
    ratio = mean_num / mean_den
    if std_num is None or std_den is None or mean_num == 0:
        return {"ratio": ratio, "se": None}
    rel = (std_num ** 2) / (n_num * mean_num ** 2) + (std_den ** 2) / (n_den * mean_den ** 2)
    return {"ratio": ratio, "se": abs(ratio) * math.sqrt(rel)}


def relative_change(first: float, last: float) -> float:
    """(last − first) / first. Dùng để so hai lần đo CÙNG một cấu hình ở đầu và cuối phiên: nếu máy
    ổn định thì giá trị gần 0, và độ lớn của nó là thước đo nhiễu của phiên."""
    if first == 0:
        raise ValueError("Giá trị đầu bằng 0")
    return (last - first) / first
