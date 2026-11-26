"""A1 – Khung đánh giá trắc nghiệm theo log-xác suất của các phương án.

Ý tưởng:
  1. Với mỗi câu hỏi, dựng prompt có 4 phương án gắn nhãn A, B, C, D.
  2. Một "bộ chấm" (scorer) trả về log-xác suất mô hình gán cho từng chữ cái ở vị trí
     token kế tiếp. Chuẩn hóa 4 số này thành phân phối p̂ trên 4 vị trí.
  3. Lặp lại với nhiều hoán vị thứ tự phương án. Nội dung phương án không đổi, chỉ đổi
     chỗ đứng, nên mọi thay đổi trong dự đoán là do thiên lệch vị trí.

Tệp này chỉ dùng NumPy và thư viện chuẩn để kiểm thử được trên máy không có GPU.
Phần gọi mô hình thật nằm ở src/eval/hf_scorer.py.

Quy ước hoán vị: perm[i] = chỉ số GỐC của phương án được đặt ở vị trí hiển thị i.
Ví dụ perm = (1, 2, 3, 0) nghĩa là vị trí A hiển thị phương án gốc số 1 (tức B cũ).
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Optional, Protocol, Sequence

import numpy as np

LETTERS = "ABCD"


# --------------------------------------------------------------------------------------
# Dữ liệu
# --------------------------------------------------------------------------------------

@dataclass(frozen=True)
class MCQ:
    """Một câu hỏi trắc nghiệm 4 phương án."""

    id: str
    question: str
    options: tuple          # 4 chuỗi nội dung phương án, theo thứ tự gốc trong đề
    answer: int             # chỉ số (0..3) của đáp án đúng theo thứ tự gốc
    subject: str = ""
    year: Optional[int] = None
    level: str = ""
    shuffle_ok: bool = True  # False nếu phương án nhắc đến vị trí ("Cả A và B đều đúng")


# Mẫu nhận diện phương án có nhắc tới chữ cái/vị trí của phương án khác.
# Những câu như vậy sẽ sai nghĩa khi đổi chỗ phương án nên không được hoán vị.
# Chữ cái A-D phải viết hoa (để không bắt nhầm biến a, b trong toán); phần chữ không phân biệt hoa thường.
# Mẫu được giữ hẹp có chủ ý: "hai điểm A và B" trong hình học KHÔNG bị coi là nhắc vị trí.
_POSITION_REF = re.compile(
    r"((?i:cả)\s+[ABCD]\s+(?i:và|lẫn)\s+[ABCD]\b|"
    r"(?i:đáp án|phương án)\s+[ABCD]\b|"
    r"(?i:tất cả (các )?(đáp án|phương án|ý|câu) (ở )?trên)|"
    r"(?i:các (đáp án|phương án|ý) (ở )?trên)|"
    r"(?i:all of the above|none of the above)|"
    r"(?i:both)\s+[ABCD]\s+(?i:and)\s+[ABCD]\b)"
)


def has_position_reference(options: Sequence[str]) -> bool:
    """True nếu có phương án nhắc tới vị trí của phương án khác."""
    return any(_POSITION_REF.search(o) for o in options)


def load_jsonl(path) -> list:
    """Đọc tệp JSONL, mỗi dòng một câu hỏi. Trường `answer` nhận chữ cái ("B") hoặc chỉ số (1)."""
    questions = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            d = json.loads(line)
            ans = d["answer"]
            if isinstance(ans, str):
                ans = LETTERS.index(ans.strip().upper())
            options = tuple(d["options"])
            if len(options) != len(LETTERS):
                raise ValueError(f"Câu {d['id']}: cần đúng {len(LETTERS)} phương án")
            if not 0 <= ans < len(LETTERS):
                raise ValueError(f"Câu {d['id']}: đáp án không hợp lệ")
            questions.append(MCQ(
                id=str(d["id"]),
                question=d["question"],
                options=options,
                answer=int(ans),
                subject=d.get("subject", ""),
                year=d.get("year"),
                level=d.get("level", ""),
                # Nếu dữ liệu không ghi rõ thì tự phát hiện câu không hoán vị được
                shuffle_ok=d.get("shuffle_ok", not has_position_reference(options)),
            ))
    return questions


# --------------------------------------------------------------------------------------
# Hoán vị và prompt
# --------------------------------------------------------------------------------------

IDENTITY = tuple(range(len(LETTERS)))


def make_permutations(scheme: str = "cyclic", k: Optional[int] = None, seed: int = 0) -> list:
    """Sinh danh sách hoán vị thứ tự phương án.

    - "identity": chỉ thứ tự gốc (1 hoán vị).
    - "cyclic":   4 phép dịch vòng. Mỗi phương án đứng ở mỗi vị trí đúng một lần,
                  nên thiết kế cân bằng với chi phí chỉ gấp 4 lần.
    - "all":      đủ 24 hoán vị. Cân bằng hoàn toàn nhưng chi phí gấp 24 lần.
    - "random":   thứ tự gốc cộng (k - 1) hoán vị ngẫu nhiên khác nhau, tái lập theo seed.
                  Chỉ cân bằng xấp xỉ.
    """
    n = len(LETTERS)
    if scheme == "identity":
        return [IDENTITY]
    if scheme == "cyclic":
        return [tuple((i + s) % n for i in range(n)) for s in range(n)]
    if scheme == "all":
        return list(itertools.permutations(range(n)))
    if scheme == "random":
        if k is None or not 1 <= k <= math.factorial(n):
            raise ValueError("scheme='random' cần 1 <= k <= 24")
        others = [p for p in itertools.permutations(range(n)) if p != IDENTITY]
        rng = random.Random(seed)
        return [IDENTITY] + rng.sample(others, k - 1)
    raise ValueError(f"Không biết kiểu hoán vị: {scheme}")


def format_prompt(q: MCQ, perm: Sequence[int] = IDENTITY) -> str:
    """Dựng nội dung câu hỏi gửi cho mô hình, phương án xếp theo hoán vị `perm`."""
    lines = [f"Câu hỏi: {q.question}"]
    for i, letter in enumerate(LETTERS):
        lines.append(f"{letter}. {q.options[perm[i]]}")
    lines.append("Hãy chọn đáp án đúng. Chỉ trả lời bằng một chữ cái A, B, C hoặc D.")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# Chấm điểm
# --------------------------------------------------------------------------------------

class Scorer(Protocol):
    """Bộ chấm: nhận prompt, trả về 4 log-xác suất của token chữ cái A, B, C, D
    ở vị trí kế tiếp (chưa chuẩn hóa trên 4 phương án)."""

    def score(self, prompt: str) -> np.ndarray: ...


def normalize_logp(logp: Sequence[float]) -> tuple:
    """Chuẩn hóa 4 log-xác suất thành phân phối trên 4 phương án.

    Trả về (p, mass):
      p    = softmax của logp, tức p̂(vị trí i | câu hỏi), tổng bằng 1;
      mass = tổng xác suất mô hình đặt lên cả 4 chữ cái trước khi chuẩn hóa.
             mass thấp nghĩa là mô hình muốn sinh thứ khác chứ không phải một chữ cái,
             khi đó điểm số kém tin cậy.
    """
    logp = np.asarray(logp, dtype=np.float64)
    m = logp.max()
    shifted = np.exp(logp - m)          # trừ max để tránh tràn số
    total = shifted.sum()
    p = shifted / total
    mass = float(total * math.exp(m))
    return p, mass


def score_question(q: MCQ, perm: Sequence[int], scorer: Scorer) -> dict:
    """Chấm một câu hỏi với một hoán vị, trả về bản ghi kết quả."""
    logp = np.asarray(scorer.score(format_prompt(q, perm)), dtype=np.float64)
    if logp.shape != (len(LETTERS),):
        raise ValueError("Bộ chấm phải trả về đúng 4 giá trị")
    p_pos, mass = normalize_logp(logp)
    pred_pos = int(np.argmax(p_pos))
    pred_orig = int(perm[pred_pos])      # đưa dự đoán về chỉ số phương án gốc
    return {
        "id": q.id,
        "subject": q.subject,
        "shuffle_ok": q.shuffle_ok,
        "perm": list(perm),
        "gold_orig": q.answer,
        "gold_pos": list(perm).index(q.answer),   # đáp án đúng đang đứng ở vị trí nào
        "logp_pos": [float(x) for x in logp],
        "p_pos": [float(x) for x in p_pos],
        "mass": mass,
        "pred_pos": pred_pos,
        "pred_orig": pred_orig,
        "correct": pred_orig == q.answer,
    }


def read_records(path) -> list:
    """Đọc các bản ghi kết quả đã lưu (JSONL). Bỏ qua dòng cuối nếu bị ghi dở do ngắt phiên."""
    records = []
    path = Path(path)
    if not path.exists():
        return records
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                break
    return records


def expected_records(questions: Iterable[MCQ], perms: Sequence[Sequence[int]]) -> int:
    """Số lượt chấm của một lượt chạy đầy đủ: mỗi câu × mọi hoán vị, riêng câu shuffle_ok=False
    chỉ một lượt (thứ tự gốc)."""
    return sum(len(perms) if q.shuffle_ok else 1 for q in questions)


def _is_clean_jsonl(path: Path, n_valid: int) -> bool:
    """Tệp kết quả có đúng n_valid dòng hợp lệ và kết thúc bằng dấu xuống dòng hay không.
    Sai khi dòng cuối bị ghi dở do ngắt phiên."""
    if not path.exists():
        return True
    data = path.read_bytes()
    if not data:
        return True
    return data.endswith(b"\n") and sum(1 for line in data.split(b"\n") if line.strip()) == n_valid


def evaluate(
    questions: Iterable[MCQ],
    scorer: Scorer,
    perms: Sequence[Sequence[int]],
    out_path=None,
    log_every: int = 0,
    log: Callable = print,
    max_seconds: Optional[float] = None,
) -> list:
    """Chấm toàn bộ câu hỏi × hoán vị.

    Nếu có `out_path`, mỗi bản ghi được ghi nối vào tệp JSONL ngay khi chấm xong.
    Khi chạy lại (ví dụ sau khi Colab ngắt phiên), các cặp (câu hỏi, hoán vị) đã có
    trong tệp được bỏ qua, không gọi lại mô hình.

    Câu có shuffle_ok=False chỉ được chấm với thứ tự gốc.

    `max_seconds`: dừng êm khi đã chạy quá chừng đó giây. Chỉ dừng ở ranh giới giữa hai câu hỏi,
    nên tệp kết quả luôn chứa đủ mọi hoán vị của các câu đã chấm. Gọi lại để chấm tiếp.
    So `len(kết quả)` với `expected_records(...)` để biết đã chấm xong chưa.
    """
    questions = list(questions)
    records = read_records(out_path) if out_path else []
    done = {(r["id"], tuple(r["perm"])) for r in records}

    f = None
    if out_path:
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if not _is_clean_jsonl(out_path, len(records)):
            # Tệp có dòng ghi dở: ghi lại phần hợp lệ ra tệp tạm rồi đổi tên. Không mở thẳng tệp
            # kết quả ở chế độ ghi đè, vì nếu bị ngắt đúng lúc đó thì mất phần đã chấm.
            tmp = out_path.with_name(out_path.name + ".tmp")
            with open(tmp, "w", encoding="utf-8") as g:
                for r in records:
                    g.write(json.dumps(r, ensure_ascii=False) + "\n")
            os.replace(tmp, out_path)
        f = open(out_path, "a", encoding="utf-8")

    remaining = sum(1 for q in questions for perm in (perms if q.shuffle_ok else [IDENTITY])
                    if (q.id, tuple(perm)) not in done)
    start = time.monotonic()
    n_new = 0
    try:
        for q in questions:
            if max_seconds is not None and time.monotonic() - start >= max_seconds:
                log(f"  hết thời gian cho phép ({max_seconds:.0f} giây): dừng, còn {remaining - n_new} lượt")
                break
            q_perms = perms if q.shuffle_ok else [IDENTITY]
            for perm in q_perms:
                perm = tuple(perm)
                if (q.id, perm) in done:
                    continue
                rec = score_question(q, perm, scorer)
                records.append(rec)
                done.add((q.id, perm))
                n_new += 1
                if f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()            # đẩy xuống đĩa/Drive ngay
                if log_every and n_new % log_every == 0:
                    per_call = (time.monotonic() - start) / n_new
                    left = remaining - n_new
                    log(f"  đã chấm thêm {n_new} lượt, còn {left}; {per_call:.3f} giây/lượt, "
                        f"còn khoảng {left * per_call / 60:.0f} phút")
    finally:
        if f:
            f.close()
    return records


# --------------------------------------------------------------------------------------
# Tổng hợp và đo thiên lệch vị trí
# --------------------------------------------------------------------------------------

def p_original(rec: dict) -> np.ndarray:
    """Đưa phân phối trên vị trí hiển thị về phân phối trên phương án gốc."""
    p = np.zeros(len(LETTERS))
    for pos, orig in enumerate(rec["perm"]):
        p[orig] = rec["p_pos"][pos]
    return p


def debiased_probs(records: Sequence[dict]) -> dict:
    """Xác suất khử thiên lệch cho từng câu: trung bình p̂ trên các hoán vị,
    tính trong không gian phương án gốc. Đây là p̂(y | x) dùng cho conformal ở A2."""
    by_q = defaultdict(list)
    for r in records:
        by_q[r["id"]].append(p_original(r))
    return {qid: np.mean(ps, axis=0) for qid, ps in by_q.items()}


def chi2_sf_df3(x: float) -> float:
    """Xác suất đuôi phải của phân phối khi-bình-phương 3 bậc tự do (dạng đóng)."""
    if x <= 0:
        return 1.0
    return math.erfc(math.sqrt(x / 2)) + math.sqrt(2 * x / math.pi) * math.exp(-x / 2)


def summarize(records: Sequence[dict]) -> dict:
    """Tổng hợp độ chính xác và các thước đo thiên lệch vị trí.

    Các thước đo thiên lệch chỉ tính trên những câu được chấm đủ mọi hoán vị
    (bỏ câu shuffle_ok=False), vì chỉ khi đó thiết kế mới cân bằng.

    Thước đo:
      acc_per_perm      độ chính xác theo từng hoán vị; mô hình không thiên lệch thì gần bằng nhau
      acc_mean/acc_std  trung bình và độ lệch chuẩn của độ chính xác qua các hoán vị
      acc_debiased      độ chính xác khi dự đoán bằng xác suất trung bình qua các hoán vị
      consistency       tỉ lệ câu mà mô hình chọn CÙNG một nội dung phương án ở mọi hoán vị
      pred_pos_freq     tần suất mô hình chọn vị trí A, B, C, D
      gold_pos_freq     tần suất đáp án đúng nằm ở A, B, C, D (thiết kế cân bằng thì đều 0,25)
      mean_p_pos        xác suất trung bình mô hình đặt lên từng vị trí
      acc_by_gold_pos   độ chính xác khi đáp án đúng nằm ở A, B, C, D
      chi2, chi2_p      kiểm định tần suất chọn vị trí so với phân phối đều (3 bậc tự do).
                        Giá trị p chỉ là xấp xỉ vì các lượt chấm của cùng một câu không độc lập.
    """
    n_letters = len(LETTERS)
    by_q = defaultdict(list)
    for r in records:
        by_q[r["id"]].append(r)
    if not by_q:
        raise ValueError("Không có bản ghi nào")

    n_perms = max(len(v) for v in by_q.values())
    full = {qid: v for qid, v in by_q.items() if len(v) == n_perms}   # câu đủ mọi hoán vị
    full_records = [r for v in full.values() for r in v]

    # ---- Độ chính xác theo từng hoán vị ----
    by_perm = defaultdict(list)
    for r in full_records:
        by_perm[tuple(r["perm"])].append(r["correct"])
    acc_per_perm = {"".join(LETTERS[i] for i in p): float(np.mean(v)) for p, v in sorted(by_perm.items())}
    accs = np.array(list(acc_per_perm.values()))

    # ---- Độ chính xác khử thiên lệch và tính nhất quán ----
    gold = {qid: v[0]["gold_orig"] for qid, v in full.items()}
    p_bar = debiased_probs(full_records)
    acc_debiased = float(np.mean([int(np.argmax(p_bar[qid])) == gold[qid] for qid in full]))
    consistency = float(np.mean([len({r["pred_orig"] for r in v}) == 1 for v in full.values()]))

    # ---- Thiên lệch vị trí ----
    n = len(full_records)
    pred_counts = np.bincount([r["pred_pos"] for r in full_records], minlength=n_letters)
    gold_counts = np.bincount([r["gold_pos"] for r in full_records], minlength=n_letters)
    mean_p_pos = np.mean([r["p_pos"] for r in full_records], axis=0)

    acc_by_gold_pos = []
    for pos in range(n_letters):
        v = [r["correct"] for r in full_records if r["gold_pos"] == pos]
        acc_by_gold_pos.append(float(np.mean(v)) if v else float("nan"))

    expected = n / n_letters
    chi2 = float(((pred_counts - expected) ** 2 / expected).sum())
    balanced = bool(np.all(gold_counts == gold_counts[0]))

    return {
        "n_questions": len(by_q),
        "n_questions_full": len(full),
        "n_excluded_from_bias": len(by_q) - len(full),
        "n_perms": n_perms,
        "n_records": n,
        "acc_identity": float(np.mean([
            r["correct"] for r in records if tuple(r["perm"]) == IDENTITY
        ])) if any(tuple(r["perm"]) == IDENTITY for r in records) else float("nan"),
        "acc_per_perm": acc_per_perm,
        "acc_mean": float(accs.mean()),
        "acc_std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
        "acc_debiased": acc_debiased,
        "consistency": consistency,
        "pred_pos_freq": [float(x) for x in pred_counts / n],
        "gold_pos_freq": [float(x) for x in gold_counts / n],
        "balanced_design": balanced,
        "mean_p_pos": [float(x) for x in mean_p_pos],
        "acc_by_gold_pos": acc_by_gold_pos,
        "acc_gold_pos_spread": float(np.nanmax(acc_by_gold_pos) - np.nanmin(acc_by_gold_pos)),
        "chi2": chi2,
        "chi2_p": chi2_sf_df3(chi2),
        "mean_mass": float(np.mean([r["mass"] for r in full_records])),
        "min_mass": float(np.min([r["mass"] for r in full_records])),
    }
