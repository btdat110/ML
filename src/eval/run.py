"""Lượt chấm chính (A1 trên dữ liệu thật, đầu vào của A2, D3, D5): chấm một bộ câu hỏi bằng một mô
hình, lưu dần, chạy tiếp được sau khi Colab ngắt phiên, và ghi lại điều kiện chạy.

Tệp này chỉ dùng NumPy và thư viện chuẩn (qua src/eval/mcq.py) nên kiểm thử được bằng mô hình giả.

Mỗi lượt chạy tên `name` sinh ba tệp trong `out_dir`:

    <name>.jsonl              mỗi dòng một lượt chấm (câu hỏi, hoán vị); ghi nối ngay khi chấm xong
    <name>__cau_hoi.json      dấu vân tay nội dung của từng câu đã đưa vào lượt chạy
    <name>__trang_thai.json   tiến độ, và điều kiện chạy của TỪNG phiên (mô hình, phiên bản thư viện, ...)

Vì sao cần dấu vân tay: bộ dữ liệu sẽ được dựng lại khi nhóm gõ thêm đề. Câu mới thì chỉ việc chấm
thêm. Nhưng nếu nội dung của một câu ĐÃ CHẤM bị sửa (cùng id, khác chữ) thì kết quả cũ không còn ứng
với câu hỏi hiện tại: lượt chạy sau phát hiện điều đó qua dấu vân tay, xóa kết quả cũ của đúng các
câu ấy rồi chấm lại, thay vì âm thầm trộn hai phiên bản dữ liệu.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import random
import time
from pathlib import Path
from typing import Callable, Optional, Sequence

from .mcq import IDENTITY, MCQ, evaluate, expected_records, format_prompt, read_records


def file_sha256(path) -> str:
    """Mã băm SHA-256 của một tệp, để ghi lại chính xác tệp dữ liệu nào đã được dùng."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def question_fingerprint(q: MCQ) -> str:
    """Dấu vân tay của mọi thứ quyết định prompt và cách chấm một câu: đề bài, bốn phương án,
    đáp án, và việc câu có được hoán vị hay không."""
    payload = json.dumps([q.question, list(q.options), q.answer, q.shuffle_ok], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def prompt_format_id() -> str:
    """Dấu vân tay của CÁCH DỰNG PROMPT (lời dẫn, cách ghi nhãn phương án), lấy trên một câu hỏi cố
    định. Nếu ai đó sửa lời dẫn trong format_prompt thì giá trị này đổi, và lượt chạy cũ không được
    phép chấm tiếp bằng prompt mới."""
    sample = MCQ(id="mau", question="Câu hỏi mẫu?", options=("một", "hai", "ba", "bốn"), answer=0)
    return hashlib.sha256(format_prompt(sample).encode("utf-8")).hexdigest()[:12]


def fixed_order(questions: Sequence[MCQ], seed: int = 12) -> list:
    """Xáo câu hỏi theo một thứ tự cố định, chỉ phụ thuộc seed và tập id (không phụ thuộc thứ tự
    trong tệp). Nhờ vậy 100 câu đầu là một mẫu ngẫu nhiên của cả bộ, dùng được để chạy thử, và
    kết quả dở dang ở bất kỳ lúc nào cũng là mẫu ngẫu nhiên chứ không dồn vào một môn."""
    ordered = sorted(questions, key=lambda q: q.id)
    random.Random(seed).shuffle(ordered)
    return ordered


def _write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)                       # đổi tên là thao tác nguyên tử: không có tệp ghi dở


def _read_json(path: Path, default):
    if not path.exists():
        return default
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except json.JSONDecodeError:
        return default


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _check_protocol(name: str, earlier: Optional[dict], protocol: dict) -> None:
    if earlier is not None and earlier != protocol:
        changed = sorted(k for k in set(earlier) | set(protocol) if earlier.get(k) != protocol.get(k))
        raise ValueError(
            f"Lượt chạy '{name}' đã được chấm với cách chấm khác (khác ở: {', '.join(changed)}). "
            "Đặt tên lượt chạy khác để không trộn hai cách chấm vào cùng một tệp.")


def assert_same_protocol(name: str, protocol: dict, out_dir) -> None:
    """Báo lỗi nếu lượt chạy `name` đã tồn tại với cách chấm khác `protocol`. Gọi trước khi dùng
    lại kết quả cũ, kể cả khi lượt chạy đã chấm xong và không cần tải mô hình."""
    state = _read_json(Path(out_dir) / f"{name}__trang_thai.json", {})
    _check_protocol(name, state.get("protocol"), protocol)


def run_scoring(name: str, questions: Sequence[MCQ], scorer, perms: Sequence[Sequence[int]], out_dir,
                max_seconds: Optional[float] = None, log_every: int = 200, meta: Optional[dict] = None,
                protocol: Optional[dict] = None, log: Callable = print) -> tuple:
    """Chấm `questions` (theo đúng thứ tự được đưa vào) và trả về (bản ghi, trạng thái).

    - Gọi lại với cùng `name` thì chỉ chấm phần còn thiếu. Đưa vào nhiều câu hơn lần trước (ví dụ
      chạy thử 100 câu rồi chạy cả bộ) thì phần đã chấm được dùng lại.
    - `max_seconds`: dừng êm sau chừng đó giây; trạng thái trả về có complete = False.
    - `meta`: điều kiện chạy của phiên này (mô hình, chế độ số học, phiên bản thư viện, mã băm tệp
      dữ liệu, ...), được ghi vào tệp trạng thái.
    - `protocol`: những thứ quyết định CON SỐ được chấm ra (mô hình, chế độ số học, kiểu hoán vị,
      tiền tố trả lời, cách dựng prompt). Phiên đầu ghi lại; các phiên sau phải đưa vào đúng như
      vậy, nếu khác thì báo lỗi thay vì trộn hai cách chấm vào cùng một tệp. Muốn đổi cách chấm thì
      đặt `name` khác.
    - Bản ghi trả về chỉ gồm các câu trong `questions`.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records_path = out_dir / f"{name}.jsonl"
    prints_path = out_dir / f"{name}__cau_hoi.json"
    state_path = out_dir / f"{name}__trang_thai.json"
    questions = list(questions)
    if len({q.id for q in questions}) != len(questions):
        raise ValueError("Có id câu hỏi bị trùng trong danh sách đưa vào")

    # ---- Cách chấm của lượt chạy này phải giống mọi phiên trước ----
    state = _read_json(state_path, {"name": name, "sessions": []})
    if protocol is not None:
        _check_protocol(name, state.get("protocol"), protocol)
        state["protocol"] = protocol

    # ---- Phát hiện câu đã chấm nhưng nội dung đã đổi; xóa kết quả cũ của các câu đó ----
    current = {q.id: question_fingerprint(q) for q in questions}
    known = _read_json(prints_path, {})
    stale = sorted(qid for qid, fp in current.items() if qid in known and known[qid] != fp)
    if stale:
        kept = [r for r in read_records(records_path) if r["id"] not in set(stale)]
        tmp = records_path.with_name(records_path.name + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, records_path)
        log(f"  {len(stale)} câu đã chấm có nội dung thay đổi: đã xóa kết quả cũ, sẽ chấm lại "
            f"(ví dụ: {', '.join(stale[:3])})")
    # Ghi dấu vân tay TRƯỚC khi chấm: nếu phiên bị ngắt giữa chừng thì phần đã chấm vẫn kiểm được
    _write_json_atomic(prints_path, {**known, **current})

    # ---- Chấm ----
    n_before = sum(1 for r in read_records(records_path) if r["id"] in current)
    started_at, t0 = _now(), time.monotonic()
    all_records = evaluate(questions, scorer, perms, out_path=records_path, log_every=log_every,
                           log=log, max_seconds=max_seconds)
    seconds = time.monotonic() - t0
    records = [r for r in all_records if r["id"] in current]
    n_new = len(records) - n_before
    n_expected = expected_records(questions, perms)

    # ---- Trạng thái ----
    state["sessions"].append({
        "started_at": started_at, "ended_at": _now(), "n_questions_requested": len(questions),
        "n_new_records": n_new, "seconds": round(seconds, 2),
        "seconds_per_record": round(seconds / n_new, 4) if n_new else None,
        "n_rescored_questions": len(stale), "meta": meta or {},
    })
    state.update({
        "n_questions": len(questions), "n_records": len(records), "n_expected": n_expected,
        "complete": len(records) == n_expected,
        # bản ghi của câu không còn trong danh sách (ví dụ câu bị loại khi dựng lại dữ liệu)
        "n_other_records": len(all_records) - len(records),
        "updated_at": _now(),
    })
    _write_json_atomic(state_path, state)
    return records, state


def load_run_records(name: str, questions: Sequence[MCQ], out_dir) -> list:
    """Đọc lại kết quả đã lưu của lượt chạy `name`, chỉ lấy các câu có trong `questions`."""
    ids = {q.id for q in questions}
    return [r for r in read_records(Path(out_dir) / f"{name}.jsonl") if r["id"] in ids]


def is_complete(name: str, questions: Sequence[MCQ], perms: Sequence[Sequence[int]], out_dir) -> bool:
    """Lượt chạy `name` đã có đủ kết quả cho `questions`, đúng với nội dung hiện tại của chúng, hay chưa.
    Không cần mô hình: dùng để khỏi tải lại một mô hình đã chấm xong."""
    out_dir = Path(out_dir)
    known = _read_json(out_dir / f"{name}__cau_hoi.json", {})
    if any(known.get(q.id) != question_fingerprint(q) for q in questions):
        return False
    done = {(r["id"], tuple(r["perm"])) for r in read_records(out_dir / f"{name}.jsonl")}
    return all((q.id, tuple(perm)) in done
               for q in questions for perm in (perms if q.shuffle_ok else [IDENTITY]))


def estimate_full_run(state: dict, n_expected_full: int) -> Optional[dict]:
    """Từ phiên vừa chạy, ước lượng thời gian để chấm đủ `n_expected_full` lượt.
    Trả về None nếu phiên đó không chấm thêm lượt nào (không có số đo thời gian)."""
    last = state["sessions"][-1]
    per = last["seconds_per_record"]
    if not per:
        return None
    left = max(n_expected_full - state["n_records"], 0)
    return {"seconds_per_record": per, "records_left": left, "minutes_left": left * per / 60}
