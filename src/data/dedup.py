"""D1 – Tìm câu hỏi trùng nhau.

Vì sao phải làm: cùng một câu có thể xuất hiện nhiều lần (hai nguồn cùng gõ lại một đề; các mã
đề của một môn dùng chung câu hỏi, chỉ đảo thứ tự phương án). Nếu để nguyên, cỡ mẫu bị thổi
phồng, khoảng tin cậy hẹp giả tạo, và cùng một câu có thể rơi vào cả tập hiệu chuẩn lẫn tập
kiểm tra của conformal.

Ba mức, từ chắc chắn đến nghi ngờ:
  1. Trùng nguồn gốc: cùng `id` (cùng kỳ thi, năm, loại đề, môn, mã đề, số câu) dù gõ khác nhau.
     Giữ bản của nguồn ưu tiên hơn, bản còn lại bị loại.
  2. Trùng nội dung: cùng mã băm sau khi chuẩn hóa mạnh, không phụ thuộc thứ tự phương án.
     Giữ cả hai dòng nhưng dòng sau mang `dup_of` và không vào đánh giá chính.
  3. Gần giống: độ tương tự Jaccard trên bộ 4 ký tự liên tiếp vượt ngưỡng. Chỉ gắn nhãn
     `near_dup_of`, KHÔNG tự loại: hai mã đề Toán thường chỉ khác con số, là hai câu khác nhau.

Tệp này chỉ dùng thư viện chuẩn.
"""

from __future__ import annotations

import hashlib
import re
import unicodedata
import zlib
from collections import defaultdict

from .schema import LETTERS

# Nguồn đứng trước được giữ lại khi hai nguồn có cùng một câu
SOURCE_PRIORITY = ("tu_so_hoa", "ViGEText_17to23", "VNHSGE")

_TEX_SPACING = re.compile(r"\\(?:(?:left|right|displaystyle|limits|quad)(?![a-z])|[,;:! ])")
_NOISE = re.compile(r"[\s$\\{}\"'“”‘’]+")


def dedup_text(s: str) -> str:
    """Chuẩn hóa mạnh, CHỈ dùng để so trùng (không dùng để lưu).

    Bỏ dấu tiếng Việt, hoa thường, khoảng trắng, ký hiệu bao công thức. Bỏ dấu giúp hai cách
    đặt dấu thanh ("hoà" và "hòa") cho cùng một kết quả.
    """
    s = unicodedata.normalize("NFD", s.casefold())
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).replace("đ", "d")
    s = _TEX_SPACING.sub("", s)
    s = _NOISE.sub("", s)
    return s.rstrip(".,;:")


def _full_question(rec: dict) -> str:
    return f"{rec.get('context', '')}\n{rec['question']}"


def content_key(rec: dict) -> str:
    """Mã băm nội dung, không đổi khi đảo thứ tự phương án."""
    parts = [dedup_text(_full_question(rec))] + sorted(dedup_text(o) for o in rec["options"])
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]


def _rank(rec: dict) -> tuple:
    """Thứ tự ưu tiên giữ lại: đề chính thức trước, rồi tới nguồn ưu tiên, rồi id nhỏ hơn."""
    src = rec.get("source", "")
    src_rank = SOURCE_PRIORITY.index(src) if src in SOURCE_PRIORITY else len(SOURCE_PRIORITY)
    return (0 if rec.get("exam_kind") == "chinh_thuc" else 1, src_rank, rec["id"])


def answers_agree(a: dict, b: dict) -> bool:
    """Hai bản gõ của cùng một câu có chỉ cùng một đáp án không.

    So theo NỘI DUNG của phương án được chọn chứ không chỉ theo chữ cái, vì hai nguồn đôi khi
    xếp phương án khác thứ tự (đề in hai cột, người gõ đọc theo hàng hoặc theo cột).
    Khi nội dung không so được vì công thức gõ khác kiểu, quay về so chữ cái; nhưng nếu đáp án
    của nguồn này lại trùng nội dung với một phương án KHÁC của nguồn kia thì coi là mâu thuẫn.
    """
    ia, ib = LETTERS.index(a["answer"]), LETTERS.index(b["answer"])
    oa = [dedup_text(o) for o in a["options"]]
    ob = [dedup_text(o) for o in b["options"]]
    if oa[ia] == ob[ib]:
        return True
    if ia != ib:
        return False
    return oa[ia] not in ob and ob[ib] not in oa


def resolve_provenance(records: list):
    """Mức 1: với mỗi `id` chỉ giữ một bản ghi. Trả về (giữ lại, bị loại kèm lý do, đối chiếu).

    Hai nguồn gõ lại cùng một câu một cách độc lập, nên đây cũng là phép đối chiếu chéo:
      - hai bản cùng đáp án: giữ bản của nguồn ưu tiên và gắn `cross_checked = True`;
      - hai bản KHÁC đáp án: ít nhất một bản sai mà không biết bản nào, nên loại cả hai, chờ
        người đối chiếu với đáp án chính thức của Bộ.
    `đối chiếu` đếm số câu có ở nhiều nguồn và số câu mâu thuẫn, dùng cho datasheet.
    """
    by_id = defaultdict(list)
    for r in records:
        by_id[r["id"]].append(r)
    kept, dropped = [], []
    check = {"n_shared": 0, "n_answer_conflict": 0}
    for group in by_id.values():
        group.sort(key=_rank)
        first = group[0]
        if len(group) > 1:
            check["n_shared"] += 1
        if not all(answers_agree(first, r) for r in group[1:]):
            check["n_answer_conflict"] += 1
            detail = ", ".join(f"{r['source']}: {r['answer']}" for r in group)
            dropped += [(r, f"các nguồn ghi đáp án khác nhau ({detail})") for r in group]
            continue
        first["cross_checked"] = len({r["source"] for r in group}) > 1
        kept.append(first)
        for r in group[1:]:
            dropped.append((r, f"trùng nguồn gốc với bản của {first['source']}"))
    return kept, dropped, check


def mark_exact_duplicates(records: list) -> int:
    """Mức 2: gắn `content_key` và `dup_of` tại chỗ. Trả về số bản ghi bị đánh dấu trùng."""
    groups = defaultdict(list)
    for r in records:
        r["content_key"] = content_key(r)
        r["dup_of"] = ""
        groups[r["content_key"]].append(r)
    n = 0
    for group in groups.values():
        group.sort(key=_rank)
        for r in group[1:]:
            r["dup_of"] = group[0]["id"]
            n += 1
    return n


def _shingles(rec: dict, k: int = 4) -> frozenset:
    # Không tính ngữ cảnh dùng chung: hai câu khác nhau của cùng một đoạn đọc hiểu (hoặc cùng
    # một chỉ dẫn dài) sẽ bị coi là gần giống chỉ vì phần chung đó.
    body = rec["question"] if rec["question"].strip() else rec.get("context", "")
    s = dedup_text(body) + "|" + "|".join(sorted(dedup_text(o) for o in rec["options"]))
    return frozenset(s[i: i + k] for i in range(max(1, len(s) - k + 1)))


def mark_near_duplicates(records: list, threshold: float = 0.85, sketch: int = 8,
                         max_bucket: int = 400) -> int:
    """Mức 3: gắn `near_dup_of` tại chỗ cho các câu chưa bị đánh dấu trùng. Trả về số cụm.

    Để khỏi so mọi cặp, mỗi câu được đại diện bằng `sketch` giá trị băm nhỏ nhất của các bộ
    4 ký tự. Hai câu gần giống nhau gần như chắc chắn chung ít nhất một giá trị, nên chỉ
    cần so các cặp cùng môn rơi vào cùng một "ngăn". Băm bằng CRC32 để kết quả tái lập được
    (hàm `hash` của Python đổi giữa các lần chạy).
    """
    cands = [r for r in records if not r.get("dup_of")]
    sh = {r["id"]: _shingles(r) for r in cands}
    buckets = defaultdict(list)
    for r in cands:
        hashes = sorted(zlib.crc32(x.encode("utf-8")) for x in sh[r["id"]])[:sketch]
        for h in hashes:
            buckets[(r["subject"], h)].append(r["id"])

    parent = {r["id"]: r["id"] for r in cands}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    checked = set()
    for ids in buckets.values():
        if len(ids) > max_bucket:          # ngăn quá đông là do cụm từ phổ biến, bỏ qua
            continue
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                pair = (ids[i], ids[j])
                if pair in checked:
                    continue
                checked.add(pair)
                a, b = sh[ids[i]], sh[ids[j]]
                inter = len(a & b)
                if inter and inter / (len(a) + len(b) - inter) >= threshold:
                    parent[find(ids[i])] = find(ids[j])

    clusters = defaultdict(list)
    by_id = {r["id"]: r for r in cands}
    for rid in parent:
        clusters[find(rid)].append(by_id[rid])
    n_clusters = 0
    for r in cands:
        r["near_dup_of"] = ""
    for group in clusters.values():
        if len(group) < 2:
            continue
        n_clusters += 1
        group.sort(key=_rank)
        for r in group[1:]:
            r["near_dup_of"] = group[0]["id"]
    return n_clusters
