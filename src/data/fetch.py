"""D1 – Kiểm tra robots.txt và tải dữ liệu thô có kiểm soát.

Đề bài yêu cầu tuân thủ robots.txt và điều khoản sử dụng. Tệp này làm ba việc:
  1. `RobotsRules`: đọc robots.txt và trả lời "đường dẫn này có được phép tải tự động không".
     Tự cài vì robots.txt của moet.gov.vn cấm tệp PDF bằng luật có ký tự đại diện
     (`Disallow: /*.pdf$`), mà `urllib.robotparser` chỉ hiểu `*` và `$` ở các bản Python mới
     (bản 3.14.5 trên máy cá nhân có hỗ trợ); bản cũ hơn so khớp theo tiền tố và sẽ trả lời
     "được phép". Bản tự cài cho cùng một kết quả trên mọi phiên bản Python, và được đối
     chiếu với thư viện chuẩn trong tests/test_data.py.
  2. `polite_download`: chỉ tải khi robots.txt cho phép, có khoảng nghỉ giữa các lượt, và
     ghi lại nhật ký (URL, thời điểm, mã băm) để datasheet truy được nguồn của từng tệp.
  3. `fetch_vigetext`, `fetch_vnhsge`: tải hai bộ đã số hóa qua kênh mà chủ trang cung cấp
     cho chương trình (API của Hugging Face, lệnh git), không cào trang web.

Trang nào robots.txt cấm (ví dụ tệp PDF trên moet.gov.vn) thì người trong nhóm tự mở trình
duyệt tải về, rồi ghi nguồn vào tệp đề gõ tay. robots.txt chỉ ràng buộc chương trình tự động.

Chạy:  python -m src.data.fetch vigetext --raw data/raw
       python -m src.data.fetch vnhsge   --raw data/raw
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import ssl
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# Tên chương trình gửi kèm mỗi yêu cầu. Không chứa thông tin cá nhân.
USER_AGENT = "edu-research-fetch/0.1"


# --------------------------------------------------------------------------------------
# robots.txt
# --------------------------------------------------------------------------------------

def _pattern_regex(pattern: str):
    """Đổi mẫu đường dẫn của robots.txt thành biểu thức chính quy.
    `*` khớp chuỗi bất kỳ; `$` ở cuối nghĩa là đường dẫn phải kết thúc tại đó."""
    anchored = pattern.endswith("$")
    if anchored:
        pattern = pattern[:-1]
    body = ".*".join(re.escape(part) for part in pattern.split("*"))
    return re.compile("^" + body + ("$" if anchored else ""))


class RobotsRules:
    """Luật của một tệp robots.txt (theo RFC 9309).

    Tệp gồm các nhóm; mỗi nhóm mở đầu bằng một hay nhiều dòng `User-agent`, theo sau là các
    dòng `Allow` / `Disallow`. Với một đường dẫn:
      - chọn nhóm có tên khớp chương trình của mình, không có thì dùng nhóm `*`;
      - trong nhóm, luật có mẫu DÀI NHẤT khớp đường dẫn sẽ quyết định; bằng nhau thì `Allow` thắng;
      - không luật nào khớp thì được phép.
    """

    def __init__(self, text: str):
        self.groups = []                     # [(danh sách tên, danh sách (allow, mẫu))]
        agents, rules, in_rules = [], [], False
        for line in text.lstrip("﻿").splitlines():
            line = line.split("#", 1)[0].strip()
            if ":" not in line:
                continue
            key, value = line.split(":", 1)
            key, value = key.strip().lower(), value.strip()
            if key == "user-agent":
                if in_rules:                 # gặp User-agent sau khi đã có luật: nhóm mới
                    self.groups.append((agents, rules))
                    agents, rules, in_rules = [], [], False
                agents.append(value.lower())
            elif key in ("allow", "disallow", "crawl-delay"):
                in_rules = True
                if agents and key != "crawl-delay":
                    rules.append((key == "allow", value))
        if agents:
            self.groups.append((agents, rules))

    def _rules_for(self, agent: str) -> list:
        agent = agent.lower()
        best_len, chosen = -1, []
        for agents, rules in self.groups:
            for name in agents:
                if name != "*" and name in agent:
                    if len(name) > best_len:
                        best_len, chosen = len(name), list(rules)
                    elif len(name) == best_len:
                        chosen += rules
        if best_len >= 0:
            return chosen
        return [r for agents, rules in self.groups if "*" in agents for r in rules]

    def allowed(self, path: str, agent: str = "*") -> tuple:
        """Trả về (được phép hay không, luật đã quyết định)."""
        if path == "/robots.txt":             # RFC 9309: chính tệp robots.txt luôn được phép đọc
            return True, "robots.txt luôn được phép"
        best = None                           # (độ dài mẫu, allow, mẫu)
        for allow, pattern in self._rules_for(agent):
            if not pattern:                   # "Disallow:" rỗng nghĩa là không cấm gì
                continue
            if _pattern_regex(pattern).match(path):
                cand = (len(pattern), allow, pattern)
                if best is None or cand[:2] > best[:2]:
                    best = cand
        if best is None:
            return True, "không có luật nào khớp"
        return best[1], f"{'Allow' if best[1] else 'Disallow'}: {best[2]}"


_ROBOTS_CACHE = {}


def _ssl_context():
    """Ngữ cảnh TLS có kiểm tra chứng chỉ. Dùng bộ chứng chỉ gốc của gói certifi nếu có, vì
    Python cài từ python.org trên macOS không tự có bộ chứng chỉ gốc. Không bao giờ tắt kiểm tra."""
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def robots_for(url: str, agent: str = USER_AGENT, timeout: int = 20) -> RobotsRules:
    """Tải robots.txt của máy chủ chứa `url` (mỗi máy chủ chỉ tải một lần).

    Theo RFC 9309: mã 4xx (không có tệp) coi như không cấm gì; lỗi mạng hoặc mã 5xx thì phải
    coi như cấm tất cả, nên hàm để lỗi nổi lên và không tải gì.
    """
    parts = urllib.parse.urlsplit(url)
    root = f"{parts.scheme}://{parts.netloc}"
    if root not in _ROBOTS_CACHE:
        req = urllib.request.Request(root + "/robots.txt", headers={"User-Agent": agent})
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
                text = resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as e:
            if not 400 <= e.code < 500:
                raise
            text = ""
        _ROBOTS_CACHE[root] = RobotsRules(text)
    return _ROBOTS_CACHE[root]


def check_url(url: str, agent: str = USER_AGENT) -> tuple:
    """(được phép hay không, luật quyết định) cho một URL đầy đủ."""
    parts = urllib.parse.urlsplit(url)
    path = parts.path or "/"
    if parts.query:
        path += "?" + parts.query
    return robots_for(url, agent).allowed(path, agent)


# --------------------------------------------------------------------------------------
# Tải có kiểm soát
# --------------------------------------------------------------------------------------

def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _log(manifest_path, row: dict) -> None:
    Path(manifest_path).parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _retry_wait(error, attempt: int, backoff: float, cap: float = 300.0) -> float:
    """Số giây phải chờ trước khi thử lại: theo tiêu đề Retry-After của máy chủ nếu có,
    không thì tăng gấp đôi sau mỗi lần (backoff, 2·backoff, 4·backoff, ...)."""
    try:
        wait = float(error.headers.get("Retry-After", ""))
    except (TypeError, ValueError):
        wait = 0.0
    return min(max(wait, backoff * 2 ** attempt), cap)


def polite_get(url: str, agent: str = USER_AGENT, delay: float = 2.0, timeout: int = 60,
               max_retries: int = 5, backoff: float = 15.0) -> bytes:
    """Tải một URL nếu robots.txt cho phép, rồi nghỉ `delay` giây.

    Khi máy chủ báo quá tải (mã 429 hoặc 503) thì chờ rồi thử lại, tối đa `max_retries` lần.
    Mọi lỗi khác được để nổi lên ngay.
    """
    ok, rule = check_url(url, agent)
    if not ok:
        raise PermissionError(f"robots.txt không cho phép tải {url} ({rule})")
    req = urllib.request.Request(url, headers={"User-Agent": agent})
    for attempt in range(max_retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as resp:
                data = resp.read()
            break
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503) or attempt == max_retries:
                raise
            time.sleep(_retry_wait(e, attempt, backoff))
    time.sleep(delay)
    return data


def polite_download(url: str, dest, manifest_path, agent: str = USER_AGENT, delay: float = 2.0) -> dict:
    """Tải `url` về `dest` và ghi một dòng nhật ký. Bỏ qua nếu tệp đã có."""
    dest = Path(dest)
    if dest.exists():
        return {"url": url, "path": str(dest), "skipped": True}
    data = polite_get(url, agent, delay)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    row = {
        "url": url, "path": str(dest), "bytes": len(data), "sha256": sha256_file(dest),
        "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "robots": check_url(url, agent)[1],
    }
    _log(manifest_path, row)
    return row


# --------------------------------------------------------------------------------------
# Hai bộ đã số hóa
# --------------------------------------------------------------------------------------

VIGE_ROWS_API = "https://datasets-server.huggingface.co/rows"
VIGE_DATASET = "uitnlp/ViGEText_17to23"
VNHSGE_GIT = "https://github.com/Xdao85/VNHSGE.git"


def fetch_vigetext(raw_dir, splits=("train", "validation", "test"), page: int = 100) -> dict:
    """Tải ViGEText_17to23 qua API đọc dòng của Hugging Face, lưu mỗi phần thành một tệp JSONL.

    Dùng API trả JSON nên không cần pandas hay pyarrow. Mỗi yêu cầu lấy tối đa 100 dòng.
    """
    out_dir = Path(raw_dir) / "vigetext"
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for split in splits:
        dest = out_dir / f"{split}.jsonl"
        if dest.exists():
            counts[split] = sum(1 for _ in open(dest, encoding="utf-8"))
            continue
        rows, offset, total = [], 0, None
        while total is None or offset < total:
            query = urllib.parse.urlencode({
                "dataset": VIGE_DATASET, "config": "default", "split": split,
                "offset": offset, "length": page,
            })
            payload = json.loads(polite_get(f"{VIGE_ROWS_API}?{query}", delay=2.0))
            total = payload["num_rows_total"]
            batch = [r["row"] for r in payload["rows"]]
            if not batch:
                break
            rows += batch
            offset += len(batch)
        if len(rows) != total:
            raise RuntimeError(f"{split}: nhận {len(rows)} dòng, nguồn báo có {total}")
        tmp = dest.with_suffix(".tmp")           # ghi tệp tạm rồi đổi tên, tránh tệp dở dang
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        tmp.replace(dest)
        counts[split] = len(rows)
        # Nhật ký đặt NGOÀI thư mục dữ liệu, để bước dựng không đọc nhầm nó thành câu hỏi
        _log(Path(raw_dir) / "vigetext_manifest.jsonl", {
            "source": VIGE_DATASET, "split": split, "rows": len(rows), "path": str(dest),
            "sha256": sha256_file(dest),
            "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        })
    return counts


def fetch_vnhsge(raw_dir) -> dict:
    """Lấy các tệp JSON đề của Bộ (tên bắt đầu bằng MET_) trong kho VNHSGE bằng git.

    Dùng "sparse checkout" để chỉ lấy các tệp cần (vài MB) thay vì cả kho có hình ảnh
    (khoảng 90 MB). Ghi lại mã commit để lần sau lấy đúng phiên bản này.
    """
    dest = Path(raw_dir) / "vnhsge"
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                        VNHSGE_GIT, str(dest)], check=True)
        subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "--no-cone",
                        "/README.md", "/Dataset/NOTES.md",
                        "/Dataset/VNHSGE-V/JSON format/**/MET_*.json"], check=True)
    commit = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"], check=True,
                            capture_output=True, text=True).stdout.strip()
    files = sorted(dest.rglob("MET_*.json"))
    info = {"source": VNHSGE_GIT, "commit": commit, "files": len(files),
            "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}
    _log(Path(raw_dir) / "vnhsge_manifest.jsonl", info)
    return info


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Tải dữ liệu thô cho D1")
    ap.add_argument("source", choices=["vigetext", "vnhsge"])
    ap.add_argument("--raw", default="data/raw", help="thư mục dữ liệu thô")
    args = ap.parse_args(argv)
    result = fetch_vigetext(args.raw) if args.source == "vigetext" else fetch_vnhsge(args.raw)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
