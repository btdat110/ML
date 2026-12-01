"""Mở đầu và kết luận của báo cáo không được chứa con số nào vắng mặt trong các mục A–D.

Hai tệp report/sections/00_mo_dau.tex và 99_ket_luan.tex chỉ nhắc lại kết quả của các mục khác; các mục đó đã có
test dò số riêng. Test này bắt lỗi gõ số khi nhắc lại: mỗi con số (trừ số nguyên nhỏ, năm, và số trong \\ref) phải
xuất hiện nguyên dạng trong ít nhất một mục A–D (thân bài hoặc phụ lục).

Chạy:  python -m pytest tests/test_report_khung.py -q
"""

import re

import pytest

from tests.test_part_c import SECTIONS, tex
from tests.test_report_d2 import body

NUMBER = re.compile(r"\d+(?:\\,\d{3})*(?:\{,\}\d+)?")
FRAME = ("00_mo_dau.tex", "99_ket_luan.tex")
ALLOWED = {str(y) for y in range(2015, 2027)} | {"12"}          # năm; seed 12 (ghi ở phần cách làm việc của mọi mục)


def numbers(text: str) -> set:
    text = re.sub(r"\\(ref|label)\{[^}]*\}", " ", text)
    text = re.sub(r"[A-Za-z]+\d[\w.\-]*", " ", text)            # tên như Qwen3.5-0.8B, FP16, INT8, T4, E2B
    return set(NUMBER.findall(text))


@pytest.mark.parametrize("name", FRAME)
def test_frame_numbers_come_from_sections(name):
    if not SECTIONS.exists():
        pytest.skip("Không có thư mục report/sections")
    pool = set()
    for path in sorted(SECTIONS.glob("[A-D]*.tex")):
        pool |= numbers(body(tex(path.name)))
    mine = numbers(body(tex(name)))
    strange = sorted(n for n in mine if n not in pool and n not in ALLOWED and not (n.isdigit() and int(n) <= 10))
    assert not strange, f"{name}: các số không có trong mục A–D nào: {strange}"


def test_no_placeholder_left_in_the_report():
    """Từ 30/11/2026 báo cáo không còn chỗ chờ nào: bìa, thân bài và phụ lục đều đã điền."""
    if not SECTIONS.exists():
        pytest.skip("Không có thư mục report/sections")
    report = SECTIONS.parent
    files = [report / "main.tex", *sorted(SECTIONS.glob("*.tex")), *sorted((report / "appendix").glob("*.tex"))]
    left = [p.name for p in files if any(s in body(p.read_text(encoding="utf-8")) for s in ("[NHÓM ĐIỀN", "[CHỜ"))]
    assert not left, f"còn chỗ chờ trong: {left}"
    cover = body((report / "main.tex").read_text(encoding="utf-8"))
    for s in ("TRƯỜNG ĐẠI HỌC GIAO THÔNG VẬN TẢI", "KHOA ĐÀO TẠO QUỐC TẾ", "MÔN HỌC : HỌC MÁY CƠ BẢN", "GIẢNG VIÊN : TS. PHẠM VĂN KHÁNH",
              "LỚP : CNTTVA 1 - K64", "NHÓM 10 : & \\mdseries ĐINH VĂN VIỆT HOÀNG", "ĐINH VĂN VIỆT HOÀNG & \\mdseries 232631003", "BÙI TRỌNG ĐẠT       & \\mdseries 232630981",
              "NGUYỄN VĂN NHẪN     & \\mdseries 232631037", "HÀ NỘI, THÁNG 12 NĂM 2026"):
        assert s in cover, s
    assert (report / "hinh" / "logo_utc.png").exists()
