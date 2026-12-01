"""Việc rút gọn báo cáo (30/11/2026) không được làm mất nội dung hay sinh số lạ.

Chạy lại các phép kiểm của tools/kiem_rut_gon.py cho từng mục: mỗi dòng của bản đầy đủ
(report/sections_day_du_2026-11-30/) phải còn nguyên ở thân bài (report/sections/) hoặc ở phụ lục (report/appendix/);
con số trong các dòng mới của thân bài phải có trong bản đầy đủ của chính mục đó; nhãn không trùng; thân bài không
\\ref sang phụ lục. Vài dòng được sửa có chủ ý (bảng SUA_CO_CHU_Y của công cụ); phần viết thêm vào phụ lục sau khi rút gọn ghi ở bảng VIET_THEM; lệnh \\cite được bỏ qua khi so dòng. Thiếu thư mục nào thì bỏ qua.

Chạy:  python -m pytest tests/test_rut_gon.py -q
"""

import importlib.util
import re
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
TOOL = REPO / "tools" / "kiem_rut_gon.py"
def _tool():
    spec = importlib.util.spec_from_file_location("kiem_rut_gon", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sections():
    k = _tool() if TOOL.exists() else None
    if k is None or not k.DAY_DU.exists() or not k.THAN.exists():
        return []
    return sorted(p.stem for p in k.DAY_DU.glob("*.tex"))


@pytest.mark.parametrize("name", _sections() or [None])
def test_nothing_lost_when_trimming(name):
    if name is None:
        pytest.skip("Không có bản đầy đủ hoặc thư mục report: bỏ qua")
    k = _tool()
    full, main, appendix = k.dong(k.DAY_DU / f"{name}.tex"), k.dong(k.THAN / f"{name}.tex"), k.dong(k.PHU_LUC / f"{name}.tex")
    lost = [l for l, n in (Counter(full) - (Counter(main) + Counter(appendix))).items() if not k.CAU_TRUC.match(l) for _ in range(n)]
    phrases, allowed = k.SUA_CO_CHU_Y.get(name, ((), set()))
    if phrases:
        assert len(lost) == len(phrases) and all(any(ph in l for l in lost) for ph in phrases), \
            f"{name}: chỉ được sửa đúng các dòng đã định: {lost}"
        lost = []
    assert not lost, f"{name}: {len(lost)} dòng của bản đầy đủ không còn ở thân bài lẫn phụ lục: {lost[:3]}"
    pool = k.so_trong("\n".join(full)) | allowed
    if name in k.VIET_THEM:
        # Phần viết thêm vào phụ lục sau khi rút gọn (có test dò số riêng): số của nó được coi là số gốc, nên câu
        # tóm tắt ở thân bài vẫn bị bắt nếu ghi một số không có trong phần đó.
        start = appendix.index(k.VIET_THEM[name]) - 1
        assert appendix[start].startswith("\\subsection"), f"{name}: nhãn của phần viết thêm phải đứng ngay sau \\subsection"
        assert not any(l in set(full) for l in appendix[start:] if not k.CAU_TRUC.match(l)), f"{name}: phần viết thêm lẫn dòng của bản đầy đủ"
        pool |= k.so_trong("\n".join(appendix[start:]))
    new_lines = [l for l in main + appendix if l not in set(full)]
    strange = sorted({s for l in new_lines for s in k.so_trong(l) if s not in pool and not (s.isdigit() and int(s) <= 12)})
    assert not strange, f"{name}: dòng mới có con số không có trong bản đầy đủ: {strange}"
    labels = lambda ls: set(re.findall(r"\\label\{([^}]*)\}", "\n".join(ls)))
    assert not labels(main) & labels(appendix), f"{name}: nhãn trùng giữa thân bài và phụ lục"
    refs = set(re.findall(r"\\ref\{([^}]*)\}", "\n".join(main)))
    assert not refs & labels(appendix), f"{name}: thân bài \\ref tới nhãn nằm ở phụ lục"
