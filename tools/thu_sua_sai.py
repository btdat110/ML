# Thử sửa sai từng con số trong một tệp văn bản (model card, datasheet, requirements, mục báo cáo) để xem test dò số
# có bắt được không. Tệp thật KHÔNG bị đụng tới: script dựng một bản sao của repo trong thư mục tạm (chép tests/,
# tai_lap.py, requirements.txt, MODEL_CARD.md, README.md, data/DATASHEET.md, report/; liên kết phần còn lại), sửa
# một con số trong bản sao, chạy test, rồi trả bản sao về như cũ.
#
# Cách dùng (chạy từ thư mục gốc của repo, bằng môi trường có pytest và numpy):
#   python3 tools/thu_sua_sai.py MODEL_CARD.md tests/test_goi_tai_lap.py
#   python3 tools/thu_sua_sai.py data/DATASHEET.md tests/test_report_d1.py --tu "## 1. Mục đích" --den "### 3.5."
#   python3 tools/thu_sua_sai.py requirements.txt tests/test_goi_tai_lap.py --chi-ghim
# --tu / --den: chỉ sửa các số nằm giữa hai chuỗi này. --chi-ghim: chỉ sửa số đứng sau "==".
# Mỗi con số được sửa một lần: chữ số cuối tăng 1 (9 thành 8). Bỏ qua những chỗ không phải số liệu: nội dung trong
# `...` (tên tệp, mã băm), dòng tiêu đề, tên mô hình và chế độ, số mục, năm, ngày tháng (trừ khi dùng --chi-ghim).
# In ra các con số sửa mà test KHÔNG bắt được, kèm dòng chứa nó.
import os, re, shutil, subprocess, sys, tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CHEP = ["tests", "tai_lap.py", "requirements.txt", "MODEL_CARD.md", "README.md", "report"]

tham_so = sys.argv[1:]
def lay_co(ten):
    if ten in tham_so:
        i = tham_so.index(ten); gia_tri = tham_so[i + 1]; del tham_so[i:i + 2]; return gia_tri
    return None
tu, den = lay_co("--tu"), lay_co("--den")
chi_ghim = "--chi-ghim" in tham_so
tham_so = [t for t in tham_so if t != "--chi-ghim"]
tep, cac_test = tham_so[0], tham_so[1:]

tam = Path(tempfile.mkdtemp(prefix="thu_sua_sai_"))
for ten in CHEP:
    nguon = REPO / ten
    if nguon.is_dir():
        shutil.copytree(nguon, tam / ten, ignore=shutil.ignore_patterns("__pycache__", "*.pdf"))
    elif nguon.exists():
        shutil.copy(nguon, tam / ten)
(tam / "data").mkdir()
for p in (REPO / "data").iterdir():
    if p.name == "DATASHEET.md":
        shutil.copy(p, tam / "data" / p.name)
    else:
        os.symlink(p, tam / "data" / p.name)
for ten in ("src", "notebooks", "tools"):
    os.symlink(REPO / ten, tam / ten)

dich = tam / tep
goc = dich.read_text(encoding="utf-8")
dau = goc.index(tu) if tu else 0
cuoi = goc.index(den, dau) if den else len(goc)
if chi_ghim:
    vi_tri = [(m.start(1), m.end(1)) for m in re.finditer(r"==(\d+(?:\.\d+)*)", goc)]
else:
    # Không phải số liệu: nội dung trong `...`, dòng tiêu đề, tên mô hình và chế độ, số mục, năm, ngày tháng
    BO = (r"`[^`\n]*`|^#.*$|Qwen3\.5(?:-0\.8B|-4B)?|Gemma 4 E2B|INT[48]|FP16|\bT4\b|Apache-2\.0|Đề tài 12|Mục \d(?:\.\d)?|"
          r"\b[A-D]\d\b|D2\([abc]\)|\d{1,2}(?:–\d{1,2})?/\d{1,2}/\d{4}|\d{1,2}/\d{4}|\b20[12]\d\b")
    trong_ma = [(m.start(), m.end()) for m in re.finditer(BO, goc, re.M)]
    vi_tri = [(m.start(), m.end()) for m in re.finditer(r"\d+(?:[ ,]\d+)*", goc)
              if not any(a <= m.start() < b for a, b in trong_ma)]
vi_tri = [(a, b) for a, b in vi_tri if dau <= a < cuoi]

def chay():
    lenh = [sys.executable, "-m", "pytest", *cac_test, "-q", "-x", "-p", "no:cacheprovider"]
    return subprocess.run(lenh, cwd=tam, capture_output=True, text=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1")).returncode

assert chay() == 0, "test phải đạt trên bản chưa sửa"
sot = []
for n, (a, b) in enumerate(vi_tri, 1):
    so = goc[a:b]
    moi = so[:-1] + ("8" if so[-1] == "9" else str(int(so[-1]) + 1))
    dich.write_text(goc[:a] + moi + goc[b:], encoding="utf-8")
    if chay() == 0:
        dong = goc[goc.rfind("\n", 0, a) + 1:goc.find("\n", b)]
        sot.append((so, moi, dong.strip()[:150]))
    if n % 25 == 0:
        print(f"  … {n}/{len(vi_tri)} con số, sót {len(sot)}", flush=True)
dich.write_text(goc, encoding="utf-8")
for so, moi, dong in sot:
    print(f"  SÓT  {so} -> {moi}   | {dong}")
print(f"\n{tep}: sửa sai {len(vi_tri)} con số, test bắt được {len(vi_tri) - len(sot)}, sót {len(sot)}")
shutil.rmtree(tam)
