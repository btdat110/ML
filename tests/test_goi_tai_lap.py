"""Kiểm gói tái lập: requirements.txt, tai_lap.py, tools/tham_chieu_tai_lap.json và MODEL_CARD.md.

Bốn nhóm test:
  1. requirements.txt ghim đúng các phiên bản mà notebook đã ghi vào tệp kết quả, và trùng các dòng `pip install`
     của notebook;
  2. các hàm của tai_lap.py (so phiên bản, so cấu trúc JSON có dung sai, chạy một notebook trong thư mục làm việc)
     và bảng thứ tự chạy của nó khớp với notebook thật;
  3. tệp tham chiếu của bước `phan-tich` trùng các số đếm gốc mà test dò số của báo cáo đang dùng (D3, D2a, D2b, D5);
  4. MODEL_CARD.md: sáu bảng kết quả trùng từng ô với bảng của báo cáo, mọi con số khác đều có trong báo cáo, và
     thông tin về ba mô hình trùng siêu dữ liệu đã đọc từ Hugging Face.

Chạy:  python -m pytest tests/test_goi_tai_lap.py -q
(Test trong nhóm 3, 4 nhập hằng số từ các test dò số của báo cáo nên cần numpy như chúng.)
"""

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import tai_lap  # noqa: E402

# Môi trường do notebook ghi vào tệp kết quả (xem đầu requirements.txt): phiên GPU và phiên CPU của Colab
ENV_GPU = {"torch": "2.14.1", "transformers": "5.24.1", "bitsandbytes": "0.50.2", "flash-linear-attention": "0.6.0"}
ENV_CPU = {"numpy": "2.4.6", "pandas": "2.2.3", "scipy": "1.16.3", "statsmodels": "0.15.0", "mapie": "1.6.0"}
PYTHON_GPU, PYTHON_CPU, TORCH_BUILD = "3.13.16", "3.13.18", "2.14.1+cu130"
UNPINNED = {"accelerate", "pytest"}                 # notebook không ghi lại phiên bản

# Siêu dữ liệu của ba kho mô hình trên Hugging Face, đọc ngày 30/11/2026 qua API của nơi lưu trữ:
# (số tham số, giấy phép, ngày tạo kho, ngày sửa cuối, commit)
MODEL_FACTS = {
    "Qwen/Qwen3.5-0.8B": (873_438_784, "apache-2.0", "2026-02-28", "2026-03-02", "2fc06364715b967f1860aea9cf38778875588b17"),
    "Qwen/Qwen3.5-4B": (4_659_865_088, "apache-2.0", "2026-02-27", "2026-03-02", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"),
    "google/gemma-4-E2B-it": (5_123_178_051, "apache-2.0", "2026-03-02", "2026-11-03", "4adf15748de9e1a0097b6274cee9c15836c41c37"),
}


def md(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def vn_date(iso: str) -> str:
    y, m, d = (int(x) for x in iso.split("-"))
    return f"{d}/{m}/{y}"


# --------------------------------------------------------------------------------------
# 1. requirements.txt
# --------------------------------------------------------------------------------------

def requirements() -> dict:
    return dict(tai_lap.doc_requirements(ROOT / "requirements.txt"))


def test_requirements_pin_the_recorded_environment():
    req = requirements()
    assert {k: v for k, v in req.items() if v is not None} == {**ENV_GPU, **ENV_CPU}
    assert {k for k, v in req.items() if v is None} == UNPINNED
    text = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    for needle in (PYTHON_GPU, PYTHON_CPU, TORCH_BUILD, "causal-conv1d"):
        assert needle in text                        # phần chú thích nói rõ bản Python, bản dựng của torch và gói cố ý không cài


def test_requirements_agree_with_notebook_install_lines():
    """Dòng `pip install "gói==x"` của các notebook phải trùng requirements.txt."""
    if not (ROOT / "notebooks").is_dir():
        pytest.skip("Không có thư mục notebooks/ (trên Drive notebook nằm ở thư mục gốc)")
    req, seen = requirements(), {}
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        nb = json.loads(path.read_text(encoding="utf-8"))
        source = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
        for package, version in re.findall(r'^!pip[^\n]*?"([A-Za-z0-9_.\-]+)==([^"]+)"', source, re.M) + \
                re.findall(r'^!pip[^\n]*"[^"]+"\s+"([A-Za-z0-9_.\-]+)==([^"]+)"', source, re.M):
            seen.setdefault(package, set()).add(version)
    assert set(seen) == {"transformers", "bitsandbytes", "mapie"}
    for package, versions in seen.items():
        assert versions == {req[package]}, package


def test_requirements_agree_with_recorded_result_files():
    """Môi trường chép trong tệp tham chiếu (từ `thong_tin` của các tệp kết quả CPU) và trong chú thích của mục D4."""
    ref = json.loads((ROOT / "tools" / "tham_chieu_tai_lap.json").read_text(encoding="utf-8"))
    for source in ref["nguon"].values():
        env = source["moi_truong"]
        assert env["python"] == PYTHON_CPU and env["seed"] == 12
        for package, version in ENV_CPU.items():
            assert env.get(package, version) == version, package
    d4 = ROOT / "report" / "sections" / "D4_trien_khai.tex"
    if d4.exists():
        assert (f"python {PYTHON_GPU}, torch {TORCH_BUILD}, transformers {ENV_GPU['transformers']}" in
                " ".join(d4.read_text(encoding="utf-8").replace("%", " ").split()))


# --------------------------------------------------------------------------------------
# 2. tai_lap.py
# --------------------------------------------------------------------------------------

def test_version_matching_ignores_the_local_build_tag():
    assert tai_lap.khop_phien_ban("2.14.1+cu130", "2.14.1")
    assert tai_lap.khop_phien_ban("5.24.1", "5.24.1")
    assert not tai_lap.khop_phien_ban("2.15.0", "2.14.1")
    assert not tai_lap.khop_phien_ban("2.14.10", "2.14.1")


def test_structure_comparison():
    ref = {"a": [1, 2.0, {"x": 0.5, "s": "lac", "ok": True, "none": None}], "b": 3}
    same = {"a": [1, 2.0 + 1e-12, {"x": 0.5, "s": "lac", "ok": True, "none": None, "extra": 9}], "b": 3, "more": 1}
    kq = tai_lap.so_cau_truc(same, ref)
    assert kq["khac"] == [] and kq["n_so"] == 4 and 0 < kq["lech"] < 1e-11        # khóa thừa ở bản mới không tính
    assert len(tai_lap.so_cau_truc({"a": [1, 2.1, ref["a"][2]], "b": 3}, ref)["khac"]) == 1
    assert "thiếu" in tai_lap.so_cau_truc({"a": ref["a"]}, ref)["khac"][0]
    assert "phần tử" in tai_lap.so_cau_truc({"a": [1], "b": 3}, ref)["khac"][0]
    for wrong in ("aps", 1, None):                                                # chuỗi, kiểu và None phải trùng đúng
        other = {"a": [1, 2.0, dict(ref["a"][2], s=wrong)], "b": 3}
        assert len(tai_lap.so_cau_truc(other, ref)["khac"]) == 1
    assert len(tai_lap.so_cau_truc({"a": ref["a"], "b": True}, ref)["khac"]) == 1  # bool không phải số
    assert tai_lap.so_cau_truc({"a": ref["a"]}, ref, bo_qua=("b",))["khac"] == []
    assert tai_lap.so_cau_truc({"p": float("nan")}, {"p": float("nan")})["khac"] == []
    assert tai_lap.lay({"bang": [{"k": 7}]}, "bang/0/k") == 7


def test_cell_source_drops_shell_lines_and_pins_the_root():
    source = '!pip -q install x\nBASE_DIR = ' + tai_lap.NHANH_KAGGLE + '\ntext = """\n  % không phải magic\n"""\n%matplotlib inline\nx = 1'
    lines = tai_lap.ma_cua_o(source).split("\n")
    assert lines[0] == "" and lines[1] == 'BASE_DIR = Path(".").resolve()' and lines[3] == "  % không phải magic"
    assert lines[5] == "" and lines[6] == "x = 1" and len(lines) == len(source.split("\n"))      # số dòng giữ nguyên
    assert tai_lap.ma_cua_o("BASE_DIR = " + tai_lap.NHANH_COLAB) == 'BASE_DIR = Path(".").resolve()'
    bare = 'from google.colab import drive\ndrive.mount("/content/drive", force_remount=True)\ny = 2'
    assert tai_lap.ma_cua_o(bare).split("\n") == ["", "", "y = 2"]                                    # lệnh gắn đứng trần: bỏ
    guarded = 'try:\n    from google.colab import drive\n    drive.mount("/content/drive")\nexcept ImportError:\n    pass'
    assert tai_lap.ma_cua_o(guarded) == guarded                                                       # trong try/except: giữ nguyên
    with pytest.raises(SystemExit):                                                                   # đường dẫn Drive khác: từ chối
        tai_lap.ma_cua_o('open("/content/drive/MyDrive/de-tai-12/results/x.json", "w")')


def _notebook(path: Path, cells: list) -> Path:
    path.write_text(json.dumps({"cells": [{"cell_type": "code", "source": [c]} for c in cells]
                                + [{"cell_type": "markdown", "source": ["## chữ"]}]}), encoding="utf-8")
    return path


SETUP_CELL = '''!pip -q install khong_ton_tai
from pathlib import Path
try:
    from google.colab import drive
    drive.mount("/content/drive")
    BASE_DIR = Path("/content/drive/MyDrive/de-tai-12")
except ImportError:
    BASE_DIR = Path("/kaggle/working/de-tai-12") if Path("/kaggle").exists() else Path(".").resolve()
OUT_DIR = BASE_DIR / "results" / "thu"
OUT_DIR.mkdir(parents=True, exist_ok=True)
'''


# Bản notebook 06 trên Drive: nhóm thêm tay hai dòng gắn Drive, không nằm trong try/except, ở đầu ô cài đặt
BARE_MOUNT_CELL = '''from google.colab import drive
drive.mount("/content/drive", force_remount=True)
!pip -q install "mapie==1.6.0" || echo "KHÔNG cài được mapie"
'''


@pytest.mark.parametrize("cells", [[SETUP_CELL], [BARE_MOUNT_CELL, SETUP_CELL]], ids=["ban_repo", "ban_sua_tay_tren_drive"])
def test_notebook_runner_writes_only_into_the_work_directory(tmp_path, cells):
    work = tmp_path / "lam_viec"
    work.mkdir()
    nb = _notebook(tmp_path / "nb.ipynb", cells + ['(OUT_DIR / "ra.txt").write_text("xong")\ndisplay("in ra")'])
    run = subprocess.run([sys.executable, str(ROOT / "tai_lap.py"), "_chay-nb", str(nb), str(work)], capture_output=True, text=True, cwd=tmp_path)
    assert run.returncode == 0, run.stdout + run.stderr
    assert (work / "results" / "thu" / "ra.txt").read_text() == "xong" and f"XONG nb.ipynb: {len(cells) + 1} ô mã" in run.stdout
    assert sorted(p.name for p in tmp_path.iterdir()) == ["lam_viec", "nb.ipynb"]


def test_notebook_runner_stops_when_the_root_points_elsewhere(tmp_path):
    work, other = tmp_path / "lam_viec", tmp_path / "noi_khac"
    work.mkdir()
    nb = _notebook(tmp_path / "nb.ipynb", [f'from pathlib import Path\nBASE_DIR = Path({str(other)!r})',
                                           '(BASE_DIR / "khong_duoc_ghi.txt").write_text("x")'])
    run = subprocess.run([sys.executable, str(ROOT / "tai_lap.py"), "_chay-nb", str(nb), str(work)], capture_output=True, text=True)
    assert run.returncode != 0 and "không phải thư mục làm việc" in run.stdout + run.stderr and not other.exists()


def test_work_directory_links_inputs_and_keeps_cpu_outputs_fresh(tmp_path):
    goc, work = tmp_path / "goc", tmp_path / "lam_viec"
    for d in ("src", "tests", "data", "results/04_cham_chinh", "results/06_D3_phan_tich", "results/15_D2b_tao_va_cham_bien_the"):
        (goc / d).mkdir(parents=True)
    (goc / "results" / "06_D3_phan_tich" / "d3.json").write_text("{}")
    work.mkdir()
    tai_lap.dung_thu_muc_lam_viec(goc, work)
    assert all((work / d).is_symlink() for d in ("src", "tests", "data", "results/04_cham_chinh", "results/15_D2b_tao_va_cham_bien_the"))
    assert not (work / "results" / "06_D3_phan_tich").exists()                    # thư mục kết quả của notebook CPU không được liên kết
    with pytest.raises(SystemExit):
        tai_lap.dung_thu_muc_lam_viec(goc, goc)


def _notebook_source(name: str) -> str:
    nb = json.loads((ROOT / "notebooks" / f"{name}.ipynb").read_text(encoding="utf-8"))
    return "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")


def test_pipeline_table_matches_the_notebooks():
    if not (ROOT / "notebooks").is_dir():
        pytest.skip("Không có thư mục notebooks/ (trên Drive notebook nằm ở thư mục gốc)")
    steps = tai_lap.CAC_BUOC
    names = [b["ten"] for b in steps if b["loai"] != "nguoi"]
    on_disk = sorted(p.stem for p in (ROOT / "notebooks").glob("*.ipynb"))
    assert names == sorted(names) and set(names) == set(on_disk) - {"13_D2b_tao_bien_the_thu", "19_demo_web"}     # bản 13 đầu đã bị bản v2 thay; 19 là ứng dụng trình diễn, không sinh số liệu của báo cáo
    for b in steps:
        if b["loai"] == "nguoi":
            continue
        source = _notebook_source(b["ten"])
        out_dir = re.search(r'^OUT_DIR = BASE_DIR / "results" / "([^"]+)"', source, re.M).group(1)
        assert any(r.startswith(f"results/{out_dir}") for r in b["ra"]), b["ten"]
        gpu = "import torch" in source
        assert (b["loai"] == "gpu") == gpu, b["ten"]
        if b["loai"] == "cpu":
            json_out = Path(b["ra"][0]).name
            assert f'OUT_DIR / "{json_out}"' in source and b["can"]
            assert tai_lap.NHANH_KAGGLE in source, b["ten"]                       # phép thế của ma_cua_o áp được cho notebook CPU
    assert [b["ten"][:2] for b in steps if b["loai"] == "cpu"] == ["06", "11", "12", "14", "16"]


def test_data_hashes_are_the_ones_in_the_datasheet():
    d1 = pytest.importorskip("tests.test_report_d1")
    d2 = pytest.importorskip("tests.test_report_d2")
    after = sum(k for _, p, k, _, _ in d2.D2C_EXAMS if p > 0)
    total = sum(k for _, _, k, _, _ in d2.D2C_EXAMS)
    assert tai_lap.DU_LIEU == {
        "data/processed/eval_main.jsonl": (d1.SHA_MAIN, d1.D1_MAIN),
        "data/processed/sau_moc/eval_sau_moc.jsonl": (d1.SHA_NEW["eval_sau_moc.jsonl"], after),
        "data/processed/sau_moc/eval_doi_chung.jsonl": (d1.SHA_NEW["eval_doi_chung.jsonl"], total - after),
    }
    for path, (digest, n) in tai_lap.DU_LIEU.items():
        if (ROOT / path).exists():                                               # máy có dữ liệu thì băm lại tệp thật
            assert tai_lap.sha256(ROOT / path) == digest and tai_lap.dem_dong(ROOT / path) == n


# --------------------------------------------------------------------------------------
# 3. Tệp tham chiếu của bước phan-tich
# --------------------------------------------------------------------------------------

def reference() -> dict:
    return json.loads((ROOT / "tools" / "tham_chieu_tai_lap.json").read_text(encoding="utf-8"))["tep"]


def test_reference_file_has_no_question_content():
    text = (ROOT / "tools" / "tham_chieu_tai_lap.json").read_text(encoding="utf-8")
    assert not re.search(r"-q\d{3}", text) and '"question"' not in text and '"options"' not in text
    assert set(reference()) == {b["ra"][0] for b in tai_lap.CAC_BUOC if b["loai"] == "cpu"}


def test_reference_d3_matches_the_report_counts():
    d3 = pytest.importorskip("tests.test_report_d3")
    ref = reference()["results/06_D3_phan_tich/d3.json"]
    acc = {r["mô hình"]: r for r in ref["bang/do_chinh_xac"]}
    assert tuple(acc[m]["số câu đúng"] for m in d3.MODELS) == d3.D3_K and all(r["số câu"] == d3.N for r in acc.values())
    for m, k, k0 in zip(d3.MODELS, d3.D3_K, d3.D3_IDENTITY):
        assert acc[m]["acc khử thiên lệch"] == pytest.approx(k / d3.N, abs=1e-9)
        assert acc[m]["acc thứ tự gốc"] == pytest.approx(k0 / d3.N, abs=1e-9)
    pairs = {(r["A"], r["B"]): (r["n11"], r["n10"], r["n01"], r["n00"]) for r in ref["bang/mcnemar"]}
    assert pairs == d3.D3_PAIRS
    low = {r["mô hình"]: (r["lượt bị loại"], r["câu không trả lời"]) for r in ref["bang/khoi_thap"]}
    assert tuple(low[m] for m in d3.MODELS) == tuple(zip(d3.D3_LOW_MASS["passes"], d3.D3_LOW_MASS["unanswered"]))
    for r in ref["bang/conformal"]:
        mean, std, size = d3.D3_CP[(r["mô hình"], r["alpha"], r["phương pháp"])][:3]
        assert (r["độ phủ TB"], r["độ phủ std"], r["kích thước TB"]) == pytest.approx((mean, std, size), abs=1e-9)
    assert len(ref["bang/conformal"]) == len(d3.D3_CP) == 12


def test_reference_d2_matches_the_report_counts():
    d2 = pytest.importorskip("tests.test_report_d2")
    ref = reference()
    main = [r for r in ref["results/12_D2a_hoan_vi_phuong_an/d2a.json"]["bang/tom_tat_loi_the"] if r["đại lượng"] == "đúng/sai"]
    assert {r["mô hình"]: r["D (thứ tự gốc)"] for r in main} == pytest.approx({m: v["d"] for m, v in d2.D2A.items()}, abs=1e-9)
    b = ref["results/16_D2b_so_goc_bien_the/d2b_so_sanh.json"]
    for role, model in zip(tai_lap.VAI_TRO, d2.MODELS):
        c, want = b["so_sanh"][role], d2.D2B[model]
        assert (c["n"], c["n_loss"], c["n_gain"]) == (want["n"], want["n_loss"], want["n_gain"])
        assert c["acc_orig"] == pytest.approx(want["k_orig"] / want["n"], abs=1e-12)
        assert c["delta"] == pytest.approx((want["n_gain"] - want["n_loss"]) / want["n"], abs=1e-12)
        assert b["cach_doc"][role]["label"] == "không khác có ý nghĩa"
    votes = d2.D2B_VOTES
    assert (b["phieu/hong"]["n"], b["phieu/hong"]["n_invalid"]) == (len(votes), sum(1 for v in votes if sum(v) < 2))
    chosen = ref["results/14_D2b_chon_mo_hinh_sinh/d2b_chon.json"]["quyet_dinh_chinh_thuc"]
    assert chosen["chosen"] == "dich" and chosen["chosen_name"] == d2.MODELS[1]


def test_reference_d5_matches_the_report_text():
    d5 = pytest.importorskip("tests.test_report_d5")
    flat = d5.flat_d5()
    rows = {(r["mô hình"], r["hiệu chuẩn"]): r for r in reference()["results/11_D5_bat_dinh_va_tu_choi/d5.json"]["bang/hieu_chuan_ca_bo"]}
    own = [rows[(m, "ngưỡng riêng từng môn")] for m in d5.MODELS]
    rate = " / ".join(f"${d5.vn(100 * r['tỉ lệ trả lời'], 1)}\\%$" for r in own)
    acc = " / ".join(f"${d5.vn(r['acc trong câu trả lời'], 3)}$" for r in own)
    assert f"hệ thống trả lời {rate} số câu, với độ chính xác khi trả lời là {acc}" in flat
    wrong = " & ".join(f"${d5.vn(r['trả lời sai / tổng số câu'], 3)}$" for r in own)
    assert f"Cả bộ & riêng &" in flat and wrong in flat


# --------------------------------------------------------------------------------------
# 4. MODEL_CARD.md
# --------------------------------------------------------------------------------------

def card() -> str:
    path = ROOT / "MODEL_CARD.md"
    if not path.exists():
        pytest.skip(f"Không có {path}")
    return path.read_text(encoding="utf-8")


def card_rows(section: str) -> list:
    """Các dòng dữ liệu của bảng đầu tiên trong một mục (###) của model card, mỗi dòng là list các ô đã bỏ dấu **."""
    part = card().split(f"### {section}")[1].split("\n### ")[0].split("\n## ")[0]
    rows = [line for line in part.splitlines() if line.startswith("|")]
    return [[c.strip().replace("**", "") for c in line.strip().strip("|").split("|")] for line in rows[2:]]


def plain(cell: str) -> str:
    """Một ô của bảng LaTeX viết lại kiểu văn bản: '$0{,}948 \\pm 0{,}007$' -> '0,948 ± 0,007'."""
    cell = cell.replace("$", "").replace("{,}", ",").replace("\\,", " ").replace("\\pm", "±").replace("\\%", "%")
    return " ".join(cell.split())


def report_rows(section_file: str, label: str) -> list:
    d2 = pytest.importorskip("tests.test_report_d2")
    lines = d2.table(d2.body(d2.tex(section_file)), label)
    return [[plain(c) for c in d2.cells(line)] for line in lines if line.count("&") >= 2 and "$" in line]


def report_text() -> str:
    """Thân của mọi mục báo cáo (thân bài nối phụ lục), bỏ dòng chú thích."""
    d2 = pytest.importorskip("tests.test_report_d2")
    names = sorted(p.name for p in (ROOT / "report" / "sections").glob("*.tex"))
    if not names:
        pytest.skip("Không có report/sections")
    return "\n".join(d2.body(d2.tex(n)) for n in names)


def test_model_card_facts_about_the_three_models():
    text = card()
    table = [line for line in text.split("## 1. Mô hình")[1].split("\n## ")[0].splitlines() if line.startswith("| `")]
    assert len(table) == len(MODEL_FACTS) == 3
    for line, (model, (n_params, licence, created, modified, commit)) in zip(table, MODEL_FACTS.items()):
        cells = [c.strip() for c in line.strip("|").split("|")]
        assert cells[1:] == [f"`{model}`", md(n_params), "Apache-2.0", vn_date(created), f"`{commit[:12]}`"], model
        assert licence == "apache-2.0" and modified < "2026-11-25"               # kho không đổi từ trước lượt chạy đầu (25/11/2026)
    assert "(" + ", ".join(vn_date(f[3]) for f in MODEL_FACTS.values()) + ")" in text
    roles = [line.split("`")[1] for line in table]
    assert tuple(roles) == tai_lap.VAI_TRO
    models_py = (ROOT / "src" / "utils" / "models.py").read_text(encoding="utf-8")
    for role, model in zip(tai_lap.VAI_TRO, MODEL_FACTS):
        assert f'"{role}": "{model}"' in models_py
    for needle in (f"`python {PYTHON_GPU}`", f"`torch {TORCH_BUILD}`", f"`transformers {ENV_GPU['transformers']}`",
                   f"`bitsandbytes {ENV_GPU['bitsandbytes']}`", f"`flash-linear-attention {ENV_GPU['flash-linear-attention']}`"):
        assert needle in text, needle
    assert "không huấn luyện và không tinh chỉnh" in text and "chưa xác định" in text
    raw = ROOT / "tools" / "raw"                                                  # có bản thô của tools/tltk_tra.py thì so thẳng
    for model, (n_params, licence, created, modified, commit) in MODEL_FACTS.items():
        path = raw / f"hf_{model.replace('/', '__')}.json"
        if path.exists():
            meta = json.loads(path.read_text(encoding="utf-8"))
            assert (meta["safetensors"]["total"], meta["cardData"]["license"], meta["createdAt"][:10], meta["sha"]) == \
                (n_params, licence, created, commit)


def test_model_card_accuracy_and_conformal_tables_equal_the_report_tables():
    acc = report_rows("D3_danh_gia.tex", "tab:D3-acc")
    assert card_rows("6.1.") == acc and len(acc) == 9 and acc[-1][0] == "Cả bộ"
    cp = [row[:5] for row in report_rows("D3_danh_gia.tex", "tab:D3-cp") if row[0] in MODEL_NAMES]
    assert card_rows("6.2.") == cp and len(cp) == 6


MODEL_NAMES = ("Qwen3.5-0.8B", "Qwen3.5-4B", "Gemma 4 E2B")


def test_model_card_deployment_tables_equal_the_report_tables():
    acc = {r[0]: r for r in report_rows("D4_trien_khai.tex", "tab:D4-acc")}
    lat = {r[0]: r for r in report_rows("D4_trien_khai.tex", "tab:D4-do")}
    rows = card_rows("6.3.")
    assert [r[0] for r in rows] == ["FP16", "INT4 (NF4)", "INT8 (LLM.int8)"]
    for r in rows:
        mode = r[0].split()[0]
        assert r[1:] == [acc[mode][2], acc[mode][4], lat[mode][1], lat[mode][3], lat[mode][5]], mode
    spec = {r[0]: r for r in report_rows("D4_trien_khai.tex", "tab:D4-spec")}
    rows = card_rows("6.4.")
    assert [r[0] for r in rows] == ["FP16", "INT4", "INT8"]
    for r in rows:
        assert r[1:] == [spec[r[0]][2], spec[r[0]][7]], r[0]


def test_model_card_abstention_and_contamination_tables():
    d2 = pytest.importorskip("tests.test_report_d2")
    d5 = pytest.importorskip("tests.test_report_d5")
    ref = {(r["mô hình"], r["hiệu chuẩn"]): r for r in reference()["results/11_D5_bat_dinh_va_tu_choi/d5.json"]["bang/hieu_chuan_ca_bo"]}
    own = [ref[(m, "ngưỡng riêng từng môn")] for m in MODEL_NAMES]
    vn = lambda x, digits: f"{x:.{digits}f}".replace(".", ",")                    # noqa: E731
    assert card_rows("6.5.") == [
        ["Tỉ lệ câu được trả lời"] + [vn(100 * r["tỉ lệ trả lời"], 1) + "%" for r in own],
        ["Độ chính xác khi trả lời"] + [vn(r["acc trong câu trả lời"], 3) for r in own],
        ["Trả lời sai trên tổng số câu"] + [vn(r["trả lời sai / tổng số câu"], 3) for r in own],
    ]
    rule = {r["mô hình"]: r for r in reference()["results/11_D5_bat_dinh_va_tu_choi/d5.json"]["bang/quy_tac"]
            if (r["alpha"], r["phương pháp"], r["trả lời khi tập ≤"]) == (d5.ALPHA, "lac", 1)}
    assert ("độ chính xác trên cùng phần kiểm tra là " + " / ".join(vn(rule[m]["acc không từ chối"], 3) for m in MODEL_NAMES) + ".") in card()
    signed = lambda x: f"{x:+.4f}".replace(".", ",").replace("-", "−")            # noqa: E731
    rows = card_rows("6.6.")
    assert rows[0][2:] == [signed(d2.D2A[m]["d"]) for m in MODEL_NAMES]
    assert rows[1][2:] == [signed((d2.D2B[m]["n_gain"] - d2.D2B[m]["n_loss"]) / d2.D2B[m]["n"]) for m in MODEL_NAMES]
    assert f"{md(d2.D2B[MODEL_NAMES[0]]['n'])} câu" in rows[1][0]
    d2c = {r[0]: r[5] for r in report_rows("D2_ghi_nho.tex", "tab:D2c") if r[0] in MODEL_NAMES}
    assert rows[2][2:] == [d2c[m].replace("-", "−") for m in MODEL_NAMES]


def test_every_number_in_the_model_card_is_in_the_report():
    """Mọi số thập phân, phần trăm và số nguyên từ 100 trở lên của model card phải có trong báo cáo (thân bài hoặc
    phụ lục), trừ thông tin về mô hình, phiên bản thư viện, ngày tháng và năm."""
    text = card()
    text = text.split("## 1. Mô hình")[0] + "\n## 1. Mô hình\n" + "\n".join(
        line for line in text.split("## 1. Mô hình")[1].splitlines() if not line.startswith("| `"))      # bảng ba mô hình: test riêng
    text = re.sub(r"`[^`]*`", " ", text)                                          # tên tệp, tên gói, phiên bản
    text = re.sub(r"\d{1,2}(?:–\d{1,2})?/\d{1,2}/\d{4}|\d{1,2}/\d{4}", " ", text)  # ngày, tháng/năm
    text = re.sub(r"\b20[12]\d\b", " ", text)                                     # năm
    text = re.sub(r"Qwen3\.5-0\.8B|Qwen3\.5-4B|Qwen3\.5|Gemma 4 E2B|Apache-2\.0|Đề tài 12|T4|B5|\b[A-D]\d\b", " ", text)
    tokens = re.findall(r"\d{1,3}(?: \d{3})+(?!\d)|\d+,\d+|\d{3,}", text)
    assert len(tokens) > 150
    report = report_text()
    missing = []
    for tok in sorted(set(tokens)):
        latex = tok.replace(",", "{,}").replace(" ", "\\,")
        if not re.search(r"(?<![\d}])" + re.escape(latex) + r"(?!\d|\{,\}|\\,\d)", report):
            missing.append(tok)
    assert missing == [], f"số không có trong báo cáo: {missing}"


def test_model_card_numbers_in_the_running_text():
    """Các con số nằm trong câu văn của model card (ngoài sáu bảng): tính lại từ số đếm gốc của các test dò số, hoặc
    đòi cùng một cụm số có mặt ở cả model card lẫn báo cáo."""
    d1 = pytest.importorskip("tests.test_report_d1")
    d3 = pytest.importorskip("tests.test_report_d3")
    d4 = pytest.importorskip("tests.test_report_d4")
    d5 = pytest.importorskip("tests.test_report_d5")
    text = " ".join(card().split())
    report = plain(" ".join(report_text().split()))
    vn = lambda x, digits: f"{x:.{digits}f}".replace(".", ",")                    # noqa: E731
    three = lambda xs, digits, tail="": " / ".join(vn(x, digits) + tail for x in xs)   # noqa: E731

    def both(fragment: str) -> None:
        assert fragment in text, f"model card thiếu: {fragment}"
        assert fragment in report, f"báo cáo không có: {fragment}"

    n = d3.N
    # Mục 1: quy tắc khối xác suất thấp
    assert "tổng xác suất dưới 0,5 bị loại" in text
    if (ROOT / "notebooks").is_dir():
        assert "MIN_MASS = 0.5 " in _notebook_source("06_D3_phan_tich")
    low = d3.D3_LOW_MASS
    assert f"chỉ đụng tới Gemma 4 E2B ({low['passes'][2]} lượt, {low['unanswered'][2]} câu)" in text and low["passes"][:2] == (0, 0)
    # Mục 3: thiên lệch vị trí, lấy từ bảng của A1
    a1 = {r[0]: r for r in report_rows("A1_khung_danh_gia.tex", "tab:A1-vi-tri")}
    assert "Độ chính xác chênh " + " / ".join(a1[m][6] for m in MODEL_NAMES) + " giữa" in text
    assert "ở cả bốn hoán vị trên " + " / ".join(a1[m][4] for m in MODEL_NAMES) + " số câu" in text
    assert f"**Môn** ({len(d3.D3_SUBJECT) - ('Cả bộ' in d3.D3_SUBJECT)} môn)" in text
    # Mục 4: tham số của các thước đo
    assert f"ECE với {d4.D4_SETUP['n_bins']} khoảng" in text and f"qua {d3.N_SPLITS} cách chia" in text
    assert f"qua {d4.D4_SETUP['n_passes']} lượt đo" in text and "khoảng Wilson 95%" in text
    # Mục 5 và 7: sai số của đáp án (cùng cách tính với mục D1)
    e = d1.D1_CONFLICT / d1.D1_SHARED / 2
    single = d1.D1_MAIN - d1.D1_CROSS_CHECKED
    assert text.count(f"ước khoảng {vn(100 * e, 1)}% đáp án") == 2 and round(e * single, -1) == 50 and "tức khoảng 50 câu" in text
    assert single / d1.D1_MAIN == pytest.approx(0.75, abs=0.01) and text.count("Ba phần tư số câu") + text.count("ba phần tư số câu") == 2
    assert f"{md(d1.D1_MAIN)} câu của đề thi tốt nghiệp THPT 2017–2023" in text
    d2 = pytest.importorskip("tests.test_report_d2")
    assert f"{md(sum(k for _, _, k, _, _ in d2.D2C_EXAMS))} câu, tách riêng" in text
    # Mục 6.1
    from src.eval.analysis import wilson_interval
    ci = ", ".join("[" + "; ".join(vn(x, 3) for x in wilson_interval(k, n)) + "]" for k in d3.D3_K)
    assert f"Khoảng Wilson 95% trên cả bộ: {ci}." in text
    assert f"thì được {three([k / n for k in d3.D3_IDENTITY], 3)}:" in text
    gain = [100 * (k - k0) / n for k, k0 in zip(d3.D3_K, d3.D3_IDENTITY)]
    assert f"thêm {vn(min(gain), 1)} đến {vn(max(gain), 1)} điểm phần trăm" in text
    diff = {pair: (c[1] - c[2]) / n for pair, c in d3.D3_PAIRS.items()}
    assert f"Qwen3.5-4B hơn Gemma 4 E2B {vn(diff[('Qwen3.5-4B', 'Gemma 4 E2B')], 4)}" in text
    assert f"Gemma 4 E2B hơn Qwen3.5-0.8B {vn(-diff[('Qwen3.5-0.8B', 'Gemma 4 E2B')], 4)}" in text
    assert all(abs(v) > 0.05 for v in diff.values())
    # Mục 6.2
    cov = [c for subject in ("Lịch sử", "Địa lí") for c in d3.D3_CP_SUBJECT[(0.1, subject)][1:]]
    assert f"chỉ từ {vn(min(cov), 3)} đến {vn(max(cov), 3)}" in text
    full = {r["mô hình"]: r["tập 4 phương án"] for r in reference()["results/06_D3_phan_tich/d3.json"]["bang/conformal"]
            if (r["alpha"], r["phương pháp"]) == (0.1, "lac")}
    assert f"chiếm {three([100 * full[m] for m in MODEL_NAMES], 1, '%')} số câu" in text
    assert f"ở cả {md(d3.D3_MAPIE[0])} trên {md(d3.D3_MAPIE[1])} tập" in text and d3.D3_MAPIE[0] == d3.D3_MAPIE[1]
    # Mục 6.3
    for other, word in (("INT8", "INT8 giữ được"), ("INT4", "INT4 mất khoảng một điểm")):
        s = d4.pair_stats(d4.D4_PAIRS[("FP16", other)])
        delta = (s["k_a"] - s["k_b"]) / s["n"]
        assert f"{word} (FP16 − {other} = {delta:+.4f}".replace(".", ",") + f", p = {plain(d4.p_text(s['p_bonf']))}" in text
    lat = {r[0]: r for r in report_rows("D4_trien_khai.tex", "tab:D4-do")}
    ratio = [float(lat[m][4].split("±")[0].replace(",", ".")) for m in ("INT4", "INT8")]
    assert text.count(f"giải mã chậm {vn(ratio[0], 2)} lần") == 2 and f"và {vn(ratio[1], 2)} lần (INT8) so với FP16" in text
    chunk = d4.D4_CHUNK
    assert f"({chunk['INT8'][1]} trên {chunk['INT8'][0]} vị trí đổi token; FP16 và INT4 không đổi vị trí nào)" in text
    assert chunk["FP16"][1] == chunk["INT4"][1] == 0
    # Mục 6.4
    spec = {r[0]: r for r in report_rows("D4_trien_khai.tex", "tab:D4-spec")}
    first = lambda cell: cell.split("±")[0].strip()                               # noqa: E731
    assert f"({first(spec['INT8'][6])} so với {first(spec['FP16'][5])} ms/token)" in text
    assert f"tốn bằng {spec['FP16'][4]} lần một token của mô hình đích FP16" in text
    ss = d4.D4_SPEC_SETUP
    assert (f"Đo trên {ss['n_test']} câu mức PH của Toán, Vật lí, Hóa học, mỗi câu sinh {ss['n_new']} token ở nhiệt độ 0, "
            f"{d4.D4_SETUP['n_passes']} lượt; số token nháp mỗi vòng chọn trên {ss['n_val']} câu khác.") in text
    # Mục 6.5, 6.6, 7: cụm số phải có ở cả hai nơi
    assert f"tập dự đoán LAC ở α = {vn(d5.ALPHA, 1)} có đúng một phương án" in text
    both("không quá 7,0%")
    both("trả lời sai 12,8% số câu Địa lí")
    both("0,152 / 0,099 / 0,096")
    both("0,606 / 0,881 / 0,776")
    assert "0,0226 / 0,0183 / 0,0217" in text
    assert f"chọn trên {d5.N_PILOT} câu thử" in text
