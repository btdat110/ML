#!/usr/bin/env python3
"""Đề tài 12 – script tái lập.

Một lệnh cho mỗi bước của chuỗi "môi trường -> dữ liệu -> chấm trên GPU -> phân tích -> báo cáo":

    python3 tai_lap.py moi-truong     so phiên bản đang cài với requirements.txt
    python3 tai_lap.py du-lieu        kiểm mã băm của các tệp dữ liệu đã dựng (--dung-lai: dựng lại từ data/raw rồi so)
    python3 tai_lap.py test           chạy bộ test
    python3 tai_lap.py gpu            in thứ tự chạy các notebook và kiểm kết quả của từng bước đã có chưa
    python3 tai_lap.py phan-tich      chạy lại các notebook CPU (06, 11, 12, 14, 16) từ bản ghi chấm, so với số tham chiếu
    python3 tai_lap.py soat           tính lại độc lập D3, D5, D4, D2c từ số đo thô (tools/soat_*.py)
    python3 tai_lap.py bao-cao        biên dịch báo cáo và chạy các test dò số
    python3 tai_lap.py tat-ca         lần lượt mọi bước trên, cuối cùng in bảng tổng kết

Ba điều cần biết trước khi chạy:

1. Phần CHẤM cần GPU (notebook 00–05, 07–10, 13, 15, 17) không chạy được từ dòng lệnh này: các notebook đó
   chạy trên Google Colab T4, lưu kết quả vào Drive, và có bước con người chấm phiếu ở giữa (D2b). Lệnh
   `gpu` chỉ in thứ tự phải chạy và kiểm xem kết quả của từng bước đã nằm trong thư mục gốc chưa.
2. Phần PHÂN TÍCH (mọi con số của D2a, D2b, D3, D5) chỉ cần CPU và chạy lại được hoàn toàn từ các tệp bản ghi
   chấm: lệnh `phan-tich` chạy đúng mã của các notebook CPU trong một THƯ MỤC LÀM VIỆC RIÊNG (liên kết tới mã
   và dữ liệu, không ghi gì vào thư mục gốc, nên không bao giờ ghi đè kết quả đã có), rồi so kết quả mới với
   tools/tham_chieu_tai_lap.json (các bảng số chính, trích từ lượt chạy đã dùng trong báo cáo) và, nếu thư
   mục gốc còn tệp kết quả cũ, so toàn bộ tệp.
3. Dữ liệu đề và tệp kết quả không nằm trong Git (xem data/DATASHEET.md). Thư mục gốc (`--goc`) phải có cùng
   bố cục với thư mục Drive của nhóm: src/, tests/, data/processed/, data/annotation/, results/. Bước nào
   thiếu đầu vào thì báo BỎ QUA kèm tên tệp còn thiếu, không báo ĐẠT.

Trạng thái của mỗi bước: ĐẠT, LỆCH (chạy được nhưng có chỗ khác cần xem), HỎNG, BỎ QUA.
Mã thoát khác 0 khi có bước HỎNG (thêm `--chat` thì LỆCH cũng tính là hỏng).
Chỉ dùng thư viện chuẩn; các bước con gọi numpy, pandas, pytest... khi cần.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

DAY = Path(__file__).resolve().parent            # thư mục chứa script: nơi có notebooks/, tools/, requirements.txt

DAT, LECH, HONG, BO_QUA = "ĐẠT", "LỆCH", "HỎNG", "BỎ QUA"

# --------------------------------------------------------------------------------------
# Hằng số của dự án
# --------------------------------------------------------------------------------------

# Tệp dữ liệu đã dựng: (SHA-256, số câu). Cùng các mã băm ghi ở data/DATASHEET.md, Mục 4; mọi kết quả đã chấm
# gắn với đúng các tệp này (trường data_sha256 trong tệp trạng thái của từng lượt chấm).
DU_LIEU = {
    "data/processed/eval_main.jsonl":
        ("0e881523f6d2316596094e9879a7c4fff604b06ed7bb0d6604c9f31dbb3aa420", 5713),
    "data/processed/sau_moc/eval_sau_moc.jsonl":
        ("8feb49f3d9e1024da7bccbd488823dbe016c50268eb8f5420a09d058d5f07de3", 562),
    "data/processed/sau_moc/eval_doi_chung.jsonl":
        ("b12da9c5382c3124e47acef0838cbd50fa34dc99708b0994576813c3d6255d5a", 510),
}

# Gói chỉ cần cho notebook GPU: thiếu chúng thì các bước CPU vẫn chạy được
CHI_GPU = {"torch", "transformers", "bitsandbytes", "flash-linear-attention", "accelerate"}
# Gói mà các bước CPU không chạy được nếu thiếu. scipy, statsmodels, mapie chỉ dùng để đối chiếu: thiếu thì
# phần đối chiếu tương ứng tự bỏ qua.
BAT_BUOC = {"numpy", "pandas", "pytest"}
# Test nạp torch ngay ở đầu tệp: bỏ qua khi máy không có torch (các test khác tự bỏ qua bằng importorskip)
TEST_CAN_TORCH = ("tests/test_quant.py", "tests/test_specdec.py", "tests/test_kvcache.py")

VAI_TRO = ("nhap", "dich", "thu_ba")              # Qwen3.5-0.8B, Qwen3.5-4B, Gemma 4 E2B
_CHINH = [f"results/04_cham_chinh/{v}__fp16__cyclic__dapan_dam{duoi}" for v in VAI_TRO
          for duoi in (".jsonl", "__trang_thai.json")]
_BT = "data/processed/bien_the"
_PHIEU = "data/annotation"

# Thứ tự chạy của cả dự án. loai: "gpu" (Colab T4), "cpu" (lệnh phan-tich chạy lại được), "nguoi" (việc của người).
# `ra`: tệp phải có sau bước đó; tệp *__trang_thai.json còn được kiểm trường `complete`.
CAC_BUOC = [
    dict(ten="00_kiem_tra_mo_hinh", loai="gpu", viec="nạp ba mô hình ở FP16/INT8/INT4, kiểm tokenizer",
         ra=["results/00_kiem_tra_mo_hinh_v2/env.json"]),
    dict(ten="01_A1_danh_gia_trac_nghiem", loai="gpu", viec="A1: khung chấm trên 10 câu mẫu",
         ra=["results/01_A1_mau_10_cau"]),
    dict(ten="02_A3_luong_tu_hoa", loai="gpu", viec="A3: lượng tử hóa tự cài, đối chiếu bitsandbytes",
         ra=["results/02_A3_luong_tu_hoa/config.json"]),
    dict(ten="03_A4_speculative_decoding", loai="gpu", viec="A4: speculative decoding tự cài",
         ra=["results/03_A4_speculative_decoding"]),
    dict(ten="04_cham_chinh_du_lieu_that", loai="gpu", viec="lượt chấm chính: ba mô hình FP16 trên 5 713 câu",
         ra=_CHINH),
    dict(ten="05_kiem_tra_khoi_thap_gemma", loai="gpu", viec="các lượt khối xác suất thấp của Gemma",
         ra=["results/05_khoi_thap_gemma/tong_hop.json"]),
    dict(ten="06_D3_phan_tich", loai="cpu", viec="D3: độ chính xác, McNemar, conformal",
         can=["data/processed/eval_main.jsonl"] + _CHINH, ra=["results/06_D3_phan_tich/d3.json"]),
    dict(ten="07_D4_cham_int4_int8", loai="gpu", viec="D4: chấm Qwen3.5-4B ở INT4, INT8",
         ra=["results/04_cham_chinh/dich__int4__cyclic__dapan_dam__trang_thai.json",
             "results/04_cham_chinh/dich__int8__cyclic__dapan_dam__trang_thai.json",
             "results/07_D4_luong_tu_hoa/d4_cham.json"]),
    dict(ten="08_D4_do_tre_bo_nho", loai="gpu", viec="D4: độ trễ, bộ nhớ, KV cache",
         ra=["results/08_D4_do_tre_bo_nho/d4_do.json", "results/08_D4_do_tre_bo_nho/d4_bo_sung.json"]),
    dict(ten="09_D4_speculative_decoding", loai="gpu", viec="D4: tăng tốc của speculative decoding",
         ra=["results/09_D4_speculative_decoding/d4_specdec.json"]),
    dict(ten="10_D4_cach_chia_luot_goi", loai="gpu", viec="D4: logit theo cách chia lượt gọi",
         ra=["results/10_D4_cach_chia_luot_goi/d4_cach_chia.json"]),
    dict(ten="11_D5_bat_dinh_va_tu_choi", loai="cpu", viec="D5: nhóm bất định cao, quy tắc từ chối",
         can=["data/processed/eval_main.jsonl"] + _CHINH, ra=["results/11_D5_bat_dinh_va_tu_choi/d5.json"]),
    dict(ten="12_D2a_hoan_vi_phuong_an", loai="cpu", viec="D2a: ghi nhớ qua hoán vị phương án",
         can=["data/processed/eval_main.jsonl"] + _CHINH, ra=["results/12_D2a_hoan_vi_phuong_an/d2a.json"]),
    dict(ten="13_D2b_tao_bien_the_thu_v2", loai="gpu", viec="D2b bước 1: hai mô hình sinh viết lại 75 câu thử",
         ra=["results/13_D2b_tao_bien_the_thu_v2/d2b_thu.json", "results/13_D2b_tao_bien_the_thu_v2/khoa_ma_nguon.json",
             f"{_PHIEU}/d2b_soat_bien_the_thu_v2.csv"]),
    dict(ten="ba người chấm phiếu soát bước 1", loai="nguoi", viec="điền 0/1 vào phiếu, lưu tên ..._da_cham.csv",
         ra=[f"{_PHIEU}/d2b_soat_bien_the_thu_v2_da_cham.csv"]),
    dict(ten="14_D2b_chon_mo_hinh_sinh", loai="cpu", viec="D2b bước 1: áp quy tắc chọn mô hình sinh",
         can=["data/processed/eval_main.jsonl", f"{_PHIEU}/d2b_soat_bien_the_thu_v2.csv",
              f"{_PHIEU}/d2b_soat_bien_the_thu_v2_da_cham.csv", "results/13_D2b_tao_bien_the_thu_v2/khoa_ma_nguon.json",
              _BT],
         ra=["results/14_D2b_chon_mo_hinh_sinh/d2b_chon.json"]),
    dict(ten="15_D2b_tao_va_cham_bien_the", loai="gpu", viec="D2b bước 2: tạo biến thể cho 4 474 câu, chấm biến thể",
         ra=[f"{_BT}/chinh__dich__fp16__f04ae7b93d31.jsonl", "results/15_D2b_tao_va_cham_bien_the/d2b_chinh.json",
             "results/15_D2b_tao_va_cham_bien_the/mau_soat.json"]
            + [f"results/15_D2b_tao_va_cham_bien_the/bt__{v}__fp16__cyclic__dapan_dam__trang_thai.json" for v in VAI_TRO]),
    dict(ten="ba người chấm mẫu soát 100 biến thể", loai="nguoi", viec="mỗi người một phiếu, lưu tên ..._da_cham.csv",
         ra=[f"{_PHIEU}/d2b_soat_bien_the_chinh__{sv}_da_cham.csv" for sv in ("SV1", "SV2", "SV3")]),
    dict(ten="16_D2b_so_goc_bien_the", loai="cpu", viec="D2b bước 3: so câu gốc với biến thể",
         can=["data/processed/eval_main.jsonl"] + _CHINH
             + ["results/15_D2b_tao_va_cham_bien_the/d2b_chinh.json", f"{_BT}/chinh__dich__fp16__f04ae7b93d31.jsonl"]
             + [f"{_PHIEU}/d2b_soat_bien_the_chinh__{sv}_da_cham.csv" for sv in ("SV1", "SV2", "SV3")],
         ra=["results/16_D2b_so_goc_bien_the/d2b_so_sanh.json"]),
    dict(ten="17_D2c_cau_sau_moc", loai="gpu", viec="D2c: chấm 1 072 câu của đề 2025–2026, so trước/sau mốc",
         ra=["results/17_D2c_cau_sau_moc/d2c.json"]
            + [f"results/17_D2c_cau_sau_moc/moi__{v}__fp16__cyclic__dapan_dam__trang_thai.json" for v in VAI_TRO]),
    dict(ten="18_A3_dau_ra_cau_that", loai="gpu", viec="A3: sai số đầu ra từng lớp và mức cả mô hình trên 500 câu thật",
         ra=["results/18_A3_dau_ra_cau_that/a3_cau_that.json"]),
]

# Mọi notebook lấy thư mục gốc theo đúng một cách; khi chạy qua script này cả ba nhánh đều về thư mục hiện tại.
NHANH_KAGGLE = 'Path("/kaggle/working/de-tai-12") if Path("/kaggle").exists() else Path(".").resolve()'
NHANH_COLAB = 'Path("/content/drive/MyDrive/de-tai-12")'
# Lệnh gắn Drive đứng trần (không thụt lề) mà nhóm thêm tay vào đầu notebook đã chạy trên Drive
GAN_DRIVE = re.compile(r"from google\.colab import drive\s*|drive\.mount\(.*\)\s*")
# Khi so toàn bộ tệp kết quả cũ và mới, bỏ qua các trường mô tả máy chạy
BO_QUA_KHI_SO = ("thong_tin/python", "thong_tin/numpy", "thong_tin/pandas", "thong_tin/scipy",
                 "thong_tin/statsmodels", "thong_tin/mapie")
THAM_CHIEU = DAY / "tools" / "tham_chieu_tai_lap.json"


# --------------------------------------------------------------------------------------
# Hàm dùng chung
# --------------------------------------------------------------------------------------

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for khoi in iter(lambda: f.read(1 << 20), b""):
            h.update(khoi)
    return h.hexdigest()


def dem_dong(path: Path) -> int:
    with open(path, "rb") as f:
        return sum(1 for dong in f if dong.strip())


def doc_requirements(path: Path) -> list:
    """Các dòng của requirements.txt thành [(tên gói, phiên bản ghim hoặc None)]."""
    out = []
    for dong in path.read_text(encoding="utf-8").splitlines():
        dong = dong.split("#")[0].strip()
        if not dong:
            continue
        m = re.fullmatch(r"([A-Za-z0-9_.\-]+)\s*(?:==\s*([^\s;]+))?", dong)
        if not m:
            raise ValueError(f"Không đọc được dòng của requirements.txt: {dong!r}")
        out.append((m.group(1), m.group(2)))
    return out


def phien_ban_cai(goi: str):
    """Phiên bản đang cài của một gói, hoặc None nếu không cài."""
    try:
        return importlib.metadata.version(goi)
    except importlib.metadata.PackageNotFoundError:
        return None


def khop_phien_ban(dang_cai: str, ghim: str) -> bool:
    """So phiên bản, bỏ phần đuôi cục bộ: '2.14.1+cu130' khớp '2.14.1'."""
    return dang_cai.split("+")[0] == ghim.split("+")[0]


def lay(o, duong: str):
    """Đi theo đường dẫn kiểu 'bang/do_chinh_xac/0' trong một cấu trúc JSON."""
    for k in duong.split("/"):
        o = o[int(k)] if isinstance(o, list) else o[k]
    return o


def _la_so(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def so_cau_truc(moi, chuan, duong: str = "", atol: float = 1e-9, rtol: float = 1e-9, bo_qua=()) -> dict:
    """So `moi` với `chuan` (JSON): số so có dung sai, chuỗi/bool/None so đúng bằng, dict so theo khóa của
    `chuan` (khóa thừa ở `moi` không tính), list so từng phần tử. Trả về số ô số đã so, độ lệch lớn nhất và
    danh sách chỗ khác."""
    kq = {"n_so": 0, "lech": 0.0, "khac": []}

    def di(a, b, p):
        if p in bo_qua:
            return
        if _la_so(a) and _la_so(b):
            kq["n_so"] += 1
            if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
                return
            d = abs(a - b)
            if not d <= atol + rtol * abs(b):
                kq["khac"].append(f"{p}: {a!r} khác {b!r}")
            else:
                kq["lech"] = max(kq["lech"], d)
        elif isinstance(b, dict) and isinstance(a, dict):
            for k, v in b.items():
                con = f"{p}/{k}" if p else str(k)
                if k not in a:
                    if con not in bo_qua:
                        kq["khac"].append(f"{con}: thiếu ở bản mới")
                else:
                    di(a[k], v, con)
        elif isinstance(b, list) and isinstance(a, list):
            if len(a) != len(b):
                kq["khac"].append(f"{p}: {len(a)} phần tử, bản chuẩn có {len(b)}")
            else:
                for i, (x, y) in enumerate(zip(a, b)):
                    di(x, y, f"{p}/{i}")
        elif a != b or type(a) is not type(b):
            kq["khac"].append(f"{p}: {a!r} khác {b!r}")

    di(moi, chuan, duong)
    return kq


def chay(lenh: list, cwd: Path, nhat_ky: Path = None, env: dict = None) -> int:
    """Chạy một lệnh con. Có `nhat_ky` thì ghi đầu ra vào tệp đó (và không in ra màn hình)."""
    moi_truong = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", **(env or {}))
    if nhat_ky is None:
        return subprocess.run(lenh, cwd=cwd, env=moi_truong).returncode
    nhat_ky.parent.mkdir(parents=True, exist_ok=True)
    with open(nhat_ky, "w", encoding="utf-8") as f:
        return subprocess.run(lenh, cwd=cwd, env=moi_truong, stdout=f, stderr=subprocess.STDOUT).returncode


def duoi_tep(path: Path, n: int = 12) -> str:
    dong = path.read_text(encoding="utf-8", errors="replace").splitlines()
    return "\n".join("      | " + d for d in dong[-n:])


def thieu(goc: Path, ds: list) -> list:
    return [p for p in ds if not (goc / p).exists()]


def tim_notebook(ten: str, goc: Path):
    for p in (DAY / "notebooks" / f"{ten}.ipynb", goc / "notebooks" / f"{ten}.ipynb", goc / f"{ten}.ipynb"):
        if p.exists():
            return p
    return None


# --------------------------------------------------------------------------------------
# Chạy một notebook như một script (dùng nội bộ: lệnh `_chay-nb`)
# --------------------------------------------------------------------------------------

def ma_cua_o(nguon: str) -> str:
    """Mã của một ô sau khi bỏ dòng lệnh shell/magic (`!pip ...`, `!python -m pytest ...`, `%...`), bỏ lệnh gắn
    Drive đứng trần ở đầu dòng, và đưa cả hai nhánh chọn thư mục gốc (Colab, Kaggle) về thư mục hiện tại.

    Notebook gắn Drive theo hai kiểu. Bản trong repo đặt lệnh trong khối try/except ImportError: `chay_notebook`
    chặn `google.colab` nên khối đó rơi về nhánh "thư mục hiện tại". Bản nhóm sửa tay trên Drive (notebook 06)
    còn có hai dòng `from google.colab import drive` và `drive.mount(...)` không thụt lề ở đầu ô: hai dòng ấy
    bị bỏ ở đây. Ô còn nhắc tới một đường dẫn khác trong Drive đã gắn thì bị từ chối: script không ghi gì vào Drive."""
    nguon = nguon.replace(NHANH_KAGGLE, 'Path(".").resolve()').replace(NHANH_COLAB, 'Path(".").resolve()')
    if "/content/drive/" in nguon:
        raise SystemExit("Ô mã dùng một đường dẫn trong /content/drive/ mà script không biết cách chuyển hướng: dừng")
    return "\n".join("" if dong.startswith(("!", "%")) or GAN_DRIVE.fullmatch(dong) else dong for dong in nguon.split("\n"))


def chay_notebook(nb_path: Path, lam_viec: Path) -> None:
    """Chạy lần lượt các ô mã của notebook với thư mục gốc là `lam_viec`.

    Nhánh Colab bị chặn (không gắn Drive, không dùng đường dẫn Drive) để BASE_DIR luôn là thư mục làm việc;
    sau mỗi ô, nếu BASE_DIR trỏ đi nơi khác thì dừng ngay, trước khi ô sau kịp ghi gì."""
    lam_viec = lam_viec.resolve()
    os.chdir(lam_viec)
    sys.path.insert(0, str(lam_viec))
    sys.modules["google.colab"] = None            # `from google.colab import drive` trong try/except sẽ báo ImportError
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    ns = {"__name__": "__main__", "display": print}
    n = 0
    for o in nb["cells"]:
        if o["cell_type"] != "code":
            continue
        print(f"\n######## ô mã {n}", flush=True)
        exec(compile(ma_cua_o("".join(o["source"])), f"<{nb_path.name}, ô mã {n}>", "exec"), ns)
        goc = ns.get("BASE_DIR")
        if goc is not None and Path(goc).resolve() != lam_viec:
            raise SystemExit(f"BASE_DIR của notebook là {goc}, không phải thư mục làm việc {lam_viec}: dừng")
        n += 1
    print(f"\n######## XONG {nb_path.name}: {n} ô mã", flush=True)


# --------------------------------------------------------------------------------------
# Các bước
# --------------------------------------------------------------------------------------

def buoc_moi_truong(a) -> tuple:
    req = DAY / "requirements.txt"
    if not req.exists():
        return HONG, f"không có {req}"
    print(f"Python đang chạy: {platform.python_version()} ({sys.executable})")
    print("Python đã dùng trên Colab: 3.13.16 (phiên GPU), 3.13.18 (phiên CPU)\n")
    print(f"  {'gói':26s} {'ghim':12s} {'đang cài':18s} nhận xét")
    lech, thieu_cpu, ghi = [], [], {"python": platform.python_version(), "platform": platform.platform()}
    for goi, ghim in doc_requirements(req):
        co = phien_ban_cai(goi)
        ghi[goi] = co
        if co is None:
            nx = "KHÔNG CÀI" + (" (chỉ cần cho notebook GPU)" if goi in CHI_GPU else
                                "" if goi in BAT_BUOC else " (chỉ dùng để đối chiếu với thư viện chuẩn)")
            (thieu_cpu if goi in BAT_BUOC else lech).append(goi)
        elif ghim is None:
            nx = "không ghim: phiên bản trên Colab không được ghi lại"
        elif khop_phien_ban(co, ghim):
            nx = "khớp"
        else:
            nx = "KHÁC bản đã dùng"
            lech.append(goi)
        print(f"  {goi:26s} {ghim or '-':12s} {co or '-':18s} {nx}")
    if a.ghi:
        try:
            import torch
            ghi["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "không có GPU"
        except Exception:
            ghi["gpu"] = "không có torch"
        Path(a.ghi).write_text(json.dumps(ghi, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"\nĐã ghi phiên bản đang cài vào {a.ghi}")
    if thieu_cpu:
        return HONG, "thiếu gói cần cho các bước CPU: " + ", ".join(thieu_cpu)
    if lech:
        return LECH, "khác bản ghim hoặc chưa cài: " + ", ".join(lech)
    return DAT, "mọi gói ghim đều khớp"


def buoc_du_lieu(a) -> tuple:
    goc = a.goc
    co, loi = 0, []
    for tep, (bam, n) in DU_LIEU.items():
        p = goc / tep
        if not p.exists():
            print(f"  THIẾU   {tep}")
            continue
        co += 1
        b, m = sha256(p), dem_dong(p)
        dung = b == bam and m == n
        print(f"  {'ĐẠT  ' if dung else 'HỎNG '}   {tep}: {m} câu, SHA-256 {b[:16]}…")
        if not dung:
            loi.append(f"{tep} (cần {n} câu, SHA-256 {bam[:16]}…)")
    if loi:
        return HONG, "tệp khác bản đã dùng để chấm: " + "; ".join(loi)
    if co == 0:
        return BO_QUA, ("không có tệp dữ liệu nào (dữ liệu đề không nằm trong Git). Chép data/processed từ nơi nhóm "
                        "lưu, hoặc dựng lại theo data/DATASHEET.md, Mục 4")
    ghi_chu = f"{co}/{len(DU_LIEU)} tệp có mặt, mã băm khớp"
    if not a.dung_lai:
        return (DAT if co == len(DU_LIEU) else LECH), ghi_chu
    # Dựng lại từ dữ liệu thô vào một thư mục tạm. after_cutoff tự kiểm rằng dữ liệu thô còn tái tạo được đúng
    # từng dòng của eval_main.jsonl (nếu không thì báo lỗi, không ghi gì), rồi dựng hai tệp của đề 2025–2026.
    con_thieu = thieu(goc, ["data/raw", "data/processed/eval_main.jsonl", "data/processed/questions.jsonl"])
    if con_thieu:
        return LECH, ghi_chu + "; không dựng lại được vì thiếu " + ", ".join(con_thieu)
    tam = Path(tempfile.mkdtemp(prefix="tai_lap_du_lieu_"))
    lenh = [sys.executable, "-m", "src.data.after_cutoff", "--raw", str(goc / "data" / "raw"),
            "--base", str(goc / "data" / "processed"), "--out", str(tam / "sau_moc")]
    print(f"\nDựng lại từ data/raw vào {tam} (không ghi vào data/processed):")
    if chay(lenh, cwd=goc) != 0:
        return HONG, "src.data.after_cutoff báo lỗi (xem thông báo ở trên): chưa dựng lại được từ dữ liệu thô"
    for tep in ("eval_sau_moc.jsonl", "eval_doi_chung.jsonl"):
        bam, n = DU_LIEU[f"data/processed/sau_moc/{tep}"]
        b = sha256(tam / "sau_moc" / tep)
        print(f"  {'ĐẠT  ' if b == bam else 'HỎNG '}   dựng lại {tep}: SHA-256 {b[:16]}…")
        if b != bam:
            loi.append(tep)
    if loi:
        return HONG, "tệp dựng lại khác bản đã chấm: " + ", ".join(loi)
    return DAT, ghi_chu + "; dựng lại từ data/raw cho đúng từng byte hai tệp của đề 2025–2026 và tái tạo được eval_main.jsonl"


def buoc_test(a) -> tuple:
    goc = a.goc
    if not (goc / "tests").is_dir():
        return BO_QUA, f"không có {goc / 'tests'}"
    if phien_ban_cai("pytest") is None:
        return HONG, "chưa cài pytest (pip install -r requirements.txt)"
    lenh = [sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"]
    ghi_chu = "cả bộ test"
    try:
        import torch  # noqa: F401
    except Exception:
        lenh += [f"--ignore={t}" for t in TEST_CAN_TORCH]
        ghi_chu = "máy không có torch: bỏ " + ", ".join(Path(t).name for t in TEST_CAN_TORCH)
    ma = chay(lenh, cwd=goc)
    return (DAT if ma == 0 else HONG), ghi_chu + (f"; pytest thoát với mã {ma}" if ma else "")


def kiem_ket_qua(goc: Path, ds: list) -> list:
    """Tên các tệp kết quả còn thiếu, hoặc có nhưng lượt chấm chưa xong."""
    loi = []
    for tep in ds:
        p = goc / tep
        if not p.exists():
            loi.append(tep)
        elif tep.endswith("__trang_thai.json"):
            try:
                xong = json.loads(p.read_text(encoding="utf-8")).get("complete")
            except ValueError:
                xong = False
            if not xong:
                loi.append(tep + " (lượt chấm chưa xong)")
    return loi


def buoc_gpu(a) -> tuple:
    goc = a.goc
    print(f"Thứ tự chạy của cả dự án, và kết quả của từng bước trong {goc}:\n")
    nhan = {"gpu": "GPU (Colab T4)", "cpu": "CPU (phan-tich)", "nguoi": "người làm"}
    chua = []
    for i, b in enumerate(CAC_BUOC, 1):
        loi = kiem_ket_qua(goc, b["ra"])
        print(f"  {i:2d}. [{nhan[b['loai']]:15s}] {b['ten']}: {b['viec']}")
        print(f"        {'đã có kết quả' if not loi else 'CHƯA CÓ: ' + '; '.join(loi[:3]) + (' …' if len(loi) > 3 else '')}")
        if loi and b["loai"] != "cpu":
            chua.append(b["ten"])
    print("\nNotebook GPU chạy trên Google Colab (GPU T4), mỗi notebook tự gắn Drive, chạy test rồi mới chấm, và chạy "
          "tiếp được sau khi phiên bị ngắt (bấm Run all lại). Trên Drive, notebook nằm ở thư mục gốc MyDrive/de-tai-12/.")
    if chua:
        return LECH, f"{len(chua)} bước GPU hoặc bước của người chưa có kết quả: " + ", ".join(chua[:4]) + (" …" if len(chua) > 4 else "")
    return DAT, "mọi bước GPU và bước của người đã có kết quả"


def thu_muc_lam_viec(a) -> Path:
    if getattr(a, "_lam_viec", None) is None:
        a._lam_viec = Path(a.ra).resolve() if a.ra else Path(tempfile.mkdtemp(prefix="tai_lap_"))
        a._lam_viec.mkdir(parents=True, exist_ok=True)
    return a._lam_viec


def dung_thu_muc_lam_viec(goc: Path, lam_viec: Path) -> None:
    """Thư mục làm việc: liên kết tới src/, tests/, data/ và tới các thư mục kết quả ĐẦU VÀO của thư mục gốc;
    thư mục kết quả của các notebook CPU là thư mục mới, nên không tệp nào của thư mục gốc bị ghi đè."""
    if lam_viec == goc or lam_viec.parent == goc / "results":
        raise SystemExit("Thư mục làm việc phải khác thư mục gốc và không nằm trong results/ của nó")
    (lam_viec / "results").mkdir(parents=True, exist_ok=True)
    ra_cpu = {Path(b["ra"][0]).parts[1] for b in CAC_BUOC if b["loai"] == "cpu"}
    lien_ket = [(lam_viec / ten, goc / ten) for ten in ("src", "tests", "data")]
    if (goc / "results").is_dir():
        lien_ket += [(lam_viec / "results" / p.name, p) for p in sorted((goc / "results").iterdir())
                     if p.is_dir() and p.name not in ra_cpu]
    for dich, nguon in lien_ket:
        if nguon.exists() and not os.path.lexists(dich):
            os.symlink(nguon, dich, target_is_directory=True)


def so_voi_tham_chieu(tep_moi: Path, khoa: str, goc: Path) -> tuple:
    """So một tệp kết quả mới với (i) các bảng số chính trong tệp tham chiếu, (ii) cả tệp kết quả cũ nếu có."""
    moi = json.loads(tep_moi.read_text(encoding="utf-8"))
    loi, canh_bao, dong = [], [], []
    if THAM_CHIEU.exists():
        chuan = json.loads(THAM_CHIEU.read_text(encoding="utf-8"))["tep"].get(khoa, {})
        n = lech = 0
        for duong, gia_tri in chuan.items():
            try:
                kq = so_cau_truc(lay(moi, duong), gia_tri, duong)
            except (KeyError, IndexError, TypeError):
                loi.append(f"{duong}: không có trong bản mới")
                continue
            n, lech = n + kq["n_so"], max(lech, kq["lech"])
            loi += kq["khac"]
        dong.append(f"{n} ô số của {len(chuan)} bảng chính khớp bản tham chiếu, lệch lớn nhất {lech:.1e}" if not loi
                    else f"KHÁC bản tham chiếu ở {len(loi)} chỗ")
    else:
        canh_bao.append(f"không có {THAM_CHIEU.name}")
    cu = goc / khoa
    if cu.exists() and cu.resolve() != tep_moi.resolve():
        kq = so_cau_truc(moi, json.loads(cu.read_text(encoding="utf-8")), bo_qua=BO_QUA_KHI_SO)
        # Phần đối chiếu MAPIE của notebook 06 chỉ có khi máy cài mapie: thiếu thì là cảnh báo, không phải lỗi
        thieu_mapie = [k for k in kq["khac"] if "mapie" in k.lower()] if phien_ban_cai("mapie") is None else []
        khac = [k for k in kq["khac"] if k not in thieu_mapie]
        if thieu_mapie:
            canh_bao.append(f"máy không cài mapie nên thiếu {len(thieu_mapie)} mục đối chiếu MAPIE")
        dong.append(f"so cả tệp với kết quả cũ: {kq['n_so']} ô số, lệch lớn nhất {kq['lech']:.1e}" if not khac
                    else f"KHÁC tệp kết quả cũ ở {len(khac)} chỗ")
        loi += khac
    return loi, canh_bao, "; ".join(dong)


def buoc_phan_tich(a) -> tuple:
    goc = a.goc
    cpu = [b for b in CAC_BUOC if b["loai"] == "cpu" and (not a.chi or any(b["ten"].startswith(c) for c in a.chi))]
    if all(thieu(goc, b["can"]) for b in cpu):
        return BO_QUA, ("thiếu đầu vào của mọi notebook CPU, ví dụ " + thieu(goc, cpu[0]["can"])[0]
                        + ". Chép results/04_cham_chinh (bản ghi lượt chấm chính) và data/processed vào thư mục gốc")
    lam_viec = thu_muc_lam_viec(a)
    dung_thu_muc_lam_viec(goc, lam_viec)
    print(f"Thư mục làm việc: {lam_viec}\n")
    hong, lech, bo, dat = [], [], [], []
    for b in cpu:
        ten, ra = b["ten"], b["ra"][0]
        con_thieu = thieu(goc, b["can"])
        nb = tim_notebook(ten, goc)
        if con_thieu or nb is None:
            ly_do = f"thiếu {con_thieu[0]}" if con_thieu else "không tìm thấy tệp notebook"
            print(f"  BỎ QUA  {ten}: {ly_do}")
            bo.append(ten[:2])
            continue
        nhat_ky = lam_viec / "nhat_ky" / f"{ten}.txt"
        ma = chay([sys.executable, str(Path(__file__).resolve()), "_chay-nb", str(nb), str(lam_viec)], cwd=lam_viec, nhat_ky=nhat_ky)
        if ma != 0 or not (lam_viec / ra).exists():
            print(f"  HỎNG    {ten}: notebook dừng với mã {ma}; cuối nhật ký {nhat_ky}:\n{duoi_tep(nhat_ky)}")
            hong.append(ten[:2])
            continue
        loi, canh_bao, tom_tat = so_voi_tham_chieu(lam_viec / ra, ra, goc)
        print(f"  {'HỎNG  ' if loi else 'ĐẠT   '}  {ten}: {tom_tat}" + ("".join(f"\n            lưu ý: {c}" for c in canh_bao)))
        for dong in loi[:8]:
            print(f"            {dong}")
        if len(loi) > 8:
            print(f"            … và {len(loi) - 8} chỗ khác")
        (hong if loi else lech if canh_bao else dat).append(ten[:2])
    ghi_chu = "; ".join(f"{nhan} notebook {', '.join(ds)}" for nhan, ds in
                        (("khớp:", dat), ("khớp nhưng có lưu ý:", lech), ("hỏng:", hong), ("bỏ qua:", bo)) if ds)
    ghi_chu += f"; kết quả mới ở {lam_viec / 'results'}"
    if hong:
        return HONG, ghi_chu
    return (LECH if bo or lech else DAT), ghi_chu


def buoc_soat(a) -> tuple:
    goc, tools = a.goc, DAY / "tools"
    lam_viec = thu_muc_lam_viec(a)
    dir04 = goc / "results" / "04_cham_chinh"

    def tep_kq(tep: str):
        for p in (goc / tep, lam_viec / tep):
            if p.exists():
                return p
        return None

    viec = []                                     # (tên, lệnh hoặc giá trị sai nếu thiếu đầu vào, cần gì)
    d3, d5 = tep_kq("results/06_D3_phan_tich/d3.json"), tep_kq("results/11_D5_bat_dinh_va_tu_choi/d5.json")
    co_chinh = not thieu(goc, ["data/processed/eval_main.jsonl"] + _CHINH)
    can_chinh = "eval_main.jsonl, ba bản ghi của lượt chấm chính trong results/04_cham_chinh"
    viec.append(("D3 (soat_nb06)", d3 and co_chinh and [str(tools / "soat_nb06.py"), str(d3), str(goc), str(dir04)],
                 f"results/06_D3_phan_tich/d3.json, {can_chinh}"))
    viec.append(("D5 (soat_nb11)", d5 and co_chinh and [str(tools / "soat_nb11.py"), str(d5),
                                                        str(goc / "data/processed/eval_main.jsonl"), str(dir04)],
                 f"results/11_D5_bat_dinh_va_tu_choi/d5.json, {can_chinh}"))
    d4 = {"nb07": "07_D4_luong_tu_hoa", "nb08": "08_D4_do_tre_bo_nho", "nb09": "09_D4_speculative_decoding",
          "nb10": "10_D4_cach_chia_luot_goi", "cham": "04_cham_chinh"}
    co_d4 = co_chinh and all((goc / "results" / t).is_dir() for t in d4.values())
    if co_d4:                                     # soat_d4.py đọc bốn thư mục kết quả dưới tên nb07…nb10 và cham
        (lam_viec / "soat_d4").mkdir(exist_ok=True)
        for ngan, dai in d4.items():
            if not os.path.lexists(lam_viec / "soat_d4" / ngan):
                os.symlink(goc / "results" / dai, lam_viec / "soat_d4" / ngan, target_is_directory=True)
    viec.append(("D4 (soat_d4)", co_d4 and [str(tools / "soat_d4.py"), str(lam_viec / "soat_d4"), str(dir04)],
                 f"bốn thư mục kết quả của notebook 07–10, {can_chinh}"))
    # soat_nb17.py cần một thư mục có cả tệp kết quả của notebook 17 lẫn bản notebook ĐÃ CHẠY (trên Drive nằm ở thư mục gốc)
    dir17, ten17 = goc / "results" / "17_D2c_cau_sau_moc", "17_D2c_cau_sau_moc.ipynb"
    nb17 = next((p for p in (dir17 / ten17, goc / ten17) if p.exists()), None)
    co_17 = bool(co_chinh and nb17 and (dir17 / "d2c.json").exists() and (DAY / "notebooks" / ten17).exists()
                 and not thieu(goc, [t for t in DU_LIEU if "sau_moc" in t]))
    if co_17:
        (lam_viec / "soat_nb17").mkdir(exist_ok=True)
        for p in list(dir17.iterdir()) + [nb17]:
            if not os.path.lexists(lam_viec / "soat_nb17" / p.name):
                os.symlink(p, lam_viec / "soat_nb17" / p.name)
    viec.append(("D2c (soat_nb17)", co_17 and [str(tools / "soat_nb17.py"), str(lam_viec / "soat_nb17"), str(goc), str(dir04),
                                               str(DAY / "notebooks" / ten17)],
                 f"results/17_D2c_cau_sau_moc, bản notebook 17 ĐÃ CHẠY (ở thư mục gốc hoặc trong thư mục kết quả), bản gốc "
                 f"notebooks/{ten17} cạnh tai_lap.py, data/processed/sau_moc, {can_chinh}"))

    hong, dat, bo = [], [], []
    for ten, lenh, can in viec:
        if lenh and not Path(lenh[0]).exists():
            lenh, can = None, f"script {Path(lenh[0]).name} trong {tools}"
        if not lenh:
            print(f"  BỎ QUA  {ten}: thiếu một trong các thứ nó cần ({can})")
            bo.append(ten)
            continue
        nhat_ky = lam_viec / "nhat_ky" / (Path(lenh[0]).stem + ".txt")
        ma = chay([sys.executable, "-I"] + lenh, cwd=lam_viec, nhat_ky=nhat_ky)       # -I: tệp kết quả chỉ được đọc như dữ liệu
        van_ban = nhat_ky.read_text(encoding="utf-8", errors="replace")
        n_dat, n_hong = van_ban.count("  ĐẠT   "), van_ban.count("  HỎNG  ")
        print(f"  {'ĐẠT   ' if ma == 0 else 'HỎNG  '}  {ten}: {n_dat} phép kiểm đạt, {n_hong} hỏng (nhật ký: {nhat_ky})")
        if ma != 0:
            print(duoi_tep(nhat_ky, 6))
        (dat if ma == 0 else hong).append(ten)
    if not dat and not hong:
        return BO_QUA, "không có tệp kết quả nào để soát"
    ghi_chu = "; ".join(f"{nhan} {', '.join(ds)}" for nhan, ds in (("đạt:", dat), ("hỏng:", hong), ("bỏ qua:", bo)) if ds)
    return (HONG if hong else LECH if bo else DAT), ghi_chu


def buoc_bao_cao(a) -> tuple:
    goc = a.goc
    # Trên GitHub báo cáo chỉ là bản nộp report/main_45.tex; bản chính report/main.tex (nguồn để sinh bản nộp) chỉ có trên
    # máy của nhóm. Biên dịch mọi tệp chính có mặt.
    tep = [t for t in ("main.tex", "main_45.tex") if (goc / "report" / t).exists()]
    if not tep:
        return BO_QUA, f"không có {goc / 'report' / 'main.tex'} hay main_45.tex"
    ghi_chu, hong = [], []
    if shutil.which("tectonic"):
        for t in tep:
            ma = chay(["tectonic", t], cwd=goc / "report")
            (hong if ma else ghi_chu).append(f"Tectonic báo lỗi ở {t}" if ma else f"đã biên dịch report/{t[:-4]}.pdf")
    else:
        ghi_chu.append("không có lệnh tectonic: không biên dịch")
    if (DAY / "tools" / "kiem_rut_gon.py").exists() and (goc / "report" / "appendix").is_dir():
        if chay([sys.executable, str(DAY / "tools" / "kiem_rut_gon.py")], cwd=goc) != 0:
            hong.append("kiem_rut_gon báo lỗi")
    test = sorted(str(p.relative_to(goc)) for p in (goc / "tests").glob("test_report_*.py"))
    test += [t for t in ("tests/test_part_c.py", "tests/test_rut_gon.py", "tests/test_goi_tai_lap.py") if (goc / t).exists()]
    if test and phien_ban_cai("pytest") is None:
        hong.append("chưa cài pytest nên không chạy được test dò số")
    elif test:
        ma = chay([sys.executable, "-m", "pytest", *test, "-q", "-p", "no:cacheprovider"], cwd=goc)
        (hong if ma else ghi_chu).append("test dò số báo lỗi" if ma else f"{len(test)} tệp test dò số đạt")
    if hong:
        return HONG, "; ".join(hong)
    return (DAT if shutil.which("tectonic") else LECH), "; ".join(ghi_chu)


BUOC = {
    "moi-truong": ("Môi trường", buoc_moi_truong),
    "du-lieu": ("Dữ liệu", buoc_du_lieu),
    "test": ("Bộ test", buoc_test),
    "gpu": ("Các bước cần GPU", buoc_gpu),
    "phan-tich": ("Phân tích (notebook CPU)", buoc_phan_tich),
    "soat": ("Soát độc lập", buoc_soat),
    "bao-cao": ("Báo cáo", buoc_bao_cao),
}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["_chay-nb"]:                  # lệnh nội bộ: chạy một notebook trong tiến trình này
        chay_notebook(Path(argv[1]), Path(argv[2]))
        return 0
    sys.stdout.reconfigure(line_buffering=True)   # để đầu ra của script và của lệnh con không lẫn thứ tự
    ap = argparse.ArgumentParser(description="Đề tài 12 – script tái lập", epilog="Chi tiết: xem chuỗi mô tả ở đầu tệp này và README.md")
    ap.add_argument("lenh", choices=list(BUOC) + ["tat-ca"])
    ap.add_argument("--goc", default=str(DAY), help="thư mục gốc có src/, tests/, data/, results/ (mặc định: thư mục chứa tệp này)")
    ap.add_argument("--ra", default=None, help="thư mục làm việc của phan-tich và soat (mặc định: một thư mục tạm mới)")
    ap.add_argument("--chi", nargs="*", default=None, help="phan-tich: chỉ chạy notebook có tên bắt đầu bằng các chuỗi này, ví dụ --chi 06 11")
    ap.add_argument("--dung-lai", action="store_true", help="du-lieu: dựng lại từ data/raw vào thư mục tạm rồi so mã băm")
    ap.add_argument("--ghi", default=None, help="moi-truong: ghi phiên bản đang cài vào tệp JSON này")
    ap.add_argument("--chat", action="store_true", help="coi LỆCH là hỏng (mã thoát khác 0)")
    a = ap.parse_args(argv)
    a.goc = Path(a.goc).resolve()
    ket_qua = []
    for khoa in (list(BUOC) if a.lenh == "tat-ca" else [a.lenh]):
        ten, ham = BUOC[khoa]
        print(f"\n{'=' * 100}\n== {ten}  (python3 tai_lap.py {khoa})\n{'=' * 100}", flush=True)
        try:
            trang_thai, ghi_chu = ham(a)
        except SystemExit as e:
            trang_thai, ghi_chu = HONG, str(e)
        ket_qua.append((ten, trang_thai, ghi_chu))
        print(f"\n-> {trang_thai}: {ghi_chu}", flush=True)
    if len(ket_qua) > 1:
        print(f"\n{'=' * 100}\n== Tổng kết\n{'=' * 100}")
        for ten, trang_thai, ghi_chu in ket_qua:
            print(f"  {trang_thai:7s} {ten}: {ghi_chu}")
    xau = {HONG, LECH} if a.chat else {HONG}
    return 1 if any(t in xau for _, t, _ in ket_qua) else 0


if __name__ == "__main__":
    sys.exit(main())
