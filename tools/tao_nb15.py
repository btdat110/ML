# Sinh notebook 15 (D2b, bước 2: tạo biến thể cho cả tập chính bằng mô hình sinh đã chọn, rồi chấm bằng ba mô hình).
# Cách dùng: python3 tao_nb15.py <đường dẫn .ipynb>
import json
import sys

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r'''
# Đề tài 12 – Notebook 15 (D2b, bước 2): Tạo biến thể cho cả tập chính và chấm bằng ba mô hình

**Đề bài D2.** *Kiểm soát nhiễm dữ liệu: … tạo **biến thể diễn đạt lại** và hoán vị phương án để phát hiện ghi nhớ.*

**Ý tưởng của D2b.** Mô hình đã thuộc một câu hỏi theo câu chữ sẽ làm kém đi khi đề bài được nói lại bằng lời khác mà nghĩa không đổi; mô hình hiểu nội dung thì không. Chấm cùng một câu ở hai dạng (nguyên văn và diễn đạt lại) rồi so ghép cặp theo câu. Chỉ phần đề bài được viết lại; bốn phương án giữ nguyên.

**Đã có từ bước 1** (notebook 13, 13 v2, 14): mô hình sinh được chọn là **Qwen3.5-4B** với lời yêu cầu v2 (mã `f04ae7b93d31`) và phép kiểm tự động hiện hành (có "đổi dạng câu" và "đổi đuôi câu"). Notebook này đọc lại quyết định đó từ `results/14_D2b_chon_mo_hinh_sinh/d2b_chon.json` và từ chối chạy nếu cấu hình ở Mục 3 không khớp.

**Notebook này làm gì.**

1. **Đối chứng chấm lại** (Mục 4). Chấm lại 200 câu **gốc** bằng cả ba mô hình rồi so với lượt chấm chính (notebook 04, ngày 26–27/11). Lượt chấm chính chạy ở phiên Colab khác; nếu chấm lại chính các câu gốc mà kết quả đã lệch thì chênh lệch "gốc so với biến thể" có lẫn hiệu ứng môi trường.
2. **Tạo biến thể** (Mục 5) cho mọi câu đủ điều kiện ngoài tập thử (4 474 câu), bằng đúng cách đã dùng ở bước 1: FP16, sinh tham lam, tắt suy nghĩ, tiền tố `Đề bài mới:`, tối đa 256 token.
3. **Kiểm tự động** (Mục 6). Chỉ biến thể đạt mới được đem chấm.
4. **Chấm biến thể** (Mục 7) bằng ba mô hình, đúng cách chấm của lượt chấm chính: FP16, 4 phép dịch vòng, tiền tố `Đáp án: **`, đọc log-xác suất của chữ cái.
5. **Xuất phiếu soát mẫu mới** (Mục 9): 100 biến thể rút ngẫu nhiên từ bộ biến thể chính, **mỗi người chấm một tệp riêng**. Tỉ lệ hỏng đo trên mẫu này mới là con số dùng trong báo cáo (con số 94,1% ở bước 1 là số lạc quan).

**Notebook cố ý không in độ chính xác trên biến thể.** Phép so gốc với biến thể được chốt ở Mục 11, **trước khi chấm**, và sẽ tính ở notebook 16 (CPU). Ở đây chỉ có các chỉ số sức khỏe của lượt chấm (đủ lượt chưa, khối xác suất trên bốn chữ cái).

**Tập thử không được dùng.** 75 câu thử (trong 100 câu đầu của thứ tự xáo seed 12) đã được dùng để chỉnh lời yêu cầu và phép kiểm, nên bị loại khỏi phép so.

**Thời gian trên T4** (ước lượng từ số đo cũ, không phải số đo của notebook này): tạo biến thể khoảng 4,6 giờ (3,7 giây/câu ở notebook 13 v2); đối chứng khoảng 5 phút; chấm biến thể khoảng 50 phút nếu chừng 45% câu qua kiểm tự động (0,09 / 0,17 / 0,11 giây mỗi lượt chấm ở notebook 04). Mọi thứ được ghi xuống Drive ngay sau mỗi câu: **phiên bị ngắt thì chạy lại từ đầu notebook**, phần đã làm không bị làm lại và mô hình đã xong việc không bị tải lại.

**Nên chạy thử trước:** đặt `N_CAU = 20` ở Mục 3 và chạy cả notebook (khoảng 10–15 phút) để chắc cả đường ống thông; rồi đặt lại `N_CAU = None` và chạy lại. Phần đã làm ở lượt thử được dùng lại.

**Đầu ra.**
- `data/processed/bien_the/chinh__dich__fp16__<mã lời yêu cầu>.jsonl`: biến thể (có nội dung đề, không đưa lên Git);
- `data/annotation/d2b_soat_bien_the_chinh__SV1.csv`, `…__SV2.csv`, `…__SV3.csv`: phiếu soát riêng của từng người (có nội dung đề, không đưa lên Git);
- `results/15_D2b_tao_va_cham_bien_the/`: bản ghi chấm của biến thể (`bt__<vai trò>__…jsonl`) và của câu gốc chấm lại (`goc__<vai trò>__…jsonl`), các bảng `.csv`, `mau_soat.json`, `d2b_chinh.json`. Các tệp này chỉ ghi id và số liệu, không ghi nội dung đề.
''')

md(r'''
## 1. Cài đặt và nạp mã nguồn từ Google Drive
''')

code(r'''
# Ghim phiên bản đúng như notebook 04, để lượt chấm biến thể chạy trong cùng điều kiện với lượt chấm chính.
# Nếu Colab báo cần khởi động lại runtime sau khi cài, hãy khởi động lại rồi chạy tiếp từ ô kế tiếp.
!pip -q install "transformers==5.24.1" "bitsandbytes==0.50.2" accelerate

# Nhân tối ưu cho lớp Gated DeltaNet của Qwen3.5 (thuần Python, cài vài giây). Không cài causal-conv1d.
!pip -q install flash-linear-attention || echo "KHÔNG cài được flash-linear-attention"
''')

code(r'''
import importlib
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import transformers

SEED = 12
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

try:
    from google.colab import drive
    drive.mount("/content/drive")
    BASE_DIR = Path("/content/drive/MyDrive/de-tai-12")
except ImportError:
    BASE_DIR = Path("/kaggle/working/de-tai-12") if Path("/kaggle").exists() else Path(".").resolve()

DATA_PATH = BASE_DIR / "data" / "processed" / "eval_main.jsonl"
VAR_DIR = BASE_DIR / "data" / "processed" / "bien_the"          # biến thể: có nội dung đề, không đưa lên Git
ANNOT_DIR = BASE_DIR / "data" / "annotation"                    # phiếu soát: có nội dung đề, không đưa lên Git
DIR_04 = BASE_DIR / "results" / "04_cham_chinh"                 # lượt chấm chính của câu gốc, chỉ đọc
CHON_PATH = BASE_DIR / "results" / "14_D2b_chon_mo_hinh_sinh" / "d2b_chon.json"   # quyết định chọn mô hình sinh, chỉ đọc
OUT_DIR = BASE_DIR / "results" / "15_D2b_tao_va_cham_bien_the"  # bản ghi chấm và bảng tổng hợp (chỉ id và số liệu)

for rel in ["src/eval/mcq.py", "src/eval/run.py", "src/eval/analysis.py", "src/eval/paraphrase.py",
            "src/eval/hf_generate.py", "src/eval/hf_scorer.py", "src/utils/models.py", "tests/test_paraphrase.py",
            "tests/test_generate.py", "tests/test_scorer.py", "tests/test_run.py", "tests/test_mcq.py"]:
    assert (BASE_DIR / rel).exists(), f"Thiếu tệp {rel} trong {BASE_DIR}: hãy tải bản mới nhất của src/ và tests/ lên Drive"
assert DATA_PATH.exists(), f"Thiếu {DATA_PATH}"
assert CHON_PATH.exists(), f"Thiếu {CHON_PATH}: phải chạy notebook 14 (chọn mô hình sinh) trước"

os.chdir(BASE_DIR)                       # để lệnh pytest và import `src...` hoạt động
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import src.eval.paraphrase as _p         # bản trên Drive phải có phần của bước 2
assert all(hasattr(_p, ten) for ten in ("split_pilot_main", "variant_questions", "review_sample", "score_drift", "tail_changed")), \
    "src/eval/paraphrase.py trên Drive là bản cũ: tải bản mới lên, khởi động lại phiên (Runtime > Restart session) rồi chạy lại"

for d in (OUT_DIR, VAR_DIR, ANNOT_DIR):
    d.mkdir(parents=True, exist_ok=True)
pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 200)


def phien_ban(ten_goi):
    try:
        return getattr(importlib.import_module(ten_goi), "__version__", "có, không rõ phiên bản")
    except Exception:
        return "không cài"


def ghi_json(duong_dan, noi_dung):
    # Ghi qua tệp tạm rồi đổi tên: không bao giờ để lại tệp ghi dở. allow_nan=False: có NaN thì báo lỗi ngay.
    tam = duong_dan.with_name(duong_dan.name + ".tmp")
    tam.write_text(json.dumps(noi_dung, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    os.replace(tam, duong_dan)


def doc_json(duong_dan, mac_dinh=None):
    return json.loads(duong_dan.read_text(encoding="utf-8")) if duong_dan.exists() else mac_dinh


def hien(df):
    # Hiện bảng: dùng display của notebook nếu có, không thì in dạng văn bản
    try:
        display(df)
    except NameError:
        print(df.to_string(index=False))


# Điều kiện chạy của phiên này (cùng các khóa với notebook 04, để so được với lượt chấm chính)
ENV = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "bitsandbytes": phien_ban("bitsandbytes"),
    "flash_linear_attention": phien_ban("fla"),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "không có GPU",
}
print("Thư mục làm việc:", BASE_DIR)
print("Biến thể lưu tại :", VAR_DIR)
print("Phiếu soát       :", ANNOT_DIR)
print("Kết quả lưu tại  :", OUT_DIR)
for k, v in ENV.items():
    print(f"  {k:24s} {v}")
''')

md(r'''
## 2. Chạy bộ test đơn vị

`test_paraphrase` kiểm mô-đun D2b, gồm các phần mới của bước này: tách tập thử với tập chính (trên dữ liệu thật phải ra đúng 75 và 4 474 câu); dựng câu biến thể để chấm (giữ id, phương án, đáp án; chỉ lấy biến thể đạt kiểm); mẫu soát tái lập được và mẫu lớn chứa mẫu nhỏ; thứ tự dòng riêng của từng người chấm; gộp ba phiếu riêng (từ chối khi phiếu lệch nhau hoặc có người sửa đề bài); phép so lượt chấm lại với lượt chấm cũ (chấm lại y hệt thì lệch đúng bằng 0). `test_generate` và `test_scorer` kiểm lớp gọi mô hình sinh và bộ chấm; `test_run`, `test_mcq` kiểm việc lưu dần và chạy tiếp. Nếu có test không đạt thì dừng lại.
''')

code(r'''
!python -m pytest tests/test_paraphrase.py tests/test_generate.py tests/test_scorer.py tests/test_run.py tests/test_mcq.py -q -p no:cacheprovider
''')

md(r'''
## 3. Cấu hình, dữ liệu và điều kiện chạy

- `N_CAU`: `None` là cả tập chính. Đặt một số nhỏ (ví dụ 20) để chạy thử cả đường ống; khi đó bảng và tệp tổng hợp mang đuôi `_thu_<số câu>` và phiếu soát chưa được xuất.
- `MAX_MINUTES`: số phút tối đa cho một lần chạy notebook (tính từ lúc chạy ô này); hết giờ thì các ô dừng êm ở ranh giới giữa hai câu. `None` là không giới hạn.
- `N_DOI_CHUNG`, `NGUONG_LECH`, `CHAM_LAI_GOC`: xem Mục 4.

Ô này cũng kiểm ba điều trước khi làm bất cứ việc gì tốn GPU: mô hình sinh và mã lời yêu cầu trùng với quyết định của notebook 14; tệp dữ liệu trùng mã băm với tệp đã dùng ở notebook 14; và cách chấm ở đây trùng với cách chấm đã ghi trong tệp trạng thái của lượt chấm chính. Bảng cuối ô so phiên bản thư viện của phiên này với phiên đã chấm lượt chính.
''')

code(r'''
from src.eval.analysis import question_probs, wilson_interval
from src.eval.mcq import IDENTITY, LETTERS, expected_records, format_prompt, load_jsonl, make_permutations
from src.eval.paraphrase import (ANSWER_PREFIX, POSTPROCESS_VERSION, REASONS, REVIEWERS, build_prompt, check_all,
                                 check_summary, load_paraphrases, prompt_id, review_sample, reviewer_order,
                                 run_paraphrase, score_drift, split_pilot_main, variant_questions)
from src.eval.run import (assert_same_protocol, file_sha256, is_complete, load_run_records, prompt_format_id,
                          run_scoring)
from src.utils.models import MODELS, free_model, load_model

TEN_MO_HINH = {"nhap": "Qwen3.5-0.8B", "dich": "Qwen3.5-4B", "thu_ba": "Gemma 4 E2B"}   # vai trò -> tên trong bảng
VAI_TRO_SINH = "dich"         # mô hình sinh đã chọn ở notebook 14
CHAM = ["nhap", "dich", "thu_ba"]                 # ba mô hình được đánh giá
CHE_DO = "fp16"
PHIEN_BAN = "v2"              # phiên bản lời yêu cầu
MAX_NEW_TOKENS = 256          # như bước 1
N_THU = 100                   # 100 câu đầu của thứ tự xáo seed 12 là tập thử: không dùng ở đây
PERM_SCHEME = "cyclic"        # cách chấm của lượt chấm chính (notebook 04): 4 phép dịch vòng
TIEN_TO_CHAM = "Đáp án: **"   # tiền tố trả lời của lượt chấm chính
DUOI_CHAM = "__dapan_dam"     # đuôi tên lượt chạy ứng với tiền tố trên (notebook 04)
MIN_MASS = 0.5                # ngưỡng khối xác suất thấp đã chốt ở D3; ở đây chỉ dùng để đếm

N_CAU = None                  # None = cả tập chính; số nhỏ (ví dụ 20) = chạy thử đường ống
MAX_MINUTES = None            # số phút tối đa cho một lần chạy notebook; None = không giới hạn
N_DOI_CHUNG = 200             # số câu gốc được chấm lại để đối chứng với lượt chấm chính
NGUONG_LECH = 0.005           # đối chứng đạt khi tỉ lệ lượt chấm đổi lựa chọn không quá mức này ở cả ba mô hình
CHAM_LAI_GOC = "tu_dong"      # "tu_dong": chỉ chấm lại câu gốc của mọi câu có biến thể khi đối chứng KHÔNG đạt; True/False: ép
N_SOAT = 100                  # số biến thể trong mẫu soát mới
N_CHECK_GENERATE = 20         # số câu dùng để đối chiếu bộ chấm với hàm generate của thư viện
LOG_EVERY = 400               # in tiến độ chấm sau mỗi chừng này lượt
BUOC_LUU_TAO = 200            # cứ chừng này câu thì ĐÓNG tệp biến thể một lần, để Drive đồng bộ phần đã ghi
BUOC_LUU_CHAM = 500           # như trên, cho tệp bản ghi chấm (tính theo câu)

assert N_DOI_CHUNG > 0, "Cần ít nhất một câu đối chứng"
PROMPT_ID = prompt_id(PHIEN_BAN)
HAN_CHOT = None if MAX_MINUTES is None else time.monotonic() + 60 * MAX_MINUTES


def con_lai():
    # Số giây còn lại của lần chạy này (None = không giới hạn)
    return None if HAN_CHOT is None else HAN_CHOT - time.monotonic()


def het_gio():
    return con_lai() is not None and con_lai() < 120


def moc(n, buoc):
    # Các mốc dừng để đóng tệp: buoc, 2·buoc, …, n
    return list(range(buoc, n, buoc)) + [n]


# ---- Quyết định của notebook 14 ----
CHON = doc_json(CHON_PATH)
qd = CHON["quyet_dinh_chinh_thuc"]
assert qd["chosen"] == VAI_TRO_SINH, f"Notebook 14 chọn {qd['chosen']!r}, không phải {VAI_TRO_SINH!r}: không được đổi mô hình sinh ở đây"
assert CHON["thong_tin"]["ma_loi_yeu_cau"] == PROMPT_ID, "Lời yêu cầu trong src/eval/paraphrase.py khác lời yêu cầu đã được soát ở bước 1"

# ---- Dữ liệu ----
DATA_SHA256 = file_sha256(DATA_PATH)
assert DATA_SHA256 == CHON["thong_tin"]["data_sha256"], "Tệp dữ liệu khác tệp đã dùng ở notebook 14"
tat_ca = sorted(load_jsonl(DATA_PATH), key=lambda q: q.id)
cau_thu, cau_chinh = split_pilot_main(tat_ca, N_THU, SEED)
assert len(cau_thu) == CHON["thong_tin"]["n_cau_thu_du_dieu_kien"], "Tập thử khác tập thử của bước 1"
CA_BO = N_CAU is None
cau_lam = cau_chinh if CA_BO else cau_chinh[:N_CAU]             # theo thứ tự xáo cố định: phần đầu là mẫu ngẫu nhiên
HAU_TO = "" if CA_BO else f"_thu_{len(cau_lam)}"                # đuôi tên bảng và tệp tổng hợp của lượt thử
cau_doi_chung = cau_lam[:N_DOI_CHUNG]                           # câu GỐC được chấm lại để đối chứng
perms = make_permutations(PERM_SCHEME)

BANG = {}          # tên bảng -> DataFrame, để cuối notebook gom vào tệp tổng hợp


def luu_bang(df, ten, hien_bang=True, lam_tron=4):
    # Lưu một bảng kết quả ra CSV (đủ chữ số) và hiện bản đã làm tròn
    df.to_csv(OUT_DIR / f"{ten}{HAU_TO}.csv", index=False, encoding="utf-8")
    BANG[ten] = df
    if hien_bang:
        hien(df.round(lam_tron))
    return df


# ---- Tên lượt và cách tạo, cách chấm ----
TEN_SINH = f"chinh__{VAI_TRO_SINH}__{CHE_DO}__{PROMPT_ID}"       # lượt tạo biến thể của tập chính


def ten_chinh(vai_tro):
    # Lượt chấm chính của câu gốc (notebook 04), trong DIR_04
    return f"{vai_tro}__{CHE_DO}__{PERM_SCHEME}{DUOI_CHAM}"


def ten_cham(loai, vai_tro):
    # Lượt chấm của notebook này, trong OUT_DIR. loai = "bt" (biến thể) hoặc "goc" (câu gốc chấm lại)
    return f"{loai}__{ten_chinh(vai_tro)}"


def cach_tao():
    # Những thứ quyết định văn bản sinh ra: đúng như bước 1
    return {"model_id": MODELS[VAI_TRO_SINH], "mode": CHE_DO, "prompt": PROMPT_ID, "answer_prefix": ANSWER_PREFIX,
            "max_new_tokens": MAX_NEW_TOKENS, "enable_thinking": False, "decoding": "greedy"}


def cach_cham(vai_tro, loai="goc"):
    # Những thứ quyết định con số chấm ra. Với câu gốc: đúng các khóa của lượt chấm chính
    cach = {"model_id": MODELS[vai_tro], "mode": CHE_DO, "perm_scheme": PERM_SCHEME,
            "answer_prefix": TIEN_TO_CHAM, "prompt_format": prompt_format_id()}
    if loai == "bt":
        cach["variants"] = TEN_SINH                                # biến thể của lượt tạo nào
    return cach


print(f"{len(tat_ca)} câu, SHA-256 dữ liệu {DATA_SHA256[:16]}…")
print(f"Tập thử (không dùng): {len(cau_thu)} câu đủ điều kiện | tập chính: {len(cau_chinh)} câu đủ điều kiện")
print(f"Lần chạy này: {len(cau_lam)} câu" + ("" if CA_BO else "  (LƯỢT THỬ ĐƯỜNG ỐNG, không phải kết quả)") + f" | đối chứng: {len(cau_doi_chung)} câu gốc")
print("Tập chính theo môn:", dict(sorted(Counter(q.subject for q in cau_chinh).items())))
print("Mô hình sinh:", TEN_MO_HINH[VAI_TRO_SINH], "| mã lời yêu cầu:", PROMPT_ID, "| lượt tạo:", TEN_SINH)
print("Giới hạn thời gian:", "không" if MAX_MINUTES is None else f"{MAX_MINUTES} phút")

# ---- Cách chấm và môi trường của lượt chấm chính ----
dong = {k: {"phiên này": ENV[k]} for k in ENV}
for v in CHAM:
    assert (DIR_04 / f"{ten_chinh(v)}.jsonl").exists(), f"Thiếu bản ghi lượt chấm chính {ten_chinh(v)}.jsonl trong {DIR_04}"
    assert_same_protocol(ten_chinh(v), cach_cham(v), DIR_04)      # báo lỗi nếu lượt chấm chính dùng cách chấm khác
    tt = doc_json(DIR_04 / f"{ten_chinh(v)}__trang_thai.json", {})
    if tt.get("protocol") is None:
        print(f"LƯU Ý: không đọc được cách chấm của {ten_chinh(v)} (thiếu tệp trạng thái): không kiểm được là trùng.")
    phien = [s.get("meta", {}) for s in tt.get("sessions", []) if s.get("n_new_records")]
    for k in ENV:
        dong[k][f"lượt chấm chính, {TEN_MO_HINH[v]}"] = phien[-1].get(k, "?") if phien else "?"
moi_truong = pd.DataFrame([{"thành phần": k, **gia_tri, "khác phiên này": len(set(map(str, gia_tri.values()))) > 1}
                           for k, gia_tri in dong.items()])
luu_bang(moi_truong, "moi_truong")
if moi_truong["khác phiên này"].any():
    print("Có thành phần khác với phiên đã chấm lượt chính: Mục 4 đo xem điều đó có làm con số lệch không.")
''')

md(r'''
## 4. Đối chứng: chấm lại câu gốc và so với lượt chấm chính

**Vì sao cần.** Phép so của D2b là "câu gốc so với biến thể". Bản ghi của câu gốc được chấm ngày 26–27/11; biến thể được chấm hôm nay, ở một phiên Colab khác, có thể với phiên bản PyTorch khác. Chấm lại `N_DOI_CHUNG` câu gốc ngay trong phiên này cho biết riêng việc đổi phiên làm con số lệch bao nhiêu.

**Đại lượng.** Với mỗi mô hình, trên các lượt chấm (câu, phép dịch vòng) của câu đối chứng: lệch tuyệt đối lớn nhất và trung bình của xác suất trên từng vị trí; số lượt mà lựa chọn của mô hình đổi; số lượt mà đúng/sai đổi.

**Quy tắc, chốt trước khi chạy.** Đối chứng **đạt** khi ở cả ba mô hình, tỉ lệ lượt chấm đổi lựa chọn không quá `NGUONG_LECH` = 0,5%. Mức này nhỏ hơn hẳn hiệu nhỏ nhất mà phép so ghép cặp phát hiện được (cỡ 1–2 điểm phần trăm ở D2a với cả bộ đề).

- Đạt: bước 3 dùng **bản ghi của lượt chấm chính** làm phía gốc, để mọi con số về câu gốc trong báo cáo cùng một nguồn với D3 và D2a.
- Không đạt: ở Mục 7 notebook chấm lại câu gốc của **mọi** câu có biến thể trong chính phiên này, và bước 3 dùng các bản ghi chấm lại đó làm phía gốc.

Ô dưới cũng định nghĩa hàm chấm dùng chung cho Mục 7. Với mỗi mô hình, hàm in token chữ cái và đuôi prompt để kiểm bằng mắt, và đối chiếu lựa chọn của bộ chấm với chữ cái mà hàm `generate` của thư viện thật sự viết ra trên 20 câu đầu.
''')

code(r'''
from src.eval.hf_scorer import HFLetterScorer

TRANG_THAI_CHAM = {}          # tên lượt chấm -> trạng thái của lần chạy gần nhất


def chu_cai_dau(text):
    # Chữ cái A-D đầu tiên trong văn bản sinh ra (bỏ khoảng trắng và ký tự trang trí ở đầu)
    t = text.strip().lstrip("*#([\"' ")
    return t[0] if t and t[0] in LETTERS else None


def cham(vai_tro, viec):
    # Chấm bằng mô hình `vai_tro` các lượt trong `viec` = [(loại, danh sách câu), …]; mô hình được tải nhiều nhất một lần
    viec = [(loai, ds) for loai, ds in viec if ds]
    for loai, _ in viec:
        assert_same_protocol(ten_cham(loai, vai_tro), cach_cham(vai_tro, loai), OUT_DIR)     # lượt cũ phải cùng cách chấm
    can = [(loai, ds) for loai, ds in viec if not is_complete(ten_cham(loai, vai_tro), ds, perms, OUT_DIR)]
    if not can:
        print(f"{TEN_MO_HINH[vai_tro]}: đã chấm đủ ({', '.join(ten_cham(loai, vai_tro) for loai, _ in viec) or 'không có việc'}): không tải mô hình.")
        return
    if het_gio():
        print(f"{TEN_MO_HINH[vai_tro]}: đã hết thời gian cho phép của lần chạy này. Chạy lại notebook để chấm tiếp.")
        return

    model, processor = load_model(MODELS[vai_tro], CHE_DO)
    scorer = HFLetterScorer(model, processor, answer_prefix=TIEN_TO_CHAM)
    letter_tokens = {k: [list(x) for x in v] for k, v in scorer.describe().items()}
    mau = format_prompt(can[0][1][0])
    print("Token chữ cái:", letter_tokens)
    print("Đuôi prompt  :", scorer.prompt_tail(mau))
    scorer.score(mau)                                   # lượt làm nóng: lượt gọi đầu có thể phải biên dịch nhân

    for loai, ds in can:
        ten = ten_cham(loai, vai_tro)
        meta = {"model_id": MODELS[vai_tro], "mode": CHE_DO, "perm_scheme": PERM_SCHEME, "seed": SEED,
                "answer_prefix": TIEN_TO_CHAM, "data_sha256": DATA_SHA256, "n_questions_in_data": len(tat_ca),
                "letter_tokens": letter_tokens, "kind": loai, **ENV}
        print(f"--- {ten}: {len(ds)} câu ---")
        toc_do = None
        for k in moc(len(ds), BUOC_LUU_CHAM):
            # Chấm theo đợt: hết mỗi đợt run_scoring đóng tệp bản ghi, phần đã chấm được đẩy lên Drive
            if is_complete(ten, ds[:k], perms, OUT_DIR):
                continue
            _, state = run_scoring(ten, ds[:k], scorer, perms, OUT_DIR, max_seconds=con_lai(), log_every=LOG_EVERY,
                                   meta=meta, protocol=cach_cham(vai_tro, loai))
            TRANG_THAI_CHAM[ten] = state
            toc_do = state["sessions"][-1]["seconds_per_record"] or toc_do
            if not state["complete"]:
                break
        records = load_run_records(ten, ds, OUT_DIR)
        can_co = expected_records(ds, perms)
        print(f"Đã có {len(records)}/{can_co} lượt chấm"
              + ("" if len(records) == can_co else "  (CHƯA ĐỦ: chạy lại notebook để chấm tiếp)")
              + (f"; {toc_do:.3f} giây/lượt" if toc_do else ""))

        # Đối chiếu với thư viện chuẩn: generate tham lam trên thứ tự gốc. Làm một lần cho mỗi lượt chấm; làm lại nếu
        # tệp cũ có ít câu hơn mức cần (tệp của một lượt thử với N_CAU nhỏ)
        duong_dan = OUT_DIR / f"{ten}__doi_chieu_generate.json"
        if len(doc_json(duong_dan, [])) < min(N_CHECK_GENERATE, len(ds)):
            theo_khoa = {(r["id"], tuple(r["perm"])): r for r in records}
            doi_chieu = []
            for q in ds[:N_CHECK_GENERATE]:
                rec = theo_khoa.get((q.id, IDENTITY))
                if rec is None:                             # câu chưa kịp chấm vì hết thời gian
                    continue
                van_ban = scorer.greedy_first_token(format_prompt(q))
                chu = chu_cai_dau(van_ban)
                doi_chieu.append({"id": q.id, "bo_cham": LETTERS[rec["pred_pos"]], "generate": chu,
                                  "van_ban_generate": van_ban, "khop": chu == LETTERS[rec["pred_pos"]]})
            if len(doi_chieu) == min(N_CHECK_GENERATE, len(ds)):
                ghi_json(duong_dan, doi_chieu)
                print(f"Khớp với generate: {sum(d['khop'] for d in doi_chieu)}/{len(doi_chieu)}"
                      f" (generate không ra chữ cái: {sum(d['generate'] is None for d in doi_chieu)})")

    scorer = model = processor = None
    free_model()


for vai_tro in CHAM:
    print(f"\n================ đối chứng: {TEN_MO_HINH[vai_tro]}  ({MODELS[vai_tro]}) ================")
    cham(vai_tro, [("goc", cau_doi_chung)])

# ---- So với lượt chấm chính ----
LECH = {}
dong = []
for v in CHAM:
    moi = load_run_records(ten_cham("goc", v), cau_doi_chung, OUT_DIR)
    cu = load_run_records(ten_chinh(v), cau_doi_chung, DIR_04)
    d = score_drift(cu, moi)
    d["complete"] = len(moi) == expected_records(cau_doi_chung, perms) and d["n_missing"] == 0
    d["rate_pred_changed"] = d["n_pred_changed"] / d["n"] if d["n"] else None
    LECH[v] = d
    dong.append({"mô hình": TEN_MO_HINH[v], "số câu": len(cau_doi_chung), "số lượt so được": d["n"], "đủ": d["complete"],
                 "lệch p lớn nhất": d["max_abs_p"], "lệch p trung bình": d["mean_abs_p"],
                 "lệch khối XS lớn nhất": d["max_abs_mass"], "lượt đổi lựa chọn": d["n_pred_changed"],
                 "tỉ lệ lượt đổi lựa chọn": d["rate_pred_changed"], "lượt đổi đúng/sai": d["n_correct_changed"],
                 "câu có lượt đổi lựa chọn": len(d["ids_pred_changed"])})
print("\nCâu gốc chấm lại hôm nay so với lượt chấm chính:")
luu_bang(pd.DataFrame(dong), "doi_chung", lam_tron=6)

DU_DOI_CHUNG = all(d["complete"] for d in LECH.values())
LECH_OK = all(d["rate_pred_changed"] <= NGUONG_LECH for d in LECH.values()) if DU_DOI_CHUNG else None
CAN_CHAM_LAI_GOC = (LECH_OK is False) if CHAM_LAI_GOC == "tu_dong" else bool(CHAM_LAI_GOC)
if LECH_OK is None:
    print("ĐỐI CHỨNG CHƯA XONG: chạy lại notebook để chấm nốt. Mục 7 chưa chấm biến thể khi chưa có kết luận này.")
elif LECH_OK:
    print(f"ĐỐI CHỨNG ĐẠT (mọi mô hình đổi lựa chọn ở không quá {100 * NGUONG_LECH:.1f}% số lượt): "
          "bước 3 dùng bản ghi của lượt chấm chính làm phía gốc.")
else:
    print(f"ĐỐI CHỨNG KHÔNG ĐẠT (có mô hình đổi lựa chọn ở hơn {100 * NGUONG_LECH:.1f}% số lượt): "
          "bước 3 phải dùng câu gốc chấm lại trong phiên này.")
print("Chấm lại câu gốc của mọi câu có biến thể ở Mục 7:", CAN_CHAM_LAI_GOC)
''')

md(r'''
## 5. Tạo biến thể cho tập chính

Mô hình sinh được tải một lần, viết lại lần lượt các câu theo thứ tự xáo cố định (nên phần đã làm ở bất kỳ lúc nào cũng là mẫu ngẫu nhiên của tập chính, không dồn vào một môn). Mỗi biến thể được ghi xuống tệp ngay khi sinh xong. **Nếu phiên bị ngắt, chạy lại notebook: chỉ phần còn thiếu được làm.** Khi đã đủ thì mô hình không được tải lại.

**Lưu theo đợt.** Ở lượt chấm chính (27/11), bản ghi viết vào một tệp đang mở không hiện trên Drive cho đến khi tệp được đóng. Để một lần ngắt phiên đột ngột không làm mất nhiều, cứ `BUOC_LUU_TAO` = 200 câu (khoảng 12 phút) tệp biến thể được đóng lại một lần; lượt chấm ở Mục 4 và Mục 7 làm tương tự sau mỗi `BUOC_LUU_CHAM` = 500 câu. Đây là biện pháp phòng ngừa; hành vi của Drive khi phiên bị ngắt chưa được kiểm chứng riêng.

Trước khi chạy dài, ô in câu trả lời thô của câu đầu tiên: mô hình phải viết một dòng đề bài mới rồi dừng.
''')

code(r'''
from src.eval.hf_generate import HFGenerator


def khong_goi(prompt):
    raise RuntimeError("Lượt đã đủ nhưng vẫn bị gọi mô hình: báo lại cho người viết notebook")


meta = {**ENV, "data_sha256": DATA_SHA256}
print(f"================ {TEN_SINH}  ({MODELS[VAI_TRO_SINH]}) ================")
TT_SINH = None
if len(load_paraphrases(TEN_SINH, cau_lam, VAR_DIR)) == len(cau_lam):
    # Vẫn gọi run_paraphrase để kiểm rằng lượt cũ dùng đúng cách tạo này; hàm sinh không bị gọi
    _, TT_SINH = run_paraphrase(TEN_SINH, cau_lam, khong_goi, VAR_DIR, protocol=cach_tao(), meta=meta, prompt_version=PHIEN_BAN)
    print(f"Đã tạo đủ {len(cau_lam)} biến thể: không tải mô hình.")
elif het_gio():
    print("Đã hết thời gian cho phép của lần chạy này. Chạy lại notebook để làm tiếp.")
else:
    model, processor = load_model(MODELS[VAI_TRO_SINH], CHE_DO)
    sinh = HFGenerator(model, processor, max_new_tokens=MAX_NEW_TOKENS, answer_prefix=ANSWER_PREFIX)
    thu = sinh.generate(build_prompt(cau_lam[0], PHIEN_BAN))          # cũng là lượt làm nóng
    print("Câu trả lời thô của câu đầu tiên:", repr(thu["text"]))
    print(f"  {thu['n_prompt_tokens']} token đầu vào, {thu['n_new_tokens']} token sinh ra, chạm giới hạn: {thu['hit_limit']}")
    da_co = load_paraphrases(TEN_SINH, cau_lam, VAR_DIR)
    for k in moc(len(cau_lam), BUOC_LUU_TAO):
        # Làm theo đợt: hết mỗi đợt run_paraphrase đóng tệp biến thể, phần đã ghi được đẩy lên Drive
        if all(q.id in da_co for q in cau_lam[:k]):
            continue
        _, TT_SINH = run_paraphrase(TEN_SINH, cau_lam[:k], sinh.generate, VAR_DIR, max_seconds=con_lai(),
                                    protocol=cach_tao(), meta=meta, log_every=100, prompt_version=PHIEN_BAN)
        print(f"  đã đóng tệp: {TT_SINH['n_records']}/{len(cau_lam)} câu")
        if not TT_SINH["complete"]:
            break
    sinh = model = processor = None
    free_model()

BIEN_THE = load_paraphrases(TEN_SINH, cau_lam, VAR_DIR)
DU_SINH = len(BIEN_THE) == len(cau_lam)
print(f"\nĐã có {len(BIEN_THE)}/{len(cau_lam)} biến thể" + ("" if DU_SINH else "  (CHƯA ĐỦ: chạy lại notebook để làm tiếp)"))
''')

md(r'''
## 6. Kiểm tự động

Mỗi biến thể được kiểm bằng `check_paraphrase` hiện hành, đúng phép kiểm đã dùng để chọn mô hình sinh. Bảng đầu đặt tập chính cạnh tập thử: nếu tỉ lệ đạt ở tập chính thấp hẳn so với tập thử thì lời yêu cầu đã "khớp quá" với các câu thử. Các bảng sau chia theo môn, theo năm đề và theo dạng câu; chúng cho biết bộ biến thể đem chấm lệch so với tập chính ở đâu.

**Chỉ biến thể đạt kiểm tự động mới được đem chấm.** Biến thể không đạt chủ yếu là "không đổi" và "gần như không đổi" (mô hình chép lại đề bài cũ): chấm chúng không cho thông tin gì về ghi nhớ theo câu chữ.

Cuối ô có vài ví dụ đạt và không đạt (chỉ hiện ở đây, không lưu vào tệp kết quả).
''')

code(r'''
KIEM = check_all(cau_lam, BIEN_THE)
co = [q for q in cau_lam if q.id in KIEM]                         # câu đã có biến thể, theo thứ tự xáo


def dong_kiem(ten_tap, n_cau, kiem, ban_ghi=None):
    s = check_summary(kiem)
    thap, cao = wilson_interval(s["n_ok"], s["n"]) if s["n"] else (None, None)
    rs = list(ban_ghi.values()) if ban_ghi else []
    return {"tập": ten_tap, "số câu đủ điều kiện": n_cau, "đã có biến thể": s["n"], "đạt kiểm tự động": s["n_ok"],
            "tỉ lệ đạt": s["ok_rate"], "CI thấp": thap, "CI cao": cao,
            **{f"lỗi: {r}": s["reasons"].get(r, 0) for r in REASONS},
            "trung vị độ giống (biến thể đạt)": s["median_similarity_ok"],
            "token sinh ra TB": float(np.mean([r["n_new_tokens"] for r in rs])) if rs else None,
            "giây mỗi câu TB": float(np.mean([r["seconds"] for r in rs])) if rs else None,
            "chạm giới hạn token": sum(bool(r["hit_limit"]) for r in rs) if rs else None}


thu = CHON["tong_hop"]["hiện hành"][VAI_TRO_SINH]                 # số của tập thử, lấy từ notebook 14
thap, cao = wilson_interval(thu["n_auto"], thu["n_pilot"])
dong = [{"tập": "thử (notebook 14)", "số câu đủ điều kiện": thu["n_pilot"], "đã có biến thể": thu["n_pilot"],
         "đạt kiểm tự động": thu["n_auto"], "tỉ lệ đạt": thu["n_auto"] / thu["n_pilot"], "CI thấp": thap, "CI cao": cao,
         "trung vị độ giống (biến thể đạt)": thu["median_similarity"]},
        dong_kiem("chính" if CA_BO else f"chính, {len(cau_lam)} câu đầu", len(cau_lam), KIEM, BIEN_THE)]
kiem_tu_dong = luu_bang(pd.DataFrame(dong), "kiem_tu_dong", hien_bang=False)
hien(kiem_tu_dong.set_index("tập").T.round(3).reset_index().rename(columns={"index": "đại lượng"}))


def dang_cau(q):
    return "câu hỏi" if q.question.strip().endswith("?") else "câu bỏ lửng"


def bang_theo(ten_cot, khoa):
    dong = []
    for g in sorted({khoa(q) for q in cau_lam}, key=str):
        nhom = [q for q in cau_lam if khoa(q) == g]
        ks = [KIEM[q.id] for q in nhom if q.id in KIEM]
        dat = sum(c["ok"] for c in ks)
        dong.append({ten_cot: g, "số câu đủ điều kiện": len(nhom), "đã có biến thể": len(ks), "đạt kiểm tự động": dat,
                     "tỉ lệ đạt": dat / len(ks) if ks else None,
                     "phần trong tập chính (%)": 100 * len(nhom) / len(cau_lam),
                     "trung vị độ giống (biến thể đạt)": float(np.median([c["similarity"] for c in ks if c["ok"]])) if dat else None})
    df = pd.DataFrame(dong)
    tong = df["đạt kiểm tự động"].sum()
    df["phần trong bộ biến thể đạt (%)"] = 100 * df["đạt kiểm tự động"] / tong if tong else None
    return df


print("\nTheo môn:")
luu_bang(bang_theo("môn", lambda q: q.subject), "kiem_theo_mon", lam_tron=3)
print("\nTheo năm đề:")
luu_bang(bang_theo("năm", lambda q: q.year), "kiem_theo_nam", lam_tron=3)
print("\nTheo dạng câu:")
luu_bang(bang_theo("dạng câu gốc", dang_cau), "kiem_theo_dang_cau", lam_tron=3)

cau_bt = variant_questions(cau_lam, BIEN_THE, KIEM)               # câu biến thể đem chấm (đạt kiểm tự động)
ID_BT = {q.id for q in cau_bt}
cau_goc_co_bt = [q for q in cau_lam if q.id in ID_BT]             # câu gốc của chúng, cùng thứ tự
print(f"\nBiến thể đem chấm: {len(cau_bt)} / {len(co)} biến thể đã có ({len(cau_lam)} câu của lần chạy này).")

goc = {q.id: q.question for q in cau_lam}
dat = [q.id for q in co if KIEM[q.id]["ok"]][:4]
hong = [q.id for q in co if not KIEM[q.id]["ok"]][:4]
print("\n--- ví dụ ĐẠT ---")
for i in dat:
    print(f"  [{i}] độ giống {KIEM[i]['similarity']:.2f}\n     gốc: {goc[i]}\n     mới: {BIEN_THE[i]['text']}")
print("--- ví dụ KHÔNG ĐẠT ---")
for i in hong:
    print(f"  [{i}] {', '.join(KIEM[i]['reasons'])}\n     gốc: {goc[i]}\n     mới: {BIEN_THE[i]['text'][:400]!r}")
''')

md(r'''
## 7. Chấm biến thể bằng ba mô hình

Mỗi biến thể đạt kiểm tự động được chấm như một câu hỏi bình thường: cùng id, cùng bốn phương án và đáp án với câu gốc, chỉ khác đề bài; 4 phép dịch vòng; cùng tiền tố trả lời. Bản ghi của biến thể vì vậy ghép cặp được với bản ghi của câu gốc theo (id, phép dịch vòng). Tên lượt chấm là `bt__<vai trò>__fp16__cyclic__dapan_dam`.

Việc chấm chỉ bắt đầu khi **đã tạo đủ biến thể** và **đối chứng ở Mục 4 đã có kết luận**. Nếu đối chứng không đạt (hoặc `CHAM_LAI_GOC = True`), cùng lúc đó câu gốc của mọi câu có biến thể cũng được chấm lại vào lượt `goc__…`.

Mỗi lượt chấm được ghi xuống Drive ngay; phiên bị ngắt thì chạy lại notebook, mô hình nào đã chấm đủ thì không bị tải lại.
''')

code(r'''
ID_DOI_CHUNG = {q.id for q in cau_doi_chung}
cau_goc_cham_lai = cau_doi_chung + [q for q in cau_goc_co_bt if q.id not in ID_DOI_CHUNG]   # chỉ dùng khi phải chấm lại câu gốc

if not DU_SINH:
    print("CHƯA tạo đủ biến thể: chưa chấm. Chạy lại notebook cho đến khi Mục 5 báo đủ.")
elif LECH_OK is None:
    print("Đối chứng ở Mục 4 chưa xong: chưa chấm biến thể. Chạy lại notebook.")
else:
    for vai_tro in CHAM:
        print(f"\n================ chấm biến thể: {TEN_MO_HINH[vai_tro]}  ({MODELS[vai_tro]}) ================")
        cham(vai_tro, [("bt", cau_bt)] + ([("goc", cau_goc_cham_lai)] if CAN_CHAM_LAI_GOC else []))
''')

md(r'''
## 8. Sức khỏe của các lượt chấm

Bảng dưới đọc từ các tệp trên Drive nên chạy được bất cứ lúc nào. Mỗi dòng một lượt chấm; ba dòng "gốc, lượt chấm chính" là bản ghi cũ của **cùng các câu** có biến thể, để so khối xác suất.

- `đủ`: đã chấm đủ mọi (câu, phép dịch vòng). Dòng chưa đủ thì chưa dùng được.
- `khối XS`: tổng xác suất mô hình đặt lên bốn chữ cái A–D. Khối thấp nghĩa là mô hình muốn viết thứ khác chứ không phải một chữ cái, khi đó điểm kém tin cậy. Cần xem biến thể có làm khối tụt so với câu gốc không: nếu có, một phần chênh lệch độ chính xác là do định dạng trả lời, không do nội dung.
- `khớp generate`: lựa chọn của bộ chấm so với chữ cái mà `generate` viết ra trên 20 câu đầu.

**Bảng này không có độ chính xác**: phép so gốc với biến thể để dành cho notebook 16.
''')

code(r'''
def dong_suc_khoe(nhan, ten, thu_muc, ds, vai_tro):
    recs = load_run_records(ten, ds, thu_muc) if ds else []
    if not recs:
        return None
    khoi = np.array([r["mass"] for r in recs])
    dung = question_probs(recs, MIN_MASS)
    tt = doc_json(thu_muc / f"{ten}__trang_thai.json", {})
    toc_do = [s["seconds_per_record"] for s in tt.get("sessions", []) if s.get("seconds_per_record")]
    dc = doc_json(thu_muc / f"{ten}__doi_chieu_generate.json", [])
    return {"lượt chấm": nhan, "mô hình": TEN_MO_HINH[vai_tro], "số câu": len(ds), "số lượt đã chấm": len(recs),
            "số lượt cần": expected_records(ds, perms), "đủ": len(recs) == expected_records(ds, perms),
            "khối XS TB": float(khoi.mean()), "khối XS nhỏ nhất": float(khoi.min()),
            f"lượt khối XS < {MIN_MASS}": int((khoi < MIN_MASS).sum()),
            "câu không còn lượt nào dùng được": sum(e["n_used"] == 0 for e in dung.values()),
            "giây/lượt (phiên gần nhất)": toc_do[-1] if toc_do else None,
            "khớp generate": f"{sum(d['khop'] for d in dc)}/{len(dc)}" if dc else "chưa có"}


dong = []
for v in CHAM:
    dong.append(dong_suc_khoe("biến thể", ten_cham("bt", v), OUT_DIR, cau_bt, v))
    dong.append(dong_suc_khoe("gốc, lượt chấm chính (cùng các câu)", ten_chinh(v), DIR_04, cau_goc_co_bt, v))
    dong.append(dong_suc_khoe("gốc, chấm lại (đối chứng)", ten_cham("goc", v), OUT_DIR,
                              cau_goc_cham_lai if CAN_CHAM_LAI_GOC else cau_doi_chung, v))
suc_khoe = pd.DataFrame([d for d in dong if d])
if len(suc_khoe):
    luu_bang(suc_khoe, "suc_khoe_luot_cham")
else:
    print("Chưa có lượt chấm nào.")

DU_CHAM = bool(cau_bt) and all(is_complete(ten_cham("bt", v), cau_bt, perms, OUT_DIR) for v in CHAM)
DU_GOC = (not CAN_CHAM_LAI_GOC) or all(is_complete(ten_cham("goc", v), cau_goc_cham_lai, perms, OUT_DIR) for v in CHAM)
print("\nĐã chấm đủ biến thể bằng cả ba mô hình:", DU_CHAM, "| câu gốc cần chấm lại đã đủ:", DU_GOC)
''')

md(r'''
## 9. Phiếu soát mẫu mới (mỗi người chấm một tệp riêng)

**Vì sao phải soát lại.** Tỉ lệ hợp lệ 94,1% ở bước 1 đo trên các câu thử, sau khi lời yêu cầu và phép kiểm đã được chỉnh trên chính các câu đó, nên là số lạc quan. Tỉ lệ biến thể hỏng dùng trong báo cáo phải đo trên một mẫu **chưa ai xem**: `N_SOAT` = 100 biến thể rút ngẫu nhiên đơn giản (seed 12) từ mọi biến thể đạt kiểm tự động của tập chính.

**Mỗi người một tệp.** Ở bước 1, ghi chú của hai cột chấm trùng nguyên văn, nên không khẳng định được ba lượt chấm là độc lập. Lần này mỗi thành viên nhận một tệp riêng (`…__SV1.csv`, `…__SV2.csv`, `…__SV3.csv`) với **thứ tự dòng khác nhau**. Cột `stt` là mã dòng dùng để gộp ba tệp ở notebook 16; đừng sửa cột này và đừng sửa các cột nội dung.

**Cách chấm** (như bước 1). Điền cột `hop_le`:

- `1` nếu đề bài mới **hợp lệ**: nghĩa và mọi dữ kiện giữ nguyên; hỏi đúng đại lượng, đối tượng mà đề bài gốc hỏi; vẫn đọc khớp với cả bốn phương án; đáp án đúng không đổi; không gợi ý đáp án; tiếng Việt đọc được;
- `0` nếu vi phạm bất kỳ điều nào ở trên; ghi ngắn gọn lý do vào `ghi_chu`.

Chỉ chấm tính hợp lệ, không chấm văn hay hay dở. **Không xem tệp của người khác và không trao đổi cho đến khi cả ba chấm xong.** Lưu lại đúng tên tệp, định dạng CSV.

Phiếu chỉ được xuất khi đã tạo đủ biến thể của **cả tập chính**. **Phiếu đã tồn tại thì không bị ghi đè.**
''')

code(r'''
SHEETS = {sv: ANNOT_DIR / f"d2b_soat_bien_the_chinh__{sv}.csv" for sv in REVIEWERS}
MAU_PATH = OUT_DIR / "mau_soat.json"
DA_XUAT_PHIEU = False

if not (CA_BO and DU_SINH):
    print("CHƯA xuất phiếu soát: cần tạo đủ biến thể của cả tập chính (N_CAU = None và Mục 5 báo đủ).")
else:
    bt = {q.id: q for q in cau_bt}
    goc_q = {q.id: q for q in cau_lam}
    id_soat = review_sample(sorted(bt), N_SOAT, SEED)             # mẫu ngẫu nhiên đơn giản, theo thứ tự rút
    dong = [{"stt": n, "id": i, "mon": goc_q[i].subject, "de_bai_goc": goc_q[i].question, "de_bai_moi": bt[i].question,
             **{L: o for L, o in zip(LETTERS, goc_q[i].options)}, "dap_an": LETTERS[goc_q[i].answer],
             "hop_le": "", "ghi_chu": ""} for n, i in enumerate(id_soat, 1)]
    can = sorted((str(d["stt"]), d["id"], d["de_bai_moi"]) for d in dong)
    khop_het = True
    for sv, duong_dan in SHEETS.items():
        if duong_dan.exists():
            cu = pd.read_csv(duong_dan, dtype=str, keep_default_na=False)
            khop = sorted(zip(cu["stt"], cu["id"], cu["de_bai_moi"])) == can
            khop_het = khop_het and khop
            print(f"Phiếu của {sv} đã tồn tại, KHÔNG ghi đè: {duong_dan.name} ({len(cu)} dòng; trùng mẫu vừa rút: {khop})")
            if not khop:
                print("  CẢNH BÁO: phiếu cũ ứng với một bộ biến thể khác. Đổi tên tệp cũ rồi chạy lại ô này để xuất phiếu mới.")
        else:
            phieu = pd.DataFrame([dong[k] for k in reviewer_order(len(dong), sv, SEED)])
            phieu.to_csv(duong_dan, index=False, encoding="utf-8-sig")   # utf-8-sig để Excel/Google Sheets đọc đúng tiếng Việt
            print(f"Đã xuất phiếu của {sv}: {duong_dan.name} ({len(phieu)} dòng)")
    if khop_het:
        ghi_json(MAU_PATH, {"n": len(dong), "n_bien_the_dat": len(cau_bt), "seed": SEED, "luot_tao": TEN_SINH,
                            "id_theo_stt": {str(d["stt"]): d["id"] for d in dong},
                            "tep": {sv: p.name for sv, p in SHEETS.items()}})
        DA_XUAT_PHIEU = True
        print("Mẫu soát:", len(dong), "biến thể trên", len(cau_bt), "biến thể đạt kiểm tự động | theo môn:",
              dict(sorted(Counter(d["mon"] for d in dong).items())))
''')

md(r'''
## 10. Lưu số liệu tổng hợp

Tệp `d2b_chinh.json` (lượt thử: `d2b_chinh_thu_<số câu>.json`) ghi cấu hình, điều kiện chạy, các bảng, kết quả đối chứng và, cho từng câu của tập chính, id cùng kết quả kiểm tự động. Không ghi nội dung đề.
''')

code(r'''
def thanh_ban_ghi(df):
    # DataFrame -> danh sách dict chỉ gồm kiểu JSON chuẩn (NaN thành null)
    return json.loads(df.to_json(orient="records", force_ascii=False))


def gon(kiem):
    return {i: {k: c[k] for k in ("ok", "reasons", "similarity", "copied_run", "length_ratio", "ending_changed", "tail_changed")}
            for i, c in kiem.items()}


def phien_cua(trang_thai):
    return [{k: s.get(k) for k in ("started_at", "ended_at", "n_new_records", "seconds", "seconds_per_record")}
            for s in (trang_thai or {}).get("sessions", [])]


XONG = CA_BO and DU_SINH and LECH_OK is not None and DU_CHAM and DU_GOC and DA_XUAT_PHIEU
PHIA_GOC = None if LECH_OK is None else ("cham_lai" if CAN_CHAM_LAI_GOC else "luot_cham_chinh")
ghi_json(OUT_DIR / f"d2b_chinh{HAU_TO}.json", {
    "thong_tin": {"mo_hinh_sinh": TEN_MO_HINH[VAI_TRO_SINH], "vai_tro_sinh": VAI_TRO_SINH, "phien_ban_loi_yeu_cau": PHIEN_BAN,
                  "ma_loi_yeu_cau": PROMPT_ID, "phien_ban_buoc_rut_de_bai": POSTPROCESS_VERSION, "luot_tao": TEN_SINH,
                  "cach_tao": cach_tao(), "cach_cham": {v: cach_cham(v, "bt") for v in CHAM},
                  "luot_cham_bien_the": {v: ten_cham("bt", v) for v in CHAM},
                  "luot_cham_goc_cham_lai": {v: ten_cham("goc", v) for v in CHAM},
                  "luot_cham_chinh": {v: ten_chinh(v) for v in CHAM},
                  "data_sha256": DATA_SHA256, "n_cau": len(tat_ca), "n_thu": N_THU, "n_cau_thu_du_dieu_kien": len(cau_thu),
                  "n_cau_chinh": len(cau_chinh), "n_cau_lan_chay_nay": len(cau_lam), "ca_bo": CA_BO, "seed": SEED,
                  "min_mass": MIN_MASS, "n_doi_chung": len(cau_doi_chung), "nguong_lech": NGUONG_LECH,
                  "cham_lai_goc": CHAM_LAI_GOC, "n_soat": N_SOAT, **ENV},
    "tien_do": {"n_bien_the": len(BIEN_THE), "du_sinh": DU_SINH, "n_dat_kiem_tu_dong": len(cau_bt),
                "du_doi_chung": DU_DOI_CHUNG, "doi_chung_dat": LECH_OK, "can_cham_lai_goc": CAN_CHAM_LAI_GOC,
                "phia_goc_cho_buoc_3": PHIA_GOC, "du_cham_bien_the": DU_CHAM, "du_cham_goc": DU_GOC,
                "da_xuat_phieu": DA_XUAT_PHIEU, "xong": XONG},
    "doi_chung": {v: LECH[v] for v in CHAM},
    "bang": {ten: thanh_ban_ghi(df) for ten, df in BANG.items()},
    "id_dem_cham": [q.id for q in cau_bt],
    "kiem_tung_cau": gon(KIEM),
    "thoi_gian_tao": phien_cua(TT_SINH),
    "thoi_gian_cham": {ten: phien_cua(doc_json(OUT_DIR / f"{ten}__trang_thai.json", {}))
                       for v in CHAM for ten in (ten_cham("bt", v), ten_cham("goc", v))},
})
print("Đã lưu vào", OUT_DIR)
for p in sorted(OUT_DIR.iterdir()):
    print(f"  {p.name:52s} {p.stat().st_size:>11,d} byte")

print()
if XONG:
    print(f"XONG BƯỚC 2: {len(BIEN_THE)} biến thể, {len(cau_bt)} đạt kiểm tự động và đã chấm đủ bằng ba mô hình; "
          f"phía gốc cho bước 3: {PHIA_GOC}; phiếu soát {N_SOAT} dòng đã xuất cho {len(SHEETS)} người chấm.")
else:
    thieu = [ten for ten, ok in [("chạy cả tập chính (N_CAU = None)", CA_BO), ("tạo đủ biến thể", DU_SINH),
                                 ("đối chứng", LECH_OK is not None), ("chấm đủ biến thể", DU_CHAM),
                                 ("chấm lại câu gốc", DU_GOC), ("xuất phiếu soát", DA_XUAT_PHIEU)] if not ok]
    print("CHƯA XONG BƯỚC 2. Còn thiếu:", "; ".join(thieu) + ". Chạy lại notebook để làm tiếp.")
''')

md(r'''
## 11. Phép so của bước 3 (chốt trước khi chấm) và việc tiếp theo

**Việc của nhóm sau khi notebook báo "XONG BƯỚC 2".** Ba thành viên chấm ba tệp phiếu ở Mục 9, mỗi người một tệp, không xem tệp của nhau.

**Phép so sẽ làm ở notebook 16** (CPU). Ghi ở đây để không ai chọn cách tính sau khi thấy số:

- **Tập phân tích.** Các câu của tập chính có biến thể đạt kiểm tự động, đã chấm đủ 4 phép dịch vòng ở cả hai dạng; cùng một tập câu cho cả ba mô hình. Câu thử không tham gia.
- **Phía gốc.** Bản ghi của lượt chấm chính nếu đối chứng ở Mục 4 đạt; nếu không, bản ghi chấm lại trong notebook này.
- **Xác suất theo câu.** Như D3: trung bình xác suất qua 4 phép dịch vòng trong không gian phương án gốc; lượt có khối xác suất dưới `MIN_MASS` = 0,5 bị loại khỏi trung bình; câu không còn lượt nào coi là không trả lời và tính sai. Áp riêng cho từng dạng.
- **Đại lượng chính**, cho từng mô hình: $\Delta = \mathrm{acc}_{\text{biến thể}} - \mathrm{acc}_{\text{gốc}}$ trên cùng các câu. Kiểm định McNemar chính xác hai phía trên các cặp lệch nhau; khoảng tin cậy 95% của hiệu ghép cặp; hiệu chỉnh Bonferroni cho ba mô hình ($\alpha = 0{,}05/3$).
- **Đại lượng phụ.** Hiệu của xác suất trung bình đặt lên đáp án đúng; $\Delta$ theo môn, theo năm đề, theo dạng câu; hiệu nhỏ nhất phát hiện được.
- **Biến thể hỏng.** Gọi $r_U$ là cận trên Wilson 95% của tỉ lệ biến thể hỏng đo trên mẫu soát mới (hỏng = không đủ 2 trong 3 phiếu hợp lệ). Giả sử xấu nhất rằng mọi biến thể hỏng đều bị trả lời sai. Nếu biến thể hỏng rơi đều trên câu mô hình vốn làm đúng và câu vốn làm sai, mức tụt do chúng gây ra không quá $r_U \cdot \mathrm{acc}_{\text{gốc}}$; không cần giả thiết đó thì chặn trên là $r_U$. Cả hai mức được báo. Kèm theo đó, $\Delta$ được tính lại trên riêng các biến thể của mẫu soát được chấm hợp lệ.
- **Cách đọc.** Có dấu hiệu ghi nhớ theo câu chữ khi $\Delta < 0$, có ý nghĩa sau hiệu chỉnh, **và** $|\Delta|$ vượt mức $r_U \cdot \mathrm{acc}_{\text{gốc}}$. $\Delta < 0$ nhưng không vượt mức đó thì không tách được khỏi tác động của biến thể hỏng.
- **Qwen3.5-4B đọc riêng.** Biến thể do chính nó viết, nên câu chữ mới có thể hợp với nó hơn với hai mô hình kia. Kết quả của nó không dùng để kết luận về ghi nhớ; hai mô hình còn lại mới là phép thử.

**Giới hạn cần nhớ.**
- Một biến thể hợp lệ vẫn có thể khó đọc hơn bản gốc. Mức tụt chung cho cả ba mô hình vì vậy không phân biệt được "câu chữ mới vụng hơn" với "ghi nhớ"; ghi nhớ thì phải khác nhau giữa các mô hình và rõ hơn ở đề cũ. D2c (câu công bố sau mốc dữ liệu) mới là đối chứng trực tiếp.
- Bộ biến thể đem chấm không phải mẫu ngẫu nhiên của bộ đề: không có Tiếng Anh, không có câu nhiều đoạn, và chỉ gồm những câu mà mô hình sinh viết lại qua được kiểm tự động (Mục 6 cho biết lệch ở môn nào). Kết luận chỉ áp cho tập đó.
- Bắt giữ dạng câu và giữ từ cuối làm biến thể "nhẹ tay": chủ yếu đổi trật tự và từ ngữ. Phép thử nhạy với việc thuộc nguyên văn hơn là với việc nhớ ý.
- Mô hình được chấm bằng log-xác suất của chữ cái, tất định; khoảng tin cậy phản ánh việc bộ câu là một mẫu hữu hạn, không phải dao động giữa các lần chạy.

**Kết quả sau khi chạy** (Colab T4, 29/11/2026). Số lấy từ `d2b_chinh.json` và đã được tính lại độc lập trên máy từ tệp biến thể, bản ghi chấm và phiếu soát tải về; chỗ lệch lớn nhất là $4{,}9 \times 10^{-11}$, do tệp tổng hợp làm tròn 10 chữ số.

- **Điều kiện chạy.** python 3.13.16, torch 2.14.1+cu130, transformers 5.24.1, Tesla T4 ở mọi phiên, trùng lượt chấm chính. 143 test đạt. Lượt tạo chạy trên hai máy ảo Colab, 00:55–02:48 và 12:09–14:26 (giờ Việt Nam), và bị đứt hai lần: nhóm bấm dừng ở câu 1 396 để nạp bản `paraphrase.py` có bản sao an toàn, rồi Colab ngắt phiên sau câu 2 000. Phiên sau lấy lại 604 bản ghi từ bản sao và làm tiếp. Cách tạo ghi trong tệp trạng thái không đổi qua các phiên; tệp biến thể cuối có 4 474 dòng đúng thứ tự cố định, không trùng, dấu vân tay khớp câu gốc, và trùng bản sao từng byte.
- **Đối chứng.** Chấm lại 200 câu gốc: ở cả ba mô hình 800/800 lượt so được, 0 lượt đổi lựa chọn, lệch xác suất lớn nhất 0. Bước 3 dùng bản ghi của lượt chấm chính làm phía gốc; không phải chấm lại câu gốc.
- **Tạo biến thể.** 4 474/4 474 câu; trung bình 3,31 giây/câu, tổng 4,11 giờ GPU; trung bình 43,4 token sinh ra, nhiều nhất 194, không câu nào chạm giới hạn 256.
- **Kiểm tự động.** 1 892/4 474 đạt, tức 42,3% (Wilson 95%: 40,8–43,7%); tập thử: 34/75 = 45,3% (34,6–56,6%). Trung vị độ giống bản gốc của biến thể đạt là 0,737 (tập thử 0,814). 2 582 biến thể bị loại: 2 282 có một lý do, 274 có hai, 26 có ba. Số lần gặp từng lý do: không đổi 1 213, gần như không đổi 913, đổi đuôi câu 338, đổi dạng câu 159, sai công thức 157, sai con số 108, đổi phủ định 12, độ dài bất thường 4, chép phương án 4.
- **Bộ biến thể lệch so với tập chính.** Theo môn (đạt/đủ điều kiện): Lịch sử 420/776 = 54,1%; Địa lí 187/373 = 50,1%; Hóa học 229/472 = 48,5%; Giáo dục công dân 294/669 = 43,9%; Sinh học 191/484 = 39,5%; Vật lí 204/555 = 36,8%; Toán 367/1 145 = 32,1%. Toán chiếm 19,4% bộ biến thể (25,6% tập chính), Lịch sử 22,2% (17,3%). Theo dạng câu: câu hỏi 1 092/1 839 = 59,4%, câu bỏ lửng 800/2 635 = 30,4%; bộ biến thể có 57,7% câu hỏi (tập chính 41,1%). Theo năm đề: từ 38,7% (2020) đến 49,6% (2023).
- **Chấm biến thể.** Mỗi mô hình 7 568/7 568 lượt (1 892 biến thể × 4 phép dịch vòng); đối chiếu `generate` 20/20 ở cả ba. Khối xác suất trung bình trên biến thể là 0,9994 / 0,9997 / 0,9964 (Qwen3.5-0.8B / Qwen3.5-4B / Gemma 4 E2B), trên câu gốc cùng tập là 0,9994 / 0,9997 / 0,9967. Gemma có 26 lượt khối dưới 0,5 trên biến thể (24 trên câu gốc) và 4 câu không còn lượt nào dùng được ở mỗi dạng, trong đó 2 câu chung. Theo phép so đã chốt ở trên, 6 câu này (Hóa học 4, Sinh học 1, Toán 1) vẫn nằm trong tập phân tích 1 892 câu và bị tính là sai ở dạng không còn lượt dùng được; chúng không bị bỏ ra. Tốc độ: 0,090–0,096 / 0,149–0,153 / 0,102–0,113 giây/lượt.
- **Mẫu soát.** 100 biến thể rút ngẫu nhiên (seed 12) từ 1 892 biến thể đạt: Giáo dục công dân 9, Hóa học 9, Lịch sử 27, Sinh học 14, Toán 18, Vật lí 13, Địa lí 10; 60 câu hỏi và 40 câu bỏ lửng. Ba phiếu đã xuất, mỗi phiếu một thứ tự dòng.
- **Chưa có ở đây.** Độ chính xác trên biến thể và hiệu $\Delta$ chưa được tính ở đâu cả: để notebook 16, sau khi ba người chấm xong mẫu soát.
- **Về bản notebook đã chạy.** Bản lưu trên Drive thiếu đầu ra của cuối Mục 7 và của Mục 8–10, vì trình duyệt mất kết nối trước khi notebook chạy xong. Các bảng của những mục đó có đủ trong tệp CSV và `d2b_chinh.json`.
- **Hạn chế của lượt chạy.** Thời gian của đợt bị bấm dừng (196 câu) không nằm trong các phiên của tệp trạng thái; thời gian từng câu thì có trong bản ghi. Tỉ lệ đạt 42,3% nghĩa là phép so của bước 3 chỉ nói về những câu mô hình sinh viết lại được, và bộ đó nghiêng về câu hỏi và về Lịch sử, Địa lí, Hóa học.
''')


def build():
    cells = []
    for n, (kind, text) in enumerate(CELLS):
        lines = text.split("\n")
        source = [line + "\n" for line in lines[:-1]] + [lines[-1]]
        cell = {"cell_type": kind, "id": f"o-{n:02d}", "metadata": {}, "source": source}
        if kind == "code":
            cell["execution_count"] = None
            cell["outputs"] = []
        cells.append(cell)
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    out = sys.argv[1]
    with open(out, "w", encoding="utf-8") as f:
        json.dump(build(), f, ensure_ascii=False, indent=1)
        f.write("\n")
    print("đã ghi", out, "|", len(CELLS), "ô")
