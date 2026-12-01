# Sinh notebook 17 (D2c: chấm các câu công bố sau mốc dữ liệu và nhóm đối chứng cùng định dạng, rồi so trước mốc với sau mốc).
# Cách dùng: python3 tao_nb17.py <đường dẫn .ipynb>
import json
import sys

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r'''
# Đề tài 12 – Notebook 17 (D2c): Câu công bố sau mốc dữ liệu

**Đề bài D2.** *Kiểm soát nhiễm dữ liệu: **tách riêng câu công bố sau mốc dữ liệu huấn luyện của mô hình**; tạo biến thể diễn đạt lại và hoán vị phương án để phát hiện ghi nhớ.*

**Ý tưởng của D2c.** Câu công bố sau mốc dữ liệu thì mô hình không thể đã gặp khi huấn luyện. Nếu điểm của mô hình có phần do nhớ đề thì trên câu sau mốc nó phải làm kém hơn trên câu trước mốc **cùng kỳ thi, cùng định dạng, cùng môn**. D2a và D2b thử gián tiếp (đổi thứ tự phương án, đổi câu chữ); D2c là đối chứng trực tiếp.

**Dữ liệu** (dựng bằng `python3 -m src.data.after_cutoff`, không đụng `eval_main.jsonl`): 1 072 câu của đề 2025–2026, nằm ở `data/processed/sau_moc/`.

| Đợt | Đề | Công bố | Số câu | Gemma 4 E2B (mốc 1/2025) | Qwen3.5 (cận trên 3/2026) |
|---|---|---|---|---|---|
| 0 | THPT 2025, đề tham khảo | 18/10/2024 | 211 | trước mốc | trước mốc (giả định) |
| 0 | ĐGNL ĐHQG-HCM 2025, đề minh họa | 12/11/2024 | 113 | trước mốc | trước mốc (giả định) |
| 0 | ĐGNL ĐHQGHN (HSA) 2025, đề tham khảo | 9/8/2024 | 186 | trước mốc | trước mốc (giả định) |
| 1 | THPT 2025, đề chính thức | 6/2025 | 228 | **sau mốc** | không rõ |
| 1 | ĐGNL ĐHQG-HCM 2026, đề minh họa | 1/2026 | 108 | **sau mốc** | không rõ |
| 2 | THPT 2026, đề chính thức | 6/2026 | 226 | **sau mốc** | **sau mốc** |

- `eval_sau_moc.jsonl`: 562 câu của đợt 1 và 2 (sau mốc của Gemma 4; trong đó 226 câu sau cả cận trên của Qwen3.5).
- `eval_doi_chung.jsonl`: 510 câu của đợt 0, **nhóm đối chứng**: cùng các kỳ thi mới nhưng công bố trước mọi mốc.
- Qwen3.5 không công bố mốc dữ liệu; 3/2026 là tháng phát hành, tức **cận trên** của mốc. Câu của đợt 1 vì vậy có thể nằm trước hoặc sau mốc thật của Qwen3.5: ghi là "không rõ" và không dùng ở phép so chính của hai mô hình Qwen. Câu của đợt 0 được coi là trước mốc của Qwen3.5 với **giả định** mốc thật của nó không sớm hơn 1/2025.

**Notebook này làm gì.**

1. **Kiểm môi trường** (Mục 5–6). Chấm lại 200 câu **cũ** bằng cả ba mô hình rồi so với lượt chấm chính (notebook 04). Chỉ cần cho bảng mô tả "đề cũ so với đề mới"; hai phép so chính dùng toàn câu được chấm trong phiên này.
2. **Chấm 1 072 câu mới** (Mục 5) bằng ba mô hình, đúng cách chấm của lượt chấm chính: FP16, 4 phép dịch vòng, tiền tố `Đáp án: **`, đọc log-xác suất của chữ cái.
3. **Tính các phép so đã chốt ở Mục 3** (Mục 7), **trước khi chấm**: trước mốc so với sau mốc cho từng mô hình (phép so A), và hiệu của hiệu giữa hai mô hình (phép so B).

**Thời gian trên T4** (ước lượng từ số đo cũ, không phải số đo của notebook này): kiểm môi trường khoảng 5 phút; chấm câu mới khoảng 25–45 phút (0,09 / 0,15 / 0,11 giây mỗi lượt ở notebook 15, nhưng câu của đề ĐGNL dài hơn nên có thể lâu hơn); cộng thời gian tải ba mô hình. Mỗi lượt chấm được ghi xuống Drive ngay: **phiên bị ngắt thì chạy lại từ đầu notebook**, phần đã chấm không bị chấm lại và mô hình đã xong việc không bị tải lại.

**Nên chạy thử trước:** đặt `N_CAU = 20` ở Mục 4 và chạy cả notebook (vài phút) để chắc cả đường ống thông; rồi đặt lại `N_CAU = None` và chạy lại. Phần đã chấm ở lượt thử được dùng lại. Lượt thử không tính các phép so.

**Đầu ra** ở `results/17_D2c_cau_sau_moc/`: bản ghi chấm của câu mới (`moi__<vai trò>__…jsonl`) và của câu cũ chấm lại (`goc__<vai trò>__…jsonl`), các bảng `.csv`, `d2c.json`. Các tệp này chỉ ghi id và số liệu, không ghi nội dung đề.
''')

md(r'''
## 1. Cài đặt và nạp mã nguồn từ Google Drive
''')

code(r'''
# Ghim phiên bản đúng như notebook 04, để câu mới được chấm trong cùng điều kiện với lượt chấm chính.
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

DATA_PATH = BASE_DIR / "data" / "processed" / "eval_main.jsonl"   # bộ đề 2017–2023, chỉ đọc
SM_DIR = BASE_DIR / "data" / "processed" / "sau_moc"              # câu mới 2025–2026: có nội dung đề, không đưa lên Git
DIR_04 = BASE_DIR / "results" / "04_cham_chinh"                   # lượt chấm chính của câu cũ, chỉ đọc
OUT_DIR = BASE_DIR / "results" / "17_D2c_cau_sau_moc"             # bản ghi chấm và bảng tổng hợp (chỉ id và số liệu)
TEP_MOI = ("eval_sau_moc.jsonl", "eval_doi_chung.jsonl", "nhom.json")

for rel in ["src/eval/mcq.py", "src/eval/run.py", "src/eval/analysis.py", "src/eval/paired.py", "src/eval/contamination.py",
            "src/eval/paraphrase.py", "src/eval/cutoff_compare.py", "src/eval/hf_scorer.py", "src/utils/models.py",
            "tests/test_cutoff_compare.py", "tests/test_scorer.py", "tests/test_run.py", "tests/test_mcq.py"]:
    assert (BASE_DIR / rel).exists(), f"Thiếu tệp {rel} trong {BASE_DIR}: hãy tải bản mới nhất của src/ và tests/ lên Drive"
assert DATA_PATH.exists(), f"Thiếu {DATA_PATH}"
for ten in TEP_MOI + ("manifest.json",):
    assert (SM_DIR / ten).exists(), f"Thiếu {SM_DIR / ten}: tải thư mục data/processed/sau_moc lên Drive"

os.chdir(BASE_DIR)                       # để lệnh pytest và import `src...` hoạt động
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

OUT_DIR.mkdir(parents=True, exist_ok=True)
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
print("Câu mới đọc từ  :", SM_DIR)
print("Kết quả lưu tại :", OUT_DIR)
for k, v in ENV.items():
    print(f"  {k:24s} {v}")
''')

md(r'''
## 2. Chạy bộ test đơn vị

`test_cutoff_compare` kiểm mô-đun của D2c: quy tắc xếp một câu là trước mốc, sau mốc hay không rõ; phép so có phân tầng (đối chiếu số tính tay, công thức Cochran–Mantel–Haenszel tính thẳng từ bảng đếm, và `statsmodels`); p của phép xáo nhãn so với liệt kê hết mọi cách chia; hiệu chỉnh liên tục đưa p xấp xỉ chuẩn về sát p của phép xáo nhãn; phép so không báo động giả quá mức danh nghĩa khi không có hiệu ứng và bắt được mức tụt cài sẵn; hiệu của hiệu triệt tiêu chênh lệch độ khó chung của hai đề. `test_scorer`, `test_run`, `test_mcq` kiểm bộ chấm và việc lưu dần, chạy tiếp. Nếu có test không đạt thì dừng lại.
''')

code(r'''
!python -m pytest tests/test_cutoff_compare.py tests/test_scorer.py tests/test_run.py tests/test_mcq.py -q -p no:cacheprovider
''')

md(r'''
## 3. Các phép so, chốt trước khi chấm

Ghi ở đây, trước các ô chấm điểm, để không ai chọn cách tính sau khi thấy số.

**Đơn vị và độ chính xác.** Đơn vị là câu hỏi. Đúng/sai tính như D3: trung bình xác suất qua 4 phép dịch vòng trong không gian phương án gốc; lượt có khối xác suất trên bốn chữ cái dưới `MIN_MASS` = 0,5 bị loại khỏi trung bình; câu không còn lượt nào coi là không trả lời và tính sai. Vì mỗi phương án đứng ở mỗi vị trí đúng một lần, việc đáp án của một đề dồn về một chữ cái không làm lệch độ chính xác.

**Trạng thái của câu đối với từng mô hình**: xem bảng ở đầu notebook. Gemma 4 E2B: đợt 0 là trước mốc, đợt 1 và 2 là sau mốc. Hai mô hình Qwen3.5: đợt 0 là trước mốc (giả định), đợt 1 không rõ, đợt 2 là sau mốc.

**Phép so A (chính), cho từng mô hình: trước mốc so với sau mốc.**

- Tầng = (kỳ thi, môn). Chỉ dùng các tầng mà mô hình đó có câu ở **cả hai phía** (mỗi phía ít nhất 2 câu); câu "không rõ" không tham gia. Hệ quả: với Gemma 4 E2B, phía trước là đề tham khảo THPT 2025 và đề minh họa ĐHQG-HCM 2025, phía sau là đề chính thức THPT 2025, 2026 và đề minh họa ĐHQG-HCM 2026; với hai mô hình Qwen3.5, phía trước là đề tham khảo THPT 2025, phía sau là đề chính thức THPT 2026. Đề HSA 2025 không có đề cùng kỳ thi ở phía sau nên chỉ có trong bảng mô tả.
- Đại lượng: $\Delta = \sum_s h_s\,(\mathrm{acc}^{\text{sau}}_s - \mathrm{acc}^{\text{trước}}_s) / \sum_s h_s$ với $h_s = n^{\text{sau}}_s n^{\text{trước}}_s / (n^{\text{sau}}_s + n^{\text{trước}}_s)$ (trọng số Mantel–Haenszel). Phân tầng để việc hai phía có tỉ lệ môn khác nhau không tạo ra chênh lệch giả.
- Kiểm định: Cochran–Mantel–Haenszel hai phía, **có hiệu chỉnh liên tục** (xấp xỉ chuẩn của phép xáo nhãn trước/sau trong từng tầng). Kèm theo là p của chính phép xáo nhãn (hai phía = gấp đôi đuôi nhỏ hơn), ước lượng bằng 100 000 lần xáo (seed 12), để kiểm lại xấp xỉ chuẩn ở các tầng nhỏ. **Giá trị p dùng để đọc là số lớn hơn trong hai số đó.** Khoảng tin cậy 95% của $\Delta$ theo sai số chuẩn cộng từ các tầng.
- Ba mô hình là ba phép thử: hiệu chỉnh Bonferroni, $\alpha = 0{,}05/3$.
- Báo kèm **hiệu nhỏ nhất phát hiện được** ở mức $0{,}05/3$ với công suất 80%. Mỗi phía chỉ có vài trăm câu nên phép so này kém nhạy hơn D2a và D2b nhiều lần; con số này nói rõ kém tới đâu.

**Cách đọc phép so A.**

- $\Delta < 0$ và có ý nghĩa sau hiệu chỉnh: **"tụt sau mốc"**. Điều này phù hợp với ghi nhớ, nhưng **chưa** phải bằng chứng ghi nhớ, vì hai phía là hai đề khác nhau (đề tham khảo so với đề chính thức) và có thể khác độ khó. Khi đó nhìn tiếp phép so chung và phép so B.
- Không có ý nghĩa: **"không khác có ý nghĩa"**, kèm hiệu nhỏ nhất phát hiện được. Đây không phải bằng chứng rằng không có ghi nhớ; nó chỉ nói mức tụt, nếu có, nhỏ hơn mức đó.

**Phép so chung (mô tả).** Đề tham khảo THPT 2025 (đợt 0) so với đề chính thức THPT 2026 (đợt 2), phân tầng theo môn, tính cho cả ba mô hình. Cả ba mô hình đứng trước cùng hai đề này, và với cả ba thì đợt 0 là trước mốc, đợt 2 là sau mốc. Nếu cả ba cùng tụt một mức thì cách giải thích đơn giản nhất là đề chính thức khó hơn. Với hai mô hình Qwen3.5 phép so này trùng phép so A.

**Phép so B (phụ): hiệu của hiệu giữa hai mô hình.** Đề chính thức THPT 2025 (gọi là X) nằm sau mốc của Gemma 4 E2B nhưng **có thể** nằm trước mốc thật của Qwen3.5; đề chính thức THPT 2026 (Y) nằm sau mốc của cả hai. Với từng mô hình Qwen3.5:
$$\Delta_B = [\mathrm{acc}_{\text{Qwen}}(X) - \mathrm{acc}_{\text{Gemma}}(X)] - [\mathrm{acc}_{\text{Qwen}}(Y) - \mathrm{acc}_{\text{Gemma}}(Y)],$$
tính ghép cặp theo câu (cùng một câu, hai mô hình), phân tầng theo môn, kiểm định xáo nhãn X/Y trong từng tầng (cùng cách lấy p như phép so A). Chênh lệch độ khó giữa X và Y tác động lên cả hai mô hình nên triệt tiêu, **với giả thiết** nó tác động như nhau lên hai mô hình. $\Delta_B > 0$ có ý nghĩa (Bonferroni cho hai phép thử) là dấu hiệu Qwen3.5 được lợi nhờ đã gặp đề 2025.

**Đại lượng phụ khác.** Hiệu của xác suất trung bình đặt lên đáp án đúng (cùng phép so A); độ chính xác theo từng đề và theo môn; bảng "đề cũ 2017–2023 so với đề mới", chỉ để mô tả vì hai bộ khác chương trình, khác định dạng, khác môn.

**Giới hạn biết trước.**

- Hai phía của phép so A là hai đề khác nhau: chênh lệch độ khó không tách được bằng thống kê. Phép so B chỉ tách được với giả thiết cộng tính, và chỉ nói về đề 2025 với Qwen3.5.
- Đề tham khảo THPT 2025 công bố 10/2024, chỉ khoảng ba tháng trước mốc 1/2025 của Gemma 4. "Trước mốc" ở đây là "có thể đã gặp", chưa chắc đã được chép lại nhiều trên mạng như đề 2017–2023.
- Đề đánh giá năng lực không có đáp án chính thức; đáp án do nhóm xác định (xem datasheet).
- Mô hình được chấm bằng log-xác suất của chữ cái, tất định; khoảng tin cậy phản ánh việc bộ câu là một mẫu hữu hạn, không phải dao động giữa các lần chạy.
''')

md(r'''
## 4. Cấu hình, dữ liệu và điều kiện chạy

- `N_CAU`: `None` là cả 1 072 câu mới. Đặt một số nhỏ (ví dụ 20) để chạy thử cả đường ống; khi đó bảng và tệp tổng hợp mang đuôi `_thu_<số câu>` và các phép so chưa được tính.
- `MAX_MINUTES`: số phút tối đa cho một lần chạy notebook (tính từ lúc chạy ô này); hết giờ thì ô chấm dừng êm ở ranh giới giữa hai câu. `None` là không giới hạn.
- `N_CHAM_LAI`, `NGUONG_LECH`: xem Mục 5.

Ô này kiểm bốn điều trước khi làm bất cứ việc gì tốn GPU: tệp `eval_main.jsonl` trùng mã băm với tệp mà tập câu mới được dựng dựa trên; ba tệp của tập câu mới trùng mã băm ghi trong `manifest.json`; hai tệp đánh giá rời nhau, rời `eval_main.jsonl`, và mỗi câu nằm đúng tệp theo đợt công bố; cách chấm ở đây trùng với cách chấm đã ghi trong tệp trạng thái của lượt chấm chính.
''')

code(r'''
from src.eval.analysis import model_table, question_probs, wilson_interval
from src.eval.contamination import minimum_detectable_effect
from src.eval.cutoff_compare import cutoff_contrast, exposure, gap_contrast, reading, stratified_contrast
from src.eval.mcq import IDENTITY, LETTERS, expected_records, format_prompt, load_jsonl, make_permutations
from src.eval.paraphrase import score_drift
from src.eval.run import (assert_same_protocol, file_sha256, fixed_order, is_complete, load_run_records,
                          prompt_format_id, run_scoring)
from src.utils.models import MODELS, free_model, load_model

TEN_MO_HINH = {"nhap": "Qwen3.5-0.8B", "dich": "Qwen3.5-4B", "thu_ba": "Gemma 4 E2B"}   # vai trò -> tên trong bảng
MOC_CUA = {"nhap": "qwen3.5", "dich": "qwen3.5", "thu_ba": "gemma-4-E2B"}                # vai trò -> mốc dữ liệu nào
CHAM = ["nhap", "dich", "thu_ba"]                 # ba mô hình được đánh giá
CAP_B = [("nhap", "thu_ba"), ("dich", "thu_ba")]  # phép so B: (mô hình chỉ biết cận trên của mốc, mô hình có mốc sớm hơn)
CHE_DO = "fp16"
PERM_SCHEME = "cyclic"        # cách chấm của lượt chấm chính (notebook 04): 4 phép dịch vòng
TIEN_TO_CHAM = "Đáp án: **"   # tiền tố trả lời của lượt chấm chính
DUOI_CHAM = "__dapan_dam"     # đuôi tên lượt chạy ứng với tiền tố trên (notebook 04)
MIN_MASS = 0.5                # ngưỡng khối xác suất thấp đã chốt ở D3
ALPHA = 0.05                  # mức ý nghĩa trước hiệu chỉnh Bonferroni
POWER = 0.8                   # công suất dùng để tính hiệu nhỏ nhất phát hiện được
N_PERM = 100000               # số lần xáo nhãn của p Monte Carlo

N_CAU = None                  # None = cả 1 072 câu mới; số nhỏ (ví dụ 20) = chạy thử đường ống
MAX_MINUTES = None            # số phút tối đa cho một lần chạy notebook; None = không giới hạn
N_CHAM_LAI = 200              # số câu CŨ được chấm lại để kiểm môi trường
NGUONG_LECH = 0.005           # môi trường "không lệch" khi tỉ lệ lượt chấm đổi lựa chọn không quá mức này ở cả ba mô hình
N_CHECK_GENERATE = 20         # số câu dùng để đối chiếu bộ chấm với hàm generate của thư viện
LOG_EVERY = 400               # in tiến độ chấm sau mỗi chừng này lượt
BUOC_LUU_CHAM = 500           # cứ chừng này câu thì ĐÓNG tệp bản ghi chấm một lần

assert N_CHAM_LAI > 0, "Cần ít nhất một câu chấm lại"
HAN_CHOT = None if MAX_MINUTES is None else time.monotonic() + 60 * MAX_MINUTES


def con_lai():
    # Số giây còn lại của lần chạy này (None = không giới hạn)
    return None if HAN_CHOT is None else HAN_CHOT - time.monotonic()


def het_gio():
    return con_lai() is not None and con_lai() < 120


def moc_dung(n, buoc):
    # Các mốc dừng để đóng tệp: buoc, 2·buoc, …, n
    return list(range(buoc, n, buoc)) + [n]


# ---- Bộ đề cũ ----
DATA_SHA256 = file_sha256(DATA_PATH)
tat_ca = sorted(load_jsonl(DATA_PATH), key=lambda q: q.id)
cau_cham_lai = fixed_order(tat_ca, SEED)[:N_CHAM_LAI]             # câu CŨ được chấm lại để kiểm môi trường

# ---- Tập câu mới ----
NHOM = doc_json(SM_DIR / "nhom.json")
MANIFEST = doc_json(SM_DIR / "manifest.json")
assert NHOM["base"]["sha256"] == DATA_SHA256, "Tập câu mới được dựng dựa trên một eval_main.jsonl khác tệp đang có trên Drive"
SHA_MOI = {ten: file_sha256(SM_DIR / ten) for ten in TEP_MOI}
for ten, ma in SHA_MOI.items():
    assert MANIFEST["outputs"][ten] == ma, f"{ten} khác tệp ghi trong manifest.json: tải lại CẢ thư mục data/processed/sau_moc"
sau_moc = load_jsonl(SM_DIR / "eval_sau_moc.jsonl")
doi_chung = load_jsonl(SM_DIR / "eval_doi_chung.jsonl")
TT = NHOM["questions"]                                            # id -> đợt, kỳ thi, đề, ngày công bố (không có nội dung đề)
assert {q.id for q in sau_moc + doi_chung} == set(TT) and len(TT) == len(sau_moc) + len(doi_chung)
assert not {q.id for q in tat_ca} & set(TT), "Có câu mới trùng id với câu của eval_main.jsonl"
assert all(TT[q.id]["period"] >= 1 for q in sau_moc) and all(TT[q.id]["period"] == 0 for q in doi_chung)
assert sum(bool(v["near_dup_of"]) for v in TT.values()) == 0, "Có câu mới gần giống một câu khác: xem lại trước khi chấm"

moi_tat_ca = fixed_order(sau_moc + doi_chung, SEED)               # thứ tự xáo cố định: phần đầu là mẫu ngẫu nhiên
CA_BO = N_CAU is None
cau_moi = moi_tat_ca if CA_BO else moi_tat_ca[:N_CAU]
HAU_TO = "" if CA_BO else f"_thu_{len(cau_moi)}"                  # đuôi tên bảng và tệp tổng hợp của lượt thử
perms = make_permutations(PERM_SCHEME)

# ---- Mốc dữ liệu và trạng thái của từng đợt đối với từng mô hình ----
MOC = NHOM["cutoffs"]                                             # đã xếp từ sớm đến muộn
HANG_MOC = {m["model"]: k for k, m in enumerate(MOC)}
assert set(MOC_CUA.values()) <= set(HANG_MOC), "nhom.json thiếu mốc của một mô hình"


def trang_thai(vai_tro, dot):
    m = MOC[HANG_MOC[MOC_CUA[vai_tro]]]
    return exposure(int(dot), HANG_MOC[m["model"]], m["kind"] == "can_tren")


TEN_TRANG_THAI = {"truoc": "trước mốc", "khong_ro": "không rõ", "sau": "sau mốc"}
TEN_KY_THI = {"thpt": "THPT", "dgnl-dhqghcm": "ĐGNL ĐHQG-HCM", "dgnl-dhqghn": "ĐGNL ĐHQGHN (HSA)"}
TEN_LOAI = {"tham_khao": "đề tham khảo", "chinh_thuc": "đề chính thức", "minh_hoa": "đề minh họa", "thu_nghiem": "đề thử nghiệm"}


def ten_de(ma_de):
    # "thpt-2025-tham_khao" -> "THPT 2025, đề tham khảo"
    v = next(x for x in TT.values() if x["exam"] == ma_de)
    return f"{TEN_KY_THI.get(v['family'], v['family'])} {v['year']}, {TEN_LOAI.get(v['exam_kind'], v['exam_kind'])}"


CAC_DE = sorted({v["exam"] for v in TT.values()}, key=lambda e: (next(x["period"] for x in TT.values() if x["exam"] == e), e))

BANG = {}          # tên bảng -> DataFrame, để cuối notebook gom vào tệp tổng hợp


def luu_bang(df, ten, hien_bang=True, lam_tron=4):
    # Lưu một bảng kết quả ra CSV (đủ chữ số) và hiện bản đã làm tròn
    df.to_csv(OUT_DIR / f"{ten}{HAU_TO}.csv", index=False, encoding="utf-8")
    BANG[ten] = df
    if hien_bang:
        hien(df.round(lam_tron))
    return df


# ---- Tên lượt và cách chấm ----
def ten_chinh(vai_tro):
    # Lượt chấm chính của câu cũ (notebook 04), trong DIR_04
    return f"{vai_tro}__{CHE_DO}__{PERM_SCHEME}{DUOI_CHAM}"


def ten_cham(loai, vai_tro):
    # Lượt chấm của notebook này, trong OUT_DIR. loai = "moi" (câu mới 2025–2026) hoặc "goc" (câu cũ chấm lại)
    return f"{loai}__{ten_chinh(vai_tro)}"


def cach_cham(vai_tro):
    # Những thứ quyết định con số chấm ra: đúng các khóa của lượt chấm chính
    return {"model_id": MODELS[vai_tro], "mode": CHE_DO, "perm_scheme": PERM_SCHEME,
            "answer_prefix": TIEN_TO_CHAM, "prompt_format": prompt_format_id()}


print(f"Bộ đề cũ: {len(tat_ca)} câu, SHA-256 {DATA_SHA256[:16]}… | chấm lại để kiểm môi trường: {len(cau_cham_lai)} câu")
print(f"Câu mới: {len(sau_moc)} câu sau mốc + {len(doi_chung)} câu đối chứng = {len(moi_tat_ca)} câu")
print(f"Lần chạy này: {len(cau_moi)} câu mới" + ("" if CA_BO else "  (LƯỢT THỬ ĐƯỜNG ỐNG, không phải kết quả)"))
print("Mốc dữ liệu:", "; ".join(f"{m['model']} {m['cutoff']} ({'mốc công bố' if m['kind'] == 'cong_bo' else 'cận trên'})" for m in MOC))
print("Giới hạn thời gian:", "không" if MAX_MINUTES is None else f"{MAX_MINUTES} phút")

# ---- Bảng dữ liệu theo đề ----
dem_lan_nay = Counter(TT[q.id]["exam"] for q in cau_moi)
dap_an = {e: Counter(LETTERS[q.answer] for q in moi_tat_ca if TT[q.id]["exam"] == e) for e in CAC_DE}
dong = []
for e in CAC_DE:
    vs = [v for v in TT.values() if v["exam"] == e]
    ngay = sorted({v["published"] for v in vs})
    dong.append({"đợt": vs[0]["period"], "đề": ten_de(e), "công bố": ngay[0] if len(ngay) == 1 else f"{ngay[0]} … {ngay[-1]}",
                 "số câu": len(vs), "lần chạy này": dem_lan_nay.get(e, 0), "số môn": len({v["subject"] for v in vs}),
                 **{f"đáp án {L}": dap_an[e].get(L, 0) for L in LETTERS},
                 **{TEN_MO_HINH[v]: TEN_TRANG_THAI[trang_thai(v, vs[0]["period"])] for v in CHAM}})
print("\nCâu mới theo đề (cột mô hình: trạng thái của đề đối với mô hình đó):")
luu_bang(pd.DataFrame(dong), "du_lieu_theo_de")

# ---- Cách chấm và môi trường của lượt chấm chính ----
dong = {k: {"phiên này": ENV[k]} for k in ENV}
for v in CHAM:
    assert (DIR_04 / f"{ten_chinh(v)}.jsonl").exists(), f"Thiếu bản ghi lượt chấm chính {ten_chinh(v)}.jsonl trong {DIR_04}"
    assert_same_protocol(ten_chinh(v), cach_cham(v), DIR_04)      # báo lỗi nếu lượt chấm chính dùng cách chấm khác
    tt = doc_json(DIR_04 / f"{ten_chinh(v)}__trang_thai.json", {})
    if tt.get("protocol") is None:
        print(f"LƯU Ý: không đọc được cách chấm của {ten_chinh(v)} (thiếu tệp trạng thái): không kiểm được là trùng.")
    phien = [s.get("meta", {}) for s in tt.get("sessions", []) if s.get("n_new_records")]
    if phien and phien[-1].get("data_sha256") not in (None, DATA_SHA256):
        print(f"LƯU Ý: lượt chấm chính của {TEN_MO_HINH[v]} ghi một mã băm dữ liệu khác tệp eval_main.jsonl hiện tại.")
    for k in ENV:
        dong[k][f"lượt chấm chính, {TEN_MO_HINH[v]}"] = phien[-1].get(k, "?") if phien else "?"
moi_truong = pd.DataFrame([{"thành phần": k, **gia_tri, "khác phiên này": len(set(map(str, gia_tri.values()))) > 1}
                           for k, gia_tri in dong.items()])
print("\nMôi trường của phiên này so với phiên đã chấm lượt chính:")
luu_bang(moi_truong, "moi_truong")
if moi_truong["khác phiên này"].any():
    print("Có thành phần khác với phiên đã chấm lượt chính: Mục 6 đo xem điều đó có làm con số lệch không.")
''')

md(r'''
## 5. Chấm: câu cũ chấm lại (kiểm môi trường) và câu mới

Mỗi mô hình được tải **một lần** và chấm hai việc liền nhau:

1. `goc__…`: chấm lại `N_CHAM_LAI` = 200 câu **cũ** (200 câu đầu của thứ tự xáo seed 12 trên `eval_main.jsonl`), để Mục 6 so với lượt chấm chính.
2. `moi__…`: chấm 1 072 câu mới theo thứ tự xáo cố định (nên phần đã chấm ở bất kỳ lúc nào cũng là mẫu ngẫu nhiên, không dồn vào một đề).

Với mỗi mô hình, ô in token chữ cái và đuôi prompt để kiểm bằng mắt, và đối chiếu lựa chọn của bộ chấm với chữ cái mà hàm `generate` của thư viện thật sự viết ra trên 20 câu đầu.

Mỗi lượt chấm được ghi xuống tệp ngay khi xong. **Nếu phiên bị ngắt, chạy lại notebook: chỉ phần còn thiếu được chấm**, mô hình nào đã chấm đủ thì không bị tải lại. Lưu ý từ notebook 15: tệp bản ghi đang được ghi nối chỉ chắc chắn lên Drive sau khi mô hình đó chấm xong và tệp được để yên; nếu phiên chết giữa chừng thì có thể mất phần đang chấm dở của **một** mô hình (nhiều nhất chừng 10–15 phút).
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
        assert_same_protocol(ten_cham(loai, vai_tro), cach_cham(vai_tro), OUT_DIR)          # lượt cũ phải cùng cách chấm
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
                "letter_tokens": letter_tokens, "kind": loai, **({"sau_moc_sha256": SHA_MOI} if loai == "moi" else {}), **ENV}
        print(f"--- {ten}: {len(ds)} câu ---")
        toc_do = None
        for k in moc_dung(len(ds), BUOC_LUU_CHAM):
            # Chấm theo đợt: hết mỗi đợt run_scoring đóng tệp bản ghi
            if is_complete(ten, ds[:k], perms, OUT_DIR):
                continue
            _, state = run_scoring(ten, ds[:k], scorer, perms, OUT_DIR, max_seconds=con_lai(), log_every=LOG_EVERY,
                                   meta=meta, protocol=cach_cham(vai_tro))
            TRANG_THAI_CHAM[ten] = state
            toc_do = state["sessions"][-1]["seconds_per_record"] or toc_do
            print(f"  đã đóng tệp: {state['n_records']}/{expected_records(ds, perms)} lượt của cả lượt chấm")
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
    print(f"\n================ {TEN_MO_HINH[vai_tro]}  ({MODELS[vai_tro]}) ================")
    cham(vai_tro, [("goc", cau_cham_lai), ("moi", cau_moi)])

DU_CHAM = all(is_complete(ten_cham("moi", v), cau_moi, perms, OUT_DIR) for v in CHAM)
DU_CHAM_LAI = all(is_complete(ten_cham("goc", v), cau_cham_lai, perms, OUT_DIR) for v in CHAM)
print("\nĐã chấm đủ câu mới bằng cả ba mô hình:", DU_CHAM, "| đã chấm lại đủ câu cũ:", DU_CHAM_LAI)
''')

md(r'''
## 6. Kiểm môi trường và sức khỏe của các lượt chấm

**Kiểm môi trường.** Bản ghi của câu cũ được chấm ngày 26–27/11; câu mới được chấm hôm nay, ở một phiên Colab khác. Bảng đầu so 200 câu cũ chấm lại hôm nay với bản ghi của lượt chấm chính: lệch tuyệt đối lớn nhất và trung bình của xác suất trên từng vị trí; số lượt mà lựa chọn của mô hình đổi. **Quy tắc, chốt trước khi chạy:** môi trường "không lệch" khi ở cả ba mô hình, tỉ lệ lượt chấm đổi lựa chọn không quá `NGUONG_LECH` = 0,5%.

Kết luận này chỉ ảnh hưởng tới bảng mô tả "đề cũ so với đề mới" ở Mục 7. Phép so A, phép so chung và phép so B chỉ dùng câu mới, tất cả được chấm trong phiên này, nên không phụ thuộc vào nó.

**Sức khỏe.** Bảng thứ hai, mỗi dòng một lượt chấm:

- `đủ`: đã chấm đủ mọi (câu, phép dịch vòng).
- `khối XS`: tổng xác suất mô hình đặt lên bốn chữ cái A–D. Khối thấp nghĩa là mô hình muốn viết thứ khác chứ không phải một chữ cái; câu không còn lượt nào đạt ngưỡng bị tính sai. Đề mới có môn và dạng câu mà đề cũ không có (Tin học, Công nghệ, phần tư duy logic của đề ĐGNL), nên phải xem khối xác suất có tụt ở đề nào không: nếu có, chênh lệch độ chính xác ở đề đó có lẫn chuyện định dạng trả lời.
- `khớp generate`: lựa chọn của bộ chấm so với chữ cái mà `generate` viết ra trên 20 câu đầu.

Bảng thứ ba chia khối xác suất theo từng đề.
''')

code(r'''
# ---- Kiểm môi trường: câu cũ chấm lại so với lượt chấm chính ----
LECH = {}
dong = []
for v in CHAM:
    moi = load_run_records(ten_cham("goc", v), cau_cham_lai, OUT_DIR)
    cu = load_run_records(ten_chinh(v), cau_cham_lai, DIR_04)
    d = score_drift(cu, moi)
    d["complete"] = len(moi) == expected_records(cau_cham_lai, perms) and d["n_missing"] == 0
    d["rate_pred_changed"] = d["n_pred_changed"] / d["n"] if d["n"] else None
    LECH[v] = d
    dong.append({"mô hình": TEN_MO_HINH[v], "số câu": len(cau_cham_lai), "số lượt so được": d["n"], "đủ": d["complete"],
                 "lệch p lớn nhất": d["max_abs_p"], "lệch p trung bình": d["mean_abs_p"],
                 "lệch khối XS lớn nhất": d["max_abs_mass"], "lượt đổi lựa chọn": d["n_pred_changed"],
                 "tỉ lệ lượt đổi lựa chọn": d["rate_pred_changed"], "lượt đổi đúng/sai": d["n_correct_changed"],
                 "câu có lượt đổi lựa chọn": len(d["ids_pred_changed"])})
print("Câu cũ chấm lại hôm nay so với lượt chấm chính:")
luu_bang(pd.DataFrame(dong), "kiem_moi_truong", lam_tron=6)

LECH_OK = all(d["rate_pred_changed"] <= NGUONG_LECH for d in LECH.values()) if all(d["complete"] for d in LECH.values()) else None
if LECH_OK is None:
    print("KIỂM MÔI TRƯỜNG CHƯA XONG: chạy lại notebook để chấm nốt.")
elif LECH_OK:
    print(f"MÔI TRƯỜNG KHÔNG LỆCH (mọi mô hình đổi lựa chọn ở không quá {100 * NGUONG_LECH:.1f}% số lượt): "
          "độ chính xác trên đề cũ (lượt chấm chính) đặt cạnh đề mới được.")
else:
    print(f"MÔI TRƯỜNG LỆCH (có mô hình đổi lựa chọn ở hơn {100 * NGUONG_LECH:.1f}% số lượt): dòng 'đề cũ' ở Mục 7 "
          "không cùng điều kiện với các dòng đề mới; các phép so A, chung và B không bị ảnh hưởng.")


# ---- Sức khỏe của các lượt chấm ----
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
    dong.append(dong_suc_khoe("câu mới 2025–2026", ten_cham("moi", v), OUT_DIR, cau_moi, v))
    dong.append(dong_suc_khoe("câu cũ, chấm lại", ten_cham("goc", v), OUT_DIR, cau_cham_lai, v))
    dong.append(dong_suc_khoe("câu cũ, lượt chấm chính (cùng các câu)", ten_chinh(v), DIR_04, cau_cham_lai, v))
suc_khoe = pd.DataFrame([d for d in dong if d])
if len(suc_khoe):
    print("\nSức khỏe của các lượt chấm:")
    luu_bang(suc_khoe, "suc_khoe_luot_cham")
else:
    print("\nChưa có lượt chấm nào.")

# ---- Khối xác suất theo đề ----
dong = []
for v in CHAM:
    recs = load_run_records(ten_cham("moi", v), cau_moi, OUT_DIR)
    if not recs:
        continue
    dung = question_probs(recs, MIN_MASS)
    for e in CAC_DE:
        rs = [r for r in recs if TT[r["id"]]["exam"] == e]
        if not rs:
            continue
        khoi = np.array([r["mass"] for r in rs])
        ids = {r["id"] for r in rs}
        dong.append({"mô hình": TEN_MO_HINH[v], "đề": ten_de(e), "số câu đã chấm": len(ids), "khối XS TB": float(khoi.mean()),
                     "khối XS nhỏ nhất": float(khoi.min()), f"lượt khối XS < {MIN_MASS}": int((khoi < MIN_MASS).sum()),
                     "câu không còn lượt nào dùng được": sum(dung[i]["n_used"] == 0 for i in ids)})
if dong:
    print("\nKhối xác suất của câu mới, theo đề:")
    luu_bang(pd.DataFrame(dong), "khoi_xac_suat_theo_de")
''')

md(r'''
## 7. Kết quả: độ chính xác theo đề và các phép so

Chỉ tính khi đã chấm đủ cả 1 072 câu mới bằng cả ba mô hình (`N_CAU = None`). Các bảng theo đúng thứ tự của Mục 3:

1. **Độ chính xác theo đề** của từng mô hình, kèm khoảng tin cậy Wilson 95% và trạng thái của đề đối với mô hình đó. Dòng "THPT 2017–2023" lấy từ lượt chấm chính, chỉ để mô tả.
2. **Phép so A** (chính): trước mốc so với sau mốc, một dòng cho mỗi mô hình; rồi bảng chi tiết theo tầng.
3. **Phép so A trên xác suất đặt lên đáp án đúng** (phụ).
4. **Phép so chung** (mô tả): đề tham khảo THPT 2025 so với đề chính thức THPT 2026, cả ba mô hình.
5. **Phép so B** (phụ): hiệu của hiệu giữa Qwen3.5 và Gemma 4 E2B, đề chính thức THPT 2025 so với 2026.
6. **Độ chính xác theo môn và đợt** của các đề THPT (mô tả).
''')

code(r'''
KQ = None
if not (CA_BO and DU_CHAM):
    print("CHƯA tính các phép so: cần chấm đủ cả 1 072 câu mới bằng cả ba mô hình (N_CAU = None và Mục 5 báo đủ).")
else:
    ids = [q.id for q in cau_moi]
    hang = np.arange(len(ids))
    dot = np.array([TT[i]["period"] for i in ids])
    ky_thi = np.array([TT[i]["family"] for i in ids])
    de = np.array([TT[i]["exam"] for i in ids])
    mon = np.array([q.subject for q in cau_moi])
    tang = np.array([f"{TEN_KY_THI.get(k, k)} | {m}" for k, m in zip(ky_thi, mon)])       # tầng = (kỳ thi, môn)
    T = {v: model_table(cau_moi, load_run_records(ten_cham("moi", v), cau_moi, OUT_DIR), MIN_MASS) for v in CHAM}
    DUNG = {v: T[v]["correct"] for v in CHAM}
    PGOLD = {v: T[v]["probs"][hang, T[v]["labels"]] for v in CHAM}
    ST = {v: np.array([trang_thai(v, p) for p in dot]) for v in CHAM}
    assert all(T[v]["ids"] == ids for v in CHAM)

    # ---- 1. Độ chính xác theo đề ----
    def dong_acc(vai_tro, ten, dot_, trang_thai_, dung, tra_loi):
        k, n = int(dung.sum()), int(dung.size)
        thap, cao = wilson_interval(k, n)
        return {"mô hình": TEN_MO_HINH[vai_tro], "đề": ten, "đợt": dot_, "trạng thái": trang_thai_, "số câu": n, "số câu đúng": k,
                "độ chính xác": k / n, "CI thấp": thap, "CI cao": cao, "không trả lời": int((~tra_loi).sum())}

    dong = []
    for v in CHAM:
        cu = model_table(tat_ca, load_run_records(ten_chinh(v), tat_ca, DIR_04), MIN_MASS)
        dong.append(dong_acc(v, "THPT 2017–2023 (lượt chấm chính)", "cũ", TEN_TRANG_THAI["truoc"], cu["correct"], cu["answered"]))
        for e in CAC_DE:
            m = de == e
            dong.append(dong_acc(v, ten_de(e), int(dot[m][0]), TEN_TRANG_THAI[ST[v][m][0]], DUNG[v][m], T[v]["answered"][m]))
    print("1. Độ chính xác theo đề" + ("" if LECH_OK else "  (LƯU Ý: kiểm môi trường không đạt hoặc chưa xong, dòng 'THPT 2017–2023' không cùng điều kiện)"))
    luu_bang(pd.DataFrame(dong), "do_chinh_xac_theo_de")

    # ---- 2. Phép so A: trước mốc so với sau mốc, từng mô hình ----
    def dong_phep_so(r, **dau):
        return {**dau, "số câu trước": r["n_b"], "số câu sau": r["n_a"], "số tầng": r["n_strata"],
                "acc trước": r["mean_b"], "acc sau": r["mean_a"], "hiệu thô": r["raw_delta"], "Δ (phân tầng)": r["delta"],
                "SE": r["se"], "CI thấp": r["ci_low"], "CI cao": r["ci_high"], "z": r["z"], "p CMH": r["p"],
                "p xáo nhãn": r["p_perm"], "p dùng để đọc": max(r["p"], r["p_perm"])}

    KQ_A, KQ_A_P = {}, {}
    dong, dong_tang, dong_p = [], [], []
    for v in CHAM:
        r = cutoff_contrast(DUNG[v], ST[v], tang, n_perm=N_PERM, seed=SEED)
        r["mde"] = minimum_detectable_effect(r["se"], ALPHA / len(CHAM), POWER)
        r["p_used"] = max(r["p"], r["p_perm"])                       # số lớn hơn trong hai p, như đã chốt ở Mục 3
        r.update(reading(r["delta"], r["p_used"], ALPHA, len(CHAM)))
        KQ_A[v] = r
        m = MOC[HANG_MOC[MOC_CUA[v]]]
        dong.append({**dong_phep_so(r, **{"mô hình": TEN_MO_HINH[v], "mốc": m["cutoff"],
                                          "loại mốc": "công bố" if m["kind"] == "cong_bo" else "cận trên"}),
                     "p Bonferroni": r["p_adjusted"], "hiệu nhỏ nhất phát hiện được": r["mde"], "cách đọc": r["label"],
                     "câu không rõ (bỏ)": r["n_unknown"], "tầng bị bỏ": len(r["dropped"]),
                     "câu trong tầng bị bỏ": sum(d["n_a"] + d["n_b"] for d in r["dropped"])})
        for s in r["strata"]:
            dong_tang.append({"mô hình": TEN_MO_HINH[v], "tầng": s["stratum"], "dùng": True, "số câu trước": s["n_b"],
                              "số câu sau": s["n_a"], "acc trước": s["mean_b"], "acc sau": s["mean_a"], "hiệu": s["diff"],
                              "trọng số": s["weight"]})
        for s in r["dropped"]:
            dong_tang.append({"mô hình": TEN_MO_HINH[v], "tầng": s["stratum"], "dùng": False, "số câu trước": s["n_b"],
                              "số câu sau": s["n_a"]})
        rp = cutoff_contrast(PGOLD[v], ST[v], tang, n_perm=0)
        KQ_A_P[v] = rp
        dong_p.append({"mô hình": TEN_MO_HINH[v], "số câu trước": rp["n_b"], "số câu sau": rp["n_a"],
                       "p đáp án đúng, trước": rp["mean_b"], "p đáp án đúng, sau": rp["mean_a"], "Δ (phân tầng)": rp["delta"],
                       "SE": rp["se"], "CI thấp": rp["ci_low"], "CI cao": rp["ci_high"], "p": rp["p"]})
    print(f"\n2. Phép so A (chính): Δ = acc sau mốc − acc trước mốc, phân tầng theo (kỳ thi, môn); Bonferroni cho {len(CHAM)} mô hình")
    luu_bang(pd.DataFrame(dong), "phep_so_A")
    theo_tang = luu_bang(pd.DataFrame(dong_tang), "phep_so_A_theo_tang", hien_bang=False)
    print("\n   Chi tiết theo tầng (chỉ hiện tầng được dùng; tầng bị bỏ có trong tệp CSV):")
    hien(theo_tang[theo_tang["dùng"]].drop(columns="dùng").round(3))
    for v in CHAM:
        bo = KQ_A[v]["dropped"]
        print(f"   {TEN_MO_HINH[v]}: bỏ {len(bo)} tầng không có câu ở cả hai phía ({sum(d['n_a'] + d['n_b'] for d in bo)} câu): "
              + ", ".join(sorted({d["stratum"].split(" | ")[0] for d in bo})))
    print("\n3. Phép so A trên xác suất trung bình đặt lên đáp án đúng (phụ):")
    luu_bang(pd.DataFrame(dong_p), "phep_so_A_p_dap_an_dung")

    # ---- 4. Phép so chung: đề tham khảo THPT 2025 (đợt 0) so với đề chính thức THPT 2026 (đợt cuối), mọi mô hình ----
    DOT_CUOI = len(MOC)
    chon = (ky_thi == "thpt") & ((dot == 0) | (dot == DOT_CUOI))
    KQ_CHUNG = {}
    dong = []
    for v in CHAM:
        r = stratified_contrast(DUNG[v][chon], dot[chon] == DOT_CUOI, mon[chon], n_perm=N_PERM, seed=SEED)
        KQ_CHUNG[v] = r
        dong.append(dong_phep_so(r, **{"mô hình": TEN_MO_HINH[v]}))
    print("\n4. Phép so chung (mô tả): THPT, đề tham khảo 2025 so với đề chính thức 2026, phân tầng theo môn")
    luu_bang(pd.DataFrame(dong), "phep_so_chung")

    # ---- 5. Phép so B: hiệu của hiệu giữa hai mô hình ----
    KQ_B = {}
    dong = []
    for a, b in CAP_B:
        x = (ST[a] == "khong_ro") & (ST[b] == "sau")                # a có thể đã gặp, b chắc chắn chưa
        y = (ST[a] == "sau") & (ST[b] == "sau")                     # cả hai chắc chắn chưa gặp
        r = gap_contrast(DUNG[a], DUNG[b], x, y, tang, n_perm=N_PERM, seed=SEED)
        r["p_used"] = max(r["p"], r["p_perm"])
        r["p_adjusted"] = min(1.0, r["p_used"] * len(CAP_B))
        r["mde"] = minimum_detectable_effect(r["se"], ALPHA / len(CAP_B), POWER)
        KQ_B[f"{a}__{b}"] = r
        dong.append({"mô hình a": TEN_MO_HINH[a], "mô hình b": TEN_MO_HINH[b], "số câu X": r["n_a"], "số câu Y": r["n_b"],
                     "số tầng": r["n_strata"], "acc a trên X": r["acc_a_x"], "acc b trên X": r["acc_b_x"],
                     "acc a trên Y": r["acc_a_y"], "acc b trên Y": r["acc_b_y"], "lợi thế trên X": r["mean_a"],
                     "lợi thế trên Y": r["mean_b"], "Δ_B (phân tầng)": r["delta"], "SE": r["se"], "CI thấp": r["ci_low"],
                     "CI cao": r["ci_high"], "z": r["z"], "p CMH": r["p"], "p xáo nhãn": r["p_perm"],
                     "p dùng để đọc": r["p_used"], "p Bonferroni": r["p_adjusted"], "hiệu nhỏ nhất phát hiện được": r["mde"],
                     "tầng bị bỏ": len(r["dropped"]), "câu trong tầng bị bỏ": sum(d["n_a"] + d["n_b"] for d in r["dropped"])})
    print("\n5. Phép so B (phụ): X = đề mà mô hình a có thể đã gặp còn b chắc chắn chưa; Y = đề cả hai chắc chắn chưa gặp")
    luu_bang(pd.DataFrame(dong), "phep_so_B")

    # ---- 6. Độ chính xác theo môn và đợt, các đề THPT ----
    dong = []
    for v in CHAM:
        for s in sorted(set(mon[ky_thi == "thpt"].tolist())):
            d = {"mô hình": TEN_MO_HINH[v], "môn": s}
            for p in sorted(set(dot.tolist())):
                m = (ky_thi == "thpt") & (mon == s) & (dot == p)
                d[f"số câu, đợt {p}"] = int(m.sum())
                d[f"acc, đợt {p}"] = float(DUNG[v][m].mean()) if m.any() else None
            dong.append(d)
    print("\n6. Độ chính xác theo môn và đợt, các đề THPT (mô tả; mỗi ô chỉ 9–41 câu):")
    luu_bang(pd.DataFrame(dong), "thpt_theo_mon_va_dot", lam_tron=3)

    KQ = {"phep_so_A": KQ_A, "phep_so_A_p_dap_an_dung": KQ_A_P, "phep_so_chung": KQ_CHUNG, "phep_so_B": KQ_B,
          "theo_cau": [{"id": i, "dot": int(dot[n]), "de": de[n], "mon": mon[n],
                        **{f"dung_{v}": bool(DUNG[v][n]) for v in CHAM},
                        **{f"tra_loi_{v}": bool(T[v]["answered"][n]) for v in CHAM},
                        **{f"p_dap_an_dung_{v}": float(PGOLD[v][n]) for v in CHAM}} for n, i in enumerate(ids)]}

    print("\nTÓM TẮT phép so A:")
    for v in CHAM:
        r = KQ_A[v]
        print(f"  {TEN_MO_HINH[v]:14s} Δ = {r['delta']:+.4f} (CI 95%: {r['ci_low']:+.4f} đến {r['ci_high']:+.4f}), "
              f"p Bonferroni = {r['p_adjusted']:.3g}, phát hiện được từ {r['mde']:.3f}: {r['label']}")
''')

md(r'''
## 8. Lưu số liệu tổng hợp

Tệp `d2c.json` (lượt thử: `d2c_thu_<số câu>.json`) ghi cấu hình, điều kiện chạy, kết quả kiểm môi trường, mọi bảng, kết quả đầy đủ của từng phép so (kể cả từng tầng) và, cho từng câu mới, id cùng đúng/sai của ba mô hình. Không ghi nội dung đề.
''')

code(r'''
def thanh_ban_ghi(df):
    # DataFrame -> danh sách dict chỉ gồm kiểu JSON chuẩn (NaN thành null)
    return json.loads(df.to_json(orient="records", force_ascii=False))


def phien_cua(trang_thai_luot):
    return [{k: s.get(k) for k in ("started_at", "ended_at", "n_new_records", "seconds", "seconds_per_record")}
            for s in (trang_thai_luot or {}).get("sessions", [])]


XONG = CA_BO and DU_CHAM and DU_CHAM_LAI and KQ is not None
ghi_json(OUT_DIR / f"d2c{HAU_TO}.json", {
    "thong_tin": {"cach_cham": {v: cach_cham(v) for v in CHAM}, "luot_cham_moi": {v: ten_cham("moi", v) for v in CHAM},
                  "luot_cham_lai": {v: ten_cham("goc", v) for v in CHAM}, "luot_cham_chinh": {v: ten_chinh(v) for v in CHAM},
                  "data_sha256": DATA_SHA256, "sau_moc_sha256": SHA_MOI, "n_cau_cu": len(tat_ca), "n_sau_moc": len(sau_moc),
                  "n_doi_chung": len(doi_chung), "n_cau_lan_chay_nay": len(cau_moi), "ca_bo": CA_BO, "seed": SEED,
                  "min_mass": MIN_MASS, "alpha": ALPHA, "power": POWER, "n_perm": N_PERM, "n_cham_lai": len(cau_cham_lai),
                  "nguong_lech": NGUONG_LECH, "moc": MOC, "moc_cua": MOC_CUA, "cap_B": [list(c) for c in CAP_B],
                  "trang_thai_theo_dot": {v: {str(p): trang_thai(v, p) for p in range(len(MOC) + 1)} for v in CHAM}, **ENV},
    "tien_do": {"du_cham_moi": DU_CHAM, "du_cham_lai": DU_CHAM_LAI, "moi_truong_khong_lech": LECH_OK, "xong": XONG},
    "kiem_moi_truong": {v: LECH[v] for v in CHAM},
    "bang": {ten: thanh_ban_ghi(df) for ten, df in BANG.items()},
    "ket_qua": KQ,
    "thoi_gian_cham": {ten: phien_cua(doc_json(OUT_DIR / f"{ten}__trang_thai.json", {}))
                       for v in CHAM for ten in (ten_cham("moi", v), ten_cham("goc", v))},
})
print("Đã lưu vào", OUT_DIR)
for p in sorted(OUT_DIR.iterdir()):
    print(f"  {p.name:52s} {p.stat().st_size:>11,d} byte")

print()
if XONG:
    print(f"XONG D2c: {len(cau_moi)} câu mới đã chấm đủ bằng ba mô hình; kiểm môi trường: "
          + ("không lệch" if LECH_OK else "LỆCH") + "; các phép so đã lưu trong d2c.json.")
else:
    thieu = [ten for ten, ok in [("chạy cả 1 072 câu (N_CAU = None)", CA_BO), ("chấm đủ câu mới", DU_CHAM),
                                 ("chấm lại đủ câu cũ", DU_CHAM_LAI), ("tính các phép so", KQ is not None)] if not ok]
    print("CHƯA XONG D2c. Còn thiếu:", "; ".join(thieu) + ". Chạy lại notebook để làm tiếp.")
''')

md(r'''
## 9. Cách đọc kết quả, và kết quả sau khi chạy

**Đọc bảng nào trước.** Bảng 2 (phép so A) là kết quả chính; cột "cách đọc" áp đúng quy tắc đã chốt ở Mục 3. Trước khi tin một dòng của bảng 2, xem bảng "khối xác suất theo đề" ở Mục 6: nếu một đề có nhiều câu không còn lượt nào dùng được thì độ chính xác trên đề đó thấp vì định dạng trả lời, không vì nội dung.

**"Tụt sau mốc" chưa phải là ghi nhớ.** Xem bảng 4: cả ba mô hình đứng trước cùng hai đề THPT. Nếu cả ba cùng tụt mức gần nhau thì đề chính thức 2026 khó hơn đề tham khảo 2025 là cách giải thích đơn giản nhất. Ghi nhớ thì phải rõ hơn ở mô hình có nhiều cơ hội gặp đề hơn; bảng 5 thử đúng điều đó cho đề chính thức 2025.

**"Không khác có ý nghĩa" chưa phải là không có ghi nhớ.** Cột "hiệu nhỏ nhất phát hiện được" cho biết phép thử mù với mức tụt nhỏ hơn bao nhiêu. Kết luận viết được là "không thấy mức tụt từ ngần ấy trở lên", không phải "không có ghi nhớ".

**Kết quả sau khi chạy** (Colab, Tesla T4, 29/11/2026, một phiên; python 3.13.16, torch 2.14.1+cu130, transformers 5.24.1). Lượt đủ 1 072 câu (`N_CAU = None`); 51 test đạt, tám ô mã chạy theo thứ tự, không ô nào lỗi; phần chấm mất 35,1 phút GPU, không kể tải mô hình. Mọi con số dưới đây đã được tính lại từ bản ghi thô bằng `tools/soat_nb17.py` (không gọi mã của `src`; p của phép xáo nhãn được tính đúng bằng tích chập phân phối siêu bội) và trùng `d2c.json`. Thứ tự bộ ba: Qwen3.5-0.8B / Qwen3.5-4B / Gemma 4 E2B.

- **Kiểm môi trường.** 200 câu cũ chấm lại: 0/800 lượt đổi lựa chọn ở cả ba mô hình, log-xác suất trùng lượt chấm chính ở cả 800 lượt. Dòng "THPT 2017–2023" vì vậy đặt cạnh đề mới được.
- **Khối xác suất.** Hai mô hình Qwen3.5 không có lượt nào dưới 0,5. Gemma 4 E2B có 3 lượt, đều thuộc một câu Hóa học của đề chính thức THPT 2025; câu đó còn một lượt dùng được và bị tính sai. Không câu nào rơi vào "không trả lời".
- **Đối chiếu với `generate`.** Khớp 20/20 ở mọi lượt, riêng Qwen3.5-4B trên câu mới 19/20: ở câu lệch, log-xác suất của hai chữ cái đứng đầu chênh nhau $1{,}7 \times 10^{-6}$ (thế hòa).
- **Độ chính xác theo đề:**

| Đề | Đợt | Số câu | Qwen3.5-0.8B | Qwen3.5-4B | Gemma 4 E2B |
|---|---|---|---|---|---|
| THPT 2017–2023 (lượt chấm chính) | cũ | 5 713 | 0,499 | 0,724 | 0,599 |
| THPT 2025, đề tham khảo | 0 | 211 | 0,602 | 0,891 | 0,782 |
| ĐGNL ĐHQG-HCM 2025, đề minh họa | 0 | 113 | 0,460 | 0,619 | 0,487 |
| ĐGNL ĐHQGHN 2025, đề tham khảo | 0 | 186 | 0,516 | 0,742 | 0,667 |
| THPT 2025, đề chính thức | 1 | 228 | 0,680 | 0,890 | 0,798 |
| ĐGNL ĐHQG-HCM 2026, đề minh họa | 1 | 108 | 0,574 | 0,713 | 0,657 |
| THPT 2026, đề chính thức | 2 | 226 | 0,606 | 0,881 | 0,810 |

- **Phép so A (chính):**

| Mô hình | Câu trước / sau | acc trước | acc sau | $\Delta$ | CI 95% | p CMH | p xáo nhãn | p Bonferroni | Phát hiện được từ |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 211 / 226 | 0,6019 | 0,6062 | +0,0044 | −0,0875 đến +0,0962 | 1 | 1 | 1 | 0,152 |
| Qwen3.5-4B | 211 / 226 | 0,8910 | 0,8805 | −0,0103 | −0,0703 đến +0,0498 | 0,854 | 0,853 | 1 | 0,099 |
| Gemma 4 E2B | 324 / 562 | 0,6790 | 0,7758 | +0,0589 | +0,0009 đến +0,1169 | 0,0559 | 0,0579 | 0,174 | 0,096 |

- **Cách đọc đã chốt.** Cả ba mô hình rơi vào "không khác có ý nghĩa"; không mô hình nào tụt sau mốc. Hiệu lớn nhất là của Gemma 4 E2B và là *tăng*, ngược hướng với dấu hiệu ghi nhớ. Khoảng tin cậy 95% của nó không chứa 0, nhưng khoảng đó chưa hiệu chỉnh cho ba mô hình; giá trị p dùng để đọc là 0,0579, nhân ba thành 0,174.
- **Mức tăng của Gemma đến từ đâu.** Đề minh họa ĐHQG-HCM 2026 dễ hơn bản 2025 với cả ba mô hình (hiệu thô +0,114 / +0,093 / +0,171), kể cả hai mô hình Qwen3.5 mà đề này không vào phép so A. Chỉ so trong THPT (phép so chung dưới đây) thì Gemma còn +0,0312.
- **Phép so chung** (THPT, đề tham khảo 2025 so với đề chính thức 2026): $\Delta$ = +0,0044 / −0,0103 / +0,0312, p = 1 / 0,854 / 0,481. Không có mức tụt chung nào: trong phạm vi sai số của phép so, hai đề khó ngang nhau với ba mô hình này.
- **Phép so B (phụ).** Qwen3.5-0.8B − Gemma: $\Delta_B$ = +0,0845, CI 95% từ −0,0031 đến +0,1720, p = 0,0741, p Bonferroni 0,148, phát hiện được từ 0,138. Qwen3.5-4B − Gemma: $\Delta_B$ = +0,0220, CI 95% từ −0,0480 đến +0,0920, p = 0,624, p Bonferroni 1, phát hiện được từ 0,110. Không cái nào có ý nghĩa: không có dấu hiệu Qwen3.5 được lợi nhờ đã gặp đề chính thức 2025.
- **Xác suất đặt lên đáp án đúng** (phụ, phép so A): +0,0245 / +0,0101 / +0,0470, p = 0,326 / 0,682 / 0,050 (chưa hiệu chỉnh). Cùng cách đọc.
- **Độ nhạy.** Hiệu nhỏ nhất phát hiện được ở mức $0{,}05/3$ với công suất 80% là 0,152 / 0,099 / 0,096, không vượt mức tính trước khi chấm (0,155 cho Qwen3.5, 0,113 cho Gemma; mức đó tính cho trường hợp phương sai lớn nhất). Cận dưới 95% của $\Delta$ là −0,0875 và −0,0703 ở hai mô hình Qwen3.5: nếu có tụt vì ghi nhớ thì mức tụt trên các đề này khó vượt quá chừng 9 và 7 điểm phần trăm. Kết luận viết được là "không thấy mức tụt từ 0,10 đến 0,15 trở lên", không phải "không có ghi nhớ".
- **Đề cũ và đề mới.** Cả ba mô hình làm đề THPT 2025–2026 tốt hơn đề 2017–2023 (0,60–0,68 so với 0,499; 0,88–0,89 so với 0,724; 0,78–0,81 so với 0,599). Hai bộ khác chương trình, khác định dạng và khác tập môn, nên con số này chỉ để mô tả; nó cho thấy vì sao nhóm đối chứng phải là đề mới công bố trước mốc chứ không phải đề cũ.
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
