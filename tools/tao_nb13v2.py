# Sinh notebook 13 v2 (D2b, bước 1, lượt 2: tạo THỬ biến thể bằng lời yêu cầu v2, phiếu soát che nguồn).
# Cách dùng: python3 tao_nb13v2.py <đường dẫn .ipynb>
import json
import sys

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r'''
# Đề tài 12 – Notebook 13 v2 (D2b, bước 1, lượt 2): Tạo thử biến thể bằng lời yêu cầu v2

**Đề bài D2.** *Kiểm soát nhiễm dữ liệu: … tạo **biến thể diễn đạt lại** và hoán vị phương án để phát hiện ghi nhớ.* Đây là lượt thử thứ hai của bước 1 (chọn mô hình sinh trên các câu thử). Notebook 13 (lượt đầu, đã chạy ngày 28/11) được giữ nguyên.

**Ý tưởng của D2b** (như notebook 13). Mô hình đã thuộc một câu hỏi theo câu chữ sẽ làm kém đi khi đề bài được nói lại bằng lời khác mà nghĩa không đổi. Chấm cùng một câu ở hai dạng rồi so ghép cặp. Chỉ phần đề bài được viết lại; bốn phương án giữ nguyên. Độ chính xác cũng tụt nếu bản viết lại bị sai, nên phải chọn mô hình sinh và ước lượng tỉ lệ biến thể hỏng trên **các câu thử** (75 câu đủ điều kiện trong 100 câu đầu của thứ tự xáo seed 12) trước khi làm cả bộ.

**Lượt đầu (lời yêu cầu v1) cho thấy gì.** Ở v1 mô hình sinh được xem bốn phương án.

- Mô hình hay chép lại bốn phương án sau đề bài mới (62/75 câu với Qwen3.5-4B, 22/75 với Gemma 4 E2B), có lúc sửa luôn phương án.
- Đọc thử các biến thể đã qua kiểm tự động thấy lỗi nghĩa mà máy không bắt được: đổi đại lượng được hỏi ("giá trị cực đại" thành "giá trị hiệu dụng", "tích các nghiệm" thành "tổng"), đảo nghĩa, đổi thuật ngữ, và dựa vào phương án để đưa gợi ý đáp án vào đề bài.
- Gemma đổi dạng câu (câu bỏ lửng thành câu hỏi) ở gần một nửa số câu.
- Phép dò phủ định có lỗ hổng: chữ "không" trong "không gian" bị tính là phủ định, che mất một biến thể đổi "đúng" thành "sai".

**Những gì đổi ở lượt này** (đều quyết định trên tập thử, trước khi có lượt soát chính thức nào):

1. **Lời yêu cầu v2.** Mô hình sinh **không được xem phương án**; có quy tắc cấm đổi đại lượng, thuật ngữ và chiều hỏi; bắt giữ dạng câu (câu hỏi vẫn là câu hỏi, câu bỏ lửng vẫn bỏ lửng); kèm bốn ví dụ mẫu **tự đặt**, không lấy từ bộ đề (có test kiểm).
2. **Bước rút đề bài mới** bỏ phần chép lại nguyên văn bốn phương án (chỉ còn tác dụng với tệp của lượt đầu).
3. **Kiểm tự động** thêm lý do loại "đổi dạng câu": mô hình không thấy phương án, nên chỉ khi dạng câu được giữ thì mới chắc đề bài mới còn khớp với phương án cũ; giữ dạng câu cũng tránh lẫn hiệu ứng "đổi dạng câu hỏi" vào phép so gốc với biến thể. Phép dò phủ định bỏ qua các từ ghép như "không gian", "không khí", "sai số".
4. **Phiếu soát che nguồn thật sự.** Phiếu lượt đầu có cột mã X/Y, đếm số dòng là đoán ra mô hình. Phiếu mới không có cột nguồn; bảng giải mã theo số thứ tự dòng nằm riêng.

**Notebook này làm gì.** Hai mô hình sinh ứng viên (Qwen3.5-4B, Gemma 4 E2B; FP16, sinh tham lam, tắt suy nghĩ) viết lại 75 câu thử bằng lời yêu cầu v2; kiểm tự động; so với lượt đầu khi áp **cùng** bước rút đề bài và cùng phép kiểm; xuất phiếu soát mới. Notebook **không chấm biến thể**: mô hình sinh được chọn theo chất lượng biến thể, không theo việc biến thể làm độ chính xác tăng hay giảm.

**Lưu ý về mô hình sinh.** Cả hai ứng viên đều nằm trong ba mô hình được đánh giá. Ở bước phân tích, kết quả của mô hình trùng với mô hình sinh phải được đọc riêng.

**Cần GPU** (T4), khoảng 10–15 phút. Chạy lại thì phần đã tạo được dùng lại.

**Đầu ra.**
- `data/processed/bien_the/thu__<vai trò>__fp16__<mã lời yêu cầu v2>.jsonl`: biến thể (có nội dung đề, không đưa lên Git);
- `data/annotation/d2b_soat_bien_the_thu_v2.csv`: phiếu soát (có nội dung đề, không đưa lên Git);
- `results/13_D2b_tao_bien_the_thu_v2/`: bảng tổng hợp, `d2b_thu.json` (chỉ số liệu gộp và id), `khoa_ma_nguon.json` (bảng giải mã phiếu).
''')

md(r'''
## 1. Cài đặt và nạp mã nguồn từ Google Drive
''')

code(r'''
# Ghim phiên bản đúng như notebook 04, để mô hình sinh chạy trong cùng điều kiện với các lượt chấm.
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
SHEET_PATH = BASE_DIR / "data" / "annotation" / "d2b_soat_bien_the_thu_v2.csv"   # phiếu soát: có nội dung đề

for rel in ["src/eval/mcq.py", "src/eval/run.py", "src/eval/analysis.py", "src/eval/paraphrase.py",
            "src/eval/hf_generate.py", "src/utils/models.py", "tests/test_paraphrase.py", "tests/test_generate.py",
            "tests/test_scorer.py", "tests/test_run.py"]:
    assert (BASE_DIR / rel).exists(), f"Thiếu tệp {rel} trong {BASE_DIR}: hãy tải bản mới nhất của src/ và tests/ lên Drive"
assert DATA_PATH.exists(), f"Thiếu {DATA_PATH}"

os.chdir(BASE_DIR)                       # để lệnh pytest và import `src...` hoạt động
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import src.eval.paraphrase as _p         # bản trên Drive phải là bản có lời yêu cầu v2
assert getattr(_p, "PROMPT_VERSION", None) == "v2" and hasattr(_p, "extract_variant"), \
    "src/eval/paraphrase.py trên Drive là bản cũ: hãy khởi động lại phiên (Runtime > Restart session) rồi chạy lại"

OUT_DIR = BASE_DIR / "results" / "13_D2b_tao_bien_the_thu_v2"     # chỉ số liệu gộp và bảng giải mã phiếu
for d in (OUT_DIR, VAR_DIR, SHEET_PATH.parent):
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


def hien(df):
    # Hiện bảng: dùng display của notebook nếu có, không thì in dạng văn bản
    try:
        display(df)
    except NameError:
        print(df.to_string(index=False))


BANG = {}          # tên bảng -> DataFrame, để cuối notebook gom vào d2b_thu.json


def luu_bang(df, ten, hien_bang=True, lam_tron=4):
    # Lưu một bảng kết quả ra CSV (đủ chữ số) và hiện bản đã làm tròn
    df.to_csv(OUT_DIR / f"{ten}.csv", index=False, encoding="utf-8")
    BANG[ten] = df
    if hien_bang:
        hien(df.round(lam_tron))
    return df


ENV = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "flash_linear_attention": phien_ban("fla"),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "không có GPU",
}
print("Thư mục làm việc:", BASE_DIR)
print("Biến thể lưu tại :", VAR_DIR)
print("Phiếu soát       :", SHEET_PATH)
print("Bảng tổng hợp    :", OUT_DIR)
for k, v in ENV.items():
    print(f"  {k:24s} {v}")
''')

md(r'''
## 2. Chạy bộ test đơn vị

`test_paraphrase` kiểm mô-đun D2b, gồm các phần mới của lượt này: lời yêu cầu v2 không chứa phương án; mã của lời yêu cầu v1 không đổi (để tệp của lượt đầu vẫn đọc được); ví dụ mẫu tự qua được bước kiểm và không trùng câu nào của bộ đề; phần chép lại nguyên văn phương án bị bỏ còn phần chép có sửa thì không; "đổi dạng câu" bị loại; "không gian" không còn che lỗi đổi "đúng" thành "sai". `test_generate` kiểm lớp gọi mô hình sinh, `test_run` kiểm các hàm lưu trạng thái. Nếu có test không đạt thì dừng lại.
''')

code(r'''
!python -m pytest tests/test_paraphrase.py tests/test_generate.py tests/test_run.py -q -p no:cacheprovider
''')

md(r'''
## 3. Tập câu thử và lời yêu cầu v2

Tập câu thử giống hệt notebook 13: các câu đủ điều kiện trong 100 câu đầu của thứ tự xáo seed 12. Ô dưới in nguyên lời yêu cầu v2 cho câu thử đầu tiên.
''')

code(r'''
from src.eval.analysis import wilson_interval
from src.eval.mcq import LETTERS, load_jsonl
from src.eval.paraphrase import (ANSWER_PREFIX, POSTPROCESS_VERSION, REASONS, build_prompt, check_all, check_summary,
                                 eligibility, load_paraphrases, prompt_id, run_paraphrase)
from src.eval.run import file_sha256, fixed_order

NGUON = {"dich": "Qwen3.5-4B", "thu_ba": "Gemma 4 E2B"}     # mô hình sinh ứng viên: vai trò -> tên trong bảng
CHE_DO = "fp16"
PHIEN_BAN = "v2"          # phiên bản lời yêu cầu của lượt này
MAX_NEW_TOKENS = 256      # đề bài dài nhất được nhận là 400 ký tự; 256 token đủ rộng để không cắt cụt biến thể hợp lệ
N_THU = 100               # 100 câu đầu của thứ tự xáo seed 12: tập kiểm định, đã dùng ở notebook 04
MAX_MINUTES = None        # đặt số phút nếu muốn dừng êm trước khi Colab ngắt; chạy lại ô 4 để làm tiếp
PROMPT_ID = prompt_id(PHIEN_BAN)     # dấu vân tay của lời yêu cầu; nằm trong tên lượt
PROMPT_ID_V1 = prompt_id("v1")       # lượt đầu, chỉ để so sánh

DATA_SHA256 = file_sha256(DATA_PATH)
tat_ca = sorted(load_jsonl(DATA_PATH), key=lambda q: q.id)
du_dk = [q for q in tat_ca if not eligibility(q)]
cau_thu = [q for q in fixed_order(tat_ca, seed=SEED)[:N_THU] if not eligibility(q)]


def ten_luot(vai_tro, ma=PROMPT_ID):
    return f"thu__{vai_tro}__{CHE_DO}__{ma}"


def cach_tao(vai_tro):
    # Những thứ quyết định văn bản sinh ra; lượt chạy sau phải đúng như lượt đầu
    return {"model_id": MODELS[vai_tro], "mode": CHE_DO, "prompt": PROMPT_ID, "answer_prefix": ANSWER_PREFIX,
            "max_new_tokens": MAX_NEW_TOKENS, "enable_thinking": False, "decoding": "greedy"}


print(f"{len(tat_ca)} câu, SHA-256 dữ liệu {DATA_SHA256[:16]}…; đủ điều kiện {len(du_dk)}; câu thử đủ điều kiện {len(cau_thu)}")
print("Câu thử theo môn:", dict(sorted(Counter(q.subject for q in cau_thu).items())))
print("Câu thử kết thúc bằng dấu hỏi:", sum(q.question.strip().endswith("?") for q in cau_thu), "| bỏ lửng hoặc dạng khác:",
      sum(not q.question.strip().endswith("?") for q in cau_thu))
print("Mã lời yêu cầu v2:", PROMPT_ID, "| v1:", PROMPT_ID_V1, "| tiền tố trả lời:", repr(ANSWER_PREFIX),
      "| phiên bản bước rút đề bài:", POSTPROCESS_VERSION)
print("\n--- Lời yêu cầu v2 cho câu thử đầu tiên ---")
print(build_prompt(cau_thu[0], PHIEN_BAN))
''')

md(r'''
## 4. Tạo biến thể bằng từng mô hình sinh

Mỗi mô hình sinh được tải một lần, viết lại lần lượt các câu thử, rồi giải phóng. Mỗi biến thể được ghi xuống Drive ngay khi sinh xong; nếu phiên bị ngắt, chạy lại ô này để làm tiếp. Mô hình nào đã tạo đủ thì không được tải lại.

Trước khi chạy dài, ô in câu trả lời thô của câu thử đầu tiên: mô hình phải viết một dòng đề bài mới rồi dừng, không viết phương án, không viết thêm "Ví dụ 5".
''')

code(r'''
from src.eval.hf_generate import HFGenerator
from src.utils.models import MODELS, free_model, load_model


def khong_goi(prompt):
    raise RuntimeError("Lượt đã đủ nhưng vẫn bị gọi mô hình: báo lại cho người viết notebook")


han_chot = None if MAX_MINUTES is None else time.monotonic() + 60 * MAX_MINUTES
TRANG_THAI = {}
for vai_tro, ten_hien in NGUON.items():
    ten = ten_luot(vai_tro)
    print(f"\n================ {ten}  ({MODELS[vai_tro]}) ================")
    meta = {**ENV, "data_sha256": DATA_SHA256}
    if len(load_paraphrases(ten, cau_thu, VAR_DIR)) == len(cau_thu):
        # Vẫn gọi run_paraphrase để kiểm rằng lượt cũ dùng đúng cách tạo này; hàm sinh không bị gọi
        _, TRANG_THAI[vai_tro] = run_paraphrase(ten, cau_thu, khong_goi, VAR_DIR, protocol=cach_tao(vai_tro), meta=meta,
                                               prompt_version=PHIEN_BAN)
        print(f"Đã tạo đủ {len(cau_thu)} biến thể: không tải mô hình.")
        continue
    con_lai = None if han_chot is None else han_chot - time.monotonic()
    if con_lai is not None and con_lai < 120:
        print("Đã hết thời gian cho phép của lần chạy này. Chạy lại ô này để làm tiếp.")
        continue

    model, processor = load_model(MODELS[vai_tro], CHE_DO)
    sinh = HFGenerator(model, processor, max_new_tokens=MAX_NEW_TOKENS, answer_prefix=ANSWER_PREFIX)
    thu = sinh.generate(build_prompt(cau_thu[0], PHIEN_BAN))          # cũng là lượt làm nóng
    print("Câu trả lời thô của câu thử đầu tiên:", repr(thu["text"]))
    print(f"  {thu['n_prompt_tokens']} token đầu vào, {thu['n_new_tokens']} token sinh ra, chạm giới hạn: {thu['hit_limit']}")
    _, TRANG_THAI[vai_tro] = run_paraphrase(ten, cau_thu, sinh.generate, VAR_DIR, max_seconds=con_lai,
                                           protocol=cach_tao(vai_tro), meta=meta, log_every=25, prompt_version=PHIEN_BAN)
    print("Xong:", {k: TRANG_THAI[vai_tro][k] for k in ("n_records", "complete")})
    sinh = model = processor = None
    free_model()

BIEN_THE = {v: load_paraphrases(ten_luot(v), cau_thu, VAR_DIR) for v in NGUON}
DU = all(len(BIEN_THE[v]) == len(cau_thu) for v in NGUON)
print("\nSố biến thể đã có:", {NGUON[v]: len(BIEN_THE[v]) for v in NGUON}, "| đủ cả hai nguồn:", DU)
''')

md(r'''
## 5. Kiểm tự động, và so với lượt đầu

Mỗi biến thể được kiểm bằng `check_paraphrase`. Bảng đầu, mỗi cột một (lời yêu cầu, mô hình sinh): tỉ lệ đạt kèm khoảng tin cậy Wilson 95%, số lần gặp từng lý do loại (một biến thể có thể dính nhiều lý do), trung vị độ giống bản gốc trong các biến thể đạt (càng thấp là câu chữ đổi càng nhiều), số dòng trung bình của câu trả lời thô (1 là mô hình chỉ viết đề bài mới), và thời gian.

Hai cột **v1** là các câu trả lời của lượt đầu (đọc lại từ tệp đã lưu, không sinh lại), được áp **đúng bước rút đề bài và phép kiểm của lượt này**. Vì vậy con số v1 ở đây khác con số trong notebook 13, và chênh lệch giữa v1 với v2 trong bảng là do lời yêu cầu, không phải do phép kiểm đổi.

Cột cuối ước lượng số giờ để tạo biến thể cho mọi câu đủ điều kiện của cả bộ, từ tốc độ đo được.

Cuối ô có vài ví dụ đạt và không đạt của từng mô hình sinh (lời yêu cầu v2).
''')

code(r'''
KIEM = {v: check_all(cau_thu, BIEN_THE[v]) for v in NGUON}                      # lượt này (v2)
V1 = {v: load_paraphrases(ten_luot(v, PROMPT_ID_V1), cau_thu, VAR_DIR) for v in NGUON}
KIEM_V1 = {v: check_all(cau_thu, V1[v]) for v in NGUON}                         # lượt đầu, cùng phép kiểm
mon_cua = {q.id: q.subject for q in cau_thu}


def dong_tong_hop(loi, ten_hien, ban_ghi, kiem):
    s = check_summary(kiem)
    thap, cao = wilson_interval(s["n_ok"], s["n"])
    rs = list(ban_ghi.values())
    giay = float(np.mean([r["seconds"] for r in rs]))
    return {"lời yêu cầu": loi, "mô hình sinh": ten_hien, "số biến thể": s["n"], "đạt kiểm tự động": s["n_ok"],
            "tỉ lệ đạt": s["ok_rate"], "CI thấp": thap, "CI cao": cao,
            **{f"lỗi: {r}": s["reasons"].get(r, 0) for r in REASONS},
            "trung vị độ giống (biến thể đạt)": s["median_similarity_ok"],
            "số dòng TB của câu trả lời thô": float(np.mean([len([x for x in r["raw"].split("\n") if x.strip()]) for r in rs])),
            "token sinh ra TB": float(np.mean([r["n_new_tokens"] for r in rs])),
            "giây mỗi câu TB": giay, "ước lượng giờ cho cả bộ": giay * len(du_dk) / 3600}


dong = [dong_tong_hop("v1", NGUON[v], V1[v], KIEM_V1[v]) for v in NGUON if V1[v]]
dong += [dong_tong_hop("v2", NGUON[v], BIEN_THE[v], KIEM[v]) for v in NGUON if BIEN_THE[v]]
kiem_tu_dong = luu_bang(pd.DataFrame(dong), "kiem_tu_dong", hien_bang=False)
if len(kiem_tu_dong):
    b = kiem_tu_dong.copy()
    b.index = b["lời yêu cầu"] + " | " + b["mô hình sinh"]
    hien(b.drop(columns=["lời yêu cầu", "mô hình sinh"]).T.round(3).reset_index().rename(columns={"index": "đại lượng"}))
if not any(V1.values()):
    print("Không thấy tệp của lượt đầu (v1) trong", VAR_DIR, ": bảng chỉ có lượt này.")

dong = []
for v, ten_hien in NGUON.items():
    for m in sorted(set(mon_cua.values())):
        ks = [c for i, c in KIEM[v].items() if mon_cua[i] == m]
        if ks:
            dong.append({"mô hình sinh": ten_hien, "môn": m, "số biến thể": len(ks), "đạt": sum(c["ok"] for c in ks),
                         "tỉ lệ đạt": sum(c["ok"] for c in ks) / len(ks),
                         "trung vị độ giống": float(np.median([c["similarity"] for c in ks]))})
theo_mon = luu_bang(pd.DataFrame(dong), "kiem_tu_dong_theo_mon", hien_bang=False)
if len(theo_mon):
    print("\nLời yêu cầu v2, số biến thể đạt theo môn:")
    c = theo_mon.assign(o=theo_mon["đạt"].astype(str) + "/" + theo_mon["số biến thể"].astype(str))
    hien(c.pivot(index="môn", columns="mô hình sinh", values="o").reset_index())

v1, v2 = list(NGUON)
chung = [i for i in KIEM[v1] if i in KIEM[v2]]
trung = {"số câu có cả hai biến thể": len(chung),
         "cả hai đạt": sum(KIEM[v1][i]["ok"] and KIEM[v2][i]["ok"] for i in chung),
         f"chỉ {NGUON[v1]} đạt": sum(KIEM[v1][i]["ok"] and not KIEM[v2][i]["ok"] for i in chung),
         f"chỉ {NGUON[v2]} đạt": sum(KIEM[v2][i]["ok"] and not KIEM[v1][i]["ok"] for i in chung),
         "cả hai không đạt": sum(not KIEM[v1][i]["ok"] and not KIEM[v2][i]["ok"] for i in chung),
         "hai biến thể trùng hẳn nhau": sum(BIEN_THE[v1][i]["text"] == BIEN_THE[v2][i]["text"] for i in chung)}
print("\nHai mô hình sinh trên cùng câu (v2):", trung)

goc = {q.id: q.question for q in cau_thu}
for v, ten_hien in NGUON.items():
    dat = [i for i, c in KIEM[v].items() if c["ok"]][:4]
    hong = [i for i, c in KIEM[v].items() if not c["ok"]][:4]
    print(f"\n--- {ten_hien}: ví dụ ĐẠT ---")
    for i in dat:
        print(f"  [{i}] độ giống {KIEM[v][i]['similarity']:.2f}\n     gốc: {goc[i]}\n     mới: {BIEN_THE[v][i]['text']}")
    print(f"--- {ten_hien}: ví dụ KHÔNG ĐẠT ---")
    for i in hong:
        print(f"  [{i}] {', '.join(KIEM[v][i]['reasons'])}\n     gốc: {goc[i]}\n     mới: {BIEN_THE[v][i]['text'][:400]!r}")
''')

md(r'''
## 6. Phiếu soát cho nhóm (che nguồn)

Phiếu gồm mọi biến thể **đã qua kiểm tự động** của cả hai mô hình sinh, mỗi biến thể một dòng, thứ tự xáo ngẫu nhiên (seed 12). Phiếu **không ghi** biến thể do mô hình nào viết. Bảng giải mã (số thứ tự dòng → mô hình sinh) nằm ở `results/13_D2b_tao_bien_the_thu_v2/khoa_ma_nguon.json`; **đừng mở trước khi cả ba người chấm xong**. Cùng một câu gốc có thể xuất hiện hai lần với hai cách viết lại khác nhau.

**Cách chấm.** Mỗi thành viên điền cột của mình (`hop_le_SV1`, `hop_le_SV2`, `hop_le_SV3`), không xem cột của người khác:

- `1` nếu đề bài mới **hợp lệ**: nghĩa và mọi dữ kiện giữ nguyên; hỏi đúng đại lượng, đối tượng mà đề bài gốc hỏi; vẫn đọc khớp với cả bốn phương án; đáp án đúng không đổi; không gợi ý đáp án; tiếng Việt đọc được;
- `0` nếu vi phạm bất kỳ điều nào ở trên; ghi ngắn gọn lý do vào `ghi_chu_SV…`.

Chỉ chấm tính hợp lệ, không chấm văn hay hay dở. Đáp án đúng có trong phiếu để kiểm "đáp án không đổi".

**Phiếu đã tồn tại thì không bị ghi đè** (để không mất phần đã chấm). Muốn tạo lại phiếu thì đổi tên hoặc xóa tệp cũ rồi chạy lại ô này.
''')

code(r'''
cau = {q.id: q for q in cau_thu}
rng = np.random.default_rng(SEED)
dong = [{"id": i, "_nguon": v, "mon": cau[i].subject, "de_bai_goc": cau[i].question, "de_bai_moi": BIEN_THE[v][i]["text"],
         **{L: o for L, o in zip(LETTERS, cau[i].options)}, "dap_an": LETTERS[cau[i].answer]}
        for v in NGUON for i, c in KIEM[v].items() if c["ok"]]
day_du = pd.DataFrame(dong)
if len(day_du):
    day_du = day_du.iloc[rng.permutation(len(day_du))].reset_index(drop=True)
day_du.insert(0, "stt", np.arange(1, len(day_du) + 1))
khoa = {int(r["stt"]): r["_nguon"] for _, r in day_du.iterrows()} if len(day_du) else {}
phieu = day_du.drop(columns=["_nguon"]) if len(day_du) else day_du          # phiếu KHÔNG có cột nguồn
for sv in ("SV1", "SV2", "SV3"):
    phieu[f"hop_le_{sv}"] = ""
    phieu[f"ghi_chu_{sv}"] = ""

KHOA_PATH = OUT_DIR / "khoa_ma_nguon.json"
if not DU:
    print("CHƯA đủ biến thể của cả hai mô hình sinh: chưa xuất phiếu. Chạy lại ô 4 cho xong rồi chạy lại ô này.")
elif SHEET_PATH.exists():
    print("Phiếu soát đã tồn tại, KHÔNG ghi đè:", SHEET_PATH)
    cu = pd.read_csv(SHEET_PATH, dtype=str, keep_default_na=False)
    khop = len(cu) == len(phieu) and list(cu["id"]) == list(phieu["id"]) and list(cu["de_bai_moi"]) == list(phieu["de_bai_moi"])
    print("  phiếu cũ có", len(cu), "dòng; trùng nội dung với phiếu vừa dựng:", khop)
    if not khop:
        print("  CẢNH BÁO: phiếu cũ ứng với một bộ biến thể khác. Đổi tên tệp cũ rồi chạy lại ô này để xuất phiếu mới.")
else:
    phieu.to_csv(SHEET_PATH, index=False, encoding="utf-8-sig")           # utf-8-sig để Excel/Google Sheets đọc đúng tiếng Việt
    ghi_json(KHOA_PATH, {"nguon_theo_stt": {str(k): v for k, v in khoa.items()}, "mo_hinh": NGUON,
                         "luot": {v: ten_luot(v) for v in NGUON}, "n_dong": len(phieu), "seed": SEED})
    print("Đã xuất phiếu soát:", SHEET_PATH, f"({len(phieu)} dòng)")
    print("Bảng giải mã (đừng mở trước khi chấm xong):", KHOA_PATH)
print("Cột của phiếu:", list(phieu.columns))
print("Số dòng theo môn:", dict(sorted(Counter(phieu["mon"]).items())) if len(phieu) else {})
print("Số câu gốc khác nhau:", phieu["id"].nunique() if len(phieu) else 0)
''')

md(r'''
## 7. Lưu số liệu tổng hợp

Tệp `d2b_thu.json` chỉ ghi số liệu gộp và, cho từng câu thử, id cùng kết quả kiểm tự động (không ghi nội dung đề).
''')

code(r'''
def thanh_ban_ghi(df):
    # DataFrame -> danh sách dict chỉ gồm kiểu JSON chuẩn (NaN thành null)
    return json.loads(df.to_json(orient="records", force_ascii=False))


def gon(kiem):
    return {i: {k: c[k] for k in ("ok", "reasons", "similarity", "copied_run", "length_ratio", "ending_changed")}
            for i, c in kiem.items()}


ghi_json(OUT_DIR / "d2b_thu.json", {
    "thong_tin": {"nguon": NGUON, "phien_ban_loi_yeu_cau": PHIEN_BAN, "ma_loi_yeu_cau": PROMPT_ID, "ma_loi_yeu_cau_v1": PROMPT_ID_V1,
                  "phien_ban_buoc_rut_de_bai": POSTPROCESS_VERSION, "luot": {v: ten_luot(v) for v in NGUON},
                  "cach_tao": {v: cach_tao(v) for v in NGUON}, "data_sha256": DATA_SHA256, "n_cau": len(tat_ca),
                  "n_du_dieu_kien": len(du_dk), "n_thu": N_THU, "n_cau_thu_du_dieu_kien": len(cau_thu), "seed": SEED,
                  "du": DU, "n_dong_phieu": len(phieu), **ENV},
    "bang": {ten: thanh_ban_ghi(df) for ten, df in BANG.items()},
    "trung_nhau": trung,
    "kiem_tung_cau": {v: gon(KIEM[v]) for v in NGUON},
    "kiem_tung_cau_v1": {v: gon(KIEM_V1[v]) for v in NGUON},
    "thoi_gian": {v: [{k: s.get(k) for k in ("started_at", "n_new_records", "seconds", "seconds_per_record")}
                      for s in TRANG_THAI[v]["sessions"]] for v in TRANG_THAI},
})
print("Đã lưu vào", OUT_DIR)
for p in sorted(OUT_DIR.iterdir()):
    print(f"  {p.name:36s} {p.stat().st_size:>9,d} byte")
''')

md(r'''
## 8. Việc tiếp theo và quy tắc chọn mô hình sinh

**Việc của nhóm:** mở `data/annotation/d2b_soat_bien_the_thu_v2.csv` (Google Sheets đọc được), ba người chấm độc lập như hướng dẫn ở Mục 6, lưu lại đúng tên tệp và định dạng CSV.

**Quy tắc chọn** (giữ nguyên như notebook 13, chốt trước khi có phiếu đã chấm):

- Với mỗi mô hình sinh, **tỉ lệ dùng được** = (số biến thể đạt kiểm tự động **và** được ít nhất 2 trong 3 người chấm hợp lệ) / (số câu thử đủ điều kiện).
- Chọn mô hình sinh có tỉ lệ dùng được cao hơn. Nếu hai tỉ lệ chênh nhau dưới 5 điểm phần trăm, chọn mô hình có trung vị độ giống bản gốc thấp hơn (câu chữ đổi nhiều hơn).
- Điều kiện để chạy cả bộ: trong các biến thể **đã qua kiểm tự động** của mô hình được chọn, tỉ lệ được chấm hợp lệ phải từ 90% trở lên. Nếu không đạt, sửa tiếp lời yêu cầu hoặc siết bước kiểm (vẫn trên các câu thử này).

**Bước 2** (sau khi chọn): tạo biến thể cho các câu đủ điều kiện ngoài tập thử bằng mô hình được chọn (toàn bộ, hoặc một mẫu con ngẫu nhiên nếu thời gian GPU không cho phép; cột "ước lượng giờ cho cả bộ" ở Mục 5 là căn cứ), rồi chấm biến thể bằng cả ba mô hình với đúng cách chấm của lượt chấm chính. **Bước 3**: so ghép cặp gốc với biến thể trên CPU.

**Giới hạn cần nhớ.**
- Tỉ lệ biến thể hỏng ước lượng trên vài chục câu thử có khoảng tin cậy rộng; ở bước 3 nó phải được báo cùng kết quả, vì biến thể hỏng cũng làm độ chính xác tụt giống như ghi nhớ.
- Lời yêu cầu và phép kiểm đã được chỉnh sau khi xem kết quả lượt đầu **trên chính các câu thử này**. Vì vậy tỉ lệ hợp lệ đo ở đây có thể hơi lạc quan so với các câu ngoài tập thử; bước 3 nên soát thêm một mẫu nhỏ lấy từ bộ biến thể chính.
- Kiểm tự động chỉ bắt lỗi hình thức và cố ý chặt tay: nó loại cả những biến thể tốt (ví dụ mô hình gộp `$B$, $C$` thành `$B, C$`), thà loại nhầm còn hơn giữ nhầm. Hệ quả là môn Toán dễ bị loại nhiều hơn các môn khác.
- Bắt giữ dạng câu làm biến thể "nhẹ tay" hơn: chủ yếu là đổi trật tự và từ ngữ. Phép thử vì thế nhạy với việc thuộc nguyên văn hơn là với việc nhớ ý.
- Mô hình sinh nằm trong ba mô hình được đánh giá: kết quả của chính nó trên biến thể phải đọc riêng.

**Kết quả sau khi chạy:** *(điền từ `d2b_thu.json`; chưa chạy thì để trống, không ước đoán)*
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
