# Sinh notebook 13 (D2b, bước 1: tạo THỬ biến thể diễn đạt lại trên các câu thử, để nhóm soát và chọn mô hình sinh).
# Cách dùng: python3 tao_nb13.py <đường dẫn .ipynb>
import json
import sys

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r'''
# Đề tài 12 – Notebook 13 (D2b, bước 1): Tạo thử biến thể diễn đạt lại trên các câu thử

**Đề bài D2.** *Kiểm soát nhiễm dữ liệu: … tạo **biến thể diễn đạt lại** và hoán vị phương án để phát hiện ghi nhớ.* Notebook 12 đã làm phần hoán vị (D2a). Phần diễn đạt lại (D2b) gồm ba bước; notebook này là **bước 1**.

**Ý tưởng của D2b.** Mô hình đã thuộc một câu hỏi theo câu chữ sẽ làm kém đi khi đề bài được nói lại bằng lời khác mà nghĩa không đổi; mô hình hiểu nội dung thì không. Vậy chấm cùng một câu ở hai dạng (nguyên văn, diễn đạt lại) rồi so ghép cặp theo câu. Chỉ **phần đề bài** được viết lại; bốn phương án giữ nguyên.

**Vì sao cần bước thử.** Độ chính xác cũng tụt nếu bản diễn đạt lại bị *sai* (đổi nghĩa, mất dữ kiện, lộ đáp án, không còn khớp với phương án). Nhóm đã chọn tạo biến thể bằng mô hình sinh, nên trước khi tạo cho cả bộ phải biết: mô hình nào viết lại đủ tốt, và bao nhiêu phần trăm biến thể còn hỏng sau khi lọc tự động. Hai câu hỏi đó được trả lời trên **các câu thử** (100 câu đầu của thứ tự xáo seed 12, đã dùng làm tập kiểm định ở notebook 04). Các câu thử sẽ **không** được dùng trong phép so chính của D2b.

**Notebook này làm gì.**

1. Đếm số câu đủ điều kiện để diễn đạt lại trên cả bộ (điều kiện chốt trước, chỉ dựa vào hình thức đề bài: không phải môn ngoại ngữ, một đoạn liền, không có chỗ trống, dài 30–400 ký tự, có đủ phần chữ ngoài công thức).
2. Cho **hai mô hình sinh ứng viên** (Qwen3.5-4B và Gemma 4 E2B, FP16, sinh tham lam, tắt chế độ suy nghĩ) viết lại các câu thử đủ điều kiện, với cùng một lời yêu cầu. Mô hình được xem bốn phương án nhưng không được cho biết đáp án đúng.
3. **Kiểm tự động** từng biến thể: mọi công thức giữa hai dấu \$ và mọi con số phải còn nguyên; từ phủ định không được thêm hay mất; không chép phương án; phải khác bản gốc đủ nhiều (và không phải chỉ thêm lời dẫn vào câu cũ); độ dài không bất thường; không bị cắt cụt.
4. Xuất **phiếu soát** cho nhóm: các biến thể đã qua kiểm tự động, xáo thứ tự, che tên mô hình sinh (mã X/Y). Ba thành viên chấm độc lập "hợp lệ / không hợp lệ".

**Notebook này không chấm biến thể.** Việc chọn mô hình sinh chỉ dựa vào chất lượng biến thể (kiểm tự động và người soát), không dựa vào việc biến thể làm độ chính xác tăng hay giảm; nếu không thì lựa chọn sẽ kéo kết quả theo hướng mình muốn.

**Lưu ý về mô hình sinh.** Cả hai ứng viên đều nằm trong ba mô hình được đánh giá (không có mô hình thứ tư đã kiểm trên T4). Một mô hình có thể thấy câu do chính nó viết lại dễ hơn. Vì vậy ở bước phân tích, kết quả của mô hình trùng với mô hình sinh phải được đọc riêng; hai mô hình còn lại cho phép đọc độc lập.

**Cần GPU** (T4), khoảng 10–20 phút. Chạy lại thì phần đã tạo được dùng lại, không gọi mô hình nữa.

**Đầu ra.**
- `data/processed/bien_the/thu__<vai trò>__fp16__<mã lời yêu cầu>.jsonl`: biến thể (có nội dung đề, không đưa lên Git);
- `data/annotation/d2b_soat_bien_the_thu.csv`: phiếu soát (có nội dung đề, không đưa lên Git);
- `results/13_D2b_tao_bien_the_thu/`: bảng tổng hợp và `d2b_thu.json` (chỉ số liệu gộp và id).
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
SHEET_PATH = BASE_DIR / "data" / "annotation" / "d2b_soat_bien_the_thu.csv"   # phiếu soát: có nội dung đề

for rel in ["src/eval/mcq.py", "src/eval/run.py", "src/eval/analysis.py", "src/eval/paraphrase.py",
            "src/eval/hf_generate.py", "src/utils/models.py", "tests/test_paraphrase.py", "tests/test_generate.py",
            "tests/test_scorer.py", "tests/test_run.py"]:
    assert (BASE_DIR / rel).exists(), f"Thiếu tệp {rel} trong {BASE_DIR}: hãy tải bản mới nhất của src/ và tests/ lên Drive"
assert DATA_PATH.exists(), f"Thiếu {DATA_PATH}"

os.chdir(BASE_DIR)                       # để lệnh pytest và import `src...` hoạt động
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

OUT_DIR = BASE_DIR / "results" / "13_D2b_tao_bien_the_thu"     # chỉ số liệu gộp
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

`test_paraphrase` kiểm mô-đun mới của D2b: điều kiện chọn câu, lời yêu cầu (không lộ đáp án), làm sạch câu trả lời của mô hình sinh, từng lý do loại của bước kiểm tự động, và lượt tạo biến thể (lưu dần, chạy tiếp, làm lại khi câu gốc đổi, không trộn hai lời yêu cầu). `test_generate` kiểm lớp gọi mô hình sinh bằng mô hình giả (chỉ lấy phần văn bản mới, nhận biết câu trả lời bị cắt cụt). `test_run` kiểm các hàm lưu trạng thái dùng chung. Nếu có test không đạt thì dừng lại.
''')

code(r'''
!python -m pytest tests/test_paraphrase.py tests/test_generate.py tests/test_run.py -q -p no:cacheprovider
''')

md(r'''
## 3. Câu đủ điều kiện và tập câu thử

Bảng đầu: trên cả bộ, bao nhiêu câu đủ điều kiện để diễn đạt lại, và bao nhiêu câu bị loại vì từng lý do, theo môn. Đây là phạm vi mà kết luận của D2b sẽ áp dụng; môn Tiếng Anh nằm ngoài phạm vi.

Tập câu thử của notebook này: các câu đủ điều kiện trong 100 câu đầu của thứ tự xáo seed 12.
''')

code(r'''
from src.eval.analysis import wilson_interval
from src.eval.mcq import LETTERS, load_jsonl
from src.eval.paraphrase import (ANSWER_PREFIX, REASONS, build_prompt, check_all, check_summary, eligibility,
                                 load_paraphrases, prompt_id, run_paraphrase)
from src.eval.run import file_sha256, fixed_order

NGUON = {"dich": "Qwen3.5-4B", "thu_ba": "Gemma 4 E2B"}     # mô hình sinh ứng viên: vai trò -> tên trong bảng
CHE_DO = "fp16"
MAX_NEW_TOKENS = 256      # đề bài dài nhất được nhận là 400 ký tự; 256 token đủ rộng để không cắt cụt biến thể hợp lệ
N_THU = 100               # 100 câu đầu của thứ tự xáo seed 12: tập kiểm định, đã dùng ở notebook 04
MAX_MINUTES = None        # đặt số phút nếu muốn dừng êm trước khi Colab ngắt; chạy lại ô 4 để làm tiếp
PROMPT_ID = prompt_id()   # dấu vân tay của lời yêu cầu; sửa lời yêu cầu thì tên lượt đổi theo

DATA_SHA256 = file_sha256(DATA_PATH)
tat_ca = sorted(load_jsonl(DATA_PATH), key=lambda q: q.id)
ly_do = {q.id: eligibility(q) for q in tat_ca}
du_dk = [q for q in tat_ca if not ly_do[q.id]]
cau_thu = [q for q in fixed_order(tat_ca, seed=SEED)[:N_THU] if not ly_do[q.id]]


def ten_luot(vai_tro):
    return f"thu__{vai_tro}__{CHE_DO}__{PROMPT_ID}"


def cach_tao(vai_tro):
    # Những thứ quyết định văn bản sinh ra; lượt chạy sau phải đúng như lượt đầu
    return {"model_id": MODELS[vai_tro], "mode": CHE_DO, "prompt": PROMPT_ID, "answer_prefix": ANSWER_PREFIX,
            "max_new_tokens": MAX_NEW_TOKENS, "enable_thinking": False, "decoding": "greedy"}


dong = []
for m in sorted({q.subject for q in tat_ca}):
    c = Counter(ly_do[q.id] or "đủ điều kiện" for q in tat_ca if q.subject == m)
    dong.append({"môn": m, "số câu": sum(c.values()), "đủ điều kiện": c["đủ điều kiện"],
                 "tỉ lệ đủ điều kiện": c["đủ điều kiện"] / sum(c.values()),
                 **{k: c[k] for k in ("môn ngoại ngữ", "nhiều đoạn", "có chỗ trống", "quá ngắn", "quá dài", "quá ít chữ")},
                 "câu thử đủ điều kiện": sum(q.subject == m for q in cau_thu)})
tong = {"môn": "(cả bộ)", **{k: sum(d[k] for d in dong) for k in dong[0] if k not in ("môn", "tỉ lệ đủ điều kiện")}}
tong["tỉ lệ đủ điều kiện"] = tong["đủ điều kiện"] / tong["số câu"]
du_dieu_kien = luu_bang(pd.DataFrame(dong + [tong]), "du_dieu_kien")
print(f"\n{len(tat_ca)} câu, SHA-256 dữ liệu {DATA_SHA256[:16]}…; đủ điều kiện {len(du_dk)}; câu thử đủ điều kiện {len(cau_thu)}")
print("Mã lời yêu cầu:", PROMPT_ID, "| tiền tố trả lời:", repr(ANSWER_PREFIX))
print("\n--- Lời yêu cầu cho câu thử đầu tiên ---")
print(build_prompt(cau_thu[0]))
''')

md(r'''
## 4. Tạo biến thể bằng từng mô hình sinh

Mỗi mô hình sinh được tải một lần, viết lại lần lượt các câu thử, rồi giải phóng. Mỗi biến thể được ghi xuống Drive ngay khi sinh xong; nếu phiên bị ngắt, chạy lại ô này để làm tiếp. Mô hình nào đã tạo đủ thì không được tải lại.

Trước khi chạy dài, ô in câu trả lời thô của câu thử đầu tiên để nhìn bằng mắt: mô hình có vào thẳng nội dung không, có dừng đúng chỗ không.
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
        _, TRANG_THAI[vai_tro] = run_paraphrase(ten, cau_thu, khong_goi, VAR_DIR, protocol=cach_tao(vai_tro), meta=meta)
        print(f"Đã tạo đủ {len(cau_thu)} biến thể: không tải mô hình.")
        continue
    con_lai = None if han_chot is None else han_chot - time.monotonic()
    if con_lai is not None and con_lai < 120:
        print("Đã hết thời gian cho phép của lần chạy này. Chạy lại ô này để làm tiếp.")
        continue

    model, processor = load_model(MODELS[vai_tro], CHE_DO)
    sinh = HFGenerator(model, processor, max_new_tokens=MAX_NEW_TOKENS, answer_prefix=ANSWER_PREFIX)
    thu = sinh.generate(build_prompt(cau_thu[0]))          # cũng là lượt làm nóng
    print("Câu trả lời thô của câu thử đầu tiên:", repr(thu["text"]))
    print(f"  {thu['n_prompt_tokens']} token đầu vào, {thu['n_new_tokens']} token sinh ra, chạm giới hạn: {thu['hit_limit']}")
    _, TRANG_THAI[vai_tro] = run_paraphrase(ten, cau_thu, sinh.generate, VAR_DIR, max_seconds=con_lai,
                                           protocol=cach_tao(vai_tro), meta=meta, log_every=25)
    print("Xong:", {k: TRANG_THAI[vai_tro][k] for k in ("n_records", "complete")})
    sinh = model = processor = None
    free_model()

BIEN_THE = {v: load_paraphrases(ten_luot(v), cau_thu, VAR_DIR) for v in NGUON}
DU = all(len(BIEN_THE[v]) == len(cau_thu) for v in NGUON)
print("\nSố biến thể đã có:", {NGUON[v]: len(BIEN_THE[v]) for v in NGUON}, "| đủ cả hai nguồn:", DU)
''')

md(r'''
## 5. Kiểm tự động

Mỗi biến thể được kiểm bằng `check_paraphrase`. Bảng đầu, mỗi mô hình sinh một dòng: tỉ lệ đạt kèm khoảng tin cậy Wilson 95%, số lần gặp từng lý do loại (một biến thể có thể dính nhiều lý do), trung vị độ giống bản gốc trong các biến thể đạt (càng thấp là câu chữ đổi càng nhiều), số biến thể đạt mà đổi dạng kết thúc (câu hỏi ↔ câu bỏ lửng; không phải lỗi, chỉ để người soát chú ý), và thời gian.

Cột cuối ước lượng số giờ để tạo biến thể cho mọi câu đủ điều kiện của cả bộ, từ tốc độ đo được ở đây.

Các bảng sau: tỉ lệ đạt theo môn, và mức hai mô hình sinh trùng nhau (cùng đạt, chỉ một bên đạt).

Cuối ô có vài ví dụ đạt và không đạt của từng mô hình sinh để nhìn bằng mắt.
''')

code(r'''
KIEM = {v: check_all(cau_thu, BIEN_THE[v]) for v in NGUON}
mon_cua = {q.id: q.subject for q in cau_thu}

dong = []
for v, ten_hien in NGUON.items():
    s = check_summary(KIEM[v])
    if not s["n"]:
        continue
    thap, cao = wilson_interval(s["n_ok"], s["n"])
    rs = list(BIEN_THE[v].values())
    giay = float(np.mean([r["seconds"] for r in rs]))
    dong.append({"mô hình sinh": ten_hien, "số biến thể": s["n"], "đạt kiểm tự động": s["n_ok"], "tỉ lệ đạt": s["ok_rate"],
                 "CI thấp": thap, "CI cao": cao, **{f"lỗi: {r}": s["reasons"].get(r, 0) for r in REASONS},
                 "trung vị độ giống (biến thể đạt)": s["median_similarity_ok"],
                 "đổi dạng kết thúc (biến thể đạt)": s["ending_changed_ok"],
                 "token sinh ra TB": float(np.mean([r["n_new_tokens"] for r in rs])),
                 "giây mỗi câu TB": giay, "ước lượng giờ cho cả bộ": giay * len(du_dk) / 3600})
kiem_tu_dong = luu_bang(pd.DataFrame(dong), "kiem_tu_dong", hien_bang=False)
hien(kiem_tu_dong.set_index("mô hình sinh").T.round(3).reset_index().rename(columns={"index": "đại lượng"}))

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
    print("\nTỉ lệ đạt theo môn:")
    hien(theo_mon.pivot(index="môn", columns="mô hình sinh", values="tỉ lệ đạt").round(3).reset_index())

v1, v2 = list(NGUON)
chung = [i for i in KIEM[v1] if i in KIEM[v2]]
trung = {"số câu có cả hai biến thể": len(chung),
         "cả hai đạt": sum(KIEM[v1][i]["ok"] and KIEM[v2][i]["ok"] for i in chung),
         f"chỉ {NGUON[v1]} đạt": sum(KIEM[v1][i]["ok"] and not KIEM[v2][i]["ok"] for i in chung),
         f"chỉ {NGUON[v2]} đạt": sum(KIEM[v2][i]["ok"] and not KIEM[v1][i]["ok"] for i in chung),
         "cả hai không đạt": sum(not KIEM[v1][i]["ok"] and not KIEM[v2][i]["ok"] for i in chung),
         "hai biến thể trùng hẳn nhau": sum(BIEN_THE[v1][i]["text"] == BIEN_THE[v2][i]["text"] for i in chung)}
print("\nHai mô hình sinh trên cùng câu:", trung)

goc = {q.id: q.question for q in cau_thu}
for v, ten_hien in NGUON.items():
    dat = [i for i, c in KIEM[v].items() if c["ok"]][:3]
    hong = [i for i, c in KIEM[v].items() if not c["ok"]][:3]
    print(f"\n--- {ten_hien}: ví dụ ĐẠT ---")
    for i in dat:
        print(f"  [{i}] độ giống {KIEM[v][i]['similarity']:.2f}\n     gốc: {goc[i]}\n     mới: {BIEN_THE[v][i]['text']}")
    print(f"--- {ten_hien}: ví dụ KHÔNG ĐẠT ---")
    for i in hong:
        print(f"  [{i}] {', '.join(KIEM[v][i]['reasons'])}\n     gốc: {goc[i]}\n     mới: {BIEN_THE[v][i]['text'][:400]!r}")
''')

md(r'''
## 6. Phiếu soát cho nhóm

Phiếu gồm mọi biến thể **đã qua kiểm tự động**, mỗi biến thể một dòng, thứ tự xáo ngẫu nhiên (seed 12). Tên mô hình sinh được thay bằng mã `X`/`Y`; bảng giải mã nằm ở `results/13_D2b_tao_bien_the_thu/khoa_ma_nguon.json`, **đừng mở trước khi cả ba người chấm xong**.

**Cách chấm.** Mỗi thành viên điền cột của mình (`hop_le_SV1`, `hop_le_SV2`, `hop_le_SV3`), không xem cột của người khác:

- `1` nếu đề bài mới **hợp lệ**: nghĩa và mọi dữ kiện giữ nguyên, vẫn đọc khớp với cả bốn phương án, đáp án đúng không đổi, không gợi ý đáp án, tiếng Việt đọc được;
- `0` nếu vi phạm bất kỳ điều nào ở trên; ghi ngắn gọn lý do vào `ghi_chu_SV…`.

Chỉ chấm tính hợp lệ, không chấm văn hay hay dở. Đáp án đúng có trong phiếu để kiểm "đáp án không đổi".

**Phiếu đã tồn tại thì không bị ghi đè** (để không mất phần đã chấm). Muốn tạo lại phiếu thì đổi tên hoặc xóa tệp cũ rồi chạy lại ô này.
''')

code(r'''
cau = {q.id: q for q in cau_thu}
rng = np.random.default_rng(SEED)
ma = dict(zip(rng.permutation(list(NGUON)).tolist(), ["X", "Y"]))        # vai trò -> mã che
dong = [{"id": i, "ma_nguon": ma[v], "mon": cau[i].subject, "de_bai_goc": cau[i].question, "de_bai_moi": BIEN_THE[v][i]["text"],
         **{L: o for L, o in zip(LETTERS, cau[i].options)}, "dap_an": LETTERS[cau[i].answer]}
        for v in NGUON for i, c in KIEM[v].items() if c["ok"]]
phieu = pd.DataFrame(dong)
if len(phieu):
    phieu = phieu.iloc[rng.permutation(len(phieu))].reset_index(drop=True)
phieu.insert(0, "stt", np.arange(1, len(phieu) + 1))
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
    ghi_json(KHOA_PATH, {"ma_nguon": {m: {"vai_tro": v, "mo_hinh": NGUON[v], "luot": ten_luot(v)} for v, m in ma.items()},
                         "n_dong": len(phieu), "seed": SEED})
    print("Đã xuất phiếu soát:", SHEET_PATH, f"({len(phieu)} dòng)")
print("Số dòng theo mã nguồn:", dict(Counter(phieu["ma_nguon"])) if len(phieu) else {})
print("Số dòng theo môn:", dict(sorted(Counter(phieu["mon"]).items())) if len(phieu) else {})
''')

md(r'''
## 7. Lưu số liệu tổng hợp

Tệp `d2b_thu.json` chỉ ghi số liệu gộp và, cho từng câu thử, id cùng kết quả kiểm tự động (không ghi nội dung đề).
''')

code(r'''
def thanh_ban_ghi(df):
    # DataFrame -> danh sách dict chỉ gồm kiểu JSON chuẩn (NaN thành null)
    return json.loads(df.to_json(orient="records", force_ascii=False))


ghi_json(OUT_DIR / "d2b_thu.json", {
    "thong_tin": {"nguon": NGUON, "luot": {v: ten_luot(v) for v in NGUON}, "cach_tao": {v: cach_tao(v) for v in NGUON},
                  "data_sha256": DATA_SHA256, "n_cau": len(tat_ca), "n_du_dieu_kien": len(du_dk), "n_thu": N_THU,
                  "n_cau_thu_du_dieu_kien": len(cau_thu), "seed": SEED, "du": DU, **ENV},
    "bang": {ten: thanh_ban_ghi(df) for ten, df in BANG.items()},
    "trung_nhau": trung,
    "kiem_tung_cau": {v: {i: {"ok": c["ok"], "reasons": c["reasons"], "similarity": c["similarity"],
                               "copied_run": c["copied_run"], "length_ratio": c["length_ratio"], "ending_changed": c["ending_changed"]}
                          for i, c in KIEM[v].items()} for v in NGUON},
    "thoi_gian": {v: [{k: s.get(k) for k in ("started_at", "n_new_records", "seconds", "seconds_per_record")}
                      for s in TRANG_THAI[v]["sessions"]] for v in TRANG_THAI},
})
print("Đã lưu vào", OUT_DIR)
for p in sorted(OUT_DIR.iterdir()):
    print(f"  {p.name:36s} {p.stat().st_size:>9,d} byte")
''')

md(r'''
## 8. Việc tiếp theo và quy tắc chọn mô hình sinh

**Việc của nhóm:** mở `data/annotation/d2b_soat_bien_the_thu.csv` (Google Sheets đọc được), ba người chấm độc lập như hướng dẫn ở Mục 6, lưu lại đúng tên tệp và định dạng CSV.

**Quy tắc chọn, chốt trước khi xem phiếu đã chấm:**

- Với mỗi mô hình sinh, **tỉ lệ dùng được** = (số biến thể đạt kiểm tự động **và** được ít nhất 2 trong 3 người chấm hợp lệ) / (số câu thử đủ điều kiện).
- Chọn mô hình sinh có tỉ lệ dùng được cao hơn. Nếu hai tỉ lệ chênh nhau dưới 5 điểm phần trăm, chọn mô hình có trung vị độ giống bản gốc thấp hơn (câu chữ đổi nhiều hơn).
- Điều kiện để chạy cả bộ: trong các biến thể **đã qua kiểm tự động** của mô hình được chọn, tỉ lệ được chấm hợp lệ phải từ 90% trở lên. Nếu không đạt, sửa lời yêu cầu hoặc siết bước kiểm tự động (vẫn trên các câu thử này), rồi tạo và soát lại. Lời yêu cầu đổi thì mã lời yêu cầu đổi, tệp biến thể cũ không bị ghi đè.

**Bước 2** (sau khi chọn): tạo biến thể cho mọi câu đủ điều kiện ngoài tập thử bằng mô hình được chọn, rồi chấm biến thể bằng cả ba mô hình với đúng cách chấm của lượt chấm chính (4 phép dịch vòng, tiền tố `Đáp án: **`). **Bước 3**: so ghép cặp gốc với biến thể trên CPU.

**Giới hạn cần nhớ.**
- Tỉ lệ biến thể hỏng ước lượng trên vài chục câu thử có khoảng tin cậy rộng; ở bước 3 nó phải được báo cùng kết quả, vì biến thể hỏng cũng làm độ chính xác tụt giống như ghi nhớ.
- Kiểm tự động chỉ bắt lỗi hình thức. Nó có thể loại nhầm biến thể tốt (ví dụ viết "hai" thay cho "2"); đó là cố ý, thà loại nhầm còn hơn giữ nhầm.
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
