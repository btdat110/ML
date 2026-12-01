# Sinh notebook 14 (D2b, bước 1: đọc phiếu soát mù đã chấm, áp quy tắc chọn mô hình sinh). Không cần GPU.
# Cách dùng: python3 tao_nb14.py <đường dẫn .ipynb>
import json
import sys

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r'''
# Đề tài 12 – Notebook 14 (D2b, bước 1): đọc phiếu soát mù đã chấm và áp quy tắc chọn mô hình sinh

**Bối cảnh.** Notebook 13 v2 cho hai mô hình sinh ứng viên (Qwen3.5-4B, Gemma 4 E2B) viết lại 75 câu thử bằng lời yêu cầu v2, kiểm tự động, rồi xuất một phiếu soát **che nguồn** (không ghi biến thể do mô hình nào viết). Ba thành viên đã chấm phiếu. Notebook này mở bảng giải mã và áp quy tắc chọn đã chốt từ trước.

**Đầu vào** (không sinh thêm gì, không cần GPU, chạy dưới một phút):

- `data/annotation/d2b_soat_bien_the_thu_v2_da_cham.csv`: phiếu đã chấm, lưu dưới **tên mới**. Phiếu trống `d2b_soat_bien_the_thu_v2.csv` giữ nguyên để đối chiếu;
- `results/13_D2b_tao_bien_the_thu_v2/khoa_ma_nguon.json`: bảng giải mã (số thứ tự dòng → mô hình sinh);
- `data/processed/bien_the/thu__<vai trò>__fp16__f04ae7b93d31.jsonl`: biến thể thử của hai mô hình sinh.

**Notebook làm gì.**

1. **Soát phiếu:** phần nội dung của phiếu đã chấm phải trùng từng ô với phiếu trống; mỗi dòng phải khớp với biến thể của đúng mô hình sinh ghi trong bảng giải mã; không còn ô chấm nào trống.
2. **Mức đồng thuận** giữa ba người chấm (tỉ lệ nhất trí, kappa của Fleiss), và một phép soát tính độc lập: hai người chấm riêng thì hầu như không thể viết ghi chú trùng từng chữ.
3. **Tỉ lệ hợp lệ** và **tỉ lệ dùng được** của từng mô hình sinh, kèm khoảng tin cậy Wilson 95%.
4. **Áp quy tắc chọn.**
5. **Mô tả các biến thể bị chấm không hợp lệ** (theo dạng câu, theo môn) để biết cần sửa gì nếu chưa mô hình nào đạt.

**Quy tắc chọn** (chốt ở Mục 8 của notebook 13, trước khi có phiếu đã chấm):

- Tỉ lệ dùng được = (số biến thể đạt kiểm tự động **và** được ít nhất 2 trong 3 người chấm hợp lệ) / (số câu thử đủ điều kiện).
- Chọn mô hình sinh có tỉ lệ dùng được cao hơn; chênh nhau dưới 5 điểm phần trăm thì chọn mô hình có trung vị độ giống bản gốc thấp hơn.
- Mô hình được chọn phải có tỉ lệ hợp lệ từ 90% trở lên trong các biến thể đã qua kiểm tự động. Không đạt thì sửa tiếp lời yêu cầu hoặc siết bước kiểm (vẫn trên các câu thử này).

**Phép kiểm tự động đã đổi hai lần sau khi phiếu được xuất.** Notebook tính cả ba mức để không lần đổi nào bị giấu:

| Tên trong bảng | Phép kiểm | Thời điểm |
|---|---|---|
| lúc xuất phiếu | như notebook 13 v2: mọi dòng của phiếu đều đạt | trước khi chấm |
| trước khi siết đuôi câu | thêm "đổi dạng câu" cho câu bỏ lửng bị viết thành câu hỏi thiếu dấu "?" | **trước** khi nhóm chấm phiếu (28/11) |
| hiện hành | thêm "đổi đuôi câu": câu gốc bỏ lửng thì biến thể phải kết thúc bằng cùng một từ | **sau** khi có phiếu đã chấm (28/11) |

Dòng phiếu không còn đạt kiểm bị bỏ khỏi cả tử số lẫn mẫu số của tỉ lệ hợp lệ.

**Về lần siết thứ hai.** Với phép kiểm "trước khi siết đuôi câu", không mô hình sinh nào đạt 90%. Quy tắc đã chốt cho hai lối: sửa lời yêu cầu hoặc siết bước kiểm; nhóm chọn siết bước kiểm (28/11). Phép kiểm mới có lý do không phụ thuộc phiếu chấm: mô hình sinh không được xem phương án, nên ở câu bỏ lửng, chỗ nối giữa đề bài và phương án phải được giữ nguyên (lời yêu cầu v2 cũng đã đòi "dừng ở đúng chỗ phương án sẽ điền vào"). Nó chỉ so từ cuối cùng, đúng từng chữ, không có danh sách từ đồng nghĩa nào được chỉnh theo phiếu. Dù vậy nó **ra đời sau khi xem phiếu**, nên tỉ lệ hợp lệ tính lại ở đây là số **lạc quan**: nó đủ để chọn mô hình sinh theo quy tắc, nhưng không phải là tỉ lệ hỏng để báo cáo. Tỉ lệ hỏng phải được đo trên một mẫu mới của bộ biến thể chính (bước 3).

**Về quy tắc chọn.** Một bản bổ sung (loại trước mọi mô hình dưới ngưỡng 90%, rồi mới so tỉ lệ dùng được) đã được đề xuất nhưng chưa được nhóm xác nhận. Quyết định chính thức theo **quy tắc gốc**; kết quả theo bản bổ sung được in kèm để đối chiếu.

**Notebook không chấm biến thể**: mô hình sinh được chọn theo chất lượng biến thể, không theo việc biến thể làm độ chính xác tăng hay giảm.

**Đầu ra:** `results/14_D2b_chon_mo_hinh_sinh/` (`d2b_chon.json` và các bảng `.csv`). Tệp kết quả chỉ ghi số liệu gộp, số thứ tự dòng, id và phiếu 0/1; không ghi nội dung đề, không ghi lời ghi chú.
''')

md(r'''
## 1. Cài đặt và nạp mã nguồn từ Google Drive
''')

code(r'''
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 12

try:
    from google.colab import drive
    drive.mount("/content/drive")
    BASE_DIR = Path("/content/drive/MyDrive/de-tai-12")
except ImportError:
    BASE_DIR = Path("/kaggle/working/de-tai-12") if Path("/kaggle").exists() else Path(".").resolve()

DATA_PATH = BASE_DIR / "data" / "processed" / "eval_main.jsonl"
VAR_DIR = BASE_DIR / "data" / "processed" / "bien_the"                                    # biến thể thử, chỉ đọc
SHEET_BLANK = BASE_DIR / "data" / "annotation" / "d2b_soat_bien_the_thu_v2.csv"           # phiếu trống, chỉ đọc
SHEET_FILLED = BASE_DIR / "data" / "annotation" / "d2b_soat_bien_the_thu_v2_da_cham.csv"  # phiếu đã chấm, chỉ đọc
KEY_PATH = BASE_DIR / "results" / "13_D2b_tao_bien_the_thu_v2" / "khoa_ma_nguon.json"     # bảng giải mã, chỉ đọc

for rel in ["src/eval/mcq.py", "src/eval/run.py", "src/eval/analysis.py", "src/eval/paraphrase.py",
            "tests/test_paraphrase.py"]:
    assert (BASE_DIR / rel).exists(), f"Thiếu tệp {rel} trong {BASE_DIR}: hãy tải bản mới nhất của src/ và tests/ lên Drive"
for p in (DATA_PATH, SHEET_BLANK, KEY_PATH):
    assert p.exists(), f"Thiếu {p}"
assert SHEET_FILLED.exists(), f"Thiếu {SHEET_FILLED}: lưu phiếu đã chấm vào đúng tên này (định dạng CSV)"

os.chdir(BASE_DIR)                       # để lệnh pytest và import `src...` hoạt động
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import src.eval.paraphrase as _p         # bản trên Drive phải có phần đọc phiếu soát và phép kiểm đuôi câu
assert hasattr(_p, "select_generator") and hasattr(_p, "form_changed") and hasattr(_p, "tail_changed"), \
    "src/eval/paraphrase.py trên Drive là bản cũ: tải bản mới lên, khởi động lại phiên (Runtime > Restart session) rồi chạy lại"

OUT_DIR = BASE_DIR / "results" / "14_D2b_chon_mo_hinh_sinh"
OUT_DIR.mkdir(parents=True, exist_ok=True)
pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 250)
pd.set_option("display.max_colwidth", 200)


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


BANG = {}          # tên bảng -> DataFrame, để cuối notebook gom vào d2b_chon.json


def luu_bang(df, ten, hien_bang=True, lam_tron=4):
    # Lưu một bảng kết quả ra CSV (đủ chữ số) và hiện bản đã làm tròn
    df.to_csv(OUT_DIR / f"{ten}.csv", index=False, encoding="utf-8")
    BANG[ten] = df
    if hien_bang:
        hien(df.round(lam_tron))
    return df


ENV = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}
print("Thư mục làm việc:", BASE_DIR)
print("Phiếu đã chấm   :", SHEET_FILLED)
print("Kết quả lưu tại :", OUT_DIR)
for k, v in ENV.items():
    print(f"  {k:12s} {v}")
''')

md(r'''
## 2. Chạy bộ test đơn vị

`test_paraphrase` kiểm cả phần mới của bước này: phép kiểm đuôi câu bỏ lửng (giữ từ cuối thì đạt, đổi từ cuối thì loại, câu hỏi không bị áp, mọi ví dụ mẫu của lời yêu cầu v2 đều giữ đuôi câu); đọc phiếu (phiếu còn ô trống thì báo lỗi), kappa của Fleiss (so với một ví dụ tính tay và với định nghĩa "tỉ lệ cặp người chấm trùng nhau"), phép soát ghi chú trùng nguyên văn, cách đếm biến thể hợp lệ, và quy tắc chọn ở các tình huống biên (đúng 90%, chênh đúng 5 điểm, không mô hình nào đạt, quy tắc gốc khác bản bổ sung ở đâu). Nếu có test không đạt thì dừng lại.
''')

code(r'''
!python -m pytest tests/test_paraphrase.py -q -p no:cacheprovider
''')

md(r'''
## 3. Câu thử, biến thể và phép kiểm tự động hiện hành

Tập câu thử giống hệt notebook 13: các câu đủ điều kiện trong 100 câu đầu của thứ tự xáo seed 12. Đề bài mới của mỗi biến thể được rút lại từ câu trả lời thô đã lưu, rồi kiểm hai lần: bằng phép kiểm **hiện hành** của `src/eval/paraphrase.py`, và bằng chính phép kiểm đó khi tắt "đổi đuôi câu" (`keep_tail=False`), tức phép kiểm tại thời điểm nhóm chấm phiếu.
''')

code(r'''
from src.eval.analysis import wilson_interval
from src.eval.mcq import load_jsonl
from src.eval.paraphrase import (MIN_VALID_RATE, MIN_VALID_VOTES, REVIEWERS, TIE_MARGIN, check_all, check_summary,
                                 eligibility, load_paraphrases, prompt_id, review_generator, review_votes,
                                 reviewer_agreement, select_generator, shared_notes)
from src.eval.run import file_sha256, fixed_order

NGUON = {"dich": "Qwen3.5-4B", "thu_ba": "Gemma 4 E2B"}     # mô hình sinh ứng viên: vai trò -> tên trong bảng
CHE_DO = "fp16"
PHIEN_BAN = "v2"          # phiên bản lời yêu cầu của lượt được soát
N_THU = 100               # 100 câu đầu của thứ tự xáo seed 12: tập kiểm định
PROMPT_ID = prompt_id(PHIEN_BAN)

DATA_SHA256 = file_sha256(DATA_PATH)
tat_ca = sorted(load_jsonl(DATA_PATH), key=lambda q: q.id)
cau_thu = [q for q in fixed_order(tat_ca, seed=SEED)[:N_THU] if not eligibility(q)]
cau = {q.id: q for q in cau_thu}
N_CAU_THU = len(cau_thu)


def ten_luot(vai_tro):
    return f"thu__{vai_tro}__{CHE_DO}__{PROMPT_ID}"


BIEN_THE = {v: load_paraphrases(ten_luot(v), cau_thu, VAR_DIR) for v in NGUON}
for v in NGUON:
    assert len(BIEN_THE[v]) == N_CAU_THU, f"{ten_luot(v)}: có {len(BIEN_THE[v])}/{N_CAU_THU} biến thể; thiếu tệp hoặc dữ liệu đã đổi"
KIEM = {v: check_all(cau_thu, BIEN_THE[v]) for v in NGUON}                          # hiện hành
KIEM_TRUOC = {v: check_all(cau_thu, BIEN_THE[v], keep_tail=False) for v in NGUON}   # trước khi siết đuôi câu

print(f"{len(tat_ca)} câu, SHA-256 dữ liệu {DATA_SHA256[:16]}…; câu thử đủ điều kiện: {N_CAU_THU}; mã lời yêu cầu: {PROMPT_ID}")
for v, ten in NGUON.items():
    s, t = check_summary(KIEM[v]), check_summary(KIEM_TRUOC[v])
    print(f"  {ten:12s} đạt kiểm tự động: trước khi siết đuôi câu {t['n_ok']}/{t['n']}, hiện hành {s['n_ok']}/{s['n']}; lý do loại (hiện hành): {s['reasons']}")
print("Câu thử là câu bỏ lửng (không kết thúc bằng dấu hỏi):", sum(not q.question.strip().endswith("?") for q in cau_thu), "/", N_CAU_THU)
''')

md(r'''
## 4. Đọc phiếu đã chấm và soát phiếu

Ba phép soát, sai phép nào thì dừng:

1. Mười cột nội dung của phiếu đã chấm trùng từng ô với phiếu trống (không ai sửa đề trong lúc chấm, không mất dòng, không đổi thứ tự).
2. Với mỗi dòng, đề bài mới trùng với biến thể mà mô hình sinh ghi trong bảng giải mã đã viết cho câu đó. Phép này bắt được cả trường hợp dùng nhầm bảng giải mã của lượt khác.
3. Mọi ô `hop_le_SV*` là 0 hoặc 1.
''')

code(r'''
CO_DINH = ["stt", "id", "mon", "de_bai_goc", "de_bai_moi", "A", "B", "C", "D", "dap_an"]


def doc_phieu(duong_dan):
    # dtype=str và keep_default_na=False: giữ nguyên từng ô như trong tệp (không đổi "1" thành 1.0, không đổi ô trống thành NaN)
    return pd.read_csv(duong_dan, dtype=str, keep_default_na=False, encoding="utf-8-sig")


trong, phieu = doc_phieu(SHEET_BLANK), doc_phieu(SHEET_FILLED)
SHEET_SHA256 = file_sha256(SHEET_FILLED)
khoa_tep = json.loads(KEY_PATH.read_text(encoding="utf-8"))
khoa = khoa_tep["nguon_theo_stt"]

# 1. Nội dung phiếu không bị đổi
thieu_cot = [c for c in CO_DINH + [f"{k}_{sv}" for sv in REVIEWERS for k in ("hop_le", "ghi_chu")] if c not in phieu.columns]
assert not thieu_cot, f"Phiếu đã chấm thiếu cột: {thieu_cot}"
assert len(phieu) == len(trong), f"Phiếu đã chấm có {len(phieu)} dòng, phiếu trống có {len(trong)} dòng"
lech = [(trong["stt"][n], c) for n in range(len(trong)) for c in CO_DINH if trong[c][n] != phieu[c][n]]
assert not lech, f"{len(lech)} ô nội dung của phiếu đã chấm khác phiếu trống, ví dụ (stt, cột): {lech[:5]}"

# 2. Dòng phiếu khớp bảng giải mã và tệp biến thể
assert set(khoa) == set(phieu["stt"]), "Bảng giải mã không phủ đúng các dòng của phiếu"
assert khoa_tep["luot"] == {v: ten_luot(v) for v in NGUON}, f"Bảng giải mã thuộc lượt khác: {khoa_tep['luot']}"
phieu["nguon"] = [khoa[s] for s in phieu["stt"]]
sai_nguon = [s for s, v, i, t in zip(phieu["stt"], phieu["nguon"], phieu["id"], phieu["de_bai_moi"])
             if i not in BIEN_THE[v] or BIEN_THE[v][i]["text"] != t]
assert not sai_nguon, f"{len(sai_nguon)} dòng phiếu không khớp biến thể của mô hình sinh ghi trong bảng giải mã (stt): {sai_nguon[:10]}"
assert not phieu.duplicated(["nguon", "id"]).any(), "Một biến thể xuất hiện hai lần trong phiếu"

# 3. Phiếu chấm đủ
PHIEU_BAU = review_votes(phieu.to_dict("records"))          # báo lỗi nếu còn ô trống hoặc khác 0/1
phieu["so_phieu_hop_le"] = [sum(v) for v in PHIEU_BAU]
phieu["hop_le"] = phieu["so_phieu_hop_le"] >= MIN_VALID_VOTES
phieu["dat_kiem"] = [KIEM[v][i]["ok"] for v, i in zip(phieu["nguon"], phieu["id"])]
phieu["dat_kiem_truoc"] = [KIEM_TRUOC[v][i]["ok"] for v, i in zip(phieu["nguon"], phieu["id"])]
phieu["dang_cau"] = ["câu hỏi" if cau[i].question.strip().endswith("?") else "câu bỏ lửng" for i in phieu["id"]]

print(f"Phiếu đã chấm: {len(phieu)} dòng, {phieu['id'].nunique()} câu gốc; SHA-256 {SHEET_SHA256[:16]}…")
print("  nội dung trùng phiếu trống; mọi dòng khớp bảng giải mã và tệp biến thể; không còn ô chấm trống")
print("  số dòng theo mô hình sinh:", {NGUON[v]: int((phieu["nguon"] == v).sum()) for v in NGUON})
print("  số dòng không đạt phép kiểm trước khi siết đuôi câu:", {NGUON[v]: int(((phieu["nguon"] == v) & ~phieu["dat_kiem_truoc"]).sum()) for v in NGUON})
print("  số dòng không đạt phép kiểm hiện hành              :", {NGUON[v]: int(((phieu["nguon"] == v) & ~phieu["dat_kiem"]).sum()) for v in NGUON})
print(f"  dòng có ít nhất {MIN_VALID_VOTES} phiếu hợp lệ: {int(phieu['hop_le'].sum())}/{len(phieu)}")
''')

md(r'''
## 5. Mức đồng thuận giữa ba người chấm

Với mỗi dòng, ba người cho 0 hoặc 1. **Kappa của Fleiss** so tỉ lệ cặp người chấm trùng nhau thực tế ($\bar P$) với mức trùng kỳ vọng nếu ai cũng chấm bừa theo cùng tần suất chung ($P_e$):

$$\kappa = \frac{\bar P - P_e}{1 - P_e}, \qquad \bar P = \frac1n \sum_i \frac{\sum_c n_{ic}^2 - k}{k(k-1)}, \qquad P_e = \sum_c p_c^2 .$$

Cần $\kappa$ chứ không chỉ $\bar P$ vì phần lớn biến thể hợp lệ: chấm bừa "1" cho mọi dòng cũng đã trùng nhau rất nhiều.

**Phép soát tính độc lập.** Ghi chú là chữ tự do. Hai người chấm riêng hầu như không thể viết trùng từng chữ. Nếu ghi chú của một cặp trùng nguyên văn ở nhiều dòng thì hai cột đó không được điền độc lập; khi ấy $\kappa$ bị thổi phồng và "ít nhất 2 trong 3 người" thực chất không còn là ba ý kiến riêng. Notebook chỉ đếm và cảnh báo, không tự sửa phiếu.
''')

code(r'''
def dong_thuan(mat_na, ten):
    a = reviewer_agreement([v for v, giu in zip(PHIEU_BAU, mat_na) if giu])
    return {"phạm vi": ten, "số dòng": a["n"], "cả ba nhất trí": a["unanimous"], "P̄": a["fleiss"]["observed"],
            "P_e": a["fleiss"]["expected"], "kappa Fleiss": a["fleiss"]["kappa"], **{f"trùng {c}": t for c, t in a["pairs"].items()}}


print("Mức đồng thuận:")
bang_dt = luu_bang(pd.DataFrame([dong_thuan([True] * len(phieu), "mọi dòng phiếu"),
                                 dong_thuan(list(phieu["dat_kiem_truoc"]), "dòng đạt phép kiểm trước khi siết đuôi câu"),
                                 dong_thuan(list(phieu["dat_kiem"]), "dòng đạt phép kiểm hiện hành")]
                                + [dong_thuan(list(phieu["nguon"] == v), NGUON[v]) for v in NGUON]), "dong_thuan")

print("\nSố dòng theo kiểu chấm (SV1, SV2, SV3):")
kieu = Counter("".join(map(str, v)) for v in PHIEU_BAU)
luu_bang(pd.DataFrame([{"kiểu chấm": k, "số dòng": n} for k, n in sorted(kieu.items(), key=lambda x: -x[1])]), "kieu_cham")

print("\nTỉ lệ chấm hợp lệ của từng người:")
luu_bang(pd.DataFrame([{"người chấm": sv, "mọi dòng": float(np.mean([v[j] for v in PHIEU_BAU])),
                        **{NGUON[n]: float(np.mean([v[j] for v, m in zip(PHIEU_BAU, phieu["nguon"]) if m == n])) for n in NGUON}}
                       for j, sv in enumerate(REVIEWERS)]), "nguoi_cham")

print("\nGhi chú trùng nguyên văn giữa từng cặp người chấm:")
GHI_CHU = shared_notes(phieu.to_dict("records"))
luu_bang(pd.DataFrame([{"cặp": c, "dòng cả hai có ghi chú": g["both"], "trùng nguyên văn": g["identical"]}
                       for c, g in GHI_CHU.items()]), "ghi_chu_trung")
NGHI_KHONG_DOC_LAP = [c for c, g in GHI_CHU.items() if g["identical"] >= 3 and g["identical"] >= 0.5 * g["both"]]
if NGHI_KHONG_DOC_LAP:
    print(f"\nCẢNH BÁO: ghi chú của cặp {', '.join(NGHI_KHONG_DOC_LAP)} trùng nguyên văn ở phần lớn các dòng cả hai cùng ghi.")
    print("Hai cột này nhiều khả năng không được điền độc lập. Khi báo cáo, hoặc chấm lại một cột cho độc lập,")
    print("hoặc nói rõ thực chất chỉ có hai lượt chấm độc lập. Kappa ở bảng trên khi đó cao hơn thực tế.")
else:
    print("\nKhông thấy dấu hiệu hai cột chép nhau qua ghi chú.")
''')

md(r'''
## 6. Tỉ lệ hợp lệ và tỉ lệ dùng được của từng mô hình sinh

- **Tỉ lệ hợp lệ** = số biến thể hợp lệ / số biến thể đã qua kiểm tự động. Đây là thứ phải đạt 90%.
- **Tỉ lệ dùng được** = số biến thể hợp lệ / số câu thử đủ điều kiện. Đây là thứ dùng để so hai mô hình sinh.

Khoảng tin cậy Wilson 95% đi kèm tỉ lệ hợp lệ để thấy vài chục biến thể cho phép nói chắc đến đâu. Quy tắc chọn dùng **ước lượng điểm** (như đã chốt), không dùng cận của khoảng.

Bảng thứ hai cho biết phép kiểm "đổi đuôi câu" đã loại những dòng nào: bao nhiêu dòng bị người chấm cho là hỏng (loại đúng) và bao nhiêu dòng được chấm hợp lệ (loại nhầm, cái giá của một phép kiểm chặt tay).

Bảng thứ ba là phép thử độ vững: thay "ít nhất 2 trong 3" bằng phiếu của riêng từng người, hoặc đòi cả ba nhất trí. Nếu mọi cách đều cho cùng một phía của ngưỡng 90% thì kết luận không phụ thuộc vào việc ba cột có độc lập hay không.
''')

code(r'''
# Phép kiểm lúc xuất phiếu: phiếu gồm đúng các biến thể đạt kiểm khi đó, nên "đạt" = "có trong phiếu"
TRONG_PHIEU = {v: set(phieu.loc[phieu["nguon"] == v, "id"]) for v in NGUON}
KIEM_LUC_XUAT = {v: {i: {**c, "ok": i in TRONG_PHIEU[v]} for i, c in KIEM[v].items()} for v in NGUON}
PHEP_KIEM = {"hiện hành": KIEM, "trước khi siết đuôi câu": KIEM_TRUOC, "lúc xuất phiếu": KIEM_LUC_XUAT}


def tong_hop(kiem, cot=None, can=MIN_VALID_VOTES):
    # cot = None: dùng cả ba phiếu, cần `can` phiếu hợp lệ; cot = j: chỉ dùng phiếu của người chấm thứ j
    out = {}
    for v in NGUON:
        bau = {i: (b if cot is None else (b[cot],)) for i, b, n in zip(phieu["id"], PHIEU_BAU, phieu["nguon"]) if n == v}
        out[v] = review_generator(kiem[v], bau, N_CAU_THU, min_votes=can if cot is None else 1)
    return out


TK = {ten: tong_hop(kiem) for ten, kiem in PHEP_KIEM.items()}
dong = []
for ten, tk in TK.items():
    for v, r in tk.items():
        thap, cao = wilson_interval(r["n_valid"], r["n_auto"]) if r["n_auto"] else (None, None)
        dong.append({"phép kiểm": ten, "mô hình sinh": NGUON[v], "câu thử": r["n_pilot"], "dòng phiếu": r["n_sheet"],
                     "đạt kiểm tự động": r["n_auto"], "hợp lệ": r["n_valid"], "tỉ lệ hợp lệ": r["valid_rate"],
                     "Wilson 95% dưới": thap, "Wilson 95% trên": cao, "tỉ lệ dùng được": r["usable_rate"],
                     "trung vị độ giống": r["median_similarity"]})
print(f"Tỉ lệ hợp lệ (cần ≥ {MIN_VALID_RATE:.0%}) và tỉ lệ dùng được, theo quy tắc ít nhất {MIN_VALID_VOTES} trong {len(REVIEWERS)} phiếu:")
bang_tk = luu_bang(pd.DataFrame(dong), "ti_le_hop_le")

bi_loai = phieu[phieu["dat_kiem_truoc"] & ~phieu["dat_kiem"]]
DUOI_CAU = {v: {"loai": sorted(int(s) for s in bi_loai.loc[bi_loai["nguon"] == v, "stt"]),
                "loai_hop_le": int(bi_loai.loc[bi_loai["nguon"] == v, "hop_le"].sum()),
                "loai_khong_hop_le": int((~bi_loai.loc[bi_loai["nguon"] == v, "hop_le"]).sum())} for v in NGUON}
print('\nDòng phiếu bị phép kiểm "đổi đuôi câu" loại (so với phép kiểm trước khi siết):')
bang_duoi = luu_bang(pd.DataFrame([{"mô hình sinh": NGUON[v], "bị loại": len(d["loai"]), "trong đó bị chấm không hợp lệ": d["loai_khong_hop_le"],
                                    "trong đó được chấm hợp lệ": d["loai_hop_le"], "stt": ", ".join(map(str, d["loai"]))}
                                   for v, d in DUOI_CAU.items()]), "duoi_cau")

CACH_DEM = {f"ít nhất {MIN_VALID_VOTES} trong {len(REVIEWERS)} (quy tắc)": {},
            **{f"chỉ phiếu của {sv}": {"cot": j} for j, sv in enumerate(REVIEWERS)},
            "cả ba nhất trí": {"can": len(REVIEWERS)}}
dong = []
for ten, kiem in PHEP_KIEM.items():
    for cach, tham_so in CACH_DEM.items():
        tk = tong_hop(kiem, **tham_so)
        dong.append({"phép kiểm": ten, "cách đếm": cach,
                     **{f"{NGUON[v]}: hợp lệ": f"{tk[v]['n_valid']}/{tk[v]['n_auto']}" for v in NGUON},
                     **{f"{NGUON[v]}: tỉ lệ": tk[v]["valid_rate"] for v in NGUON},
                     "có mô hình đạt ngưỡng": any(select_generator(tk)["passes"].values())})
print("\nĐộ vững của tỉ lệ hợp lệ theo cách đếm phiếu:")
bang_vung = luu_bang(pd.DataFrame(dong), "do_vung")
''')

md(r'''
## 7. Áp quy tắc chọn

Quyết định chính thức: **quy tắc gốc**, **phép kiểm hiện hành**. Các dòng còn lại để đối chiếu: chúng cho thấy quyết định sẽ ra sao nếu không siết phép kiểm, hoặc nếu dùng bản bổ sung của quy tắc.
''')

code(r'''
QUYET_DINH = {}
dong = []
for ten, tk in TK.items():
    for bo_sung in (False, True):
        q = select_generator(tk, threshold_first=bo_sung)
        QUYET_DINH[(ten, bo_sung)] = q
        dong.append({"phép kiểm": ten, "quy tắc": "bổ sung (loại trước)" if bo_sung else "gốc",
                     "ngang nhau ở bước so": ", ".join(NGUON[v] for v in q["tied"]) or "–",
                     "ứng viên": NGUON[q["candidate"]] if q["candidate"] else "–",
                     **{f"{NGUON[v]} đạt ngưỡng": q["passes"][v] for v in NGUON},
                     "được chọn": NGUON[q["chosen"]] if q["chosen"] else "KHÔNG CHỌN"})
bang_qd = luu_bang(pd.DataFrame(dong), "quyet_dinh")

CHINH = QUYET_DINH[("hiện hành", False)]
print()
if CHINH["chosen"]:
    r = TK["hiện hành"][CHINH["chosen"]]
    print(f"KẾT LUẬN: chọn {NGUON[CHINH['chosen']]} (hợp lệ {r['n_valid']}/{r['n_auto']} = {r['valid_rate']:.1%}, dùng được {r['usable_rate']:.1%}).")
else:
    r = TK["hiện hành"][CHINH["candidate"]]
    print(f"KẾT LUẬN: CHƯA chọn được mô hình sinh. Ứng viên {NGUON[CHINH['candidate']]} chỉ có {r['n_valid']}/{r['n_auto']} = "
          f"{r['valid_rate']:.1%} biến thể hợp lệ, dưới ngưỡng {MIN_VALID_RATE:.0%}.")
    print("Theo quy tắc đã chốt: sửa tiếp lời yêu cầu hoặc siết bước kiểm, vẫn trên các câu thử này.")
print("\nĐối chiếu (quy tắc gốc | bản bổ sung):")
for ten in PHEP_KIEM:
    goc, bo_sung = (QUYET_DINH[(ten, b)]["chosen"] for b in (False, True))
    print(f"  phép kiểm {ten:24s}: {NGUON[goc] if goc else 'không chọn':12s} | {NGUON[bo_sung] if bo_sung else 'không chọn'}")
if CHINH["chosen"] and not QUYET_DINH[("trước khi siết đuôi câu", False)]["chosen"]:
    print('\nLƯU Ý: mô hình sinh chỉ đạt ngưỡng SAU khi thêm phép kiểm "đổi đuôi câu", là phép kiểm ra đời sau khi xem phiếu.')
    print("Tỉ lệ hợp lệ ở trên vì vậy là số lạc quan; tỉ lệ hỏng để báo cáo phải đo trên một mẫu mới ở bước 3.")
''')

md(r'''
## 8. Biến thể bị chấm không hợp lệ nằm ở đâu

Chỉ xét các biến thể đạt phép kiểm hiện hành. "Câu bỏ lửng" là đề bài không kết thúc bằng dấu hỏi: phương án là phần nối tiếp của câu, nên chỉ cần đoạn cuối câu bị đổi là phương án không còn khớp. Mô hình sinh (lời yêu cầu v2) không được xem phương án, nên đây là chỗ dễ hỏng nhất; phép kiểm "đổi đuôi câu" nhằm đúng vào chỗ này.

Bảng liệt kê từng biến thể không hợp lệ chỉ hiện trong notebook (có nội dung đề), không lưu ra `results/`.
''')

code(r'''
con = phieu[phieu["dat_kiem"]]
dong = []
for v in NGUON:
    for dang in ("câu hỏi", "câu bỏ lửng"):
        d = con[(con["nguon"] == v) & (con["dang_cau"] == dang)]
        dong.append({"mô hình sinh": NGUON[v], "dạng câu gốc": dang, "đạt kiểm tự động": len(d), "hợp lệ": int(d["hop_le"].sum()),
                     "tỉ lệ hợp lệ": float(d["hop_le"].mean()) if len(d) else None})
print("Theo dạng câu:")
bang_dang = luu_bang(pd.DataFrame(dong), "theo_dang_cau")

dong = []
for mon in sorted(con["mon"].unique()):
    d = con[con["mon"] == mon]
    dong.append({"môn": mon, **{f"{NGUON[v]}: hợp lệ": f"{int(d.loc[d['nguon'] == v, 'hop_le'].sum())}/{int((d['nguon'] == v).sum())}" for v in NGUON}})
print("\nTheo môn (số hợp lệ / số đạt kiểm tự động):")
bang_mon = luu_bang(pd.DataFrame(dong), "theo_mon")

print("\nCác biến thể đạt kiểm tự động nhưng bị chấm không hợp lệ (chỉ hiện ở đây, không lưu):")
xem = con[~con["hop_le"]].copy()
xem["mô hình sinh"] = xem["nguon"].map(NGUON)
xem["phiếu"] = [f"{a}{b}{c}" for a, b, c in zip(*(xem[f"hop_le_{sv}"] for sv in REVIEWERS))]
xem["ghi chú"] = [" | ".join(dict.fromkeys(g for g in gs if g.strip())) for gs in zip(*(xem[f"ghi_chu_{sv}"] for sv in REVIEWERS))]
hien(xem[["stt", "mô hình sinh", "mon", "dang_cau", "phiếu", "de_bai_goc", "de_bai_moi", "ghi chú"]].sort_values(["mô hình sinh", "dang_cau", "stt"]))
''')

md(r'''
## 9. Lưu số liệu tổng hợp

`d2b_chon.json` ghi số liệu gộp và, cho từng dòng phiếu: số thứ tự, id, mô hình sinh, ba phiếu 0/1, đạt kiểm hay không (hiện hành và trước khi siết đuôi câu). Không ghi nội dung đề và lời ghi chú.
''')

code(r'''
def thanh_ban_ghi(df):
    # DataFrame -> danh sách dict chỉ gồm kiểu JSON chuẩn (NaN thành null)
    return json.loads(df.to_json(orient="records", force_ascii=False))


def gon(q):
    return {**q, "chosen_name": NGUON[q["chosen"]] if q["chosen"] else None}


ghi_json(OUT_DIR / "d2b_chon.json", {
    "thong_tin": {"nguon": NGUON, "phien_ban_loi_yeu_cau": PHIEN_BAN, "ma_loi_yeu_cau": PROMPT_ID,
                  "luot": {v: ten_luot(v) for v in NGUON}, "data_sha256": DATA_SHA256, "phieu_sha256": SHEET_SHA256,
                  "n_cau_thu_du_dieu_kien": N_CAU_THU, "n_dong_phieu": len(phieu), "nguoi_cham": list(REVIEWERS),
                  "can_phieu_hop_le": MIN_VALID_VOTES, "nguong_hop_le": MIN_VALID_RATE, "bien_ngang_nhau": TIE_MARGIN,
                  "seed": SEED, **ENV},
    "tong_hop": {ten: {v: tk[v] for v in NGUON} for ten, tk in TK.items()},
    "quyet_dinh": {f"{ten} | {'bổ sung' if bo_sung else 'gốc'}": gon(q) for (ten, bo_sung), q in QUYET_DINH.items()},
    "quyet_dinh_chinh_thuc": gon(CHINH),
    "duoi_cau": DUOI_CAU,
    "ghi_chu_trung": GHI_CHU,
    "nghi_khong_doc_lap": NGHI_KHONG_DOC_LAP,
    "bang": {ten: thanh_ban_ghi(df) for ten, df in BANG.items()},
    "tung_dong": [{"stt": int(s), "id": i, "nguon": v, "phieu": list(b), "dat_kiem": bool(k), "dat_kiem_truoc": bool(t)}
                  for s, i, v, b, k, t in zip(phieu["stt"], phieu["id"], phieu["nguon"], PHIEU_BAU, phieu["dat_kiem"],
                                              phieu["dat_kiem_truoc"])],
})
print("Đã lưu vào", OUT_DIR)
for p in sorted(OUT_DIR.iterdir()):
    print(f"  {p.name:28s} {p.stat().st_size:>8,d} byte")
''')

md(r'''
## 10. Đọc kết quả thế nào

- **Ngưỡng 90% áp cho ước lượng điểm.** Với vài chục biến thể, khoảng tin cậy của tỉ lệ hợp lệ rộng cả chục điểm phần trăm; một mô hình ở 86% và một mô hình ở 92% chưa chắc khác nhau thật. Ngưỡng được chốt trước là để không ai chọn theo ý muốn sau khi thấy số, không phải vì 90% là ranh giới có ý nghĩa thống kê.
- **Tỉ lệ này đo trên câu thử.** Lời yêu cầu và phép kiểm đã được chỉnh nhiều lần trên chính 75 câu này, nên tỉ lệ hợp lệ ở đây lạc quan hơn so với các câu ngoài tập thử. Ở bước 3 phải soát một mẫu mới lấy từ bộ biến thể chính và báo tỉ lệ hỏng của mẫu đó cùng kết quả.
- **Người chấm cũng có sai số.** Một dòng 2 phiếu chống 1 phiếu thuận là dòng có tranh cãi; số dòng như vậy nằm ở bảng "kiểu chấm".
- **Siết bước kiểm sau khi xem phiếu.** Phép kiểm "đổi đuôi câu" loại đúng kiểu lỗi mà người chấm đã chỉ ra, nên tỉ lệ hợp lệ tính lại tất yếu đẹp lên. Nó được chấp nhận vì ba lẽ: quy tắc đã chốt cho phép lối này; phép kiểm có lý do độc lập với phiếu (giữ chỗ nối giữa đề bài và phương án) và không có tham số nào chỉnh theo phiếu; và con số dùng trong báo cáo sẽ là tỉ lệ hỏng đo trên mẫu mới, không phải con số ở đây.
- **Mô hình sinh được chọn cũng là một trong ba mô hình được đánh giá.** Kết quả của chính nó trên biến thể do nó viết phải đọc riêng.
- **Bước tiếp theo** (nếu đã chọn được): tạo biến thể cho các câu đủ điều kiện ngoài tập thử bằng mô hình được chọn, chấm biến thể bằng cả ba mô hình với đúng cách chấm của lượt chấm chính, rồi so ghép cặp gốc với biến thể.

**Kết quả sau khi chạy** (Colab, 28/11/2026, lấy từ `d2b_chon.json`; cả 526 ô số trùng bản chạy thử trên máy; thứ tự Qwen3.5-4B / Gemma 4 E2B):

- **Phiếu.** 74 dòng trên 52 câu gốc, mỗi mô hình sinh 37 dòng; nội dung trùng phiếu trống, mọi dòng khớp bảng giải mã và tệp biến thể, không ô chấm nào trống. 61/74 dòng có ít nhất 2 phiếu hợp lệ.
- **Đồng thuận.** Cả ba nhất trí ở 68/74 dòng (58 dòng cùng chấm hợp lệ, 10 dòng cùng chấm không hợp lệ). Kappa Fleiss 0,81 trên mọi dòng và 0,72 trên 59 dòng đạt phép kiểm hiện hành. Mỗi người chấm hợp lệ đúng 61/74 dòng.
- **Tính độc lập của ba cột chấm.** Ghi chú của SV2 và SV3 trùng nguyên văn ở 10/10 dòng cả hai cùng ghi (SV1–SV2: 0/12; SV1–SV3: 0/11). Hai cột này nhiều khả năng không được điền độc lập, nên kappa ở trên cao hơn thực tế. Nhóm chưa xác nhận cách chấm; khi viết báo cáo phải nói rõ điểm này.
- **Phép kiểm hiện hành.** Đạt kiểm tự động 34 / 25 trên 75 câu thử. Hợp lệ 32/34 = 94,1% (Wilson 95%: 80,9–98,4%) / 20/25 = 80,0% (60,9–91,1%). Dùng được 42,7% / 26,7%. Trung vị độ giống bản gốc 0,81 / 0,68.
- **Phép kiểm trước khi siết đuôi câu** (lúc nhóm chấm phiếu). Hợp lệ 32/37 = 86,5% (72,0–94,1%) / 24/31 = 77,4% (60,2–88,6%); dùng được 42,7% / 32,0%. Không mô hình nào đạt 90%.
- **Phép kiểm "đổi đuôi câu" loại gì.** Qwen3.5-4B: 3 dòng (stt 3, 19, 41), cả 3 đã bị chấm không hợp lệ. Gemma 4 E2B: 6 dòng (stt 12, 14, 30, 56, 60, 65), trong đó 2 bị chấm không hợp lệ và 4 được chấm hợp lệ.
- **Độ vững** (phép kiểm hiện hành). Chỉ dùng phiếu của riêng SV1, SV2 hoặc SV3: Qwen3.5-4B đều 32/34. Đòi cả ba nhất trí: 31/34 = 91,2%. Gemma 4 E2B: 20/25, 20/25, 21/25 và 19/25, không cách đếm nào đạt ngưỡng.
- **Quyết định.** Quy tắc gốc với phép kiểm hiện hành chọn **Qwen3.5-4B**; bản bổ sung của quy tắc cho cùng kết quả. Với hai mức phép kiểm cũ, cả hai bản quy tắc đều không chọn mô hình nào.
- **Theo dạng câu** (trong số đã qua kiểm tự động). Câu hỏi: 16/18 / 14/19. Câu bỏ lửng: 16/16 / 6/6.
- **Theo môn** (Qwen3.5-4B, hợp lệ / đạt kiểm). Giáo dục công dân 4/4, Hóa học 8/9, Lịch sử 3/3, Sinh học 1/1, Toán 6/6, Vật lí 7/7, Địa lí 3/4.

**Kết luận.** Mô hình sinh cho bước 2 là Qwen3.5-4B với lời yêu cầu v2 (mã `f04ae7b93d31`) và phép kiểm hiện hành. Mô hình chỉ đạt ngưỡng sau khi thêm một phép kiểm ra đời sau lúc xem phiếu, nên 94,1% là số lạc quan và không được dùng làm tỉ lệ hỏng trong báo cáo: tỉ lệ đó phải đo trên một mẫu mới của bộ biến thể chính ở bước 3. Chỉ 34/75 câu thử cho ra biến thể qua được kiểm tự động, nên bộ biến thể chính sẽ nhỏ hơn nhiều so với số câu đủ điều kiện. Tỉ lệ qua kiểm cũng khác nhau giữa các môn trên câu thử (tính lại trên máy từ tệp biến thể, không nằm trong `d2b_chon.json`: Sinh học 1/8, Toán 6/20, Giáo dục công dân 4/12, Lịch sử 3/5, Vật lí 7/11, Địa lí 4/6, Hóa học 9/13). Số câu mỗi môn quá ít để khẳng định, nhưng ở bước 3 phải so ghép cặp trên đúng các câu có biến thể và báo số câu theo môn, không so với độ chính xác của cả bộ đề.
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
            "colab": {"provenance": []},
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
