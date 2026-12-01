# Sinh notebook 16 (D2b, bước 3: so độ chính xác trên câu gốc với trên biến thể, đọc phiếu soát mẫu mới). Không cần GPU.
# Cách dùng: python3 tao_nb16.py <đường dẫn .ipynb>
import json
import sys

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r'''
# Đề tài 12 – Notebook 16 (D2b, bước 3): so câu gốc với biến thể diễn đạt lại

**Câu hỏi.** Nếu một mô hình làm đúng đề thi vì đã gặp nguyên văn câu hỏi lúc huấn luyện, thì khi đề bài được diễn đạt lại (phương án và đáp án giữ nguyên) độ chính xác phải tụt. Notebook này đo mức tụt đó.

**Đầu vào** (đều đã có trên Drive, chỉ đọc):
- biến thể của 4 474 câu tập chính do Qwen3.5-4B viết (notebook 15), và phép kiểm tự động chọn ra các biến thể đem chấm;
- bản ghi chấm biến thể bằng ba mô hình (notebook 15) và bản ghi lượt chấm chính của câu gốc (notebook 04). Đối chứng ở notebook 15 cho thấy chấm lại câu gốc hôm đó ra đúng bản ghi cũ, nên phía gốc là lượt chấm chính;
- ba phiếu soát mẫu mới, mỗi người chấm một tệp.

**Phép so đã chốt trước khi chấm biến thể** (Mục 11 của notebook 15), nhắc lại:
- Tập phân tích: mọi câu có biến thể đạt kiểm tự động, cùng một tập cho ba mô hình. Xác suất theo câu tính như D3, riêng cho từng dạng; lượt có khối xác suất dưới 0,5 bị bỏ; câu không còn lượt nào tính là sai.
- Đại lượng chính: $\Delta = \mathrm{acc}_{\text{biến thể}} - \mathrm{acc}_{\text{gốc}}$, McNemar chính xác hai phía, khoảng tin cậy 95% của hiệu ghép cặp, Bonferroni cho ba mô hình.
- Biến thể hỏng: $r_U$ là cận trên Wilson 95% của tỉ lệ biến thể hỏng trên mẫu soát (hỏng = dưới 2 trong 3 phiếu hợp lệ). Mức tụt do biến thể hỏng gây ra không quá $r_U \cdot \mathrm{acc}_{\text{gốc}}$ nếu chúng rơi đều trên câu vốn đúng và câu vốn sai, và không quá $r_U$ nếu không giả thiết gì.
- Cách đọc: có dấu hiệu ghi nhớ theo câu chữ khi $\Delta < 0$, có ý nghĩa sau hiệu chỉnh, **và** $|\Delta| > r_U \cdot \mathrm{acc}_{\text{gốc}}$.
- Qwen3.5-4B viết ra các biến thể nên kết quả của nó đọc riêng, không dùng để kết luận về ghi nhớ.

Mục 8 có hai phép tính **không chốt trước**; chúng được ghi rõ là thăm dò và không dùng để kết luận.

Không cần GPU. Tệp kết quả chỉ ghi id và số liệu, không ghi nội dung đề.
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
VAR_DIR = BASE_DIR / "data" / "processed" / "bien_the"                     # biến thể, chỉ đọc
ANNOT_DIR = BASE_DIR / "data" / "annotation"                               # phiếu đã chấm, chỉ đọc
DIR_04 = BASE_DIR / "results" / "04_cham_chinh"                            # lượt chấm chính của câu gốc, chỉ đọc
DIR_15 = BASE_DIR / "results" / "15_D2b_tao_va_cham_bien_the"              # bản ghi chấm biến thể, chỉ đọc
CHINH_PATH = DIR_15 / "d2b_chinh.json"
MAU_PATH = DIR_15 / "mau_soat.json"
SHEETS = {sv: ANNOT_DIR / f"d2b_soat_bien_the_chinh__{sv}_da_cham.csv" for sv in ("SV1", "SV2", "SV3")}
OUT_DIR = BASE_DIR / "results" / "16_D2b_so_goc_bien_the"

for rel in ["src/eval/mcq.py", "src/eval/run.py", "src/eval/analysis.py", "src/eval/paired.py", "src/eval/paraphrase.py",
            "src/eval/variant_compare.py", "tests/test_variant_compare.py", "tests/test_paraphrase.py",
            "tests/test_paired.py", "tests/test_analysis.py"]:
    assert (BASE_DIR / rel).exists(), f"Thiếu tệp {rel} trong {BASE_DIR}: hãy tải bản mới nhất của src/ và tests/ lên Drive"
for p in (DATA_PATH, CHINH_PATH, MAU_PATH):
    assert p.exists(), f"Thiếu {p}"
for sv, p in SHEETS.items():
    assert p.exists(), f"Thiếu phiếu đã chấm của {sv}: lưu vào đúng tên {p.name} (định dạng CSV)"

os.chdir(BASE_DIR)                       # để lệnh pytest và import `src...` hoạt động
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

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


def doc_json(duong_dan):
    return json.loads(duong_dan.read_text(encoding="utf-8"))


def hien(df):
    # Hiện bảng: dùng display của notebook nếu có, không thì in dạng văn bản
    try:
        display(df)
    except NameError:
        print(df.to_string(index=False))


BANG = {}          # tên bảng -> DataFrame, để cuối notebook gom vào d2b_so_sanh.json


def luu_bang(df, ten, hien_bang=True, lam_tron=4):
    # Lưu một bảng kết quả ra CSV (đủ chữ số) và hiện bản đã làm tròn
    df.to_csv(OUT_DIR / f"{ten}.csv", index=False, encoding="utf-8")
    BANG[ten] = df
    if hien_bang:
        hien(df.round(lam_tron))
    return df


ENV = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}
print("Thư mục làm việc:", BASE_DIR)
print("Kết quả lưu tại :", OUT_DIR)
for k, v in ENV.items():
    print(f"  {k:12s} {v}")
''')

md(r'''
## 2. Chạy bộ test đơn vị

`test_variant_compare` kiểm phép so của notebook này trên bảng dựng bằng tay: số đếm, McNemar, khoảng tin cậy, câu không trả lời tính là sai, và cách đọc đã chốt trước. Ba tệp còn lại kiểm các hàm được dùng lại (đọc phiếu, kiểm định ghép cặp, xác suất theo câu).
''')

code(r'''
!python -m pytest tests/test_variant_compare.py tests/test_paraphrase.py tests/test_paired.py tests/test_analysis.py -q -p no:cacheprovider
''')

md(r'''
## 3. Dữ liệu: câu gốc, biến thể đã chấm, và bảng ghép cặp theo câu

Ô này dựng lại bộ biến thể đem chấm từ tệp biến thể và phép kiểm tự động, rồi đòi nó trùng danh sách notebook 15 đã chấm. Nếu tệp biến thể hoặc phép kiểm đã đổi sau khi chấm thì notebook dừng ở đây.
''')

code(r'''
from src.eval.mcq import expected_records, load_jsonl, make_permutations
from src.eval.paraphrase import (MIN_VALID_VOTES, REVIEWERS, check_all, load_paraphrases, merge_reviewer_sheets,
                                 review_sample, review_votes, reviewer_agreement, shared_notes, split_pilot_main,
                                 variant_questions)
from src.eval.run import assert_same_protocol, file_sha256, is_complete, load_run_records
from src.eval.variant_compare import (compare_by_group, compare_forms, invalid_rate, paired_form_table, reading)

TEN_MO_HINH = {"nhap": "Qwen3.5-0.8B", "dich": "Qwen3.5-4B", "thu_ba": "Gemma 4 E2B"}   # vai trò -> tên trong bảng
CHAM = ["nhap", "dich", "thu_ba"]       # ba mô hình được đánh giá
VAI_TRO_SINH = "dich"                   # mô hình đã viết biến thể: kết quả của nó đọc riêng
MIN_MASS = 0.5                          # ngưỡng khối xác suất thấp, chốt ở D3
ALPHA = 0.05                            # mức ý nghĩa trước hiệu chỉnh; Bonferroni chia cho số mô hình
N_THU = 100                             # 100 câu đầu của thứ tự xáo seed 12 là tập thử: không tham gia

CHINH = doc_json(CHINH_PATH)
tt, td = CHINH["thong_tin"], CHINH["tien_do"]
assert td["xong"], "Notebook 15 chưa báo xong bước 2"
assert td["phia_goc_cho_buoc_3"] == "luot_cham_chinh", "Notebook này chỉ viết cho trường hợp phía gốc là lượt chấm chính"
assert tt["min_mass"] == MIN_MASS and tt["seed"] == SEED and tt["vai_tro_sinh"] == VAI_TRO_SINH
DATA_SHA256 = file_sha256(DATA_PATH)
assert DATA_SHA256 == tt["data_sha256"], "Tệp dữ liệu khác tệp đã dùng ở notebook 15"

tat_ca = sorted(load_jsonl(DATA_PATH), key=lambda q: q.id)
cau_thu, cau_chinh = split_pilot_main(tat_ca, N_THU, SEED)
assert len(cau_chinh) == tt["n_cau_chinh"]
BIEN_THE = load_paraphrases(tt["luot_tao"], cau_chinh, VAR_DIR)
assert len(BIEN_THE) == len(cau_chinh), "Tệp biến thể không đủ câu"
KIEM = check_all(cau_chinh, BIEN_THE)
cau_bt = variant_questions(cau_chinh, BIEN_THE, KIEM)            # biến thể đạt kiểm tự động, theo thứ tự xáo cố định
assert [q.id for q in cau_bt] == CHINH["id_dem_cham"], \
    "Bộ biến thể đạt kiểm tự động khác bộ đã chấm ở notebook 15: tệp biến thể hoặc phép kiểm đã đổi"
ID_BT = {q.id for q in cau_bt}
cau_goc = [q for q in cau_chinh if q.id in ID_BT]                # câu gốc của chúng, cùng thứ tự
assert not ID_BT & {q.id for q in cau_thu}, "Câu thử lọt vào tập phân tích"

perms = make_permutations(tt["cach_cham"][CHAM[0]]["perm_scheme"])
BANG_CAP = {}        # vai trò -> bảng ghép cặp theo câu (đúng/sai và xác suất trên đáp án đúng ở hai dạng)
for v in CHAM:
    cach_bt = tt["cach_cham"][v]
    cach_goc = {k: x for k, x in cach_bt.items() if k != "variants"}
    ten_goc, ten_bt = tt["luot_cham_chinh"][v], tt["luot_cham_bien_the"][v]
    assert_same_protocol(ten_goc, cach_goc, DIR_04)              # hai dạng phải được chấm cùng một cách
    assert_same_protocol(ten_bt, cach_bt, DIR_15)
    assert is_complete(ten_bt, cau_bt, perms, DIR_15), f"{ten_bt}: bản ghi không ứng với bộ biến thể hiện có"
    goc = load_run_records(ten_goc, cau_goc, DIR_04)
    bt = load_run_records(ten_bt, cau_bt, DIR_15)
    assert len(goc) == len(bt) == expected_records(cau_goc, perms), f"{TEN_MO_HINH[v]}: thiếu lượt chấm"
    BANG_CAP[v] = paired_form_table(cau_goc, goc, bt, MIN_MASS)


def dang_cau(q):
    return "câu hỏi" if q.question.strip().endswith("?") else "câu bỏ lửng"


NHOM = {"môn": [q.subject for q in cau_goc], "năm": [q.year for q in cau_goc], "dạng câu gốc": [dang_cau(q) for q in cau_goc]}
print(f"{len(tat_ca)} câu, SHA-256 dữ liệu {DATA_SHA256[:16]}…")
print(f"Tập chính: {len(cau_chinh)} câu đủ điều kiện | có biến thể đạt kiểm tự động và đã chấm: {len(cau_goc)} câu")
print("Theo môn:", dict(sorted(Counter(NHOM["môn"]).items())))
print("Theo dạng câu:", dict(Counter(NHOM["dạng câu gốc"])))
print(f"Mỗi mô hình: {expected_records(cau_goc, perms)} lượt chấm cho mỗi dạng ({len(perms)} phép dịch vòng)")
''')

md(r'''
## 4. Phiếu soát: đồng thuận và tỉ lệ biến thể hỏng

Ba phiếu được gộp theo cột `stt`. Hàm gộp từ chối nếu thiếu người chấm, lệch `stt`, hoặc có ai sửa các cột nội dung. Sau đó notebook đòi mẫu trong phiếu đúng là mẫu ngẫu nhiên rút ở notebook 15, và đề bài mới trong phiếu trùng tệp biến thể.

Một biến thể **hỏng** khi có dưới 2 trong 3 phiếu hợp lệ. $r_U$ là cận trên của khoảng Wilson 95% cho tỉ lệ hỏng: mẫu chỉ 100 dòng nên phải dùng cận trên chứ không dùng tỉ lệ quan sát.
''')

code(r'''
MAU = doc_json(MAU_PATH)
phieu = {sv: pd.read_csv(SHEETS[sv], dtype=str, keep_default_na=False, encoding="utf-8-sig").to_dict("records")
         for sv in REVIEWERS}
SHEET_SHA256 = {sv: file_sha256(SHEETS[sv]) for sv in REVIEWERS}
gop = merge_reviewer_sheets(phieu)                                # xếp theo stt; báo lỗi nếu ba phiếu không khớp nhau
bt = {q.id: q for q in cau_bt}
goc_q = {q.id: q for q in cau_goc}
assert len(gop) == MAU["n"] and all(MAU["id_theo_stt"][str(r["stt"])] == r["id"] for r in gop), "Phiếu không ứng với mẫu của notebook 15"
assert [r["id"] for r in gop] == review_sample(sorted(bt), MAU["n"], SEED), "Mẫu trong phiếu không phải mẫu rút bằng seed 12"
assert all(r["de_bai_moi"] == bt[r["id"]].question and r["de_bai_goc"] == goc_q[r["id"]].question for r in gop), \
    "Đề bài trong phiếu khác tệp biến thể hoặc tệp dữ liệu"

PHIEU_BAU = review_votes(gop)                                     # mỗi dòng một bộ (SV1, SV2, SV3); báo lỗi nếu còn ô trống
DT = reviewer_agreement(PHIEU_BAU)
GHI_CHU = shared_notes(gop)
HONG = invalid_rate(PHIEU_BAU, MIN_VALID_VOTES)
R_U = HONG["upper"]
so_phieu = Counter(sum(b) for b in PHIEU_BAU)

dong = [{"người chấm": sv, "số dòng": len(gop), "chấm hợp lệ": sum(b[j] for b in PHIEU_BAU),
         "tỉ lệ hợp lệ": DT["valid_rate"][sv], "có ghi chú": sum(bool(r[f"ghi_chu_{sv}"].strip()) for r in gop)}
        for j, sv in enumerate(REVIEWERS)]
luu_bang(pd.DataFrame(dong), "nguoi_cham")
print(f"Cả ba nhất trí: {DT['unanimous']:.3f} số dòng | kappa Fleiss: {DT['fleiss']['kappa']:.3f}")
print("Giống nhau theo cặp:", {k: round(x, 3) for k, x in DT["pairs"].items()})
print("Số dòng theo số phiếu hợp lệ:", dict(sorted(so_phieu.items())))
for cap, g in GHI_CHU.items():
    print(f"  ghi chú {cap}: cả hai cùng ghi ở {g['both']} dòng, trùng nguyên văn {g['identical']} dòng")
NGHI_KHONG_DOC_LAP = any(g["both"] >= 3 and g["identical"] == g["both"] for g in GHI_CHU.values())
if NGHI_KHONG_DOC_LAP:
    print("CẢNH BÁO: có cặp người chấm ghi chú trùng nguyên văn ở mọi dòng cùng ghi. Hai cột đó có thể không độc lập.")

print(f"\nBiến thể hỏng: {HONG['n_invalid']}/{HONG['n']} = {HONG['rate']:.3f} | khoảng Wilson 95%: {HONG['lower']:.4f} đến {HONG['upper']:.4f} | r_U = {R_U:.4f}")
hong = pd.DataFrame([{"stt": int(r["stt"]), "id": r["id"], "môn": r["mon"], "dạng câu gốc": dang_cau(goc_q[r["id"]]),
                      **{sv: b[j] for j, sv in enumerate(REVIEWERS)}, "số phiếu hợp lệ": sum(b)}
                     for r, b in zip(gop, PHIEU_BAU) if sum(b) < len(REVIEWERS)])
print("Các dòng không được cả ba chấm hợp lệ (dưới 2 phiếu là hỏng):")
luu_bang(hong, "dong_khong_nhat_tri")
for r, b in zip(gop, PHIEU_BAU):
    if sum(b) < len(REVIEWERS):
        print(f"  stt {r['stt']} [{r['id']}]:", " | ".join(f"{sv}: {r[f'ghi_chu_{sv}'].strip() or '(không ghi)'}" for sv in REVIEWERS))
''')

md(r'''
## 5. Đại lượng chính: $\Delta$ của từng mô hình

Với mỗi câu, $d_i = (\text{đúng ở biến thể}) - (\text{đúng ở câu gốc}) \in \{-1, 0, 1\}$ và $\Delta = \frac{1}{n}\sum_i d_i$. Chỉ các câu **đổi kết quả** mới mang thông tin: McNemar chính xác xét trong số đó, số câu "đúng thành sai" có lệch khỏi một nửa hay không. Khoảng tin cậy dùng phương sai ghép cặp $[\,p_{10} + p_{01} - (p_{10} - p_{01})^2\,]/n$.

Cột "hiệu nhỏ nhất phát hiện được" là mức $|\Delta|$ thật mà kiểm định ở mức $\alpha/3$ bắt được với xác suất 80%. Hiệu thật nhỏ hơn mức này thì phép thử này dễ bỏ sót.
''')

code(r'''
SO_SANH = {v: compare_forms(BANG_CAP[v], alpha=ALPHA / len(CHAM)) for v in CHAM}
dong = []
for v in CHAM:
    c, t = SO_SANH[v], BANG_CAP[v]
    p_bon = min(1.0, c["p_exact"] * len(CHAM))
    dong.append({"mô hình": TEN_MO_HINH[v], "viết biến thể": v == VAI_TRO_SINH, "số câu": c["n"],
                 "acc gốc": c["acc_orig"], "acc biến thể": c["acc_var"], "Δ": c["delta"],
                 "CI thấp": c["ci_low"], "CI cao": c["ci_high"], "đúng thành sai": c["n_loss"], "sai thành đúng": c["n_gain"],
                 "p McNemar": c["p_exact"], "p Bonferroni": p_bon, "có ý nghĩa": p_bon < ALPHA,
                 "hiệu nhỏ nhất phát hiện được": c["mde"],
                 "không trả lời (gốc)": int((~t["answered_orig"]).sum()), "không trả lời (biến thể)": int((~t["answered_var"]).sum())})
so_sanh_chinh = luu_bang(pd.DataFrame(dong), "so_sanh_chinh")
''')

md(r'''
## 6. Biến thể hỏng chặn được bao nhiêu, và cách đọc đã chốt

Giả sử xấu nhất: mọi biến thể hỏng đều bị trả lời sai. Chúng chỉ làm mất điểm ở những câu mô hình vốn làm đúng. Nếu biến thể hỏng rơi đều trên câu vốn đúng và câu vốn sai, mức tụt do chúng gây ra không quá $r_U \cdot \mathrm{acc}_{\text{gốc}}$; không giả thiết gì thì không quá $r_U$.

Bảng thứ hai tính lại $\Delta$ trên riêng 100 biến thể của mẫu soát, và trên phần được chấm hợp lệ. Mẫu nhỏ nên khoảng tin cậy rộng: bảng này chỉ để xem dấu và độ lớn có cùng hướng với cả bộ hay không.
''')

code(r'''
DOC = {v: reading(SO_SANH[v]["delta"], SO_SANH[v]["p_exact"], R_U, SO_SANH[v]["acc_orig"], ALPHA, len(CHAM)) for v in CHAM}
dong = [{"mô hình": TEN_MO_HINH[v], "Δ": SO_SANH[v]["delta"], "p Bonferroni": DOC[v]["p_adjusted"], "r_U": R_U,
         "mức r_U · acc gốc": DOC[v]["bound_even"], "mức r_U": DOC[v]["bound_free"],
         "|Δ| vượt r_U · acc gốc": DOC[v]["exceeds_even"], "|Δ| vượt r_U": DOC[v]["exceeds_free"],
         "cách đọc": DOC[v]["label"], "dùng để kết luận về ghi nhớ": v != VAI_TRO_SINH} for v in CHAM]
cach_doc = luu_bang(pd.DataFrame(dong), "cach_doc")

hop_le = {r["id"]: sum(b) >= MIN_VALID_VOTES for r, b in zip(gop, PHIEU_BAU)}
dong = []
for v in CHAM:
    t = BANG_CAP[v]
    trong_mau = np.array([i in hop_le for i in t["ids"]])
    tot = np.array([hop_le.get(i, False) for i in t["ids"]])
    for nhan, mat_na in (("cả mẫu soát", trong_mau), ("mẫu soát, biến thể hợp lệ", tot), ("mẫu soát, biến thể hỏng", trong_mau & ~tot)):
        if mat_na.any():
            c = compare_forms(t, mat_na)
            dong.append({"mô hình": TEN_MO_HINH[v], "tập": nhan, "số câu": c["n"], "acc gốc": c["acc_orig"], "acc biến thể": c["acc_var"],
                         "Δ": c["delta"], "CI thấp": c["ci_low"], "CI cao": c["ci_high"],
                         "đúng thành sai": c["n_loss"], "sai thành đúng": c["n_gain"], "p McNemar": c["p_exact"]})
so_sanh_mau = luu_bang(pd.DataFrame(dong), "so_sanh_mau_soat")
''')

md(r'''
## 7. Đại lượng phụ: xác suất trên đáp án đúng, và $\Delta$ theo môn, năm, dạng câu

Hiệu của xác suất trung bình đặt lên đáp án đúng nhạy hơn đúng/sai, vì nó thấy cả những câu mô hình chỉ bớt chắc mà chưa đổi lựa chọn.

Ở bảng theo nhóm có nhiều ô, nên giá trị p được nhân với **tổng số ô** của cả ba bảng và ba mô hình. Nếu có ghi nhớ đề cũ thì $\Delta$ phải âm hơn ở những năm đề xa hơn; bảng theo năm là chỗ nhìn điều đó.
''')

code(r'''
dong = [{"mô hình": TEN_MO_HINH[v], "p đáp án đúng TB (gốc)": float(BANG_CAP[v]["p_gold_orig"].mean()),
         "p đáp án đúng TB (biến thể)": float(BANG_CAP[v]["p_gold_var"].mean()), "hiệu": SO_SANH[v]["d_p_gold"],
         "SE": SO_SANH[v]["se_p_gold"], "CI thấp": SO_SANH[v]["ci_low_p_gold"], "CI cao": SO_SANH[v]["ci_high_p_gold"]} for v in CHAM]
luu_bang(pd.DataFrame(dong), "xac_suat_dap_an_dung")

dong = []
for ten_nhom, g in NHOM.items():
    for v in CHAM:
        for khoa, c in compare_by_group(BANG_CAP[v], g).items():
            dong.append({"nhóm": ten_nhom, "giá trị": str(khoa), "mô hình": TEN_MO_HINH[v], "số câu": c["n"],
                         "acc gốc": c["acc_orig"], "acc biến thể": c["acc_var"], "Δ": c["delta"], "CI thấp": c["ci_low"],
                         "CI cao": c["ci_high"], "đúng thành sai": c["n_loss"], "sai thành đúng": c["n_gain"], "p McNemar": c["p_exact"]})
theo_nhom = pd.DataFrame(dong)
theo_nhom["p Bonferroni (mọi ô)"] = (theo_nhom["p McNemar"] * len(theo_nhom)).clip(upper=1.0)
theo_nhom["có ý nghĩa"] = theo_nhom["p Bonferroni (mọi ô)"] < ALPHA
luu_bang(theo_nhom, "so_sanh_theo_nhom", hien_bang=False)
for ten_nhom in NHOM:
    con = theo_nhom[theo_nhom["nhóm"] == ten_nhom]
    bang = con.pivot(index="giá trị", columns="mô hình", values="Δ")[[TEN_MO_HINH[v] for v in CHAM]]
    bang.insert(0, "số câu", con.drop_duplicates("giá trị").set_index("giá trị")["số câu"])
    print(f"\nΔ theo {ten_nhom}:")
    hien(bang.round(4).reset_index())
print(f"\nSố ô có ý nghĩa sau Bonferroni: {int(theo_nhom['có ý nghĩa'].sum())}/{len(theo_nhom)}")
if theo_nhom["có ý nghĩa"].any():
    hien(theo_nhom[theo_nhom["có ý nghĩa"]].round(4))
''')

md(r'''
## 8. Hai phép tính thăm dò (không chốt trước)

Hai bảng dưới đây **không** nằm trong phép so đã chốt và không dùng để kết luận. Chúng trả lời hai câu hỏi tự nhiên khi đọc kết quả:

- **(a)** Câu không còn lượt nào dùng được bị tính là sai. Nếu bỏ hẳn những câu đó (ở bất kỳ mô hình hay dạng nào) thì $\Delta$ đổi bao nhiêu?
- **(b)** Biến thể càng khác bản gốc thì có tụt nhiều hơn không? Các câu được chia ba phần bằng nhau theo độ giống giữa biến thể và bản gốc.
''')

code(r'''
tra_loi = np.all([BANG_CAP[v]["answered_orig"] & BANG_CAP[v]["answered_var"] for v in CHAM], axis=0)
dong = []
for v in CHAM:
    c = compare_forms(BANG_CAP[v], tra_loi)
    dong.append({"phép tính": "(a) bỏ câu không trả lời", "nhóm": f"{int(tra_loi.sum())} câu", "mô hình": TEN_MO_HINH[v], "số câu": c["n"],
                 "acc gốc": c["acc_orig"], "acc biến thể": c["acc_var"], "Δ": c["delta"], "CI thấp": c["ci_low"], "CI cao": c["ci_high"],
                 "đúng thành sai": c["n_loss"], "sai thành đúng": c["n_gain"], "p McNemar": c["p_exact"]})

giong = np.array([KIEM[q.id]["similarity"] for q in cau_goc])
hang = np.argsort(np.argsort(giong, kind="stable"), kind="stable")          # thứ hạng 0..n-1, giống ít nhất trước
phan = hang * 3 // len(giong)
TEN_PHAN = {}
for k, ten in enumerate(("giống ít", "giống vừa", "giống nhiều")):
    TEN_PHAN[k] = f"{ten} ({giong[phan == k].min():.2f} đến {giong[phan == k].max():.2f})"
nhan = [TEN_PHAN[k] for k in phan]
for v in CHAM:
    for k in sorted(TEN_PHAN):
        c = compare_forms(BANG_CAP[v], phan == k)
        dong.append({"phép tính": "(b) theo độ giống bản gốc", "nhóm": TEN_PHAN[k], "mô hình": TEN_MO_HINH[v], "số câu": c["n"],
                     "acc gốc": c["acc_orig"], "acc biến thể": c["acc_var"], "Δ": c["delta"], "CI thấp": c["ci_low"], "CI cao": c["ci_high"],
                     "đúng thành sai": c["n_loss"], "sai thành đúng": c["n_gain"], "p McNemar": c["p_exact"]})
tham_do = luu_bang(pd.DataFrame(dong), "tham_do")
''')

md(r'''
## 9. Lưu số liệu tổng hợp
''')

code(r'''
def thanh_ban_ghi(df):
    # DataFrame -> danh sách dict chỉ gồm kiểu JSON chuẩn (NaN thành null)
    return json.loads(df.to_json(orient="records", force_ascii=False))


ghi_json(OUT_DIR / "d2b_so_sanh.json", {
    "thong_tin": {"luot_tao": tt["luot_tao"], "luot_cham_goc": tt["luot_cham_chinh"], "luot_cham_bien_the": tt["luot_cham_bien_the"],
                  "cach_cham": tt["cach_cham"], "data_sha256": DATA_SHA256, "phieu_sha256": SHEET_SHA256,
                  "n_cau_chinh": len(cau_chinh), "n_cau_phan_tich": len(cau_goc), "min_mass": MIN_MASS, "alpha": ALPHA,
                  "so_mo_hinh_hieu_chinh": len(CHAM), "vai_tro_sinh": VAI_TRO_SINH, "nguoi_cham": list(REVIEWERS),
                  "can_phieu_hop_le": MIN_VALID_VOTES, "seed": SEED, **ENV},
    "phieu": {"dong_thuan": DT, "ghi_chu_trung": {k: {"both": g["both"], "identical": g["identical"]} for k, g in GHI_CHU.items()},
              "nghi_khong_doc_lap": NGHI_KHONG_DOC_LAP, "hong": HONG, "r_U": R_U,
              "tung_dong": [{"stt": int(r["stt"]), "id": r["id"], "phieu": list(b)} for r, b in zip(gop, PHIEU_BAU)]},
    "so_sanh": SO_SANH,
    "cach_doc": DOC,
    "bang": {ten: thanh_ban_ghi(df) for ten, df in BANG.items()},
    "tung_cau": {"id": [q.id for q in cau_goc],
                 **{v: {"dung_goc": BANG_CAP[v]["correct_orig"].astype(int).tolist(),
                        "dung_bien_the": BANG_CAP[v]["correct_var"].astype(int).tolist()} for v in CHAM}},
})
print("Đã lưu vào", OUT_DIR)
for p in sorted(OUT_DIR.iterdir()):
    print(f"  {p.name:30s} {p.stat().st_size:>9,d} byte")

print()
for v in CHAM:
    c = SO_SANH[v]
    print(f"{TEN_MO_HINH[v]:13s} Δ = {c['delta']:+.4f}  (CI 95%: {c['ci_low']:+.4f} đến {c['ci_high']:+.4f}; p Bonferroni {DOC[v]['p_adjusted']:.3g})"
          f"  ->  {DOC[v]['label']}" + ("  [mô hình viết biến thể: đọc riêng]" if v == VAI_TRO_SINH else ""))
print(f"r_U = {R_U:.4f} ({HONG['n_invalid']}/{HONG['n']} biến thể hỏng trên mẫu soát)")
''')

md(r'''
## 10. Đọc kết quả thế nào

- **Một mô hình "có dấu hiệu ghi nhớ"** chỉ khi cả ba điều cùng đúng: $\Delta < 0$; có ý nghĩa sau Bonferroni; và $|\Delta|$ lớn hơn mức mà biến thể hỏng có thể gây ra ($r_U \cdot \mathrm{acc}_{\text{gốc}}$). Thiếu điều thứ ba thì mức tụt không tách được khỏi lỗi của chính các biến thể.
- **"Không khác có ý nghĩa" không phải là "không ghi nhớ".** Nó nói rằng nếu có tụt thì mức tụt nhỏ hơn cỡ "hiệu nhỏ nhất phát hiện được" ở Mục 5. Phép thử này chỉ nhạy với việc thuộc nguyên văn đề bài.
- **Qwen3.5-4B** là mô hình viết biến thể. Câu chữ mới là câu chữ của chính nó, nên nó có thể làm biến thể dễ hơn hai mô hình kia. Kết quả của nó không dùng để kết luận về ghi nhớ.
- **Mức tụt giống nhau ở cả ba mô hình** gợi ý biến thể khó đọc hơn bản gốc, không phải ghi nhớ. Ghi nhớ thì phải khác nhau giữa các mô hình và rõ hơn ở đề cũ (bảng theo năm ở Mục 7).

**Hạn chế.**
- Tập phân tích không phải mẫu ngẫu nhiên của bộ đề: không có Tiếng Anh, không có câu nhiều đoạn, và chỉ gồm những câu mà mô hình sinh viết lại qua được kiểm tự động (42% số câu đủ điều kiện, nghiêng về câu hỏi và các môn xã hội). Kết luận chỉ áp cho tập đó.
- Biến thể bị buộc giữ dạng câu và từ cuối nên "nhẹ tay": chủ yếu đổi trật tự và từ ngữ.
- $r_U$ đo trên 100 biến thể do ba thành viên nhóm chấm. Mức $r_U \cdot \mathrm{acc}_{\text{gốc}}$ dựa trên giả thiết biến thể hỏng rơi đều trên câu vốn đúng và câu vốn sai; mức $r_U$ thì không cần giả thiết đó.
- Mô hình được chấm bằng log-xác suất của chữ cái, tất định; khoảng tin cậy phản ánh việc bộ câu là một mẫu hữu hạn, không phải dao động giữa các lần chạy.
- D2(c), câu công bố sau mốc dữ liệu huấn luyện, mới là đối chứng trực tiếp cho ghi nhớ.

**Kết quả sau khi chạy** (Colab, CPU, 29/11/2026; python 3.13.18, numpy 2.4.6, pandas 2.2.3). 173 test đạt, chín ô mã chạy theo thứ tự, không ô nào lỗi. Cả 14 953 ô số và chữ của `d2b_so_sanh.json` trùng bản chạy thử trên máy (python 3.14.5, numpy 2.5.5); chỗ lệch lớn nhất là $7 \times 10^{-18}$. Số câu đổi kết quả, hai độ chính xác, $\Delta$ và p McNemar còn được tính lại bằng một đường không dùng mã của `src`, và trùng.

- **Phiếu soát.** Ba người chấm 100 biến thể: 97, 96 và 95 dòng hợp lệ; cả ba nhất trí ở 97 dòng; kappa Fleiss 0,740. Không cặp người chấm nào có ghi chú trùng nguyên văn. Biến thể hỏng: 3/100 (stt 8, 11, 92, thuộc Giáo dục công dân, Vật lí, Toán; cả ba người cùng chấm 0). Khoảng Wilson 95%: 1,03% đến 8,45%, nên $r_U = 0{,}0845$.
- **Đại lượng chính**, trên 1 892 câu:

| Mô hình | acc gốc | acc biến thể | $\Delta$ | CI 95% | đúng thành sai | sai thành đúng | p McNemar | p Bonferroni |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | 0,5122 | 0,5254 | +0,0132 | −0,0005 đến +0,0269 | 75 | 100 | 0,0693 | 0,208 |
| Qwen3.5-4B (viết biến thể) | 0,7881 | 0,7822 | −0,0058 | −0,0169 đến +0,0053 | 63 | 52 | 0,351 | 1 |
| Gemma 4 E2B | 0,6105 | 0,6110 | +0,0005 | −0,0126 đến +0,0137 | 80 | 81 | 1 | 1 |

- **Cách đọc đã chốt.** Cả ba mô hình rơi vào "không khác có ý nghĩa". Hai mô hình dùng để thử (Qwen3.5-0.8B và Gemma 4 E2B) có $\Delta \ge 0$. Không có dấu hiệu ghi nhớ theo câu chữ trên tập này.
- **Độ nhạy.** Hiệu nhỏ nhất phát hiện được ở mức $0{,}05/3$ với công suất 80% là 0,0226 / 0,0183 / 0,0217. Cận dưới 95% của $\Delta$ là −0,0005 (0.8B) và −0,0126 (Gemma): nếu có tụt vì ghi nhớ thì mức tụt trên tập này khó vượt quá chừng 1,3 điểm phần trăm.
- **Biến thể hỏng.** Mức $r_U \cdot \mathrm{acc}_{\text{gốc}}$ là 0,0433 / 0,0666 / 0,0516 và mức $r_U$ là 0,0845. Không mô hình nào tụt có ý nghĩa nên không phải dùng tới hai mức này để loại trừ; chúng cho biết biến thể hỏng, nếu đều bị trả lời sai, có thể kéo độ chính xác xuống nhiều nhất chừng đó.
- **Gemma không trả lời** 4 câu ở mỗi dạng (2 câu chung); chúng được tính là sai như đã chốt.
- **Xác suất trên đáp án đúng.** Hiệu biến thể trừ gốc: +0,0007 (−0,0025 đến +0,0039) / −0,0047 (−0,0089 đến −0,0005) / −0,0039 (−0,0114 đến +0,0036). Chỉ khoảng của Qwen3.5-4B không chứa 0, chưa hiệu chỉnh cho ba mô hình, và đó là mô hình viết biến thể.
- **Theo môn, năm, dạng câu.** 0/48 ô có ý nghĩa sau Bonferroni. Đề cũ không tụt nhiều hơn đề mới: năm 2017 là −0,0054 / −0,0027 / +0,0027, năm 2023 là +0,0096 / 0,0000 / +0,0096.
- **Trên mẫu soát.** Cả 100 biến thể: $\Delta$ = +0,040 / −0,050 / −0,020; riêng 97 biến thể hợp lệ: +0,041 / −0,041 / −0,010. Khoảng tin cậy rộng, nửa độ rộng từ 0,04 đến 0,06; riêng Qwen3.5-4B mất 5 câu và không được câu nào trong mẫu (p = 0,0625).
- **Thăm dò, không chốt trước.** (a) Bỏ 6 câu có mô hình không trả lời: $\Delta$ = +0,0122 / −0,0048 / 0,0000. (b) Theo ba mức độ giống bản gốc (ít, vừa, nhiều): 0.8B là +0,016 / +0,006 / +0,017; Gemma là −0,013 / +0,010 / +0,005; Qwen3.5-4B là +0,017 / −0,014 / −0,021. Không ô nào có p dưới 0,05.
- **Điều rút ra.** Viết lại đề bài (giữ phương án, đáp án, dạng câu) không làm hai mô hình dùng để thử kém đi. Kết quả này cùng hướng với D2(a), nơi thứ tự phương án gốc cũng không cho lợi thế. Nó không loại trừ việc mô hình nhớ ý của câu hỏi, và chỉ nói về 1 892 câu mà mô hình sinh viết lại được.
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
