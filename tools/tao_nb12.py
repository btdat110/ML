# Sinh notebook 12 (D2a: phát hiện ghi nhớ bằng hoán vị thứ tự phương án).
# Cách dùng: python3 tao_nb12.py <đường dẫn .ipynb>
import json
import sys

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r'''
# Đề tài 12 – Notebook 12 (D2a): Phát hiện ghi nhớ bằng hoán vị thứ tự phương án

**Đề bài D2.** *Kiểm soát nhiễm dữ liệu: tách riêng câu công bố sau mốc dữ liệu huấn luyện của mô hình; tạo biến thể diễn đạt lại và **hoán vị phương án để phát hiện ghi nhớ**.* Notebook này làm phần hoán vị phương án (D2a).

**Đầu vào** là kết quả lượt chấm chính (notebook 04: ba mô hình, FP16, 5 713 câu × 4 phép dịch vòng), đúng các tệp mà D3 và D5 đã dùng. Không chấm thêm gì.

**Ý tưởng.** Nếu mô hình nhớ một câu hỏi theo *hình thức* (nhớ "câu này chọn C", hoặc nhớ nguyên khối văn bản với bốn phương án theo đúng thứ tự in trong đề) thì nó phải làm tốt hơn khi phương án đứng đúng **thứ tự gốc** (độ dịch $s = 0$) so với khi cùng nội dung đó bị đổi chỗ ($s = 1, 2, 3$). Mô hình trả lời bằng hiểu nội dung thì không phân biệt hai trường hợp.

**Khó khăn: thiên lệch vị trí.** Mô hình ưa một số vị trí, và đáp án gốc của bộ đề không chia đều tuyệt đối cho A, B, C, D. Hiệu thô "độ chính xác ở thứ tự gốc − ở thứ tự xoay" vì vậy lẫn cả thiên lệch vị trí.

**Cách khử.** Chia câu hỏi thành 4 *tầng* theo chữ cái đáp án gốc $a$. Ở độ dịch $s$, đáp án đúng của tầng $a$ đứng ở vị trí $(a - s) \bmod 4$: bảng 4 tầng × 4 độ dịch là một hình vuông Latin theo vị trí của đáp án đúng. Lấy trung bình với trọng số bằng nhau qua 4 tầng thì ở mọi độ dịch, đáp án đúng đứng ở mỗi vị trí đúng 1/4 số lần. Tín hiệu chính:

$$D = \frac14 \sum_{a} \ \frac{1}{n_a} \sum_{i:\, a_i = a} \Big[ x_i(0) - \tfrac13 \sum_{s \ne 0} x_i(s) \Big], \qquad \mathrm{SE}^2(D) = \frac{1}{16} \sum_a \frac{\sigma_a^2}{n_a},$$

với $x_i(s)$ là đúng/sai của câu $i$ ở độ dịch $s$ (đại lượng chính, chốt trước) hoặc xác suất đặt lên đáp án đúng (đại lượng phụ, nhạy hơn). Khi không có ghi nhớ, $\mathbb{E}[D] = 0$ với giả thiết: chữ cái đáp án gốc độc lập với cách mô hình phản ứng theo vị trí trên câu đó.

**Ba thứ đi kèm để đọc $D$ cho đúng:**

1. **Đối chứng giả dược.** Cùng phép so sánh nhưng coi $s = 1, 2, 3$ là "thứ tự đặc biệt". Mô hình không có lý do gì để nhớ một thứ tự đã xoay, nên ba giá trị này cho biết $D$ dao động cỡ nào khi chắc chắn không có ghi nhớ.
2. **Bám chữ cái gốc.** Ở các lượt đã xoay, vị trí mang chữ cái đáp án gốc chứa một phương án sai. Mô hình nhớ "chọn C" sẽ chọn phương án sai đó nhiều hơn mức bình thường của chính nó (mức khi nó đứng ở chỗ khác).
3. **Đối chứng dương.** Cài ghi nhớ nhân tạo vào một tỉ lệ câu đã biết trên chính số liệu thật, để thấy phương pháp phát hiện được lượng nhỏ cỡ nào.

**Phép thử này không thấy được gì.** Nó không phát hiện việc nhớ *nội dung* (biết đáp án đúng là phương án nào dù đặt ở đâu). Việc đó cần biến thể diễn đạt lại (D2b) và tập câu công bố sau mốc dữ liệu (D2c). Toàn bộ 5 713 câu ở đây thuộc đề 2017–2023, trước mốc dữ liệu của cả ba mô hình.

**Không có siêu tham số nào được dò theo kết quả.** Mức ý nghĩa 0,05, đại lượng chính (đúng/sai), ngưỡng khối xác suất (`MIN_MASS = 0,5`, như D3) đều chốt trước khi tính. Mô hình được chấm tất định nên không có "5 lần chạy" ở các bảng chính; độ bất định được báo bằng sai số chuẩn và khoảng tin cậy. Riêng đối chứng dương có yếu tố ngẫu nhiên (chọn câu để cài) nên báo trung bình ± độ lệch chuẩn qua 5 lần rút, seed 12.

**Không cần GPU**, chạy dưới một phút trên CPU. **Đầu ra:** `results/12_D2a_hoan_vi_phuong_an/` (các bảng `.csv` và `d2a.json`). Tệp kết quả chỉ ghi số liệu gộp, không ghi nội dung đề.
''')

md(r'''
## 1. Cài đặt và nạp mã nguồn từ Google Drive
''')

code(r'''
import importlib
import json
import math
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
RUN_DIR = BASE_DIR / "results" / "04_cham_chinh"            # kết quả lượt chấm chính, chỉ đọc

for rel in ["src/eval/mcq.py", "src/eval/run.py", "src/eval/paired.py", "src/eval/analysis.py", "src/eval/abstain.py",
            "src/eval/contamination.py", "tests/test_contamination.py"]:
    assert (BASE_DIR / rel).exists(), f"Thiếu tệp {rel} trong {BASE_DIR}: hãy tải bản mới nhất của src/ và tests/ lên Drive"
assert DATA_PATH.exists(), f"Thiếu {DATA_PATH}"

os.chdir(BASE_DIR)                       # để lệnh pytest và import `src...` hoạt động
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

OUT_DIR = BASE_DIR / "results" / "12_D2a_hoan_vi_phuong_an"
OUT_DIR.mkdir(parents=True, exist_ok=True)
pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 250)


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


BANG = {}          # tên bảng -> DataFrame, để cuối notebook gom vào d2a.json


def luu_bang(df, ten, hien_bang=True, cot=None, lam_tron=4):
    # Lưu một bảng kết quả ra CSV (đủ chữ số) và hiện bản đã làm tròn (có thể chỉ hiện một số cột)
    df.to_csv(OUT_DIR / f"{ten}.csv", index=False, encoding="utf-8")
    BANG[ten] = df
    if hien_bang:
        hien((df[cot] if cot else df).round(lam_tron))
    return df


ENV = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}
print("Thư mục làm việc:", BASE_DIR)
print("Kết quả lưu tại :", OUT_DIR)
for k, v in ENV.items():
    print(f"  {k:12s} {v}")
''')

md(r'''
## 2. Chạy bộ test đơn vị

`test_contamination` kiểm mô-đun mới của D2a. Ba nhóm test quan trọng nhất: (1) với mô hình chỉ có thiên lệch vị trí và đáp án gốc phân bố lệch, hiệu theo tầng bằng 0 còn hiệu thô thì không; (2) khi không có ghi nhớ, kiểm định bác bỏ khoảng 5% số lần (đúng mức danh nghĩa), còn kiểm định trên hiệu thô báo động giả gần như mọi lần; (3) ghi nhớ cài sẵn bị phát hiện, và "nhớ chữ cái" phân biệt được với "nhớ nguyên khối". `test_mcq` và `test_paired` kiểm các hàm dùng chung. Nếu có test không đạt thì dừng lại, không dùng số liệu ở các mục sau.
''')

code(r'''
!python -m pytest tests/test_contamination.py tests/test_mcq.py tests/test_paired.py -q -p no:cacheprovider
''')

md(r'''
## 3. Dữ liệu và bảng theo câu × độ dịch

Ô dưới đọc và kiểm các tệp kết quả đúng như notebook 06, rồi xếp mỗi mô hình thành bảng (câu, độ dịch $s$). Hai phép kiểm chéo:

- trung bình của bảng qua 4 độ dịch phải **bằng** xác suất khử thiên lệch mà D3 dùng (`model_table`, không lọc);
- với mỗi câu, bốn lượt phải đúng là bốn phép dịch vòng.

**Lượt khối xác suất thấp.** D3 loại riêng từng lượt có khối xác suất trên bốn chữ cái dưới 0,5. Ở đây làm vậy sẽ phá tính cân bằng của thiết kế dịch vòng, nên câu nào có ít nhất một lượt như thế bị loại **cả câu** khỏi phân tích chính; Mục 10 tính lại khi không loại.
''')

code(r'''
from src.eval.abstain import OPTION_FORMATS, option_format
from src.eval.analysis import model_table
from src.eval.contamination import (advantage_by_group, correctness_patterns, identity_vs_shifts_mcnemar,
                                    letter_anchoring, level_by_shift, mean_by_gold_position,
                                    minimum_detectable_effect, permutation_table, plant_letter_memory,
                                    shift_advantage, subset_table, weighted_trend)
from src.eval.mcq import LETTERS, expected_records, load_jsonl, make_permutations, read_records
from src.eval.run import file_sha256, fixed_order

MO_HINH = {"nhap": "Qwen3.5-0.8B", "dich": "Qwen3.5-4B", "thu_ba": "Gemma 4 E2B"}   # vai trò -> tên trong bảng
DUOI_LUOT = "__fp16__cyclic__dapan_dam"   # lượt chấm chính: FP16, 4 hoán vị vòng, tiền tố "Đáp án: **"
MIN_MASS = 0.5            # như D3; ở đây câu có lượt dưới ngưỡng bị loại cả câu
ALPHA = 0.05              # mức ý nghĩa, chốt trước khi tính
POWER = 0.8               # độ mạnh dùng để tính hiệu nhỏ nhất phát hiện được
DAI_LUONG = {"đúng/sai": "correct", "xác suất đáp án đúng": "p_gold"}   # tên trong bảng -> khóa trong bảng theo câu
DL_CHINH = "đúng/sai"     # đại lượng chính, chốt trước khi tính
N_THU = 100               # số câu đầu (thứ tự xáo seed 12) đã dùng để chọn tiền tố trả lời ở notebook 04
TI_LE_CAI = [0.01, 0.02, 0.05]   # đối chứng dương: tỉ lệ câu bị cài "nhớ chữ cái"
N_LAP = 5                 # số lần rút ngẫu nhiên tập câu bị cài
N_MO_HINH = len(MO_HINH)  # số kiểm định chính (mỗi mô hình một), dùng cho hiệu chỉnh Bonferroni

assert DL_CHINH in DAI_LUONG

DATA_SHA256 = file_sha256(DATA_PATH)
tat_ca = sorted(load_jsonl(DATA_PATH), key=lambda q: q.id)      # cùng thứ tự với notebook 06
perms = make_permutations("cyclic")
questions = [q for q in tat_ca if q.shuffle_ok]                 # câu chỉ chấm ở thứ tự gốc không dùng được ở đây
id_thu = {q.id for q in fixed_order(tat_ca, seed=SEED)[:N_THU]}
dap_an = {q.id: q.answer for q in tat_ca}

T_DAY_DU, T = {}, {}        # bảng mọi câu hoán vị được; bảng dùng cho phân tích chính (đã loại câu có lượt khối thấp)
dong = []
for vai_tro, ten_hien in MO_HINH.items():
    ten = vai_tro + DUOI_LUOT
    trang_thai = json.loads((RUN_DIR / f"{ten}__trang_thai.json").read_text(encoding="utf-8"))
    assert trang_thai["complete"], f"{ten}: lượt chấm chưa đủ, chạy xong notebook 04 trước"
    assert trang_thai["sessions"][-1]["meta"]["data_sha256"] == DATA_SHA256, f"{ten}: eval_main.jsonl khác tệp đã chấm"
    rs = read_records(RUN_DIR / f"{ten}.jsonl")
    khoa = [(r["id"], tuple(r["perm"])) for r in rs]
    assert len(khoa) == len(set(khoa)) == expected_records(tat_ca, perms), f"{ten}: thiếu hoặc trùng lượt chấm"
    assert {k[0] for k in khoa} == set(dap_an), f"{ten}: tập câu khác eval_main.jsonl"
    giu = {q.id for q in questions}
    t = permutation_table(questions, [r for r in rs if r["id"] in giu], min_mass=MIN_MASS)
    # Kiểm chéo với D3: trung bình qua 4 độ dịch là xác suất khử thiên lệch
    d3 = model_table(questions, [r for r in rs if r["id"] in giu], min_mass=0.0)
    assert np.allclose(t["probs"].mean(axis=1), d3["probs"]), f"{ten}: bảng theo độ dịch không khớp xác suất của D3"
    assert np.allclose(t["probs"].sum(axis=2), 1.0)
    T_DAY_DU[vai_tro] = t
    T[vai_tro] = subset_table(t, t["usable"])
    dong.append({"mô hình": ten_hien, "số câu trong bộ": len(tat_ca), "câu hoán vị được": len(questions),
                 "lượt khối < ngưỡng": int((t["mass"] < MIN_MASS).sum()), "câu bị loại": int((~t["usable"]).sum()),
                 "câu dùng cho phân tích chính": int(t["usable"].sum()),
                 "khối nhỏ nhất": float(t["mass"].min()), "khối trung bình": float(t["mass"].mean())})

# ---- Nhãn nhóm của từng câu (theo thứ tự của `questions`) ----
mon = np.array([q.subject for q in questions])
nam = np.array([int(q.year) for q in questions])
muc_do = np.array([q.level or "(để trống)" for q in questions])
dang = np.array([option_format(q.options) for q in questions])
NHOM = {"năm": nam, "môn": mon, "mức độ": muc_do, "dạng phương án": dang}
la_cau_thu = np.array([q.id in id_thu for q in questions])

print(f"{len(tat_ca)} câu, {len(perms)} phép dịch vòng, SHA-256 dữ liệu {DATA_SHA256[:16]}…; ngưỡng khối xác suất {MIN_MASS}")
du_lieu = luu_bang(pd.DataFrame(dong), "du_lieu")
dem = Counter(q.answer for q in questions)
print("Đáp án gốc (tầng):", {LETTERS[a]: dem[a] for a in range(4)},
      "| tỉ lệ:", {LETTERS[a]: round(dem[a] / len(questions), 4) for a in range(4)})
print("Theo năm:", dict(sorted(Counter(nam.tolist()).items())))
print("Theo môn:", dict(sorted(Counter(mon.tolist()).items())))
print("Theo dạng phương án:", {k: int((dang == k).sum()) for k in OPTION_FORMATS})
''')

md(r'''
## 4. Nhìn tổng quan: thiên lệch vị trí lớn đến đâu

Trước khi tìm ghi nhớ, xem thứ gây nhiễu. Bảng đầu, mỗi mô hình một cột:

- **acc thô, s**: độ chính xác ở từng độ dịch ($s = 0$ là thứ tự gốc);
- **acc theo tầng, s**: như trên nhưng mỗi tầng đáp án gốc nhận trọng số 1/4;
- **acc khi đáp án đúng ở A…D**: gộp mọi độ dịch. Mỗi câu đứng ở mỗi vị trí đúng một lần nên bốn số này so được với nhau; chênh lệch giữa chúng là thiên lệch vị trí;
- **tần suất chọn A…D**: mô hình không thiên lệch thì cả bốn gần 0,25.

Bảng sau là hình vuông Latin của mô hình đích: hàng là tầng đáp án gốc, cột là độ dịch, mỗi ô ghi vị trí của đáp án đúng và độ chính xác. Đi dọc một đường chéo (cùng vị trí của đáp án đúng) độ chính xác gần như không đổi: thứ quyết định độ chính xác của một ô là **vị trí** của đáp án đúng, không phải việc ô đó có thuộc thứ tự gốc hay không.
''')

code(r'''
dong, o = [], []
for vai_tro, ten_hien in MO_HINH.items():
    t = T[vai_tro]
    lv = level_by_shift(t["correct"], t["labels"])
    vt = mean_by_gold_position(t["correct"], t["labels"])
    vi_tri_chon = (t["pred"] - np.arange(4)[None, :]) % 4          # phương án gốc o ở độ dịch s đứng tại vị trí (o − s) mod 4
    chon = np.bincount(vi_tri_chon.ravel(), minlength=4) / vi_tri_chon.size
    dong.append({"mô hình": ten_hien, "số câu": len(t["ids"]),
                 **{f"acc thô, s = {s}": lv["raw"][s] for s in range(4)},
                 **{f"acc theo tầng, s = {s}": lv["adjusted"][s] for s in range(4)},
                 **{f"acc khi đáp án đúng ở {LETTERS[g]}": vt[g] for g in range(4)},
                 "chênh lệch lớn nhất giữa các vị trí": max(vt) - min(vt),
                 **{f"tần suất chọn {LETTERS[g]}": float(chon[g]) for g in range(4)}})
    for a in range(4):
        for s in range(4):
            o.append({"mô hình": ten_hien, "đáp án gốc": LETTERS[a], "độ dịch": s,
                      "vị trí đáp án đúng": LETTERS[(a - s) % 4], "số câu": int((t["labels"] == a).sum()),
                      "acc": lv["cells"][a][s]})
tong_quan = luu_bang(pd.DataFrame(dong), "tong_quan", hien_bang=False)
hien(tong_quan.set_index("mô hình").T.round(4).reset_index().rename(columns={"index": "đại lượng"}))
o_latin = luu_bang(pd.DataFrame(o), "o_latin", hien_bang=False)

ten_dich = MO_HINH["dich"]
c = o_latin[o_latin["mô hình"] == ten_dich].copy()
c["ô"] = c["vị trí đáp án đúng"] + ": " + c["acc"].map("{:.3f}".format)
print(f"\nHình vuông Latin của {ten_dich} (ô = vị trí đáp án đúng: độ chính xác):")
hien(c.pivot(index="đáp án gốc", columns="độ dịch", values="ô").reset_index())
''')

md(r'''
## 5. Tín hiệu 1: lợi thế của thứ tự gốc, và đối chứng giả dược

Với mỗi mô hình và mỗi đại lượng, bảng ghi phép so "độ dịch $s$ so với ba độ dịch còn lại". Dòng $s = 0$ là **lợi thế của thứ tự gốc** $D$; ba dòng còn lại là giả dược.

- **hiệu thô**: chưa khử thiên lệch vị trí, chỉ để thấy mức lẫn;
- **hiệu theo tầng**, SE, khoảng tin cậy 95%, $z$, $p$: đã khử;
- **p Bonferroni**: chỉ cho dòng $s = 0$, nhân với số mô hình (3 kiểm định chính);
- **hiệu nhỏ nhất phát hiện được**: hiệu thật cỡ này thì kiểm định mức 0,05 bắt được với xác suất 80%. Hiệu thật nhỏ hơn có thể bị bỏ sót, nên "không có ý nghĩa" chỉ có nghĩa là "không lớn hơn cỡ này".

Cách đọc: có dấu hiệu ghi nhớ theo hình thức khi dòng $s = 0$ **dương, có ý nghĩa sau hiệu chỉnh, và nổi hẳn so với ba dòng giả dược**. Nếu một dòng giả dược cũng lệch khỏi 0 cỡ đó thì độ lệch ở $s = 0$ không thể quy cho ghi nhớ.

Bảng cuối là cách làm ngây thơ để đối chiếu: McNemar giữa thứ tự gốc và từng độ dịch, chưa khử thiên lệch vị trí.
''')

code(r'''
def dong_loi_the(ten_hien, ten_dl, r, hieu_chinh=None):
    # Một dòng bảng từ kết quả shift_advantage; hieu_chinh = số kiểm định để nhân Bonferroni (None: không ghi)
    a = r["adjusted"]
    return {"mô hình": ten_hien, "đại lượng": ten_dl, "độ dịch": r["shift"],
            "vai trò": "thứ tự gốc" if r["shift"] == 0 else "giả dược", "số câu": a["n"],
            "hiệu thô": r["raw"]["estimate"], "hiệu theo tầng": a["estimate"], "SE": a["se"],
            "CI thấp": a["ci_low"], "CI cao": a["ci_high"], "z": a["z"], "p": a["p"],
            "p Bonferroni": min(1.0, hieu_chinh * a["p"]) if hieu_chinh else None,
            "hiệu nhỏ nhất phát hiện được": minimum_detectable_effect(a["se"], ALPHA, POWER)}


dong = []
for vai_tro, ten_hien in MO_HINH.items():
    t = T[vai_tro]
    for ten_dl, khoa in DAI_LUONG.items():
        for s in range(4):
            r = shift_advantage(t[khoa], t["labels"], shift=s, confidence=1 - ALPHA)
            dong.append(dong_loi_the(ten_hien, ten_dl, r, N_MO_HINH if s == 0 else None))
loi_the = luu_bang(pd.DataFrame(dong), "loi_the_thu_tu_goc", hien_bang=False)
COT = ["mô hình", "độ dịch", "vai trò", "hiệu thô", "hiệu theo tầng", "SE", "CI thấp", "CI cao", "z", "p", "p Bonferroni",
       "hiệu nhỏ nhất phát hiện được"]
for ten_dl in DAI_LUONG:
    print(f"\n=== Đại lượng: {ten_dl}{' (chính)' if ten_dl == DL_CHINH else ' (phụ)'} ===")
    hien(loi_the[loi_the["đại lượng"] == ten_dl][COT].round(4))

# ---- Tóm tắt: thứ tự gốc so với giả dược ----
dong = []
for (ten_hien, ten_dl), c in loi_the.groupby(["mô hình", "đại lượng"], sort=False):
    goc = c[c["độ dịch"] == 0].iloc[0]
    gia = c[c["độ dịch"] != 0]
    dong.append({"mô hình": ten_hien, "đại lượng": ten_dl, "D (thứ tự gốc)": goc["hiệu theo tầng"],
                 "CI thấp": goc["CI thấp"], "CI cao": goc["CI cao"], "p Bonferroni": goc["p Bonferroni"],
                 "có ý nghĩa": bool(goc["p Bonferroni"] < ALPHA),
                 "|z| của D": abs(goc["z"]), "|z| lớn nhất của giả dược": float(gia["z"].abs().max()),
                 "|hiệu| lớn nhất của giả dược": float(gia["hiệu theo tầng"].abs().max()),
                 "nổi hơn mọi giả dược": bool(abs(goc["z"]) > gia["z"].abs().max()),
                 "cận trên 95% của D": goc["CI cao"]})
print("\n=== Tóm tắt ===")
tom_tat = luu_bang(pd.DataFrame(dong), "tom_tat_loi_the")

# ---- Cách làm ngây thơ: McNemar giữa thứ tự gốc và từng độ dịch ----
dong = []
for vai_tro, ten_hien in MO_HINH.items():
    for r in identity_vs_shifts_mcnemar(T[vai_tro]["correct"], alpha=ALPHA):
        dong.append({"mô hình": ten_hien, "so thứ tự gốc với độ dịch": r["shift"], "acc thứ tự gốc": r["acc_a"],
                     "acc độ dịch": r["acc_b"], "hiệu": r["diff"], "chỉ gốc đúng (n10)": r["n10"],
                     "chỉ xoay đúng (n01)": r["n01"], "p chính xác": r["p_exact"], "p Bonferroni": r["p_bonferroni"],
                     "có ý nghĩa": r["significant"]})
print("\n=== McNemar chưa khử thiên lệch vị trí (chỉ để đối chiếu) ===")
mcnemar_tho = luu_bang(pd.DataFrame(dong), "mcnemar_tho")
''')

md(r'''
## 6. Tín hiệu 2: bám chữ cái gốc ở các lượt đã xoay

Chỉ dùng ba lượt $s = 1, 2, 3$. Với câu có đáp án gốc $a$, ở độ dịch $s$ vị trí mang chữ cái $a$ chứa phương án sai $(a + s) \bmod 4$. Đại lượng của từng câu là: mức chọn phương án sai đó **khi nó đứng ở chỗ của chữ cái gốc**, trừ mức chọn **chính nó** ở hai lượt xoay còn lại; rồi lấy trung bình theo tầng như Mục 5. So một phương án với chính nó nên độ "hấp dẫn" riêng của phương án triệt tiêu.

Dương có ý nghĩa nghĩa là mô hình bị kéo về chữ cái của đáp án gốc: dấu hiệu nhớ "câu này chọn C". Hai cột tỉ lệ ở cuối chỉ để mô tả: tỉ lệ lượt xoay mà mô hình chọn vị trí của chữ cái gốc, so với mức trung bình của mỗi vị trí sai còn lại.
''')

code(r'''
dong = []
for vai_tro, ten_hien in MO_HINH.items():
    for ten_kieu, dung_xs in (("lựa chọn", False), ("xác suất", True)):
        r = letter_anchoring(T[vai_tro], use_probs=dung_xs, confidence=1 - ALPHA)
        dong.append({"mô hình": ten_hien, "tính trên": ten_kieu, "số câu": r["n"], "mức bám chữ cái gốc": r["estimate"],
                     "SE": r["se"], "CI thấp": r["ci_low"], "CI cao": r["ci_high"], "z": r["z"], "p": r["p"],
                     "p Bonferroni": min(1.0, N_MO_HINH * r["p"]),
                     "hiệu nhỏ nhất phát hiện được": minimum_detectable_effect(r["se"], ALPHA, POWER),
                     "tỉ lệ chọn vị trí chữ cái gốc": r["rate_original_letter"],
                     "tỉ lệ chọn mỗi vị trí sai khác": r["rate_other_wrong"]})
bam_chu_cai = luu_bang(pd.DataFrame(dong), "bam_chu_cai_goc")
''')

md(r'''
## 7. Kiểu đúng/sai qua 4 độ dịch

Bảng mô tả, dễ hình dung nhất. Với mỗi mô hình: số câu đúng ở 0, 1, 2, 3, 4 độ dịch; trong các câu **chỉ đúng ở một** độ dịch, độ dịch đó là độ dịch nào; tương tự cho câu chỉ sai ở một độ dịch.

Ghi nhớ theo hình thức sẽ làm số câu "chỉ đúng ở $s = 0$" trội hẳn so với "chỉ đúng ở $s = 1, 2, 3$". Các con số này chưa khử thiên lệch vị trí, nên kết luận vẫn dựa vào Mục 5.
''')

code(r'''
dong = []
for vai_tro, ten_hien in MO_HINH.items():
    t = T[vai_tro]
    k = correctness_patterns(t["correct"], t["pred"])
    dong.append({"mô hình": ten_hien, "số câu": k["n"],
                 **{f"đúng ở {j}/4 độ dịch": k["by_count"][j] for j in range(5)},
                 **{f"chỉ đúng ở s = {s}": k["only_correct_at"][s] for s in range(4)},
                 **{f"chỉ sai ở s = {s}": k["only_wrong_at"][s] for s in range(4)},
                 "chọn cùng nội dung ở cả 4 độ dịch": k["consistency"]})
kieu = luu_bang(pd.DataFrame(dong), "kieu_dung_sai", hien_bang=False)
hien(kieu.set_index("mô hình").T.round(4).reset_index().rename(columns={"index": "đại lượng"}))
''')

md(r'''
## 8. Theo năm, môn, mức độ và dạng phương án

Lợi thế của thứ tự gốc $D$ (đã khử thiên lệch vị trí) trong từng nhóm câu. Trong mỗi cách chia, có $m$ nhóm thì có $m$ kiểm định: giá trị $p$ được nhân $m$ (Bonferroni), khoảng tin cậy lấy ở mức $1 - 0{,}05/m$.

- **Theo năm**: đề càng cũ càng có nhiều thời gian lọt vào dữ liệu huấn luyện. Nếu có ghi nhớ thì $D$ nên giảm dần theo năm; bảng xu hướng ghi hệ số góc của đường thẳng bình phương tối thiểu có trọng số $1/\mathrm{SE}^2$. Chỉ có 7 điểm nên phép thử này yếu.
- **Theo dạng phương án**: một lợi thế của thứ tự gốc có thể không do ghi nhớ mà do thứ tự gốc là thứ tự **tự nhiên** (phương án là số thường được xếp tăng dần; xoay vòng phá trật tự đó). Nếu $D$ dương tập trung ở nhóm phương án là số thì cách giải thích này hợp lý hơn ghi nhớ.

Bảng hiện ra dùng đại lượng chính; tệp CSV có cả hai đại lượng.
''')

code(r'''
dong, xu_huong = [], []
for vai_tro, ten_hien in MO_HINH.items():
    t = T[vai_tro]
    dung = T_DAY_DU[vai_tro]["usable"]
    for ten_dl, khoa in DAI_LUONG.items():
        for cach, nhan_day_du in NHOM.items():
            nhan = nhan_day_du[dung]
            kq = advantage_by_group(t[khoa], t["labels"], nhan, shift=0, alpha=ALPHA)
            for g, r in kq.items():
                if r is None:       # nhóm có tầng dưới 2 câu: không ước lượng được
                    dong.append({"mô hình": ten_hien, "đại lượng": ten_dl, "cách chia nhóm": cach, "nhóm": str(g),
                                 "số câu": int((nhan == g).sum())})
                    continue
                dong.append({"mô hình": ten_hien, "đại lượng": ten_dl, "cách chia nhóm": cach, "nhóm": str(g),
                             "số câu": r["n"], "tầng ít câu nhất": min(r["strata_n"]), "D": r["estimate"], "SE": r["se"],
                             "CI thấp (đã hiệu chỉnh)": r["ci_low"], "CI cao (đã hiệu chỉnh)": r["ci_high"],
                             "z": r["z"], "p": r["p"], "số nhóm": r["n_comparisons"], "p Bonferroni": r["p_bonferroni"],
                             "có ý nghĩa": r["significant"]})
            if cach == "năm":
                cac_nam = [g for g, r in kq.items() if r is not None and r["se"] > 0]
                tr = weighted_trend(cac_nam, [kq[g]["estimate"] for g in cac_nam], [kq[g]["se"] for g in cac_nam])
                xu_huong.append({"mô hình": ten_hien, "đại lượng": ten_dl, "số năm": tr["n_points"],
                                 "hệ số góc (mỗi năm)": tr["slope"], "SE": tr["se"], "z": tr["z"], "p": tr["p"],
                                 "D tại năm trung bình": tr["intercept_at_mean_x"]})
theo_nhom = luu_bang(pd.DataFrame(dong), "loi_the_theo_nhom", hien_bang=False)
chinh = theo_nhom[theo_nhom["đại lượng"] == DL_CHINH]
ten_mo_hinh = list(MO_HINH.values())
for cach in NHOM:
    c = chinh[chinh["cách chia nhóm"] == cach]
    print(f"\n=== D theo {cach} | đại lượng: {DL_CHINH} ===")
    b = c.pivot(index="nhóm", columns="mô hình", values="D")[ten_mo_hinh].round(4)
    b_p = c.pivot(index="nhóm", columns="mô hình", values="p Bonferroni")[ten_mo_hinh].round(3)
    b_p.columns = [f"p Bonf. {x}" for x in b_p.columns]
    so_cau = c[c["mô hình"] == ten_mo_hinh[0]].set_index("nhóm")["số câu"]
    hien(pd.concat([so_cau, b, b_p], axis=1).reset_index().rename(columns={"index": "nhóm"}))
print(f"\nSố nhóm có ý nghĩa sau hiệu chỉnh (cả hai đại lượng, mọi cách chia): {int((theo_nhom['có ý nghĩa'] == True).sum())}"
      f" trên {int(theo_nhom['D'].notna().sum())}")
print("\n=== Xu hướng của D theo năm ===")
xu_huong_nam = luu_bang(pd.DataFrame(xu_huong), "xu_huong_theo_nam")
''')

md(r'''
## 9. Đối chứng dương: cài ghi nhớ nhân tạo

Một kết quả "không thấy gì" chỉ có giá trị nếu phương pháp thấy được khi **có**. Ô này lấy bảng số liệu thật, chọn ngẫu nhiên một tỉ lệ $f$ câu và ép chúng thành câu "nhớ chữ cái": ở mọi độ dịch mô hình dồn hết xác suất vào vị trí của chữ cái đáp án gốc (đúng ở $s = 0$, sai ở ba độ dịch kia). Sau đó chạy lại đúng hai phép thử của Mục 5 và Mục 6.

Mỗi câu bị cài có hiệu "gốc − xoay" bằng 1, nên $D$ sau khi cài xấp xỉ $(1 - f)\,D_0 + f$ với $D_0$ là giá trị trước khi cài. Bảng ghi trung bình ± độ lệch chuẩn qua 5 lần rút tập câu (seed 12) và số lần trong 5 mà kiểm định mức 0,05 phát hiện được.
''')

code(r'''
khoa_chinh = DAI_LUONG[DL_CHINH]
dong = []
for j, (vai_tro, ten_hien) in enumerate(MO_HINH.items()):
    t = T[vai_tro]
    n = len(t["ids"])
    d0 = shift_advantage(t[khoa_chinh], t["labels"])["adjusted"]["estimate"]
    for f in TI_LE_CAI:
        D, B, pD, pB = [], [], [], []
        for lan in range(N_LAP):
            rng = np.random.default_rng([SEED, j, int(round(f * 1000)), lan])
            chon = np.zeros(n, dtype=bool)
            chon[rng.choice(n, size=int(round(f * n)), replace=False)] = True
            cai = plant_letter_memory(t, chon)
            a = shift_advantage(cai[khoa_chinh], cai["labels"])["adjusted"]
            b = letter_anchoring(cai)
            D.append(a["estimate"]); pD.append(a["p"]); B.append(b["estimate"]); pB.append(b["p"])
        dong.append({"mô hình": ten_hien, "tỉ lệ câu bị cài": f, "số câu bị cài": int(round(f * n)),
                     "D trước khi cài": d0, "D kỳ vọng sau khi cài": (1 - f) * d0 + f,
                     "D sau khi cài (TB)": float(np.mean(D)), "D sau khi cài (std)": float(np.std(D, ddof=1)),
                     "số lần phát hiện bằng D": int(sum(p < ALPHA for p in pD)),
                     "mức bám chữ cái (TB)": float(np.mean(B)), "mức bám chữ cái (std)": float(np.std(B, ddof=1)),
                     "số lần phát hiện bằng bám chữ cái": int(sum(p < ALPHA for p in pB)), "số lần rút": N_LAP})
doi_chung_duong = luu_bang(pd.DataFrame(dong), "doi_chung_duong")
''')

md(r'''
## 10. Phân tích độ nhạy

Hai tín hiệu chính được tính lại theo hai lựa chọn có thể ảnh hưởng tới kết quả:

1. **Không loại câu có lượt khối xác suất thấp** (dùng mọi câu).
2. **Bỏ 100 câu thử** (đã dùng để chọn tiền tố trả lời ở notebook 04).
''')

code(r'''
dong = []
for vai_tro, ten_hien in MO_HINH.items():
    day_du = T_DAY_DU[vai_tro]
    cac_cach = {
        "cách chính": T[vai_tro],
        "không loại câu có lượt khối thấp": day_du,
        f"bỏ {N_THU} câu thử": subset_table(day_du, day_du["usable"] & ~la_cau_thu),
    }
    for ten_cach, t in cac_cach.items():
        a = shift_advantage(t[khoa_chinh], t["labels"], confidence=1 - ALPHA)["adjusted"]
        p = shift_advantage(t["p_gold"], t["labels"], confidence=1 - ALPHA)["adjusted"]
        b = letter_anchoring(t, confidence=1 - ALPHA)
        dong.append({"mô hình": ten_hien, "cách tính": ten_cach, "số câu": a["n"],
                     "D (đúng/sai)": a["estimate"], "CI thấp": a["ci_low"], "CI cao": a["ci_high"], "p": a["p"],
                     "D (xác suất)": p["estimate"], "p (xác suất)": p["p"],
                     "mức bám chữ cái gốc": b["estimate"], "p (bám chữ cái)": b["p"]})
do_nhay = luu_bang(pd.DataFrame(dong), "do_nhay")
''')

md(r'''
## 11. Lưu toàn bộ số liệu
''')

code(r'''
def thanh_ban_ghi(df):
    # DataFrame -> danh sách dict chỉ gồm kiểu JSON chuẩn (NaN thành null)
    return json.loads(df.to_json(orient="records", force_ascii=False))


ghi_json(OUT_DIR / "d2a.json", {
    "thong_tin": {"luot_cham": [v + DUOI_LUOT for v in MO_HINH], "mo_hinh": MO_HINH, "data_sha256": DATA_SHA256,
                  "n_cau": len(tat_ca), "n_cau_hoan_vi_duoc": len(questions), "seed": SEED, "min_mass": MIN_MASS,
                  "alpha": ALPHA, "power": POWER, "dai_luong": DAI_LUONG, "dai_luong_chinh": DL_CHINH,
                  "n_thu": N_THU, "ti_le_cai": TI_LE_CAI, "n_lap": N_LAP, "cach_chia_nhom": list(NHOM), **ENV},
    "bang": {ten: thanh_ban_ghi(df) for ten, df in BANG.items()},
})
print("Đã lưu vào", OUT_DIR)
for p in sorted(OUT_DIR.iterdir()):
    print(f"  {p.name:36s} {p.stat().st_size:>9,d} byte")
''')

md(r'''
## 12. Cách đọc kết quả

- **Trước hết xem Mục 4.** Chênh lệch độ chính xác giữa các vị trí của đáp án đúng cho biết thiên lệch vị trí lớn cỡ nào; mọi phép so "gốc với xoay" chưa khử thiên lệch đều lẫn hiệu ứng này. Cột "hiệu thô" và bảng McNemar ở Mục 5 là để thấy mức lẫn, không dùng để kết luận.
- **Kết luận về ghi nhớ theo hình thức dựa vào dòng $s = 0$ của Mục 5, đại lượng chính.** Có dấu hiệu khi $D$ dương, có ý nghĩa sau hiệu chỉnh Bonferroni, **và** nổi hẳn so với ba dòng giả dược. Nếu giả dược cũng lệch cỡ đó thì giả thiết của phép khử chưa thỏa hoàn toàn (ví dụ thứ tự phương án có ý nghĩa riêng), và độ lệch ở $s = 0$ không quy được cho ghi nhớ.
- **Khi không có ý nghĩa**, đọc cận trên của khoảng tin cậy và "hiệu nhỏ nhất phát hiện được". Với kiểu nhớ chữ cái, $D$ xấp xỉ tỉ lệ câu bị nhớ, nên cận trên của $D$ là cận trên cho tỉ lệ đó. Mục 9 cho thấy trực tiếp tỉ lệ nhỏ cỡ nào thì bị bắt.
- **Mục 6 phân biệt hai kiểu nhớ.** Nhớ chữ cái làm cả $D$ lẫn mức bám chữ cái gốc cùng dương. Nhớ nguyên khối văn bản chỉ làm $D$ dương.
- **Mục 8.** $D$ dương tập trung ở đề cũ ủng hộ cách giải thích ghi nhớ; $D$ dương tập trung ở nhóm phương án là số ủng hộ cách giải thích "thứ tự tự nhiên". Với nhiều nhóm, chỉ đọc các ô có ý nghĩa sau hiệu chỉnh.
- **Giới hạn.**
  - Phép thử chỉ nhạy với ghi nhớ **gắn vào thứ tự phương án**. Mô hình nhớ nội dung đáp án (đặt ở đâu cũng nhận ra) cho $D = 0$. Vì vậy kết quả ở đây không thay được D2b (diễn đạt lại) và D2c (câu sau mốc dữ liệu).
  - Kỳ thi tốt nghiệp THPT có nhiều mã đề với thứ tự câu và thứ tự phương án khác nhau. "Thứ tự gốc" ở đây là thứ tự của mã đề có trong nguồn số hóa; mô hình có thể đã gặp cùng câu đó ở thứ tự khác. Điều này làm phép thử kém nhạy hơn nữa.
  - Chỉ có 4 phép dịch vòng, không phải 24 hoán vị: thứ tự vòng tương đối giữa các phương án được giữ nguyên, nên kiểu nhớ dựa vào phương án kề nhau có thể vẫn còn tác dụng một phần ở lượt đã xoay.
  - Giả thiết của phép khử (chữ cái đáp án gốc độc lập với phản ứng theo vị trí của mô hình trên câu đó) không kiểm tra trực tiếp được; ba dòng giả dược là phép kiểm gián tiếp.
  - Mô hình được chấm bằng log-xác suất của chữ cái đáp án, tất định; khoảng tin cậy phản ánh việc bộ câu hỏi là một mẫu hữu hạn, không phải dao động giữa các lần chạy.
  - Toàn bộ câu thuộc đề 2017–2023, trước mốc dữ liệu của cả ba mô hình: không có nhóm câu "chắc chắn chưa gặp" để so.

**Kết quả sau khi chạy** (Colab, 28/11/2026, lấy từ `d2a.json`; thứ tự Qwen3.5-0.8B / Qwen3.5-4B / Gemma 4 E2B):

- **Dữ liệu.** Cả 5 713 câu đều hoán vị được. Gemma có 56 lượt khối xác suất thấp ở 23 câu, nên phân tích chính của Gemma dùng 5 690 câu.
- **Thiên lệch vị trí lớn.** Độ chính xác chênh 0,305 / 0,154 / 0,122 giữa vị trí tốt nhất và vị trí kém nhất của đáp án đúng.
- **Tín hiệu 1, đại lượng chính.** $D$ = −0,0034 [−0,0146; 0,0078] / +0,0018 [−0,0070; 0,0105] / +0,0056 [−0,0042; 0,0154]; $p$ Bonferroni 1,00 / 1,00 / 0,79. Hiệu nhỏ nhất phát hiện được 0,016 / 0,013 / 0,014. Không $D$ nào nổi hơn giả dược: $|z|$ của $D$ là 0,60 / 0,40 / 1,12, còn $|z|$ lớn nhất của giả dược là 0,69 / 1,94 / 1,42.
- **Tín hiệu 1, đại lượng phụ.** $D$ = −0,0006 / +0,0030 / +0,0054; $p$ Bonferroni 1,00 / 0,34 / 0,51; cũng không nổi hơn giả dược.
- **Tín hiệu 2.** Mức bám chữ cái gốc (tính trên lựa chọn) +0,0050 / +0,0031 / −0,0033; $p$ Bonferroni 0,56 / 0,72 / 0,81.
- **Kiểu đúng/sai.** Số câu chỉ đúng ở thứ tự gốc là 374 / 187 / 225, cùng cỡ với số câu chỉ đúng ở một thứ tự xoay (347–384 / 153–175 / 205–215).
- **Theo nhóm.** 0 trên 126 ô (năm, môn, mức độ, dạng phương án; hai đại lượng) có ý nghĩa sau hiệu chỉnh. Hệ số góc của $D$ theo năm: −0,0001 / +0,0034 / −0,0031 mỗi năm, $p$ = 0,98 / 0,13 / 0,23.
- **Đối chứng dương.** Cài 2% câu "nhớ chữ cái": $D$ phát hiện 5/5 lần ở cả ba mô hình. Cài 1%: 0/5 ở Qwen3.5-0.8B, 5/5 ở hai mô hình kia. Phép bám chữ cái phát hiện 5/5 lần ngay từ 1% ở cả ba mô hình.
- **Độ nhạy.** Không loại câu có lượt khối thấp, hoặc bỏ 100 câu thử, đều không đổi kết luận ($D$ của Gemma: 0,0056 → 0,0047 và 0,0055).

**Kết luận.** Không có bằng chứng rằng ba mô hình nhớ các câu của bộ đề theo hình thức gắn với thứ tự phương án. Cận trên 95% của $D$ là 0,8% / 1,1% / 1,5%: nếu có kiểu nhớ chữ cái thì nó chiếm không quá cỡ đó số câu. Kết luận này không nói gì về việc nhớ nội dung; phần đó thuộc D2b và D2c.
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
