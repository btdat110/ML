# Sinh notebook 11 (D5: nhóm câu bất định cao và quy tắc từ chối trả lời theo kích thước tập dự đoán).
# Cách dùng: python3 tao_nb11.py <đường dẫn .ipynb>
import json
import sys

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r'''
# Đề tài 12 – Notebook 11 (D5): Nhóm câu bất định cao và quy tắc từ chối trả lời

**Đề bài D5.** *Phân tích môn/dạng câu có độ bất định cao; đề xuất quy tắc từ chối trả lời dựa trên kích thước tập dự đoán.*

**Đầu vào** là kết quả lượt chấm chính (notebook 04: ba mô hình, FP16, 5 713 câu × 4 hoán vị vòng), đúng các tệp mà notebook 06 (D3) đã dùng. Mọi quy ước của D3 được giữ nguyên: xác suất khử thiên lệch $\bar p$, quy tắc lượt khối xác suất thấp (`MIN_MASS = 0,5`), 5 cách chia hiệu chuẩn/kiểm tra với seed 12. Vì vậy các tập dự đoán ở đây **chính là** các tập của D3; notebook kiểm lại điều này.

**Phần 1 – Nhóm nào bất định cao.** Thước đo độ bất định của một câu là kích thước tập dự đoán conformal $|C(x)|$: tập càng nhiều phương án thì mô hình càng không phân biệt được chúng. Thước đo đối chiếu là entropy của $\bar p$ (bit), không phụ thuộc cách chia. Các câu được nhóm theo môn, theo mức độ (CB/PH), theo dạng phương án (một chữ số, số khác, không phải số), và theo cặp môn × mức độ.

**Phần 2 – Quy tắc từ chối.** Ở mức $\alpha$:

$$\text{trả lời bằng } \arg\max_y \bar p(y \mid x) \ \text{ nếu } |C(x)| = 1; \qquad \text{từ chối nếu không.}$$

Quy tắc này có một bảo đảm suy thẳng từ mệnh đề B1. Khi tập chỉ có một phương án thì đó là phương án có xác suất cao nhất, nên nếu hệ thống trả lời mà sai thì đáp án đúng nằm ngoài tập:

$$\{\text{trả lời} \wedge \text{sai}\} \subseteq \{Y \notin C(X)\} \quad\Longrightarrow\quad \Pr(\text{trả lời} \wedge \text{sai}) \le \Pr(Y \notin C(X)) \le \alpha.$$

Tức là tính trên **toàn bộ** câu hỏi, tỉ lệ câu bị trả lời sai không vượt $\alpha$. Chia cho tỉ lệ trả lời được cận cho sai số trong các câu được trả lời: không quá $\alpha / \Pr(\text{trả lời})$. Bảo đảm này là bảo đảm **biên** (trung bình trên cả bộ và trên cách rút tập hiệu chuẩn); nó không đúng cho riêng từng môn, và không có khi cho phép trả lời cả ở tập hai phương án.

Với hàm điểm LAC, $C(x) = \{y : \bar p(y \mid x) \ge 1 - \hat q\}$, nên quy tắc trên tương đương: *trả lời khi đúng một phương án có xác suất từ $c = 1 - \hat q$ trở lên*. Khi $c \le 1/4$ điều kiện này chính là *phương án đứng thứ hai có xác suất dưới $c$* (khi đó phương án đứng đầu chắc chắn đạt $c$). Đó là một ngưỡng trên xác suất, nhưng không trùng với việc xếp hạng theo xác suất lớn nhất. Vì vậy notebook so quy tắc này với mốc "trả lời đúng bấy nhiêu câu có độ tự tin $\max_y \bar p$ cao nhất": mốc cho biết ở cùng tỉ lệ trả lời, cách chọn câu đơn giản nhất đạt độ chính xác bao nhiêu.

**Phần 3 – Hiệu chuẩn riêng từng môn.** D3 thấy Lịch sử và Địa lí bị phủ thiếu. Notebook thử biến thể mỗi môn một ngưỡng $\hat q$ (conformal theo tầng), khi đó bảo đảm đúng cho từng môn.

**Không có siêu tham số nào được dò theo kết quả.** $\alpha \in \{0{,}05;\ 0{,}1\}$ lấy từ đề bài D3; lưới $\alpha$ rộng hơn chỉ để mô tả đường đánh đổi, không dùng để chọn.

**Không cần GPU**, chạy dưới một phút trên CPU. **Đầu ra:** `results/11_D5_bat_dinh_va_tu_choi/` (các bảng `.csv` và `d5.json`). Tệp kết quả chỉ ghi số liệu theo nhóm, không ghi nội dung đề.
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
D3_PATH = BASE_DIR / "results" / "06_D3_phan_tich" / "d3.json"   # chỉ để đối chiếu, không bắt buộc

for rel in ["src/eval/mcq.py", "src/eval/run.py", "src/eval/analysis.py", "src/eval/abstain.py",
            "src/conformal/split.py", "src/conformal/simulate.py", "tests/test_abstain.py"]:
    assert (BASE_DIR / rel).exists(), f"Thiếu tệp {rel} trong {BASE_DIR}: hãy tải bản mới nhất của src/ và tests/ lên Drive"
assert DATA_PATH.exists(), f"Thiếu {DATA_PATH}"

os.chdir(BASE_DIR)                       # để lệnh pytest và import `src...` hoạt động
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

OUT_DIR = BASE_DIR / "results" / "11_D5_bat_dinh_va_tu_choi"
OUT_DIR.mkdir(parents=True, exist_ok=True)
pd.set_option("display.max_rows", 200)
pd.set_option("display.max_columns", 50)
pd.set_option("display.width", 250)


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


BANG = {}          # tên bảng -> DataFrame, để cuối notebook gom vào d5.json


def luu_bang(df, ten, hien_bang=True):
    # Lưu một bảng kết quả ra CSV (đủ chữ số) và hiện bản đã làm tròn
    df.to_csv(OUT_DIR / f"{ten}.csv", index=False, encoding="utf-8")
    BANG[ten] = df
    if hien_bang:
        hien(df.round(4))
    return df


ENV = {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}
print("Thư mục làm việc:", BASE_DIR)
print("Kết quả lưu tại :", OUT_DIR)
for k, v in ENV.items():
    print(f"  {k:12s} {v}")
''')

md(r'''
## 2. Chạy bộ test đơn vị

`test_abstain` kiểm mô-đun mới của D5, gồm cả phép mô phỏng cho bảo đảm $\Pr(\text{trả lời} \wedge \text{sai}) \le \alpha$ (kể cả khi mô hình hiệu chuẩn kém) và phép kiểm rằng các tập dự đoán trùng với D3. `test_analysis` và `test_conformal` kiểm các hàm dùng chung với D3. Nếu có test không đạt thì dừng lại, không dùng số liệu ở các mục sau.
''')

code(r'''
!python -m pytest tests/test_abstain.py tests/test_analysis.py tests/test_conformal.py -q -p no:cacheprovider
''')

md(r'''
## 3. Dữ liệu, quy tắc lượt khối xác suất thấp và cách chia nhóm

Ô dưới đọc và kiểm các tệp kết quả đúng như notebook 06, rồi dựng bảng theo câu của từng mô hình. Sau đó gắn cho mỗi câu các nhãn nhóm:

- **môn**: 8 môn;
- **mức độ**: CB, PH hoặc để trống (nhãn theo vị trí câu trong đề, xem D1). Nhãn PH của Địa lí kém tin cậy, nên có thêm cách chia tách riêng Địa lí;
- **dạng phương án**: bốn phương án đều là một chữ số / đều là số khác / không phải số;
- **môn × mức độ**: 24 ô, để tìm ô bất định nhất.
''')

code(r'''
from src.eval.abstain import OPTION_FORMATS, abstention_trials, entropy_bits, option_format
from src.eval.analysis import conformal_trials, model_table
from src.eval.mcq import LETTERS, expected_records, load_jsonl, make_permutations, read_records
from src.eval.run import file_sha256, fixed_order

MO_HINH = {"nhap": "Qwen3.5-0.8B", "dich": "Qwen3.5-4B", "thu_ba": "Gemma 4 E2B"}   # vai trò -> tên trong bảng
DUOI_LUOT = "__fp16__cyclic__dapan_dam"   # lượt chấm chính: FP16, 4 hoán vị vòng, tiền tố "Đáp án: **"
MIN_MASS = 0.5            # như D3: lượt có khối xác suất trên bốn chữ cái dưới mức này bị loại
ALPHAS = [0.05, 0.1]      # như D3
ALPHA_CHINH = 0.1         # mức dùng cho các bảng hiện ra và cho quy tắc đề xuất; chốt trước khi tính
ALPHA_LUOI = [0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]   # chỉ để mô tả đường đánh đổi, KHÔNG dùng để chọn alpha
PHUONG_PHAP = ["lac", "aps"]   # lac: s = 1 − p̂(y|x) (đề bài); aps: bản thích nghi, ngẫu nhiên hóa
PP_CHINH = "lac"
KICH_THUOC_TOI_DA = [1, 2]     # trả lời khi tập có không quá chừng này phương án; 1 là quy tắc đề xuất
N_SPLITS = 5              # số lần chia hiệu chuẩn/kiểm tra, như D3
CAL_FRACTION = 0.5        # như D3
N_THU = 100               # số câu đầu (thứ tự xáo seed 12) đã dùng để chọn tiền tố trả lời ở notebook 04
N_TOI_THIEU = 30          # ô môn × mức độ có ít hơn chừng này câu kiểm tra mỗi lần chia thì không đưa vào xếp hạng
CHIA = dict(n_splits=N_SPLITS, cal_fraction=CAL_FRACTION, seed=SEED)

assert ALPHA_CHINH in ALPHAS and PP_CHINH in PHUONG_PHAP and 1 in KICH_THUOC_TOI_DA

DATA_SHA256 = file_sha256(DATA_PATH)
questions = sorted(load_jsonl(DATA_PATH), key=lambda q: q.id)      # cùng thứ tự với notebook 06
perms = make_permutations("cyclic")
id_thu = {q.id for q in fixed_order(questions, seed=SEED)[:N_THU]}
dap_an = {q.id: q.answer for q in questions}

ban_ghi, bang = {}, {}
for vai_tro, ten_hien in MO_HINH.items():
    ten = vai_tro + DUOI_LUOT
    trang_thai = json.loads((RUN_DIR / f"{ten}__trang_thai.json").read_text(encoding="utf-8"))
    assert trang_thai["complete"], f"{ten}: lượt chấm chưa đủ, chạy xong notebook 04 trước"
    assert trang_thai["sessions"][-1]["meta"]["data_sha256"] == DATA_SHA256, f"{ten}: eval_main.jsonl khác tệp đã chấm"
    rs = read_records(RUN_DIR / f"{ten}.jsonl")
    khoa = [(r["id"], tuple(r["perm"])) for r in rs]
    assert len(khoa) == len(set(khoa)) == expected_records(questions, perms), f"{ten}: thiếu hoặc trùng lượt chấm"
    assert {k[0] for k in khoa} == set(dap_an), f"{ten}: tập câu khác eval_main.jsonl"
    assert all(r["gold_orig"] == dap_an[r["id"]] for r in rs), f"{ten}: đáp án trong bản ghi khác eval_main.jsonl"
    ban_ghi[vai_tro] = rs
    bang[vai_tro] = model_table(questions, rs, min_mass=MIN_MASS)

# ---- Nhãn nhóm của từng câu ----
mon = np.array([q.subject for q in questions])
muc_do = np.array([q.level or "(để trống)" for q in questions])
dang = np.array([option_format(q.options) for q in questions])
NHOM = {
    "môn": mon,
    "mức độ": muc_do,
    "mức độ, tách riêng Địa lí": np.where(mon == "Địa lí", "(Địa lí)", muc_do),
    "dạng phương án": dang,
    "môn × mức độ": np.array([f"{m} | {l}" for m, l in zip(mon, muc_do)]),
}

print(f"{len(questions)} câu, {len(perms)} hoán vị, SHA-256 dữ liệu {DATA_SHA256[:16]}…; ngưỡng khối xác suất {MIN_MASS}")
print("Câu không trả lời (không còn lượt nào đạt ngưỡng):", {t: int((~bang[v]["answered"]).sum()) for v, t in MO_HINH.items()})
print("Theo môn:", dict(sorted(Counter(mon.tolist()).items())))
print("Theo mức độ:", dict(sorted(Counter(muc_do.tolist()).items())))
print("Theo dạng phương án:", {k: int((dang == k).sum()) for k in OPTION_FORMATS})
print("Dạng phương án theo môn (số câu):")
hien(pd.crosstab(pd.Series(mon, name="môn"), pd.Series(dang, name="dạng phương án"))[list(OPTION_FORMATS)].reset_index())
''')

md(r'''
## 4. Nhóm nào bất định cao

Với mỗi mô hình, mỗi $\alpha$ và mỗi hàm điểm, chạy 5 lần chia như D3. Ở mỗi lần, các câu của nửa kiểm tra nhận một tập dự đoán; bảng ghi trung bình qua 5 lần của: kích thước tập trung bình, tỉ lệ tập một phương án (mô hình "chắc"), tỉ lệ tập đủ bốn phương án (mô hình "không biết gì"), và độ phủ. Hai cột đầu (độ chính xác và entropy trung bình) tính trên mọi câu của nhóm, không phụ thuộc cách chia.

Ô này cũng kiểm rằng độ phủ và kích thước tập ở đây **bằng đúng** kết quả của `conformal_trials` (hàm của D3), và nếu có tệp `d3.json` trên Drive thì so tiếp với con số D3 đã lưu.
''')

code(r'''
KQ = {}            # (vai trò, alpha, phương pháp) -> kết quả của quy tắc "trả lời khi tập có đúng một phương án"
dong = []
for vai_tro, ten_hien in MO_HINH.items():
    b = bang[vai_tro]
    H = entropy_bits(b["probs"])
    for alpha in ALPHAS:
        for pp in PHUONG_PHAP:
            res = abstention_trials(b["probs"], b["labels"], b["correct"], alpha, pp, max_size=1, groups=NHOM, **CHIA)
            d3 = conformal_trials(b["probs"], b["labels"], alpha, pp, **CHIA)
            assert res["coverage_mean"] == d3["coverage_mean"] and res["mean_size_mean"] == d3["mean_size_mean"], \
                "Tập dự đoán ở đây khác tập của D3"
            KQ[(vai_tro, alpha, pp)] = res
            for cach, nhan in NHOM.items():
                for g, e in res["by_group"][cach].items():
                    chon = nhan == g
                    dong.append({"mô hình": ten_hien, "alpha": alpha, "phương pháp": pp, "cách chia nhóm": cach, "nhóm": g,
                                 "số câu": int(chon.sum()), "acc": float(b["correct"][chon].mean()),
                                 "entropy TB (bit)": float(H[chon].mean()),
                                 "số câu kiểm tra TB": e["n_test_mean"],
                                 "kích thước TB": e["mean_size_mean"], "kích thước std": e["mean_size_std"],
                                 "tập 1 phương án": e["share_size_1_mean"], "tập 4 phương án": e["share_full_mean"],
                                 "độ phủ TB": e["coverage_mean"], "độ phủ std": e["coverage_std"]})
bat_dinh = luu_bang(pd.DataFrame(dong), "bat_dinh_theo_nhom", hien_bang=False)
print(f"Đã kiểm: {len(KQ)} tổ hợp (mô hình, alpha, hàm điểm) cho đúng độ phủ và kích thước tập của conformal_trials (D3).")

# ---- Đối chiếu với d3.json đã lưu trên Drive (nếu có) ----
DOI_CHIEU = {"trung_conformal_trials": len(KQ)}
if D3_PATH.exists():
    d3_luu = json.loads(D3_PATH.read_text(encoding="utf-8"))
    lech = 0.0
    for r in d3_luu["bang"]["conformal"]:
        vai_tro = next(v for v, t in MO_HINH.items() if t == r["mô hình"])
        res = KQ.get((vai_tro, r["alpha"], r["phương pháp"]))
        if res is not None:
            lech = max(lech, abs(res["coverage_mean"] - r["độ phủ TB"]), abs(res["mean_size_mean"] - r["kích thước TB"]))
    DOI_CHIEU["lech_lon_nhat_so_voi_d3_json"] = lech
    print(f"So với d3.json đã lưu (data_sha256 {'trùng' if d3_luu['thong_tin']['data_sha256'] == DATA_SHA256 else 'KHÁC'}):"
          f" độ phủ và kích thước tập lệch nhiều nhất {lech:.1e}")
else:
    print("Không thấy d3.json trên Drive: bỏ qua bước đối chiếu với số đã lưu của D3.")

chinh = bat_dinh[(bat_dinh["alpha"] == ALPHA_CHINH) & (bat_dinh["phương pháp"] == PP_CHINH)]
ten_mo_hinh = list(MO_HINH.values())


def xep_hang(cot_x, cot_y, df):
    # Hệ số tương quan hạng Spearman giữa hai cột (không dùng scipy; hạng bằng nhau lấy hạng trung bình)
    hx, hy = df[cot_x].rank().to_numpy(), df[cot_y].rank().to_numpy()
    return float(np.corrcoef(hx, hy)[0, 1])


for cach in ("môn", "mức độ", "mức độ, tách riêng Địa lí", "dạng phương án"):
    c = chinh[chinh["cách chia nhóm"] == cach]
    print(f"\n=== Theo {cach} | alpha = {ALPHA_CHINH}, {PP_CHINH.upper()} ===")
    print("Kích thước tập trung bình (xếp từ bất định nhất, theo Qwen3.5-4B):")
    kt = c.pivot(index="nhóm", columns="mô hình", values="kích thước TB")[ten_mo_hinh]
    kt.insert(0, "số câu", c.groupby("nhóm")["số câu"].first())
    hien(kt.sort_values(MO_HINH["dich"], ascending=False).round(3).reset_index())
    print("Tỉ lệ tập một phương án (mô hình chắc):")
    hien(c.pivot(index="nhóm", columns="mô hình", values="tập 1 phương án")[ten_mo_hinh]
         .loc[kt.sort_values(MO_HINH["dich"], ascending=False).index].round(3).reset_index())

print(f"\n=== Chi tiết theo môn của {MO_HINH['dich']} | alpha = {ALPHA_CHINH}, {PP_CHINH.upper()} ===")
hien(chinh[(chinh["cách chia nhóm"] == "môn") & (chinh["mô hình"] == MO_HINH["dich"])]
     .drop(columns=["mô hình", "alpha", "phương pháp", "cách chia nhóm"]).sort_values("kích thước TB", ascending=False).round(3))

# ---- Độ bất định có đi cùng độ khó không: tương quan hạng giữa các môn ----
dong = []
for ten_hien in ten_mo_hinh:
    c = chinh[(chinh["cách chia nhóm"] == "môn") & (chinh["mô hình"] == ten_hien)]
    dong.append({"mô hình": ten_hien, "số môn": len(c),
                 "Spearman(kích thước tập, acc)": xep_hang("kích thước TB", "acc", c),
                 "Spearman(kích thước tập, entropy)": xep_hang("kích thước TB", "entropy TB (bit)", c),
                 "Spearman(kích thước tập, độ phủ)": xep_hang("kích thước TB", "độ phủ TB", c)})
print("\nTương quan hạng giữa 8 môn (chỉ mô tả: 8 điểm):")
tuong_quan = luu_bang(pd.DataFrame(dong), "tuong_quan_theo_mon")

# ---- Các ô môn × mức độ bất định nhất ----
o = chinh[(chinh["cách chia nhóm"] == "môn × mức độ") & (chinh["số câu kiểm tra TB"] >= N_TOI_THIEU)]
print(f"\nMôn × mức độ: {o['nhóm'].nunique()} ô có từ {N_TOI_THIEU} câu kiểm tra trở lên. Tám ô bất định nhất của từng mô hình:")
dong = []
for ten_hien in ten_mo_hinh:
    top = o[o["mô hình"] == ten_hien].sort_values("kích thước TB", ascending=False).head(8)
    dong += [{"mô hình": ten_hien, "hạng": i + 1, "môn | mức độ": r["nhóm"], "số câu": r["số câu"], "acc": r["acc"],
              "kích thước TB": r["kích thước TB"], "tập 1 phương án": r["tập 1 phương án"],
              "tập 4 phương án": r["tập 4 phương án"]} for i, (_, r) in enumerate(top.iterrows())]
o_bat_dinh = luu_bang(pd.DataFrame(dong), "o_bat_dinh_nhat")
''')

md(r'''
## 5. Quy tắc từ chối theo kích thước tập dự đoán

Ở mỗi lần chia: tính $\hat q$ trên nửa hiệu chuẩn, dựng tập cho nửa kiểm tra, **trả lời khi $1 \le |C(x)| \le k$**, rồi đo trên nửa kiểm tra. Các cột:

- **tỉ lệ trả lời**: phần câu được trả lời;
- **acc trong câu trả lời**: độ chính xác tính riêng trên các câu được trả lời;
- **acc nếu chọn theo độ tự tin**: mốc so sánh, độ chính xác khi trả lời đúng bấy nhiêu câu nhưng chọn các câu có $\max_y \bar p$ cao nhất;
- **acc không từ chối**: độ chính xác khi trả lời mọi câu;
- **trả lời sai / tổng số câu**: đại lượng mà bảo đảm conformal chặn bởi $\alpha$ (chỉ khi $k = 1$). Cột "vượt alpha rõ" đánh dấu khi trung bình vượt $\alpha$ quá hai sai số chuẩn của một lần chia; đây là dấu hiệu để xem xét, không phải kiểm định;
- **cận alpha / tỉ lệ trả lời**: cận trên suy ra cho sai số trong các câu được trả lời, để so với $1 -$ acc trong câu trả lời;
- **lỗi tránh được**: trong các câu mà mô hình sẽ sai, phần được từ chối; **câu đúng bị từ chối**: trong các câu mà mô hình sẽ đúng, phần bị từ chối oan.

Bảng đầu là đường đánh đổi của quy tắc đề xuất ($k = 1$, LAC) khi $\alpha$ đổi. Bảng sau so hai hàm điểm và so $k = 1$ với $k = 2$ ở hai mức $\alpha$ của D3.
''')

code(r'''
def dong_quy_tac(ten_hien, res):
    # Một dòng của bảng quy tắc, từ kết quả abstention_trials
    alpha, n_test = res["alpha"], res["trials"][0]["n_test"]
    se = math.sqrt(alpha * (1 - alpha) / n_test)
    co_bao_dam = res["max_size"] == 1
    qs = [t["qhat"] for t in res["trials"] if isinstance(t["qhat"], float)]
    return {"mô hình": ten_hien, "alpha": alpha, "phương pháp": res["method"], "trả lời khi tập ≤": res["max_size"],
            "ngưỡng c = 1 − q̂ (TB)": 1 - float(np.mean(qs)) if (res["method"] == "lac" and qs) else None,
            "tỉ lệ trả lời": res["answer_rate_mean"], "tỉ lệ trả lời std": res["answer_rate_std"],
            "acc trong câu trả lời": res["selective_accuracy_mean"], "acc trong câu trả lời std": res["selective_accuracy_std"],
            "acc nếu chọn theo độ tự tin": res["baseline_accuracy_mean"], "acc không từ chối": res["test_accuracy_mean"],
            "trả lời sai / tổng số câu": res["answered_wrong_rate_mean"], "trả lời sai / tổng std": res["answered_wrong_rate_std"],
            "vượt alpha rõ": bool(res["answered_wrong_rate_mean"] > alpha + 2 * se) if co_bao_dam else None,
            "cận alpha / tỉ lệ trả lời": (alpha / res["answer_rate_mean"] if res["answer_rate_mean"] > 0 else None) if co_bao_dam else None,
            "lỗi tránh được": res["errors_avoided_mean"], "câu đúng bị từ chối": res["correct_lost_mean"],
            "số lần chia có trả lời": res["selective_n_splits"]}


COT_HIEN = ["mô hình", "alpha", "ngưỡng c = 1 − q̂ (TB)", "tỉ lệ trả lời", "acc trong câu trả lời", "acc nếu chọn theo độ tự tin", "acc không từ chối",
            "trả lời sai / tổng số câu", "cận alpha / tỉ lệ trả lời", "lỗi tránh được", "câu đúng bị từ chối"]

# ---- (a) Đường đánh đổi của quy tắc đề xuất khi alpha đổi ----
dong = []
for vai_tro, ten_hien in MO_HINH.items():
    b = bang[vai_tro]
    for alpha in ALPHA_LUOI:
        res = KQ.get((vai_tro, alpha, PP_CHINH)) or abstention_trials(b["probs"], b["labels"], b["correct"], alpha, PP_CHINH, **CHIA)
        dong.append(dong_quy_tac(ten_hien, res))
duong_danh_doi = luu_bang(pd.DataFrame(dong), "duong_danh_doi", hien_bang=False)
print(f"Đường đánh đổi: trả lời khi tập {PP_CHINH.upper()} có đúng một phương án (trung bình qua {N_SPLITS} lần chia)")
hien(duong_danh_doi[COT_HIEN].round(4))

# ---- (b) Hai mức alpha của D3: hai hàm điểm, k = 1 và k = 2 ----
KQ_K = {}
dong = []
for vai_tro, ten_hien in MO_HINH.items():
    b = bang[vai_tro]
    for alpha in ALPHAS:
        for pp in PHUONG_PHAP:
            for k in KICH_THUOC_TOI_DA:
                res = KQ[(vai_tro, alpha, pp)] if k == 1 else abstention_trials(b["probs"], b["labels"], b["correct"], alpha, pp, max_size=k, **CHIA)
                KQ_K[(vai_tro, alpha, pp, k)] = res
                dong.append(dong_quy_tac(ten_hien, res))
quy_tac = luu_bang(pd.DataFrame(dong), "quy_tac", hien_bang=False)
print("\nQuy tắc ở hai mức alpha của D3:")
hien(quy_tac[["mô hình", "alpha", "phương pháp", "trả lời khi tập ≤", "tỉ lệ trả lời", "tỉ lệ trả lời std",
              "acc trong câu trả lời", "acc trong câu trả lời std", "acc nếu chọn theo độ tự tin", "acc không từ chối",
              "trả lời sai / tổng số câu", "vượt alpha rõ"]].round(4))

k1 = pd.concat([duong_danh_doi, quy_tac[quy_tac["trả lời khi tập ≤"] == 1]], ignore_index=True)
print(f"\nQuy tắc tập một phương án: {int(k1['vượt alpha rõ'].sum())}/{len(k1)} dòng có 'trả lời sai / tổng số câu' vượt alpha rõ;"
      f" chênh lớn nhất so với alpha: {(k1['trả lời sai / tổng số câu'] - k1['alpha']).max():+.4f}")
kem = (k1["acc nếu chọn theo độ tự tin"] - k1["acc trong câu trả lời"]).dropna()
print(f"So với mốc chọn theo độ tự tin (cùng số câu): mốc hơn quy tắc nhiều nhất {kem.max():+.4f}, kém nhiều nhất {kem.min():+.4f}")
''')

md(r'''
## 6. Quy tắc từ chối theo nhóm câu, và hiệu chuẩn riêng từng môn

Bảng đầu cho biết quy tắc đề xuất ($\alpha$ chính, LAC, tập một phương án) từ chối ở đâu: tỉ lệ trả lời, độ chính xác trong câu trả lời, và tỉ lệ trả lời sai tính trên số câu của nhóm, theo môn, mức độ và dạng phương án.

Bảng sau so hai cách hiệu chuẩn theo từng môn:

- **ngưỡng chung**: một $\hat q$ cho mọi môn (cách của D3). Bảo đảm chỉ đúng trên cả bộ;
- **ngưỡng riêng**: mỗi môn một $\hat q$, tính trên các câu hiệu chuẩn của môn đó. Bảo đảm phủ và bảo đảm $\Pr(\text{trả lời} \wedge \text{sai}) \le \alpha$ đúng cho **từng môn**, đổi lại mỗi ngưỡng được ước lượng từ ít câu hơn (khoảng 210 đến 620 câu) nên dao động nhiều hơn.

Cột "vượt alpha rõ" dùng sai số chuẩn tính theo số câu kiểm tra của môn.
''')

code(r'''
# ---- (a) Quy tắc đề xuất theo nhóm câu ----
dong = []
for vai_tro, ten_hien in MO_HINH.items():
    res = KQ[(vai_tro, ALPHA_CHINH, PP_CHINH)]
    for cach in ("môn", "mức độ", "mức độ, tách riêng Địa lí", "dạng phương án"):
        for g, e in res["by_group"][cach].items():
            dong.append({"mô hình": ten_hien, "cách chia nhóm": cach, "nhóm": g, "số câu kiểm tra TB": e["n_test_mean"],
                         "acc không từ chối": e["accuracy_mean"], "tỉ lệ trả lời": e["answer_rate_mean"],
                         "tỉ lệ trả lời std": e["answer_rate_std"], "acc trong câu trả lời": e["selective_accuracy_mean"],
                         "acc trong câu trả lời std": e["selective_accuracy_std"],
                         "trả lời sai / số câu của nhóm": e["answered_wrong_rate_mean"],
                         "số lần chia có trả lời": e["selective_n_splits"]})
quy_tac_theo_nhom = luu_bang(pd.DataFrame(dong), "quy_tac_theo_nhom", hien_bang=False)
for cach in ("môn", "mức độ", "dạng phương án"):
    c = quy_tac_theo_nhom[quy_tac_theo_nhom["cách chia nhóm"] == cach]
    print(f"\n=== Quy tắc đề xuất theo {cach} | alpha = {ALPHA_CHINH}, {PP_CHINH.upper()}, tập một phương án ===")
    for cot in ("tỉ lệ trả lời", "acc trong câu trả lời", "trả lời sai / số câu của nhóm"):
        print(f"{cot}:")
        hien(c.pivot(index="nhóm", columns="mô hình", values=cot)[ten_mo_hinh].round(3).reset_index())

# ---- (b) Ngưỡng chung so với ngưỡng riêng từng môn ----
KQ_TANG = {}
dong, dong_chung = [], []
for vai_tro, ten_hien in MO_HINH.items():
    b = bang[vai_tro]
    chung = KQ[(vai_tro, ALPHA_CHINH, PP_CHINH)]
    rieng = abstention_trials(b["probs"], b["labels"], b["correct"], ALPHA_CHINH, PP_CHINH, max_size=1,
                              groups={"môn": mon}, strata=mon, **CHIA)
    KQ_TANG[vai_tro] = rieng
    for ten_cach, res in (("ngưỡng chung", chung), ("ngưỡng riêng từng môn", rieng)):
        dong_chung.append({"mô hình": ten_hien, "hiệu chuẩn": ten_cach, "độ phủ TB": res["coverage_mean"],
                           "kích thước TB": res["mean_size_mean"], "tỉ lệ trả lời": res["answer_rate_mean"],
                           "acc trong câu trả lời": res["selective_accuracy_mean"],
                           "trả lời sai / tổng số câu": res["answered_wrong_rate_mean"]})
        for g, e in res["by_group"]["môn"].items():
            se = math.sqrt(ALPHA_CHINH * (1 - ALPHA_CHINH) / e["n_test_mean"])
            dong.append({"mô hình": ten_hien, "hiệu chuẩn": ten_cach, "môn": g, "số câu kiểm tra TB": e["n_test_mean"],
                         "độ phủ TB": e["coverage_mean"], "độ phủ std": e["coverage_std"],
                         "phủ thiếu rõ": bool(e["coverage_mean"] < 1 - ALPHA_CHINH - 2 * se),
                         "kích thước TB": e["mean_size_mean"], "tỉ lệ trả lời": e["answer_rate_mean"],
                         "acc trong câu trả lời": e["selective_accuracy_mean"],
                         "trả lời sai / số câu của môn": e["answered_wrong_rate_mean"],
                         "vượt alpha rõ": bool(e["answered_wrong_rate_mean"] > ALPHA_CHINH + 2 * se)})
hieu_chuan_theo_mon = luu_bang(pd.DataFrame(dong), "hieu_chuan_theo_mon", hien_bang=False)
print(f"\n=== Ngưỡng chung so với ngưỡng riêng từng môn | alpha = {ALPHA_CHINH}, {PP_CHINH.upper()} ===")
print("Trên cả bộ:")
hieu_chuan_ca_bo = luu_bang(pd.DataFrame(dong_chung), "hieu_chuan_ca_bo")
for cot, muc_tieu in (("độ phủ TB", f"mục tiêu {1 - ALPHA_CHINH:.2f}"), ("trả lời sai / số câu của môn", f"bảo đảm ≤ {ALPHA_CHINH}"),
                      ("tỉ lệ trả lời", "")):
    print(f"\n{cot} theo môn" + (f" ({muc_tieu})" if muc_tieu else "") + ":")
    hien(hieu_chuan_theo_mon.pivot(index="môn", columns=["mô hình", "hiệu chuẩn"], values=cot)[ten_mo_hinh].round(3).reset_index())
dem = hieu_chuan_theo_mon.groupby("hiệu chuẩn")[["phủ thiếu rõ", "vượt alpha rõ"]].sum()
print("\nSố ô (mô hình, môn) bị đánh dấu, trên", len(hieu_chuan_theo_mon) // 2, "ô mỗi cách:")
hien(dem.reset_index())
danh_dau = hieu_chuan_theo_mon[hieu_chuan_theo_mon["phủ thiếu rõ"] | hieu_chuan_theo_mon["vượt alpha rõ"]]
if len(danh_dau):
    print("Các ô bị đánh dấu:")
    hien(danh_dau[["mô hình", "hiệu chuẩn", "môn", "số câu kiểm tra TB", "độ phủ TB", "kích thước TB", "tỉ lệ trả lời",
                   "acc trong câu trả lời", "trả lời sai / số câu của môn", "phủ thiếu rõ", "vượt alpha rõ"]].round(3))
''')

md(r'''
## 7. Phân tích độ nhạy

Quy tắc đề xuất được tính lại theo hai lựa chọn có thể ảnh hưởng tới kết quả, như ở D3:

1. **Bỏ 100 câu thử** (đã dùng để chọn tiền tố trả lời ở notebook 04).
2. **Không lọc lượt khối xác suất thấp** (`MIN_MASS = 0`): mọi lượt đều được dùng, không có câu nào bị coi là không trả lời.
''')

code(r'''
giu = np.array([q.id not in id_thu for q in questions])
dong = []
for vai_tro, ten_hien in MO_HINH.items():
    b = bang[vai_tro]
    khong_loc = model_table(questions, ban_ghi[vai_tro], min_mass=0.0)
    cac_cach = {
        "cách chính": KQ[(vai_tro, ALPHA_CHINH, PP_CHINH)],
        f"bỏ {N_THU} câu thử": abstention_trials(b["probs"][giu], b["labels"][giu], b["correct"][giu], ALPHA_CHINH, PP_CHINH, **CHIA),
        "không lọc lượt khối thấp": abstention_trials(khong_loc["probs"], khong_loc["labels"], khong_loc["correct"],
                                                      ALPHA_CHINH, PP_CHINH, **CHIA),
    }
    for ten_cach, res in cac_cach.items():
        dong.append({"mô hình": ten_hien, "cách tính": ten_cach, "số câu kiểm tra": res["trials"][0]["n_test"],
                     "tỉ lệ trả lời": res["answer_rate_mean"], "acc trong câu trả lời": res["selective_accuracy_mean"],
                     "trả lời sai / tổng số câu": res["answered_wrong_rate_mean"], "độ phủ TB": res["coverage_mean"],
                     "kích thước TB": res["mean_size_mean"]})
print(f"Quy tắc đề xuất (alpha = {ALPHA_CHINH}, {PP_CHINH.upper()}, tập một phương án) theo ba cách tính:")
do_nhay = luu_bang(pd.DataFrame(dong), "do_nhay")
''')

md(r'''
## 8. Lưu toàn bộ số liệu
''')

code(r'''
def thanh_ban_ghi(df):
    # DataFrame -> danh sách dict chỉ gồm kiểu JSON chuẩn (NaN thành null)
    return json.loads(df.to_json(orient="records", force_ascii=False))


def bo_chi_tiet_nhom(res):
    # Giữ số liệu từng lần chia ở mức cả bộ; số liệu theo nhóm đã nằm trong các bảng nên không ghi lại ở đây
    return {**{k: v for k, v in res.items() if k != "by_group"},
            "trials": [{k: v for k, v in t.items() if k != "by_group"} for t in res["trials"]]}


ghi_json(OUT_DIR / "d5.json", {
    "thong_tin": {"luot_cham": [v + DUOI_LUOT for v in MO_HINH], "mo_hinh": MO_HINH, "data_sha256": DATA_SHA256,
                  "n_cau": len(questions), "seed": SEED, "min_mass": MIN_MASS, "alphas": ALPHAS, "alpha_chinh": ALPHA_CHINH,
                  "alpha_luoi": ALPHA_LUOI, "phuong_phap": PHUONG_PHAP, "phuong_phap_chinh": PP_CHINH,
                  "kich_thuoc_toi_da": KICH_THUOC_TOI_DA, "n_splits": N_SPLITS, "cal_fraction": CAL_FRACTION,
                  "n_thu": N_THU, "n_toi_thieu": N_TOI_THIEU, "cach_chia_nhom": list(NHOM), **ENV},
    "doi_chieu": DOI_CHIEU,
    "bang": {ten: thanh_ban_ghi(df) for ten, df in BANG.items()},
    "quy_tac_tung_lan_chia": {f"{v}|{a}|{pp}|k={k}": bo_chi_tiet_nhom(res) for (v, a, pp, k), res in KQ_K.items()},
    "nguong_rieng_tung_mon": {v: bo_chi_tiet_nhom(res) for v, res in KQ_TANG.items()},
})
print("Đã lưu vào", OUT_DIR)
for p in sorted(OUT_DIR.iterdir()):
    print(f"  {p.name:36s} {p.stat().st_size:>9,d} byte")
''')

md(r'''
## 9. Cách đọc kết quả

- **Nhóm bất định cao.** Nhóm có kích thước tập trung bình lớn và ít tập một phương án là nhóm mô hình không phân biệt được các phương án. Nếu tương quan hạng giữa kích thước tập và độ chính xác âm mạnh thì độ bất định đi cùng độ khó: mô hình "biết là mình không biết". Nhóm đáng lo là nhóm vừa có tập **nhỏ** vừa bị **phủ thiếu**: ở đó mô hình tự tin mà sai.
- **Kích thước tập phụ thuộc mô hình.** Cùng một câu, mô hình yếu hơn cho tập lớn hơn. Vì vậy so sánh giữa các nhóm phải làm trong từng mô hình.
- **Quy tắc từ chối.** Đọc ba cột cùng nhau: tỉ lệ trả lời, độ chính xác trong câu trả lời, và độ chính xác không từ chối. $\alpha$ nhỏ thì trả lời ít hơn nhưng chắc hơn. Cột "trả lời sai / tổng số câu" phải nằm dưới $\alpha$ (xê dịch cỡ một hai sai số chuẩn giữa các lần chia là bình thường).
- **So với mốc chọn theo độ tự tin.** Cột ngưỡng $c$ cho biết quy tắc đang cắt ở đâu. Nếu mốc cao hơn "acc trong câu trả lời" thì ở cùng tỉ lệ trả lời, xếp hạng theo $\max_y \bar p$ chọn câu tốt hơn quy tắc theo kích thước tập; chênh lệch thường lớn dần khi $\alpha$ lớn ($c$ nhỏ) và với APS. Quy tắc theo kích thước tập không "thông minh hơn" việc xếp hạng theo độ tự tin; cái nó có thêm là một ngưỡng được chọn có nguyên tắc và bảo đảm $\Pr(\text{trả lời} \wedge \text{sai}) \le \alpha$.
- **Trả lời cả khi tập có hai phương án** ($k = 2$) làm tăng tỉ lệ trả lời nhưng mất bảo đảm: tập hai phương án chứa đáp án đúng thì phương án được chọn vẫn có thể sai.
- **Ngưỡng riêng từng môn.** Nếu với ngưỡng chung có môn bị phủ thiếu hoặc bị trả lời sai quá $\alpha$, còn với ngưỡng riêng thì không, đó là lý do để đề xuất hiệu chuẩn theo môn khi cần bảo đảm cho từng môn. Giá phải trả là ngưỡng của môn ít câu dao động nhiều hơn.
- **Giới hạn.**
  - Bảo đảm conformal cần giả thiết hoán đổi được giữa câu hiệu chuẩn và câu kiểm tra. Ở đây cả hai rút từ cùng bộ đề 2017–2023; với đề của năm khác hoặc loại đề khác thì bảo đảm không tự động còn đúng.
  - 5 nửa kiểm tra chồng lấn nhau, nên độ lệch chuẩn qua các lần chia không phải sai số chuẩn của trung bình.
  - "Dạng câu" chỉ gồm các đặc trưng có trong dữ liệu (mức độ theo vị trí câu, dạng phương án). Nhãn PH của Địa lí kém tin cậy.
  - Với APS và 8 câu Gemma không trả lời (phân phối đều), tập một phương án có thể xuất hiện do ngẫu nhiên hóa; các câu này luôn bị tính là sai, nên phép bao hàm ở đầu notebook không áp dụng cho chúng. LAC không bị ảnh hưởng.
  - Notebook đo quy tắc trên cách chấm theo log-xác suất của chữ cái đáp án; nó không nói gì về chất lượng lời giải mà mô hình sinh ra.

**Kết quả sau khi chạy:** *(điền từ `d5.json`; chưa chạy thì để trống, không ước đoán)*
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
