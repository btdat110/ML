# Sinh notebook 18 (A3: sai số trên đầu ra của từng lớp và ảnh hưởng lên cả mô hình, đo trên CÂU HỎI THẬT).
# Notebook 02 ghi cứng 10 câu mẫu (data/samples/mcq_10.jsonl) cho Mục 7–8 nên không ra được số báo cáo; notebook
# này làm lại đúng hai mục đó trên câu của eval_main.jsonl, ghi kết quả vào thư mục MỚI, không đụng tệp nào của
# notebook 02.
# Cách dùng: python3 tools/tao_nb18.py notebooks/18_A3_dau_ra_cau_that.ipynb
import json
import sys

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r'''
# Đề tài 12 – Notebook 18 (A3): Sai số trên đầu ra của từng lớp và ảnh hưởng lên cả mô hình, trên câu hỏi thật

**Vì sao có notebook này.** Notebook 02 đo sai số của phép lượng tử hóa tự cài trên *trọng số* của cả ba mô hình (số liệu đã vào mục A3 của báo cáo). Hai phép đo còn lại của nó, Mục 7 (sai số trên *đầu ra* của từng lớp, kiểm cận của B4) và Mục 8 (ảnh hưởng lên *cả mô hình*), mới chạy trên 10 câu mẫu để thử đường ống, và notebook 02 ghi cứng tệp câu mẫu. Notebook này làm lại đúng hai phép đo đó trên câu hỏi của bộ đánh giá chính.

**Chốt trước khi chạy** (ghi vào `config.json`; đừng đổi sau khi đã xem kết quả):

| Việc | Lựa chọn |
|---|---|
| Câu hỏi | `eval_main.jsonl`, thứ tự xáo cố định `fixed_order(seed=12)`; bỏ 100 câu đầu (câu thử, đã dùng để chọn tiền tố trả lời) |
| Mục 8 (cả mô hình) | 500 câu kế tiếp: vị trí 101–600 |
| Mục 7 (đầu ra từng lớp) | 16 câu đầu trong 500 câu đó: vị trí 101–116 |
| Cách hỏi | như lượt chấm chính: tiền tố trả lời `Đáp án: **`, tắt suy nghĩ, **chỉ thứ tự phương án gốc** (một lượt mỗi câu) |
| Cấu hình tự cài | 8 bit và 4 bit, đối xứng và bất đối xứng, nhóm 64 trọng số (bốn cấu hình chính của A3) |
| Thư viện chuẩn | bitsandbytes INT8 và INT4 (NF4), đặt cạnh bản tự cài trên cùng 500 câu |

**Đo gì.**

- *Mục 7.* Với kích hoạt thật $x$ của mô hình FP16 tại từng lớp tuyến tính: sai số tương đối của đầu ra $\lVert \hat W x - W x\rVert / \lVert W x\rVert$, và tỉ số $\max_i |e_i| / \sum_j (\Delta_{ij}/2)|x_j|$, phải $\le 1$ theo cận của B4. Đây là sai số *cục bộ* của từng lớp (đầu vào vẫn là của mô hình gốc).
- *Mục 8.* Thay trọng số của mọi lớp tuyến tính bằng $\hat W$ rồi so phân phối của token kế tiếp với mô hình FP16 trên từng câu: $D_{\mathrm{KL}}(p_{\text{FP16}} \Vert p_{\text{lượng tử}})$ trên cả từ vựng, tỉ lệ cùng token xác suất cao nhất, tỉ lệ cùng chữ cái đáp án, và độ chính xác.

**Giới hạn biết trước.** Độ chính xác ở đây chỉ chấm thứ tự phương án gốc trên 500 câu, nên (i) không so được với độ chính xác khử thiên lệch của D3, (ii) khoảng Wilson 95% rộng tới khoảng ±4,4 điểm phần trăm: chỉ thấy được chênh lệch lớn. Thước đo chính của Mục 8 là KL và tỉ lệ cùng lựa chọn với FP16. Bản tự cài là lượng tử hóa *mô phỏng* ($\hat W$ vẫn lưu ở FP16), nên không đo bộ nhớ hay tốc độ ở đây (phần đó ở D4, với bitsandbytes).

**Chạy lại sau khi bị ngắt phiên.** Mỗi phần ghi kết quả ra tệp riêng trên Drive ngay khi xong; bấm Run all lại thì phần đã có tệp được bỏ qua. Log-xác suất tham chiếu của FP16 trên cả từ vựng (khoảng 0,5 GB mỗi mô hình) chỉ lưu ở đĩa của máy ảo; phiên mới sẽ tính lại và so với bản đã ghi trên Drive.

**Thời gian** (ước lượng từ lượt chạy notebook 02 và tốc độ chấm đã đo, chưa đo cho notebook này): khoảng 30–45 phút trên T4, chưa kể tải mô hình lần đầu. Muốn thử trước thì đặt `N_CAU = 20` ở Mục 3: kết quả chạy thử mang hậu tố `_thu_20`, không lẫn với lượt thật.
''')

md(r'''
## 1. Cài đặt và nạp mã nguồn từ Google Drive
''')

code(r'''
# Ghim phiên bản như các notebook chấm khác (xem requirements.txt), để số liệu so được với nhau.
!pip -q install "transformers==5.24.1" "bitsandbytes==0.50.2" accelerate
# Nhân tối ưu cho lớp Gated DeltaNet của Qwen3.5. Không cài causal-conv1d (biên dịch CUDA rất lâu).
!pip -q install flash-linear-attention || echo "KHÔNG cài được flash-linear-attention"
''')

code(r'''
import gc
import importlib
import json
import os
import random
import sys
import time
import traceback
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
for rel in ["src/quant/ptq.py", "src/quant/model.py", "src/eval/mcq.py", "src/eval/run.py", "src/eval/hf_scorer.py",
            "src/eval/analysis.py", "src/eval/paired.py", "src/utils/models.py",
            "tests/test_quant.py", "tests/test_scorer.py", "tests/test_mcq.py"]:
    assert (BASE_DIR / rel).exists(), f"Thiếu tệp {rel} trong {BASE_DIR}: hãy tải bản mới nhất của src/ và tests/ lên Drive"
assert DATA_PATH.exists(), f"Thiếu {DATA_PATH}"

os.chdir(BASE_DIR)                       # để lệnh pytest và import `src...` hoạt động
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

OUT_DIR = BASE_DIR / "results" / "18_A3_dau_ra_cau_that"
DIR_02 = BASE_DIR / "results" / "02_A3_luong_tu_hoa"        # sai số trên trọng số của notebook 02, chỉ đọc
DIR_04 = BASE_DIR / "results" / "04_cham_chinh"             # bản ghi lượt chấm chính, chỉ đọc (kiểm môi trường)
OUT_DIR.mkdir(parents=True, exist_ok=True)
# Log-xác suất tham chiếu trên cả từ vựng: tệp lớn, chỉ để ở đĩa của máy ảo (không đưa lên Drive)
TAM_DIR = Path("/content/tam_nb18") if Path("/content").is_dir() else BASE_DIR / "_tam_nb18"
TAM_DIR.mkdir(parents=True, exist_ok=True)


def phien_ban(ten_goi):
    try:
        return getattr(importlib.import_module(ten_goi), "__version__", "có, không rõ phiên bản")
    except Exception:
        return "không cài"


def ghi_json(duong_dan, noi_dung):
    # Ghi qua tệp tạm rồi đổi tên: không bao giờ để lại tệp ghi dở trên Drive
    tam = duong_dan.with_name(duong_dan.name + ".tmp")
    tam.write_text(json.dumps(noi_dung, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tam, duong_dan)


def ghi_csv(df, duong_dan):
    tam = duong_dan.with_name(duong_dan.name + ".tmp")
    df.to_csv(tam, index=False)
    os.replace(tam, duong_dan)


def hien(df):
    with pd.option_context("display.max_rows", 200, "display.max_columns", 50, "display.width", 250):
        print(df.to_string(index=False))


# Điều kiện chạy của phiên này, được ghi kèm vào từng tệp kết quả
ENV = {
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "bitsandbytes": phien_ban("bitsandbytes"),
    "flash_linear_attention": phien_ban("fla"),
    "accelerate": phien_ban("accelerate"),
    "numpy": np.__version__,
    "pandas": pd.__version__,
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "không có GPU",
}
print("Thư mục làm việc:", BASE_DIR)
print("Kết quả lưu tại :", OUT_DIR)
for k, v in ENV.items():
    print(f"  {k:24s} {v}")
''')

md(r'''
## 2. Chạy bộ test đơn vị

Các test dùng mô hình giả, không cần GPU. Chúng kiểm đúng những thứ notebook này dựa vào: phép lượng tử hóa theo nhóm và cận của B4 (`test_quant.py`), bộ chấm và tiền tố trả lời (`test_scorer.py`), cách dựng prompt (`test_mcq.py`). Mọi test phải đạt trước khi đi tiếp.
''')

code(r'''
!python -m pytest tests/test_quant.py tests/test_scorer.py tests/test_mcq.py -q -p no:cacheprovider
''')

md(r'''
## 3. Cấu hình và câu hỏi

Các hằng số dưới đây là phần đã chốt ở đầu notebook. Chỉ `ROLES` (bỏ bớt mô hình), `N_CAU` (chạy thử) và `FORCE_RERUN` là để chỉnh khi vận hành.
''')

code(r'''
from src.eval.mcq import LETTERS, IDENTITY, load_jsonl, format_prompt, read_records
from src.eval.run import fixed_order, file_sha256
from src.eval.hf_scorer import HFLetterScorer
from src.eval.analysis import wilson_interval
from src.eval.paired import mcnemar
from src.utils.models import MODELS, load_model, build_inputs, free_model
from src.quant.ptq import QuantConfig
from src.quant.model import linear_layers, OutputErrorProbe, quantize_model_, bytes_by_module_class, tower_of

ROLES = ["nhap", "dich", "thu_ba"]          # bỏ bớt nếu chỉ muốn chạy một mô hình
TEN = {"nhap": "Qwen3.5-0.8B", "dich": "Qwen3.5-4B", "thu_ba": "Gemma 4 E2B"}

# Bốn cấu hình chính của A3: 8/4 bit × đối xứng/bất đối xứng, nhóm 64 trọng số
MAIN_CONFIGS = [QuantConfig(b, s, 64) for b in (8, 4) for s in ("sym", "asym")]
BNB_MODES = ["int8", "int4"]                # thư viện chuẩn, đặt cạnh bản tự cài ở Mục 5
ANSWER_PREFIX = "Đáp án: **"                # tiền tố trả lời của lượt chấm chính
N_SKIP = 100                                # bỏ 100 câu thử ở đầu thứ tự cố định
N_E2E = 500                                 # số câu của Mục 5 (cả mô hình)
N_PROBE = 16                                # số câu đầu trong đó dùng để lấy kích hoạt thật ở Mục 4
DATA_SHA256 = "0e881523f6d2316596094e9879a7c4fff604b06ed7bb0d6604c9f31dbb3aa420"

N_CAU = None                                # đặt 20 để chạy thử; None = lượt thật (N_E2E câu)
FORCE_RERUN = False                         # True: đo lại cả phần đã có tệp

assert file_sha256(DATA_PATH) == DATA_SHA256, "eval_main.jsonl khác tệp mà mọi kết quả đã chấm gắn với"
thu_tu = fixed_order(load_jsonl(DATA_PATH), SEED)
n_e2e = N_E2E if N_CAU is None else int(N_CAU)
n_probe = min(N_PROBE, n_e2e)
HAU_TO = "" if N_CAU is None else f"_thu_{n_e2e}"
questions = thu_tu[N_SKIP:N_SKIP + n_e2e]
assert len(questions) == n_e2e
PROMPTS = [format_prompt(q, IDENTITY) for q in questions]
IDS = [q.id for q in questions]
GOLD = np.array([int(q.answer) for q in questions])
MON = [q.subject for q in questions]

config = {
    "notebook": "18_A3_dau_ra_cau_that", "seed": SEED, "roles": ROLES, "models": {r: MODELS[r] for r in ROLES},
    "main_configs": [c.name for c in MAIN_CONFIGS], "bnb_modes": BNB_MODES, "answer_prefix": ANSWER_PREFIX,
    "perm": list(IDENTITY), "data": "data/processed/eval_main.jsonl", "data_sha256": DATA_SHA256,
    "n_skip": N_SKIP, "n_e2e": n_e2e, "n_probe": n_probe, "chay_thu": N_CAU is not None,
    "ids": IDS, "gold": GOLD.tolist(), "subject": MON, "moi_truong": ENV,
}
ghi_json(OUT_DIR / f"config{HAU_TO}.json", config)
print(f"{'LƯỢT CHẠY THỬ' if N_CAU is not None else 'Lượt thật'}: {n_e2e} câu (vị trí {N_SKIP + 1}–{N_SKIP + n_e2e} của thứ tự cố định), "
      f"{n_probe} câu đầu dùng cho Mục 4")
print("Theo môn:", pd.Series(MON).value_counts().to_dict())
print("Đáp án đúng theo chữ cái:", {LETTERS[i]: int((GOLD == i).sum()) for i in range(4)})
''')

md(r'''
## 4. Mô hình FP16: sai số trên đầu ra của từng lớp (Mục 7 của notebook 02) và chuẩn tham chiếu

Với mỗi mô hình, tải một lần ở FP16 rồi làm hai việc:

| Tệp | Nội dung |
|---|---|
| `output_error_<vai trò>.csv` | Với từng lớp tuyến tính × từng cấu hình: `out_rel_err` $= \lVert \hat W x - W x\rVert / \lVert W x\rVert$ cộng dồn qua mọi vị trí token của 16 câu; `bound_ratio_max` $= \max_i |e_i| / \sum_j (\Delta_{ij}/2)|x_j|$ (phải $\le 1$, cận B4); `bound_tightness` (cận lỏng đến mức nào); `x_peak_over_rms` (độ "ngoại lai" của kích hoạt đầu vào) |
| `ref_<vai trò>.json` | Chuẩn tham chiếu FP16 trên 500 câu: log-xác suất của bốn chữ cái, token xác suất cao nhất, lựa chọn; kèm phép **kiểm môi trường** so với bản ghi của lượt chấm chính |

**Kiểm môi trường.** Lượt chấm chính (notebook 04) đã chấm chính các câu này ở thứ tự phương án gốc với cùng tiền tố. Log-xác suất bốn chữ cái tính ở đây phải trùng bản ghi đó (các lần chấm lại trước đây trùng từng bit). Nếu lệch thì môi trường đã đổi, và phải nói rõ khi dùng số của notebook này.
''')

code(r'''
def letter_logp(logp, scorer):
    # logp: vectơ log-xác suất trên cả từ vựng (numpy float64) -> 4 log-xác suất của A, B, C, D
    return [float(np.logaddexp.reduce(logp[ids])) for ids in scorer.letter_ids]


@torch.inference_mode()
def tham_chieu_fp16(scorer):
    # Log-xác suất token kế tiếp của mô hình FP16 trên cả từ vựng, dạng (số câu, cỡ từ vựng), float32
    hang = []
    t0 = time.time()
    for n, p in enumerate(PROMPTS, 1):
        hang.append(scorer.next_token_logp(p).float().cpu().numpy())
        if n % 100 == 0:
            print(f"    FP16: {n}/{len(PROMPTS)} câu, {time.time() - t0:.0f} s")
    return np.stack(hang)


def tom_tat_tham_chieu(ref, scorer):
    chu = np.array([letter_logp(ref[i].astype(np.float64), scorer) for i in range(len(ref))])
    return {"logp_letters": chu.tolist(), "pred": chu.argmax(axis=1).tolist(), "top1": ref.argmax(axis=1).tolist(),
            "mass": np.exp(np.logaddexp.reduce(chu, axis=1)).tolist()}


def so_voi_luot_cham_chinh(role, chu):
    # So log-xác suất bốn chữ cái với bản ghi của lượt chấm chính (cùng câu, thứ tự phương án gốc)
    tep = DIR_04 / f"{role}__fp16__cyclic__dapan_dam.jsonl"
    if not tep.exists():
        return {"co_ban_ghi": False}
    ghi = {r["id"]: r for r in read_records(tep) if list(r["perm"]) == list(IDENTITY)}
    lech, doi, n = 0.0, 0, 0
    for i, ma in enumerate(IDS):
        if ma not in ghi:
            continue
        n += 1
        cu = np.array(ghi[ma]["logp_pos"], dtype=np.float64)
        lech = max(lech, float(np.abs(cu - np.array(chu[i])).max()))
        doi += int(int(cu.argmax()) != int(np.argmax(chu[i])))
    return {"co_ban_ghi": True, "n_cau_so": n, "lech_logp_lon_nhat": lech, "n_doi_lua_chon": doi}


def do_fp16(role):
    p_out = OUT_DIR / f"output_error_{role}{HAU_TO}.csv"
    p_ref = OUT_DIR / f"ref_{role}{HAU_TO}.json"
    p_npy = TAM_DIR / f"ref_logp_{role}{HAU_TO}.npy"
    can_do = FORCE_RERUN or not p_out.exists()
    can_ref = FORCE_RERUN or not p_ref.exists() or not p_npy.exists()
    if not (can_do or can_ref):
        print(f"[{role}] đã có đủ kết quả, bỏ qua")
        return
    print(f"[{role}] tải {MODELS[role]} ở FP16; cần làm:", [t for t, c in (("đầu ra từng lớp", can_do), ("chuẩn tham chiếu", can_ref)) if c])
    model, processor = load_model(MODELS[role], "fp16")
    try:
        if can_do:
            layers = linear_layers(model)
            t0 = time.time()
            with OutputErrorProbe(layers, MAIN_CONFIGS) as probe, torch.inference_mode():
                for p in PROMPTS[:n_probe]:
                    model(**build_inputs(processor, p, model.device, False, ANSWER_PREFIX))
            df = pd.DataFrame(probe.rows())
            df["n_prompts"] = n_probe
            ghi_csv(df, p_out)
            print(f"[{role}] sai số đầu ra của {df['layer'].nunique()}/{len(layers)} lớp được gọi: xong sau {time.time() - t0:.0f} s")
        if can_ref:
            scorer = HFLetterScorer(model, processor, answer_prefix=ANSWER_PREFIX)
            t0 = time.time()
            ref = tham_chieu_fp16(scorer)
            rec = {"role": role, "model": MODELS[role], "n": len(IDS), "ids": IDS, "letter_ids": scorer.letter_ids,
                   "giay": time.time() - t0, "moi_truong": ENV}
            rec.update(tom_tat_tham_chieu(ref, scorer))
            rec["so_voi_luot_cham_chinh"] = so_voi_luot_cham_chinh(role, rec["logp_letters"])
            if p_ref.exists() and not FORCE_RERUN:
                # Phiên mới tính lại chuẩn tham chiếu: bản đã ghi trên Drive được GIỮ, chỉ báo độ lệch
                cu = json.loads(p_ref.read_text(encoding="utf-8"))
                lech = float(np.abs(np.array(cu["logp_letters"]) - np.array(rec["logp_letters"])).max())
                print(f"[{role}] chuẩn tham chiếu tính lại lệch bản đã ghi nhiều nhất {lech:.2e}"
                      + ("" if lech < 1e-4 else "  <-- LỆCH LỚN: chạy lại với FORCE_RERUN = True cho cả mô hình này"))
            else:
                ghi_json(p_ref, rec)
            np.save(p_npy, ref)
            mt = rec["so_voi_luot_cham_chinh"]
            print(f"[{role}] chuẩn tham chiếu: xong sau {rec['giay']:.0f} s; kiểm môi trường:",
                  f"lệch log-xác suất lớn nhất {mt['lech_logp_lon_nhat']:.2e}, {mt['n_doi_lua_chon']}/{mt['n_cau_so']} câu đổi lựa chọn"
                  if mt["co_ban_ghi"] else "không có bản ghi lượt chấm chính để so")
    finally:
        del model
        free_model()


for role in ROLES:
    do_fp16(role)
''')

md(r'''
## 5. Ảnh hưởng lên cả mô hình (Mục 8 của notebook 02)

Với mỗi cấu hình chính: tải lại mô hình FP16, thay trọng số của mọi lớp tuyến tính bằng $\hat W$ (lượng tử hóa mô phỏng), rồi so từng câu với chuẩn tham chiếu FP16. Làm tương tự với mô hình tải qua bitsandbytes. Mỗi cấu hình một tệp `e2e_<vai trò>_<cấu hình>.json`, ghi **theo từng câu** (KL, log-xác suất bốn chữ cái, token xác suất cao nhất) để mọi con số tổng hợp tính lại được mà không cần mô hình.

Mỗi cấu hình phải tải lại mô hình nên đây là mục chạy lâu nhất; mỗi cấu hình xong được ghi ngay ra Drive.
''')

code(r'''
@torch.inference_mode()
def so_voi_tham_chieu(scorer, ref):
    # Chấm từng câu bằng mô hình đã lượng tử hóa và so ngay với hàng tương ứng của chuẩn tham chiếu
    kl, chu, top1 = [], [], []
    t0 = time.time()
    for n, p in enumerate(PROMPTS, 1):
        logp = scorer.next_token_logp(p).double().cpu().numpy()
        r = ref[n - 1].astype(np.float64)
        co = np.isfinite(r)                                   # token FP16 cho xác suất 0 không góp vào KL
        kl.append(float((np.exp(r[co]) * (r[co] - logp[co])).sum()))
        chu.append(letter_logp(logp, scorer))
        top1.append(int(logp.argmax()))
        if n % 100 == 0:
            print(f"    {n}/{len(PROMPTS)} câu, {time.time() - t0:.0f} s")
    return {"kl": kl, "logp_letters": chu, "top1": top1, "pred": np.array(chu).argmax(axis=1).tolist(),
            "giay_cham": time.time() - t0}


def chay_e2e(role, tag, cfg=None, bnb_mode=None):
    path = OUT_DIR / f"e2e_{role}_{tag}{HAU_TO}.json"
    if path.exists() and not FORCE_RERUN:
        print(f"[{role} | {tag}] đã có kết quả, bỏ qua")
        return
    p_npy = TAM_DIR / f"ref_logp_{role}{HAU_TO}.npy"
    if not p_npy.exists():
        print(f"[{role} | {tag}] chưa có chuẩn tham chiếu FP16 ở máy ảo này: chạy lại ô của Mục 4 trước")
        return
    ref = np.load(p_npy)
    rec = {"role": role, "model": MODELS[role], "tag": tag, "n": len(IDS), "ids": IDS, "moi_truong": ENV}
    model = None
    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        if cfg is not None:                                   # bản tự cài: FP16 rồi lượng tử hóa mô phỏng
            model, processor = load_model(MODELS[role], "fp16")
            rec.update(quantize_model_(model, cfg))
            rec["kind"] = "tu_cai_mo_phong"
        else:                                                 # thư viện chuẩn
            model, processor = load_model(MODELS[role], bnb_mode)
            rec["kind"] = "bitsandbytes"
            rec["bytes_by_module_class"] = bytes_by_module_class(model)
            rec["param_gb"] = sum(rec["bytes_by_module_class"].values()) / 2**30
        rec["giay_tai_va_luong_tu_hoa"] = time.time() - t0
        scorer = HFLetterScorer(model, processor, answer_prefix=ANSWER_PREFIX)
        rec.update(so_voi_tham_chieu(scorer, ref))
        if torch.cuda.is_available():
            rec["peak_gpu_gb"] = torch.cuda.max_memory_allocated() / 2**30
        ghi_json(path, rec)
        print(f"[{role} | {tag}] KL trung bình {np.mean(rec['kl']):.2e}; xong sau {time.time() - t0:.0f} s")
    except Exception:
        print(f"[{role} | {tag}] LỖI:")
        traceback.print_exc()
    finally:
        del model
        free_model()


for role in ROLES:
    for cfg in MAIN_CONFIGS:
        chay_e2e(role, cfg.name, cfg=cfg)
    for mode in BNB_MODES:
        chay_e2e(role, f"bnb-{mode}", bnb_mode=mode)
''')

md(r'''
## 6. Tổng hợp

Các ô dưới chỉ đọc tệp kết quả trên Drive (không cần GPU), chạy lại được bất cứ lúc nào.

### 6.1. Kiểm môi trường và chuẩn tham chiếu FP16
''')

code(r'''
def doc_json(p):
    return json.loads(p.read_text(encoding="utf-8"))


REF = {r: doc_json(OUT_DIR / f"ref_{r}{HAU_TO}.json") for r in ROLES if (OUT_DIR / f"ref_{r}{HAU_TO}.json").exists()}
rows = []
for role, r in REF.items():
    assert r["ids"] == IDS, f"{role}: chuẩn tham chiếu thuộc bộ câu khác"
    dung = int((np.array(r["pred"]) == GOLD).sum())
    lo, hi = wilson_interval(dung, len(IDS))
    mt = r["so_voi_luot_cham_chinh"]
    rows.append({"mo_hinh": TEN[role], "so_cau": len(IDS), "cau_dung_fp16": dung, "acc_fp16": dung / len(IDS),
                 "wilson_duoi": lo, "wilson_tren": hi, "khoi_xs_nho_nhat": float(np.min(r["mass"])),
                 "co_ban_ghi_luot_chinh": mt["co_ban_ghi"], "n_cau_so": mt.get("n_cau_so"),
                 "lech_logp_lon_nhat": mt.get("lech_logp_lon_nhat"), "n_doi_lua_chon": mt.get("n_doi_lua_chon")})
bang_tham_chieu = pd.DataFrame(rows)
if len(bang_tham_chieu):
    ghi_csv(bang_tham_chieu, OUT_DIR / f"bang_tham_chieu{HAU_TO}.csv")
    hien(bang_tham_chieu)
''')

md(r'''
### 6.2. Sai số trên đầu ra của từng lớp và cận B4

Bảng chính tính trên các lớp của **tháp ngôn ngữ** (với prompt dạng chữ, chỉ các lớp này được gọi). `ti_so_dau_ra_tren_trong_so` là trung vị, qua các lớp, của sai số tương đối trên đầu ra chia cho sai số tương đối trên trọng số của cùng lớp (lấy từ notebook 02): lớn hơn 1 nghĩa là kích hoạt thật làm sai số nặng hơn mức "trung bình" của trọng số.
''')

code(r'''
OUT = {r: pd.read_csv(OUT_DIR / f"output_error_{r}{HAU_TO}.csv") for r in ROLES
       if (OUT_DIR / f"output_error_{r}{HAU_TO}.csv").exists()}
rows = []
for role, df in OUT.items():
    df["tower"] = df["layer"].map(tower_of)
    print(TEN[role], "- số lớp được gọi theo tháp:", df.drop_duplicates("layer")["tower"].value_counts().to_dict())
    w = None
    if (DIR_02 / f"weight_error_{role}.csv").exists():
        w = pd.read_csv(DIR_02 / f"weight_error_{role}.csv")[["layer", "config", "rel_fro"]]
    for cname, g in df.groupby("config", sort=False):
        for thap, h in [("language", g[g["tower"] == "language"]), ("moi_thap", g)]:
            if not len(h):
                continue
            row = {"mo_hinh": TEN[role], "cau_hinh": cname, "thap": thap, "so_lop": len(h), "so_cau": int(h["n_prompts"].iloc[0]),
                   "out_rel_err_trung_vi": h["out_rel_err"].median(), "out_rel_err_max": h["out_rel_err"].max(),
                   "bound_ratio_max": h["bound_ratio_max"].max(), "so_lop_vuot_can": int((h["bound_ratio_max"] > 1 + 1e-4).sum()),
                   "bound_tightness_trung_vi": h["bound_tightness"].median(),
                   "x_peak_over_rms_trung_vi": h["x_peak_over_rms"].median()}
            if w is not None:
                m = h.merge(w, on=["layer", "config"])
                row["so_lop_co_sai_so_trong_so"] = len(m)
                row["ti_so_dau_ra_tren_trong_so"] = (m["out_rel_err"] / m["rel_fro"]).median() if len(m) else None
            rows.append(row)
bang_dau_ra = pd.DataFrame(rows)
if len(bang_dau_ra):
    ghi_csv(bang_dau_ra, OUT_DIR / f"bang_sai_so_dau_ra{HAU_TO}.csv")
    hien(bang_dau_ra[bang_dau_ra["thap"] == "language"].drop(columns=["thap"]))
    vuot = int(bang_dau_ra.loc[bang_dau_ra["thap"] == "moi_thap", "so_lop_vuot_can"].sum())
    print("\nCẬN B4:", "đúng ở mọi lớp và mọi cấu hình (bound_ratio_max ≤ 1)" if vuot == 0 else f"BỊ VƯỢT ở {vuot} (lớp, cấu hình)")
''')

md(r'''
### 6.3. Mức cả mô hình

`cung_chu_cai`: tỉ lệ câu mà mô hình lượng tử hóa chọn cùng chữ cái với FP16. `acc`: độ chính xác (chỉ thứ tự phương án gốc), kèm khoảng Wilson 95%. `p_mcnemar`: kiểm định McNemar chính xác so với FP16 trên cùng 500 câu, **chưa** hiệu chỉnh cho nhiều phép thử.
''')

code(r'''
rows = []
for role in ROLES:
    if role not in REF:
        continue
    pred_fp = np.array(REF[role]["pred"])
    top_fp = np.array(REF[role]["top1"])
    dung_fp = pred_fp == GOLD
    for tag in [c.name for c in MAIN_CONFIGS] + [f"bnb-{m}" for m in BNB_MODES]:
        p = OUT_DIR / f"e2e_{role}_{tag}{HAU_TO}.json"
        if not p.exists():
            continue
        r = doc_json(p)
        assert r["ids"] == IDS, f"{p.name}: thuộc bộ câu khác"
        pred, kl = np.array(r["pred"]), np.array(r["kl"])
        dung = pred == GOLD
        n10, n01 = int((dung_fp & ~dung).sum()), int((~dung_fp & dung).sum())
        lo, hi = wilson_interval(int(dung.sum()), len(IDS))
        rows.append({"mo_hinh": TEN[role], "cau_hinh": tag, "loai": r["kind"], "bits_per_weight": r.get("bits_per_weight"),
                     "so_cau": len(IDS), "kl_trung_binh": kl.mean(), "kl_trung_vi": float(np.median(kl)), "kl_max": kl.max(),
                     "cung_token_dau": float((np.array(r["top1"]) == top_fp).mean()),
                     "cung_chu_cai": float((pred == pred_fp).mean()),
                     "cau_dung": int(dung.sum()), "acc": float(dung.mean()), "wilson_duoi": lo, "wilson_tren": hi,
                     "acc_fp16": float(dung_fp.mean()), "hieu_acc": float(dung.mean() - dung_fp.mean()),
                     "fp16_dung_ban_nay_sai": n10, "fp16_sai_ban_nay_dung": n01, "p_mcnemar": mcnemar(n10, n01)["p_exact"],
                     "param_gb": r.get("param_gb"), "giay_cham": r.get("giay_cham")})
bang_ca_mo_hinh = pd.DataFrame(rows)
if len(bang_ca_mo_hinh):
    ghi_csv(bang_ca_mo_hinh, OUT_DIR / f"bang_ca_mo_hinh{HAU_TO}.csv")
    hien(bang_ca_mo_hinh.drop(columns=["loai", "so_cau", "wilson_duoi", "wilson_tren", "param_gb", "giay_cham"]))
''')

md(r'''
### 6.4. Lưu tệp tổng hợp
''')

code(r'''
du = {"tham_chieu": len(REF) == len(ROLES), "dau_ra": len(OUT) == len(ROLES),
      "ca_mo_hinh": len(bang_ca_mo_hinh) == len(ROLES) * (len(MAIN_CONFIGS) + len(BNB_MODES))}
ghi_json(OUT_DIR / f"a3_cau_that{HAU_TO}.json", {
    "thong_tin": {k: v for k, v in config.items() if k not in ("ids", "gold", "subject")},
    "du": du,
    "bang": {"tham_chieu": json.loads(bang_tham_chieu.to_json(orient="records", force_ascii=False)),
             "sai_so_dau_ra": json.loads(bang_dau_ra.to_json(orient="records", force_ascii=False)),
             "ca_mo_hinh": json.loads(bang_ca_mo_hinh.to_json(orient="records", force_ascii=False))},
})
print("Đã đủ từng phần:", du)
print("XONG A3 câu thật" if all(du.values()) else "CHƯA ĐỦ: bấm Run all lại để làm tiếp phần còn thiếu")
for p in sorted(OUT_DIR.iterdir()):
    print(f"  {p.name:45s} {p.stat().st_size:>10,} byte")
''')

md(r'''
## 7. Cách đọc kết quả và gửi lại

**Đọc.**

- *Kiểm môi trường (6.1).* `lech_logp_lon_nhat` bằng 0 và `n_doi_lua_chon` bằng 0 nghĩa là notebook này chấm FP16 giống hệt lượt chấm chính; mọi so sánh ở 6.3 khi đó đứng trên cùng một nền.
- *Cận B4 (6.2).* `bound_ratio_max` $\le 1$ ở mọi lớp là điều định lý của B4 bảo đảm; con số đáng nói là `bound_tightness`: cận lỏng đến mức nào trên kích hoạt thật.
- *Sai số đầu ra so với sai số trọng số (6.2).* Tỉ số quanh 1 nghĩa là kích hoạt không làm tình hình xấu đi; lớn hơn hẳn 1 ở lớp có `x_peak_over_rms` cao là hiện tượng kích hoạt ngoại lai mà B4 nói tới.
- *Cả mô hình (6.3).* Thước đo chính là KL và tỉ lệ cùng chữ cái với FP16. Hiệu độ chính xác trên 500 câu chỉ phát hiện được chênh lệch lớn.

**Gửi lại cho trợ giảng:** không cần chép gì; báo là đã chạy xong (dòng `XONG A3 câu thật`), trợ giảng đọc thẳng thư mục `results/18_A3_dau_ra_cau_that` trên Drive. Nếu có dòng `LỖI`, `LỆCH LỚN` hoặc `BỊ VƯỢT`, chép nguyên văn dòng đó.

**Chỗ điền vào báo cáo sau khi chạy:** đoạn "Chưa đo" của mục A3 và câu cuối của nhận xét "Đối chiếu với cài đặt ở A3" trong phụ lục B4 (hai chỗ `[CHỜ CHẠY LẠI notebook 02, Mục 7--8]`).

## Kết quả sau khi chạy

**Kết quả** (Colab, Tesla T4, 30/11/2026, một phiên; python 3.13.16, torch 2.14.1+cu130, transformers 5.24.1, bitsandbytes 0.50.2, flash-linear-attention 0.6.0, accelerate 1.15.0). Lượt thật 500 câu (`N_CAU = None`, không có lượt thử 20 câu trước đó); mười ô mã chạy theo thứ tự, không ô nào lỗi, không dòng `LỖI`, `LỆCH LỚN` hay `BỊ VƯỢT`; từ tệp đầu đến tệp cuối khoảng 54 phút. Mọi con số dưới đây đã được tính lại từ tệp theo từng lớp và theo từng câu bằng `tools/soat_nb18.py` (không gọi mã của `src`) và trùng `a3_cau_that.json` (33 + 312 + 378 ô). Thứ tự bộ ba: Qwen3.5-0.8B / Qwen3.5-4B / Gemma 4 E2B. Bảng đầy đủ: phụ lục A3 của báo cáo.

- **Kiểm môi trường: KHÔNG trùng lượt chấm chính ở hai mô hình Qwen.** Lệch log-xác suất lớn nhất 0,031 / 0,038 / 1,0e-6; số câu đổi lựa chọn 3 / 3 / 1 trên 500. Ở hai mô hình Qwen chỉ 144 và 133 câu lệch dưới 1e-5. Cả bảy câu đổi lựa chọn là thế gần hòa (hai phương án dẫn đầu cách nhau không quá 1/64 nat ở cả hai lần chấm; ở Gemma dưới 1e-7). Số câu đúng theo lượt chấm chính 231 / 348 / 305, theo notebook này 233 / 348 / 304. **Nguyên nhân chưa xác định** (cùng hàm chấm; torch, transformers, bitsandbytes, flash-linear-attention cùng phiên bản với lượt chấm chính). Các phép so ở 6.3 dùng chuẩn FP16 của chính phiên này nên không bị ảnh hưởng; 3/500 là mức nền khi đọc "giữ lựa chọn".
- **Sai số đầu ra của lớp (16 câu, tháp ngôn ngữ 186 / 248 / 276 lớp).** Trung vị: 8 bit đối xứng 0,40 / 0,51 / 0,51 %; 8 bit bất đối xứng 0,36 / 0,44 / 0,44 %; 4 bit đối xứng 7,5 / 9,2 / 9,1 %; 4 bit bất đối xứng 6,1 / 7,5 / 7,5 %. Tỉ số đầu ra / trọng số (trung vị) 0,66 / 0,79–0,81 / 0,80–0,81.
- **Cận B4** đúng ở mọi lớp, mọi cấu hình; tỉ số lớn nhất 0,75 / 0,55 / 0,9995 (Gemma: 92 trên 1 104 cặp lớp–cấu hình trên 0,9, lớn nhất ở một lớp `per_layer_projection`). Trung bình |e| bằng 0,014–0,021 lần trung bình của cận.
- **Cả mô hình (500 câu), bản tự cài.** 8 bit: giữ lựa chọn 96,6–99,4 %, số câu đúng lệch FP16 không quá 2 câu, KL trung bình 0,27–2,44 (×10⁻³ nat). 4 bit: giữ lựa chọn 66,6–84,8 %, mất 9 đến 32 câu đúng; p McNemar chưa hiệu chỉnh dưới 0,05 ở bốn trong sáu phép so, sau Bonferroni cho 18 phép so chỉ còn Qwen3.5-0.8B 4 bit đối xứng (p = 0,002).
- **bitsandbytes.** INT8: giữ lựa chọn 89,6 / 92,8 / 93,8 %, mỗi mô hình mất 4 câu đúng (p ≥ 0,50). INT4: giữ lựa chọn 72,2 / 89,0 / 80,6 %, mất 12 / 8 / 17 câu đúng.
- **Gemma 4 E2B ở 4 bit có đuôi nặng:** KL trung bình 0,63 và 0,74 nat nhưng trung vị 0,016 và 0,061 nat.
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
