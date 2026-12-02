# Sinh notebook 19: ứng dụng web trình diễn (Gradio) chấm câu trắc nghiệm do người dùng gõ hoặc tải lên, bằng mô hình
# đích Qwen3.5-4B (FP16) và đúng quy trình của báo cáo (A1: bốn thứ tự phương án; A2: tập dự đoán LAC; D5: quy tắc từ chối).
# Phần lõi nằm ở src/demo/app.py và có test ở tests/test_demo_app.py; notebook chỉ nạp mô hình, tính ngưỡng và bật giao diện.
# Cách dùng: python3 tools/tao_nb19.py notebooks/19_demo_web.ipynb
import json
import sys

CELLS = []


def md(text):
    CELLS.append(("markdown", text.strip("\n")))


def code(text):
    CELLS.append(("code", text.strip("\n")))


md(r'''
# Đề tài 12 – Notebook 19: Ứng dụng web chấm câu trắc nghiệm

Notebook này bật một trang web nhỏ (Gradio) để **chấm câu trắc nghiệm bốn phương án do người dùng gõ hoặc tải lên**.
Nó dùng lại đúng quy trình của báo cáo, không có bước nào mới:

1. chấm mỗi câu ở bốn phép dịch vòng thứ tự phương án bằng mô hình đích Qwen3.5-4B (FP16), tiền tố `Đáp án: **` (mục A1);
2. lấy trung bình xác suất qua các lượt có khối xác suất từ 0,5 trở lên (quy ước của D3);
3. dựng tập dự đoán LAC với ngưỡng $\hat q$ ở $\alpha = 0{,}1$ (mục A2, B1);
4. trả lời khi tập có đúng một phương án, từ chối nếu không; dùng ngưỡng riêng của môn nếu biết môn (mục D5).

**Ngưỡng lấy từ đâu.** Từ lượt chấm chính đã lưu (`results/04_cham_chinh/dich__fp16__cyclic__dapan_dam.jsonl`, notebook 04),
hiệu chuẩn trên **toàn bộ** 5 713 câu: ở đây câu của người dùng là câu kiểm tra, nên không cần chừa phần kiểm tra.
Vì vậy các ngưỡng in ra dưới đây khác chút ít so với bảng của D5 (ở đó mỗi lần chia chỉ hiệu chuẩn trên một nửa số câu).

**Giới hạn.** Bảo đảm của conformal chỉ đúng khi câu mới hoán đổi được với các câu hiệu chuẩn (đề tốt nghiệp THPT
2017–2023). Với môn hoặc kiểu đề khác, kết quả chỉ để tham khảo. Câu cần hình vẽ không chấm được.

Cần GPU (Tesla T4 là đủ). Thời gian: tải mô hình vài phút; mỗi câu bốn lượt chấm.
''')

code(r'''
# Ô 1 – Gắn Drive và vào thư mục dự án (như các notebook trước)
import os
import sys
from pathlib import Path

try:
    from google.colab import drive
    drive.mount("/content/drive")
    BASE_DIR = Path("/content/drive/MyDrive/de-tai-12")
except ImportError:                      # chạy ngoài Colab: coi thư mục hiện tại là gốc dự án
    BASE_DIR = Path.cwd()
os.chdir(BASE_DIR)
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))
assert (BASE_DIR / "src" / "demo" / "app.py").exists(), "Thiếu src/demo/app.py: hãy chép bản mới của thư mục src lên Drive"
print("Thư mục dự án:", BASE_DIR)
''')

code(r'''
# Ô 2 – Cài thư viện. Ghim transformers như các notebook đã ra số liệu; gradio không ghim.
# Nếu Colab báo cần khởi động lại runtime thì khởi động lại rồi chạy tiếp từ Ô 1.
!pip -q install "transformers==5.24.1" accelerate gradio
!pip -q install flash-linear-attention || echo "KHÔNG cài được flash-linear-attention"
''')

code(r'''
# Ô 3 – Tính ngưỡng conformal từ lượt chấm chính đã lưu (không cần GPU)
from src.demo.app import ALPHA, MIN_MASS, cham_danh_sach, nguong_tu_luot_cham, tao_giao_dien
from src.eval.mcq import load_jsonl, read_records

DATA_PATH = BASE_DIR / "data" / "processed" / "eval_main.jsonl"
RUN_PATH = BASE_DIR / "results" / "04_cham_chinh" / "dich__fp16__cyclic__dapan_dam.jsonl"
assert DATA_PATH.exists(), f"Thiếu {DATA_PATH}"
assert RUN_PATH.exists(), f"Thiếu {RUN_PATH}"

questions = load_jsonl(DATA_PATH)
records = read_records(RUN_PATH)
nguong = nguong_tu_luot_cham(questions, records, alpha=ALPHA, min_mass=MIN_MASS,
                             nguon="đề tốt nghiệp THPT 2017–2023 (lượt chấm chính của báo cáo)")
print(f"Hiệu chuẩn trên {nguong.n_hieu_chuan} câu, alpha = {nguong.alpha}")
print(f"Ngưỡng chung: q̂ = {nguong.chung:.4f}  (phương án vào tập khi p >= {1 - nguong.chung:.4f})")
for mon, q in nguong.theo_mon.items():
    print(f"  {mon:20s} q̂ = {q:.4f}  (p >= {1 - q:.4f})")
''')

code(r'''
# Ô 4 – Nạp mô hình đích và bộ chấm
import torch

from src.eval.hf_scorer import HFLetterScorer
from src.utils.models import MODELS, load_model

assert torch.cuda.is_available(), "Cần GPU: Runtime > Change runtime type > T4 GPU"
model, processor = load_model(MODELS["dich"], "fp16")
scorer = HFLetterScorer(model, processor, answer_prefix="Đáp án: **")
print("Đã nạp", MODELS["dich"], "| bộ nhớ GPU đang dùng:", round(torch.cuda.memory_allocated() / 2**30, 2), "GiB")
''')

code(r'''
# Ô 5 – Kiểm nhanh: chấm lại 20 câu đầu của bộ chính và so lựa chọn với lượt chấm đã lưu.
# Lệch vài câu ở thế gần hòa là điều đã gặp (xem phần bổ sung cho A3 của báo cáo); lệch nhiều thì dừng lại kiểm môi trường.
from src.eval.analysis import question_probs
from src.eval.mcq import LETTERS
import numpy as np

mau = sorted(questions, key=lambda q: q.id)[:20]
da_luu = question_probs([r for r in records if r["id"] in {q.id for q in mau}], MIN_MASS)
moi = cham_danh_sach(mau, scorer, nguong)
trung = sum(r["du_doan"] == (LETTERS[int(np.argmax(da_luu[r["id"]]["p"]))] if da_luu[r["id"]]["p"] is not None else None) for r in moi)
print(f"Lựa chọn trùng lượt chấm đã lưu: {trung}/20 câu")
assert trung >= 18, "Lệch quá nhiều so với lượt chấm đã lưu: kiểm lại phiên bản thư viện và tiền tố trả lời"
''')

code(r'''
# Ô 6 – Bật giao diện. Đường dẫn công khai (dạng https://....gradio.live) sống tối đa 72 giờ và chỉ khi ô này còn chạy.
# Ai có đường dẫn đều dùng được, nên đừng đăng nó ở nơi công cộng. Dừng: bấm nút dừng của ô, hoặc chạy demo.close().
demo = tao_giao_dien(scorer, nguong, mo_hinh="Qwen3.5-4B (FP16)", gioi_han_cau=500)
demo.launch(share=True, debug=True)
''')

md(r'''
## Định dạng tệp tải lên

CSV có dòng tiêu đề, các cột: `question` (hoặc `cau_hoi`), `A`, `B`, `C`, `D`; tùy chọn `subject` (hoặc `mon`),
`answer` (hoặc `dap_an`, là chữ cái A–D), `id`. JSON (một danh sách) và JSONL với cùng tên trường cũng đọc được;
trường `options` (danh sách bốn chuỗi) thay được cho bốn cột A–D.

Tên môn phải viết đúng như ở Ô 3 thì ngưỡng riêng của môn mới được dùng; không có hoặc viết khác thì dùng ngưỡng chung.
Mỗi lần chấm tối đa 500 câu. Dòng hỏng được liệt kê và bỏ qua, không làm hỏng cả tệp.

Xem thử giao diện trên máy không có GPU (bộ chấm giả, mọi số là số giả): `python3 -m src.demo.app`.
''')


def build():
    cells = []
    for i, (kieu, noi_dung) in enumerate(CELLS):
        o = {"cell_type": kieu, "metadata": {}, "source": noi_dung.splitlines(keepends=True), "id": f"nb19-{i:02d}"}
        if kieu == "code":
            o.update({"execution_count": None, "outputs": []})
        cells.append(o)
    return {
        "cells": cells,
        "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                     "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "language_info": {"name": "python"}},
        "nbformat": 4,
        "nbformat_minor": 5,
    }


if __name__ == "__main__":
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(build(), f, ensure_ascii=False, indent=1)
    print("đã ghi", sys.argv[1], "với", len(CELLS), "ô")
