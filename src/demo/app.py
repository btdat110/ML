"""Ứng dụng web nhỏ: chấm câu trắc nghiệm bốn phương án do người dùng gõ hoặc tải lên, bằng đúng quy trình của báo cáo.

Quy trình cho MỖI câu (như các mục A1, A2, D5 của báo cáo):
  1. chấm câu ở bốn phép dịch vòng thứ tự phương án bằng bộ chấm theo log-xác suất (src/eval/hf_scorer.py);
  2. bỏ lượt có khối xác suất trên bốn chữ cái dưới MIN_MASS, lấy trung bình xác suất các lượt còn lại (khử thiên lệch vị trí);
  3. dựng tập dự đoán LAC: gồm mọi phương án có 1 - p <= q̂, với q̂ đã hiệu chuẩn trên lượt chấm chính;
  4. trả lời nếu tập có đúng một phương án, từ chối nếu không (quy tắc của D5).

Phần lõi ở tệp này chỉ cần NumPy và chạy được với bất kỳ bộ chấm nào có hàm score(prompt) -> 4 log-xác suất, nên
test dùng bộ chấm giả. Gradio chỉ được nạp trong `tao_giao_dien` (chạy trên Colab: notebooks/19_demo_web.ipynb).

GIỚI HẠN PHẢI NÓI VỚI NGƯỜI DÙNG (giao diện có in ra): ngưỡng q̂ hiệu chuẩn trên đề tốt nghiệp THPT 2017–2023, nên
bảo đảm độ phủ chỉ đúng khi câu mới "hoán đổi được" với các câu đó; câu cần hình vẽ không chấm được.
"""
from __future__ import annotations

import csv
import io
import json
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from src.conformal.split import conformal_quantile
from src.eval.analysis import question_probs
from src.eval.mcq import IDENTITY, LETTERS, MCQ, has_position_reference, make_permutations, score_question

MIN_MASS = 0.5          # như D3: lượt có khối xác suất dưới mức này bị loại
ALPHA = 0.1             # mức sai cho phép của tập dự đoán, như quy tắc đề xuất ở D5

# Tên cột được chấp nhận trong tệp tải lên (không phân biệt hoa thường, bỏ khoảng trắng hai đầu)
_COT = {
    "question": ("question", "cau_hoi", "câu hỏi", "cau hoi", "de_bai", "đề bài"),
    "subject": ("subject", "mon", "môn", "mon_hoc", "môn học"),
    "answer": ("answer", "dap_an", "đáp án", "dap an"),
    "id": ("id", "ma", "mã", "stt"),
}


# --------------------------------------------------------------------------------------
# 1. Đọc câu hỏi do người dùng đưa vào
# --------------------------------------------------------------------------------------

def _lay(d: dict, ten: str):
    """Lấy giá trị của một trường theo các tên cột được chấp nhận; không có thì trả về None."""
    thuong = {str(k).strip().lower(): v for k, v in d.items() if k is not None}
    for k in _COT[ten]:
        if k in thuong and thuong[k] is not None and str(thuong[k]).strip() != "":
            return thuong[k]
    return None


def tao_cau(d: dict, stt: int) -> MCQ:
    """Dựng một câu hỏi từ một dòng dữ liệu. Báo lỗi bằng ValueError kèm lý do đọc được.

    Phương án lấy từ bốn cột A, B, C, D hoặc từ trường `options` (danh sách 4 chuỗi). Đáp án (nếu có) nhận chữ cái
    A–D hoặc chỉ số 0–3; không có đáp án thì `answer` = -1.
    """
    cau_hoi = _lay(d, "question")
    if cau_hoi is None:
        raise ValueError("thiếu nội dung câu hỏi (cột `question` hoặc `cau_hoi`)")
    thuong = {str(k).strip().lower(): v for k, v in d.items() if k is not None}
    if isinstance(thuong.get("options"), (list, tuple)):
        phuong_an = [str(x).strip() for x in thuong["options"]]
    else:
        phuong_an = [str(thuong.get(c.lower(), "") or "").strip() for c in LETTERS]
    if len(phuong_an) != len(LETTERS) or any(not x for x in phuong_an):
        raise ValueError("cần đủ bốn phương án A, B, C, D và không phương án nào để trống")
    if len(set(phuong_an)) != len(LETTERS):
        raise ValueError("có hai phương án trùng nội dung")
    dap_an = _lay(d, "answer")
    if dap_an is None:
        chi_so = -1
    else:
        s = str(dap_an).strip().upper()
        if s in LETTERS:
            chi_so = LETTERS.index(s)
        elif s in {"0", "1", "2", "3"}:
            chi_so = int(s)
        else:
            raise ValueError(f"đáp án phải là A, B, C hoặc D, thấy `{dap_an}`")
    ma = _lay(d, "id")
    return MCQ(id=str(ma) if ma is not None else f"cau_{stt}", question=str(cau_hoi).strip(), options=tuple(phuong_an),
               answer=chi_so, subject=str(_lay(d, "subject") or "").strip(),
               shuffle_ok=not has_position_reference(phuong_an))


def doc_cau_hoi(noi_dung: str, ten_tep: str = "") -> tuple:
    """Đọc câu hỏi từ nội dung một tệp CSV, JSON (danh sách) hoặc JSONL.

    Trả về (danh sách MCQ, danh sách lỗi). Dòng hỏng không làm hỏng cả tệp: nó được ghi vào danh sách lỗi
    dưới dạng "dòng i: lý do" và bị bỏ qua. Mã câu trùng nhau cũng là lỗi (câu sau bị bỏ).
    """
    duoi = Path(ten_tep).suffix.lower()
    van_ban = noi_dung.lstrip("﻿")
    loi, dong = [], []
    try:
        if duoi == ".csv" or (not duoi and not van_ban.lstrip().startswith(("[", "{"))):
            dong = list(csv.DictReader(io.StringIO(van_ban)))
        elif duoi == ".jsonl" or (van_ban.lstrip().startswith("{") and "\n" in van_ban.strip()):
            dong = [json.loads(l) for l in van_ban.splitlines() if l.strip()]
        else:
            du_lieu = json.loads(van_ban)
            dong = du_lieu if isinstance(du_lieu, list) else [du_lieu]
    except (json.JSONDecodeError, csv.Error) as e:
        return [], [f"không đọc được tệp: {e}"]
    cau, da_co = [], set()
    for i, d in enumerate(dong, start=1):
        try:
            if not isinstance(d, dict):
                raise ValueError("mỗi câu phải là một đối tượng có tên trường")
            q = tao_cau(d, i)
            if q.id in da_co:
                raise ValueError(f"mã câu `{q.id}` bị trùng")
            da_co.add(q.id)
            cau.append(q)
        except ValueError as e:
            loi.append(f"dòng {i}: {e}")
    return cau, loi


# --------------------------------------------------------------------------------------
# 2. Ngưỡng conformal
# --------------------------------------------------------------------------------------

# Tên gọn hay gặp của các môn trong dữ liệu (viết theo khóa đã chuẩn hóa của `khoa_mon`)
_TEN_GON_MON = {
    "toán học": "toán", "lí": "vật lí", "hóa": "hóa học", "sinh": "sinh học", "sử": "lịch sử", "địa": "địa lí",
    "gdcd": "giáo dục công dân", "anh": "tiếng anh", "anh văn": "tiếng anh",
}


def khoa_mon(mon: str) -> str:
    """Khóa để so tên môn, bỏ qua những khác biệt chỉ ở cách viết.

    Chuẩn Unicode NFC (tệp lưu trên macOS có thể ở dạng tổ hợp NFD, trông giống mà không bằng), chữ thường, gộp khoảng
    trắng, "lý" -> "lí" (Vật lý, Địa lý), dấu kiểu cũ "hoá" -> "hóa", rồi vài tên gọn ("Lí", "Hóa", "GDCD", ...).
    """
    s = re.sub(r"\s+", " ", unicodedata.normalize("NFC", str(mon or "")).strip().lower())
    s = re.sub(r"\bhoá\b", "hóa", re.sub(r"\blý\b", "lí", s))
    return _TEN_GON_MON.get(s, s)


@dataclass(frozen=True)
class Nguong:
    """Ngưỡng q̂ của tập dự đoán LAC: một ngưỡng chung và (nếu có) ngưỡng riêng từng môn."""

    alpha: float
    chung: float
    theo_mon: dict = field(default_factory=dict)
    n_hieu_chuan: int = 0
    nguon: str = ""

    def mon_khop(self, mon: str) -> Optional[str]:
        """Tên môn (đúng như trong dữ liệu hiệu chuẩn) mà `mon` chỉ tới, hoặc None nếu không khớp môn nào."""
        if mon in self.theo_mon:
            return mon
        k = khoa_mon(mon)
        return next((ten for ten in self.theo_mon if k and khoa_mon(ten) == k), None)

    def cua(self, mon: str) -> tuple:
        """(q̂, loại ngưỡng) dùng cho một câu thuộc môn `mon`: ngưỡng riêng nếu biết môn, không thì ngưỡng chung."""
        ten = self.mon_khop(mon)
        if ten is not None:
            return self.theo_mon[ten], "riêng môn"
        return self.chung, "chung"


def mon_khong_khop(questions: Sequence[MCQ], nguong: Nguong) -> Counter:
    """Đếm các tên môn (khác rỗng) không khớp môn nào có ngưỡng riêng: những câu đó đang dùng ngưỡng chung."""
    return Counter(q.subject for q in questions if q.subject and nguong.mon_khop(q.subject) is None)


def tinh_nguong(probs, labels: Sequence[int], subjects: Sequence[str], alpha: float = ALPHA, nguon: str = "") -> Nguong:
    """Hiệu chuẩn q̂ trên TOÀN BỘ các câu đưa vào (câu mới là câu kiểm tra, nên không cần chừa phần kiểm tra).

    Điểm không phù hợp là LAC: s = 1 - p(đáp án đúng). q̂ là giá trị nhỏ thứ ceil((n+1)(1-alpha)) (Mục B1).
    """
    probs = np.asarray(probs, dtype=np.float64)
    labels = np.asarray(labels, dtype=int)
    assert probs.ndim == 2 and probs.shape == (len(labels), len(LETTERS)) and len(subjects) == len(labels)
    diem = 1.0 - probs[np.arange(len(labels)), labels]
    theo_mon = {}
    for mon in sorted(set(subjects)):
        chon = np.array([s == mon for s in subjects])
        if mon and chon.sum() > 0:
            theo_mon[mon] = float(conformal_quantile(diem[chon], alpha))
    return Nguong(alpha=alpha, chung=float(conformal_quantile(diem, alpha)), theo_mon=theo_mon, n_hieu_chuan=len(labels), nguon=nguon)


def nguong_tu_luot_cham(questions: Sequence[MCQ], records: Sequence[dict], alpha: float = ALPHA, min_mass: float = MIN_MASS,
                        nguon: str = "") -> Nguong:
    """Ngưỡng từ lượt chấm chính đã lưu (results/04_cham_chinh/dich__fp16__cyclic__dapan_dam.jsonl).

    Câu không còn lượt nào đạt `min_mass` nhận phân phối đều, đúng như quy ước của D3.
    """
    thong_tin = question_probs(records, min_mass)
    probs, labels, subjects = [], [], []
    for q in questions:
        if q.id not in thong_tin:
            continue
        p = thong_tin[q.id]["p"]
        probs.append(np.full(len(LETTERS), 1.0 / len(LETTERS)) if p is None else p)
        labels.append(q.answer)
        subjects.append(q.subject)
    if not probs:
        raise ValueError("không câu nào của tệp dữ liệu có trong lượt chấm đã lưu")
    return tinh_nguong(probs, labels, subjects, alpha, nguon)


# --------------------------------------------------------------------------------------
# 3. Chấm và quyết định
# --------------------------------------------------------------------------------------

def cham_cau(q: MCQ, scorer, min_mass: float = MIN_MASS) -> dict:
    """Chấm một câu: bốn phép dịch vòng (hoặc chỉ thứ tự gốc nếu phương án nhắc tới vị trí của phương án khác).

    Trả về {"p": xác suất khử thiên lệch (ndarray 4) hoặc None nếu không lượt nào đạt ngưỡng khối xác suất,
            "n_luot": số lượt đã chấm, "n_dung": số lượt được dùng, "khoi_tb": khối xác suất trung bình}.
    """
    perms = make_permutations("cyclic") if q.shuffle_ok else [IDENTITY]
    # đáp án không ảnh hưởng tới điểm; score_question cần một chỉ số hợp lệ để ghi bản ghi
    q_cham = q if q.answer >= 0 else MCQ(id=q.id, question=q.question, options=q.options, answer=0, subject=q.subject, shuffle_ok=q.shuffle_ok)
    ban_ghi = [score_question(q_cham, perm, scorer) for perm in perms]
    tt = question_probs(ban_ghi, min_mass)[q.id]
    return {"p": tt["p"], "n_luot": tt["n_records"], "n_dung": tt["n_used"], "khoi_tb": float(np.mean([r["mass"] for r in ban_ghi]))}


def quyet_dinh(p: Optional[np.ndarray], nguong: Nguong, mon: str = "") -> dict:
    """Từ xác suất khử thiên lệch tới tập dự đoán và quyết định trả lời hay từ chối.

    Tập dự đoán LAC: {y : 1 - p[y] <= q̂}. Trả lời khi và chỉ khi tập có đúng một phương án. p = None (mô hình không
    đặt đủ xác suất lên bốn chữ cái ở lượt nào) thì tập là cả bốn phương án và luôn từ chối.
    """
    q_hat, loai = nguong.cua(mon)
    if p is None:
        return {"tap": list(LETTERS), "tra_loi": False, "chon": None, "q_hat": q_hat, "loai_nguong": loai, "ly_do": "khối xác suất thấp ở mọi lượt"}
    p = np.asarray(p, dtype=np.float64)
    trong_tap = (1.0 - p) <= q_hat
    tap = [LETTERS[i] for i in range(len(LETTERS)) if trong_tap[i]]
    chon = LETTERS[int(np.argmax(p))]
    tra_loi = len(tap) == 1
    ly_do = "" if tra_loi else ("tập dự đoán rỗng: không phương án nào đủ xác suất" if not tap else f"tập dự đoán có {len(tap)} phương án")
    return {"tap": tap, "tra_loi": tra_loi, "chon": chon, "q_hat": q_hat, "loai_nguong": loai, "ly_do": ly_do}


def cham_danh_sach(questions: Sequence[MCQ], scorer, nguong: Nguong, min_mass: float = MIN_MASS) -> list:
    """Chấm một danh sách câu. Mỗi phần tử là một dict phẳng, ghi thẳng được ra CSV."""
    ket_qua = []
    for q in questions:
        c = cham_cau(q, scorer, min_mass)
        d = quyet_dinh(c["p"], nguong, q.subject)
        p = c["p"]
        dong = {"id": q.id, "mon": q.subject, "cau_hoi": q.question}
        for i, chu in enumerate(LETTERS):
            dong[f"p_{chu}"] = None if p is None else round(float(p[i]), 4)
        dong.update({"du_doan": d["chon"], "tap_du_doan": "".join(d["tap"]), "quyet_dinh": "trả lời" if d["tra_loi"] else "từ chối",
                     "ly_do_tu_choi": d["ly_do"], "nguong": d["loai_nguong"], "q_hat": round(d["q_hat"], 4),
                     "so_luot_dung": f"{c['n_dung']}/{c['n_luot']}", "khoi_xac_suat_tb": round(c["khoi_tb"], 4),
                     "dap_an": LETTERS[q.answer] if q.answer >= 0 else "", "dung": (d["chon"] == LETTERS[q.answer]) if q.answer >= 0 and d["chon"] else None})
        ket_qua.append(dong)
    return ket_qua


def tom_tat(ket_qua: Sequence[dict]) -> dict:
    """Số liệu gộp của một lần chấm. Các tỉ lệ cần đáp án chỉ tính trên những câu có đáp án."""
    n = len(ket_qua)
    tra_loi = [r for r in ket_qua if r["quyet_dinh"] == "trả lời"]
    co_dap_an = [r for r in ket_qua if r["dap_an"]]
    out = {"so_cau": n, "so_tra_loi": len(tra_loi), "ti_le_tra_loi": len(tra_loi) / n if n else None, "so_co_dap_an": len(co_dap_an)}
    if co_dap_an:
        dung = [r for r in co_dap_an if r["dung"]]
        tl = [r for r in co_dap_an if r["quyet_dinh"] == "trả lời"]
        tl_dung = [r for r in tl if r["dung"]]
        out.update({"do_chinh_xac_moi_cau": len(dung) / len(co_dap_an),
                    "do_chinh_xac_khi_tra_loi": len(tl_dung) / len(tl) if tl else None,
                    "ti_le_tra_loi_sai": (len(tl) - len(tl_dung)) / len(co_dap_an),      # đại lượng được bảo đảm không vượt alpha
                    "do_phu": sum(r["dap_an"] in r["tap_du_doan"] for r in co_dap_an) / len(co_dap_an)})
    return out


def ra_csv(ket_qua: Sequence[dict]) -> str:
    """Ghi kết quả ra chuỗi CSV (UTF-8 có BOM để Excel mở đúng tiếng Việt)."""
    if not ket_qua:
        return ""
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(ket_qua[0].keys()))
    w.writeheader()
    w.writerows(ket_qua)
    return "﻿" + buf.getvalue()


# --------------------------------------------------------------------------------------
# 4. Bộ chấm giả (cho test và để xem thử giao diện khi không có GPU)
# --------------------------------------------------------------------------------------

class BoChamGia:
    """Bộ chấm tất định KHÔNG dùng mô hình: chỉ để thử đường đi của dữ liệu. MỌI SỐ NÓ CHO RA LÀ SỐ GIẢ.

    Phương án có chuỗi dài nhất nhận log-xác suất cao nhất; `do_tu_tin` càng lớn thì phân phối càng nhọn.
    """

    def __init__(self, do_tu_tin: float = 3.0, khoi: float = 0.99):
        self.do_tu_tin, self.khoi = do_tu_tin, khoi

    def score(self, prompt: str) -> np.ndarray:
        dong = [l for l in prompt.split("\n") if l[:2] in {f"{c}." for c in LETTERS}]
        do_dai = np.array([len(l) for l in dong], dtype=np.float64)
        logit = self.do_tu_tin * (do_dai - do_dai.max()) / max(1.0, do_dai.std() + 1e-9)
        return logit - np.log(np.exp(logit).sum()) + np.log(self.khoi)


# --------------------------------------------------------------------------------------
# 5. Giao diện Gradio
# --------------------------------------------------------------------------------------

LOI_CANH_BAO = (
    "**Cách đọc kết quả.** Mô hình: {mo_hinh}. Mỗi câu được chấm ở bốn thứ tự phương án rồi lấy trung bình xác suất. "
    "Tập dự đoán gồm mọi phương án có 1 − p ≤ q̂ (α = {alpha}); hệ thống chỉ **trả lời** khi tập có đúng một phương án.\n\n"
    "**Giới hạn.** Ngưỡng q̂ được hiệu chuẩn trên {n} câu của {nguon}. Bảo đảm \"tỉ lệ trả lời sai không quá α\" chỉ đúng "
    "khi câu mới cùng kiểu với các câu đó; với môn hoặc kiểu đề khác, hãy coi kết quả là tham khảo. Câu cần hình vẽ không chấm được."
)


def tao_giao_dien(scorer, nguong: Nguong, mo_hinh: str = "Qwen3.5-4B (FP16)", gioi_han_cau: int = 500):
    """Dựng giao diện Gradio hai thẻ: gõ một câu, hoặc tải lên một tệp nhiều câu. Trả về đối tượng `gr.Blocks`."""
    import gradio as gr   # chỉ cần khi chạy giao diện

    mon_biet = sorted(nguong.theo_mon)
    COT_BANG = ["id", "mon", "du_doan", "tap_du_doan", "quyet_dinh", "nguong", "p_A", "p_B", "p_C", "p_D", "dap_an", "dung", "ly_do_tu_choi"]

    def mot_cau(cau_hoi, a, b, c, d, mon):
        try:
            q = tao_cau({"question": cau_hoi, "A": a, "B": b, "C": c, "D": d, "subject": "" if mon == "(không rõ)" else mon}, 1)
        except ValueError as e:
            return f"**Chưa chấm được:** {e}.", None
        r = cham_danh_sach([q], scorer, nguong)[0]
        dong = [f"### {'Trả lời: ' + r['du_doan'] if r['quyet_dinh'] == 'trả lời' else 'Từ chối trả lời'}"]
        if r["quyet_dinh"] != "trả lời":
            dong.append(f"Lý do: {r['ly_do_tu_choi']}. Phương án có xác suất cao nhất là {r['du_doan'] or '(không có)'}.")
        dong.append(f"Tập dự đoán: {{{', '.join(r['tap_du_doan'])}}} · ngưỡng {r['nguong']} q̂ = {r['q_hat']} · số lượt dùng {r['so_luot_dung']}")
        bang = [[chu, q.options[i], r[f"p_{chu}"], "có" if chu in r["tap_du_doan"] else ""] for i, chu in enumerate(LETTERS)]
        return "\n\n".join(dong), bang

    def nhieu_cau(tep):
        if tep is None:
            return "Chưa có tệp.", None, None
        duong_dan = Path(tep if isinstance(tep, str) else tep.name)
        cau, loi = doc_cau_hoi(duong_dan.read_text(encoding="utf-8"), duong_dan.name)
        if not cau:
            return "**Không có câu nào đọc được.**\n\n" + "\n".join(f"- {l}" for l in loi[:20]), None, None
        bo_bot = len(cau) - gioi_han_cau if len(cau) > gioi_han_cau else 0
        ket_qua = cham_danh_sach(cau[:gioi_han_cau], scorer, nguong)
        t = tom_tat(ket_qua)
        dong = [f"Đã chấm **{t['so_cau']}** câu; trả lời **{t['so_tra_loi']}** câu ({t['ti_le_tra_loi']:.1%})."]
        if t["so_co_dap_an"]:
            dong.append(f"Trên {t['so_co_dap_an']} câu có đáp án: độ chính xác nếu trả lời mọi câu {t['do_chinh_xac_moi_cau']:.3f}; "
                        + (f"độ chính xác khi trả lời {t['do_chinh_xac_khi_tra_loi']:.3f}; " if t["do_chinh_xac_khi_tra_loi"] is not None else "")
                        + f"tỉ lệ vừa trả lời vừa sai {t['ti_le_tra_loi_sai']:.3f}; độ phủ của tập dự đoán {t['do_phu']:.3f}.")
        if bo_bot:
            dong.append(f"Tệp có nhiều hơn {gioi_han_cau} câu: {bo_bot} câu cuối chưa được chấm.")
        la = mon_khong_khop(cau[:gioi_han_cau], nguong)
        if la and nguong.theo_mon:
            dong.append("Tên môn không khớp môn nào của dữ liệu hiệu chuẩn, các câu này dùng **ngưỡng chung**: "
                        + "; ".join(f"`{m}` ({n} câu)" for m, n in la.most_common())
                        + f". Các môn có ngưỡng riêng: {', '.join(sorted(nguong.theo_mon))}.")
        if loi:
            dong.append(f"{len(loi)} dòng bị bỏ qua:\n" + "\n".join(f"- {l}" for l in loi[:20]))
        tep_ra = Path(duong_dan).with_name("ket_qua_cham.csv")
        tep_ra.write_text(ra_csv(ket_qua), encoding="utf-8")
        return "\n\n".join(dong), [[r[c] for c in COT_BANG] for r in ket_qua], str(tep_ra)

    with gr.Blocks(title="Đề tài 12: chấm câu trắc nghiệm") as demo:
        gr.Markdown("# Chấm câu trắc nghiệm có bảo đảm thống kê\nĐề tài 12 · Nhóm 10")
        gr.Markdown(LOI_CANH_BAO.format(mo_hinh=mo_hinh, alpha=nguong.alpha, n=nguong.n_hieu_chuan, nguon=nguong.nguon or "tập hiệu chuẩn"))
        with gr.Tab("Một câu"):
            cau_hoi = gr.Textbox(label="Câu hỏi", lines=3)
            o = [gr.Textbox(label=f"Phương án {chu}") for chu in LETTERS]
            mon = gr.Dropdown(["(không rõ)"] + mon_biet, value="(không rõ)", label="Môn (để dùng ngưỡng riêng của môn)")
            nut = gr.Button("Chấm", variant="primary")
            kq = gr.Markdown()
            bang = gr.Dataframe(headers=["Phương án", "Nội dung", "Xác suất", "Trong tập dự đoán"], interactive=False)
            nut.click(mot_cau, [cau_hoi, *o, mon], [kq, bang])
        with gr.Tab("Tải tệp lên"):
            gr.Markdown("Tệp CSV có các cột `question` (hoặc `cau_hoi`), `A`, `B`, `C`, `D`; tùy chọn `subject` (hoặc `mon`), "
                        "`answer` (hoặc `dap_an`), `id`. Cũng nhận JSON và JSONL với cùng tên trường. Tên môn không phân biệt "
                        "hoa thường và cách viết \"lí/lý\", \"hóa/hoá\"; tên gọn như \"Lí\", \"Hóa\", \"GDCD\" cũng được.")
            tep = gr.File(label="Tệp câu hỏi", file_types=[".csv", ".json", ".jsonl"])
            nut2 = gr.Button("Chấm cả tệp", variant="primary")
            kq2 = gr.Markdown()
            bang2 = gr.Dataframe(headers=COT_BANG, interactive=False)
            tai = gr.File(label="Tải kết quả (CSV)")
            nut2.click(nhieu_cau, [tep], [kq2, bang2, tai])
    return demo


if __name__ == "__main__":
    # Xem thử giao diện trên máy không có GPU:  python3 -m src.demo.app [cổng]
    # Dùng BỘ CHẤM GIẢ và một ngưỡng đặt tay, nên mọi con số hiện ra là SỐ GIẢ, chỉ để thử đường đi của dữ liệu.
    import sys

    cong = int(sys.argv[1]) if len(sys.argv) > 1 else 7860
    nguong_gia = Nguong(alpha=ALPHA, chung=0.5, theo_mon={}, n_hieu_chuan=0, nguon="KHÔNG CÓ: đang chạy bộ chấm giả, mọi số là số giả")
    tao_giao_dien(BoChamGia(), nguong_gia, mo_hinh="BỘ CHẤM GIẢ (không phải mô hình)").launch(server_name="127.0.0.1", server_port=cong)
