"""Test phần lõi của ứng dụng web (src/demo/app.py): đọc tệp tải lên, ngưỡng conformal, quyết định trả lời hay từ chối.

Không cần mô hình hay Gradio: bộ chấm ở đây là bộ chấm giả hoặc bộ chấm viết ngay trong test. Mọi số trong tệp này là
số dựng để kiểm logic, không phải kết quả đo.
"""
import json
import math
import unicodedata
from pathlib import Path

import numpy as np
import pytest

from src.conformal.split import conformal_quantile
from src.demo.app import (ALPHA, BoChamGia, Nguong, cham_cau, cham_danh_sach, doc_cau_hoi, khoa_mon, mon_khong_khop,
                          nguong_tu_luot_cham, quyet_dinh, ra_csv, tao_cau, tinh_nguong, tom_tat)
from src.eval.mcq import LETTERS, MCQ, make_permutations, score_question

CSV = "cau_hoi,A,B,C,D,mon,dap_an\nThủ đô của Việt Nam là?,Huế,Hà Nội,Đà Nẵng,Cần Thơ,dia_li,B\n2 + 2 = ?,3,4,5,6,toan,\n"


class BoChamBiet:
    """Bộ chấm 'biết' phương án nào đúng theo nội dung: đặt xác suất `p` lên phương án có chuỗi `dung`."""

    def __init__(self, dung: str, p: float = 0.97, khoi: float = 1.0):
        self.dung, self.p, self.khoi = dung, p, khoi

    def score(self, prompt: str) -> np.ndarray:
        dong = [l[3:] for l in prompt.split("\n") if l[:2] in {f"{c}." for c in LETTERS}]
        q = np.array([self.p if d == self.dung else (1 - self.p) / 3 for d in dong])
        return np.log(q * self.khoi)


# ---------------------------------------------------------------- đọc tệp

def test_doc_csv_va_cac_ten_cot():
    cau, loi = doc_cau_hoi(CSV, "de.csv")
    assert not loi and [q.id for q in cau] == ["cau_1", "cau_2"]
    assert cau[0].options == ("Huế", "Hà Nội", "Đà Nẵng", "Cần Thơ") and cau[0].answer == 1 and cau[0].subject == "dia_li"
    assert cau[1].answer == -1                       # không có đáp án vẫn chấm được


def test_doc_json_va_jsonl_cho_cung_ket_qua():
    mot = '{"id": "x1", "question": "Q?", "options": ["a", "b", "c", "d"], "answer": 2, "subject": "toan"}'
    tu_json, _ = doc_cau_hoi("[" + mot + "]", "de.json")
    tu_jsonl, _ = doc_cau_hoi(mot + "\n", "de.jsonl")
    assert tu_json == tu_jsonl and tu_json[0].answer == 2 and tu_json[0].id == "x1"


def test_dong_hong_khong_lam_hong_ca_tep():
    csv_ = "question,A,B,C,D,answer\nĐủ,1,2,3,4,A\nThiếu phương án,1,2,,4,A\nTrùng,1,1,3,4,A\nĐáp án lạ,1,2,3,4,E\n,1,2,3,4,A\n"
    cau, loi = doc_cau_hoi(csv_, "de.csv")
    assert len(cau) == 1 and len(loi) == 4
    assert "dòng 2" in loi[0] and "bốn phương án" in loi[0] and "trùng" in loi[1] and "đáp án" in loi[2] and "thiếu nội dung" in loi[3]


def test_ma_cau_trung_va_tep_khong_doc_duoc():
    cau, loi = doc_cau_hoi('[{"id": 1, "question": "Q", "A": "a", "B": "b", "C": "c", "D": "d"}, {"id": 1, "question": "Q2", "A": "a", "B": "b", "C": "c", "D": "d"}]', "x.json")
    assert len(cau) == 1 and "trùng" in loi[0]
    assert doc_cau_hoi("{khong phai json", "x.json") == ([], [doc_cau_hoi("{khong phai json", "x.json")[1][0]])


def test_phuong_an_nhac_vi_tri_thi_khong_hoan_vi():
    q = tao_cau({"question": "Q", "A": "x", "B": "y", "C": "Cả A và B đều đúng", "D": "z"}, 1)
    assert q.shuffle_ok is False
    da_goi = []

    class Dem:
        def score(self, prompt):
            da_goi.append(prompt)
            return np.log(np.array([0.7, 0.1, 0.1, 0.1]))

    assert cham_cau(q, Dem())["n_luot"] == 1 and len(da_goi) == 1


# ---------------------------------------------------------------- ngưỡng

def test_tinh_nguong_trung_conformal_quantile():
    rng = np.random.default_rng(12)
    probs = rng.dirichlet(np.ones(4), size=200)
    labels = rng.integers(0, 4, size=200)
    mon = ["toan" if i % 2 else "van" for i in range(200)]
    ng = tinh_nguong(probs, labels, mon, alpha=0.1)
    diem = 1 - probs[np.arange(200), labels]
    assert ng.chung == pytest.approx(conformal_quantile(diem, 0.1)) and ng.n_hieu_chuan == 200
    for m in ("toan", "van"):
        chon = np.array([x == m for x in mon])
        assert ng.theo_mon[m] == pytest.approx(conformal_quantile(diem[chon], 0.1))
    assert ng.cua("toan") == (ng.theo_mon["toan"], "riêng môn") and ng.cua("mon_la") == (ng.chung, "chung") and ng.cua("") == (ng.chung, "chung")


def test_nguong_tu_luot_cham_dung_dung_quy_uoc_khoi_thap():
    qs = [MCQ(id=f"q{i}", question="Q", options=("a", "b", "c", "d"), answer=i % 4, subject="toan") for i in range(40)]
    perms = make_permutations("cyclic")
    recs = [score_question(q, p, BoChamBiet(q.options[q.answer], p=0.9)) for q in qs for p in perms]
    ng = nguong_tu_luot_cham(qs, recs, alpha=0.1)
    assert ng.chung == pytest.approx(0.1) and ng.theo_mon == {"toan": pytest.approx(0.1)}
    # mọi lượt của q0 có khối thấp: câu đó nhận phân phối đều, điểm 0,75, và đẩy ngưỡng lên khi alpha đủ nhỏ
    thap = [dict(r, mass=0.1) if r["id"] == "q0" else r for r in recs]
    # n = 40, alpha = 0,03: hạng ceil(41 * 0,97) = 40, tức điểm lớn nhất
    assert nguong_tu_luot_cham(qs, thap, alpha=0.03).chung == pytest.approx(0.75)
    assert nguong_tu_luot_cham(qs, thap, alpha=0.01).chung == math.inf      # hạng 41 > n: tập dự đoán luôn đủ bốn phương án
    with pytest.raises(ValueError):
        nguong_tu_luot_cham(qs, [dict(r, id="khac") for r in recs])


# ---------------------------------------------------------------- tên môn

# Tám tên môn đúng như trong data/processed/eval_main.jsonl (test cuối mục này đối chiếu khi có tệp)
MON_DU_LIEU = ("Toán", "Vật lí", "Hóa học", "Sinh học", "Lịch sử", "Địa lí", "Giáo dục công dân", "Tiếng Anh")


@pytest.mark.parametrize("viet, mon", [
    ("Vật lý", "Vật lí"), ("VẬT LÝ", "Vật lí"), ("  vật   lí ", "Vật lí"), ("Lí", "Vật lí"), ("Lý", "Vật lí"),
    (unicodedata.normalize("NFD", "Vật lí"), "Vật lí"), (unicodedata.normalize("NFD", "Vật lý"), "Vật lí"),
    ("Hoá học", "Hóa học"), ("hóa", "Hóa học"), ("Địa lý", "Địa lí"), ("Địa", "Địa lí"), ("GDCD", "Giáo dục công dân"),
    ("Toán học", "Toán"), ("Lịch Sử", "Lịch sử"), ("Sử", "Lịch sử"), ("Sinh", "Sinh học"), ("Anh", "Tiếng Anh"),
])
def test_cach_viet_khac_cua_ten_mon_van_dung_nguong_rieng(viet, mon):
    ng = Nguong(alpha=0.1, chung=0.9, theo_mon={m: 0.01 * (i + 1) for i, m in enumerate(MON_DU_LIEU)})
    assert ng.mon_khop(viet) == mon and ng.cua(viet) == (ng.theo_mon[mon], "riêng môn")


def test_ten_mon_khac_nhau_khong_bi_gop():
    assert len({khoa_mon(m) for m in MON_DU_LIEU}) == len(MON_DU_LIEU)
    ng = Nguong(alpha=0.1, chung=0.9, theo_mon={m: 0.2 for m in MON_DU_LIEU})
    for la in ("Ngữ văn", "Vật lí hạt nhân", "Lý thuyết", "", "   "):
        assert ng.mon_khop(la) is None and ng.cua(la) == (0.9, "chung")
    cau, _ = doc_cau_hoi("question,A,B,C,D,mon\nQ1,a,b,c,d,Vật lý\nQ2,a,b,c,d,Ngữ văn\nQ3,a,b,c,d,Ngữ văn\nQ4,a,b,c,d,\n", "x.csv")
    assert mon_khong_khop(cau, ng) == {"Ngữ văn": 2}
    kq = cham_danh_sach(cau, BoChamGia(), ng)
    assert [r["nguong"] for r in kq] == ["riêng môn", "chung", "chung", "chung"]


def test_ten_mon_trong_test_trung_du_lieu():
    duong = Path(__file__).resolve().parents[1] / "data" / "processed" / "eval_main.jsonl"
    if not duong.exists():
        pytest.skip(f"Không có {duong}")
    mon = {json.loads(l)["subject"] for l in duong.read_text(encoding="utf-8").splitlines() if l.strip()}
    assert mon == set(MON_DU_LIEU)


# ---------------------------------------------------------------- quyết định

NG = Nguong(alpha=0.1, chung=0.8, theo_mon={"toan": 0.5}, n_hieu_chuan=100, nguon="test")


@pytest.mark.parametrize("p, mon, tap, tra_loi", [
    ([0.90, 0.05, 0.03, 0.02], "", ["A"], True),               # chỉ A có 1 - p <= 0,8
    ([0.45, 0.35, 0.15, 0.05], "", ["A", "B"], False),         # hai phương án vượt ngưỡng chung 0,2
    ([0.45, 0.35, 0.15, 0.05], "toan", [], False),             # ngưỡng riêng 0,5 đòi p >= 0,5: tập rỗng
    ([0.60, 0.30, 0.05, 0.05], "toan", ["A"], True),
    ([0.25, 0.25, 0.25, 0.25], "", ["A", "B", "C", "D"], False),
])
def test_quyet_dinh(p, mon, tap, tra_loi):
    d = quyet_dinh(np.array(p), NG, mon)
    assert d["tap"] == tap and d["tra_loi"] is tra_loi and d["chon"] == "A"
    assert (d["ly_do"] == "") == tra_loi


def test_khong_luot_nao_dat_khoi_thi_tu_choi():
    d = quyet_dinh(None, NG, "toan")
    assert d["tra_loi"] is False and d["chon"] is None and d["tap"] == list(LETTERS) and "khối xác suất" in d["ly_do"]
    q = MCQ(id="q", question="Q", options=("a", "b", "c", "d"), answer=1)
    r = cham_danh_sach([q], BoChamBiet("b", khoi=0.2), NG)[0]
    assert r["quyet_dinh"] == "từ chối" and r["p_A"] is None and r["so_luot_dung"] == "0/4" and r["dung"] is None


def test_khu_thien_lech_dua_xac_suat_ve_phuong_an_goc():
    q = MCQ(id="q", question="Q", options=("a", "bb", "c", "d"), answer=1)
    c = cham_cau(q, BoChamBiet("bb", p=0.91))
    assert c["n_luot"] == 4 and c["n_dung"] == 4 and c["p"] == pytest.approx([0.03, 0.91, 0.03, 0.03]) and c["khoi_tb"] == pytest.approx(1.0)

    class ThienLechViTri:                 # luôn chọn vị trí A, bất kể nội dung
        def score(self, prompt):
            return np.log(np.array([0.7, 0.1, 0.1, 0.1]))

    assert cham_cau(q, ThienLechViTri())["p"] == pytest.approx([0.25] * 4)      # bốn phép dịch vòng san đều thiên lệch


# ---------------------------------------------------------------- cả tệp

def test_cham_danh_sach_va_tom_tat():
    cau, _ = doc_cau_hoi(CSV, "de.csv")
    kq = cham_danh_sach(cau, BoChamBiet("Hà Nội", p=0.97), Nguong(alpha=0.1, chung=0.5))
    assert kq[0]["du_doan"] == "B" and kq[0]["quyet_dinh"] == "trả lời" and kq[0]["dung"] is True and kq[0]["tap_du_doan"] == "B"
    assert kq[1]["quyet_dinh"] == "từ chối" and kq[1]["dap_an"] == "" and kq[1]["dung"] is None      # câu 2: bộ chấm chia đều
    t = tom_tat(kq)
    assert t["so_cau"] == 2 and t["so_tra_loi"] == 1 and t["ti_le_tra_loi"] == 0.5 and t["so_co_dap_an"] == 1
    assert t["do_chinh_xac_moi_cau"] == 1.0 and t["do_chinh_xac_khi_tra_loi"] == 1.0 and t["ti_le_tra_loi_sai"] == 0.0 and t["do_phu"] == 1.0
    van_ban = ra_csv(kq)
    assert van_ban.startswith("﻿id,mon,cau_hoi,p_A") and van_ban.count("\n") == 3 and "Thủ đô của Việt Nam là?" in van_ban
    assert ra_csv([]) == "" and tom_tat([])["ti_le_tra_loi"] is None


def test_ti_le_tra_loi_sai_tinh_tren_tong_so_cau():
    qs = [MCQ(id=f"q{i}", question="Q", options=("dung", "s1", "s2", "s3"), answer=0 if i < 3 else 1) for i in range(4)]
    t = tom_tat(cham_danh_sach(qs, BoChamBiet("dung", p=0.97), Nguong(alpha=0.1, chung=0.5)))
    # cả bốn câu đều được trả lời "A"; câu thứ tư có đáp án B nên là một câu vừa trả lời vừa sai
    assert t["so_tra_loi"] == 4 and t["do_chinh_xac_khi_tra_loi"] == 0.75 and t["ti_le_tra_loi_sai"] == 0.25 and t["do_phu"] == 0.75


def test_bo_cham_gia_la_phan_phoi_hop_le_va_tat_dinh():
    b = BoChamGia()
    prompt = "Câu hỏi: Q\nA. ngắn\nB. dài hơn nhiều lắm\nC. vừa vừa\nD. x\nHãy chọn đáp án đúng."
    lp = b.score(prompt)
    assert lp.shape == (4,) and math.isclose(float(np.exp(lp).sum()), 0.99, rel_tol=1e-9) and int(np.argmax(lp)) == 1
    assert np.array_equal(lp, b.score(prompt)) and ALPHA == 0.1
