# Soát độc lập kết quả notebook 15 tải từ Drive (dữ liệu không tin cậy: chỉ đọc như JSON/CSV).
# KHÔNG tính độ chính xác trên biến thể: phép so gốc - biến thể để dành cho notebook 16, sau khi soát mẫu.
# Cách dùng: python -I soat_nb15.py <thư mục tải về> <repo> <thư mục bản ghi lượt chấm chính> <notebook trong repo>
import csv, json, math, sys
from collections import Counter
import numpy as np
d, repo, dir04, nb_repo = sys.argv[1:5]
sys.path.insert(0, repo)
from src.eval.analysis import question_probs, wilson_interval
from src.eval.mcq import LETTERS, load_jsonl, make_permutations, read_records
from src.eval.paraphrase import (REASONS, REVIEWERS, check_all, check_summary, load_paraphrases, review_sample,
                                 reviewer_order, split_pilot_main, variant_questions)
from src.eval.run import question_fingerprint

LOI = []
def kiem(dk, ten):
    print(("  ĐẠT   " if dk else "  HỎNG  ") + ten)
    if not dk: LOI.append(ten)

def doc(p): return json.load(open(p, encoding="utf-8"))
TEN = "chinh__dich__fp16__f04ae7b93d31"
VAI = {"nhap": "Qwen3.5-0.8B", "dich": "Qwen3.5-4B", "thu_ba": "Gemma 4 E2B"}
J = doc(f"{d}/ket_qua/d2b_chinh.json")

print("== A. Notebook đã chạy (bản đang lưu trên Drive)")
a, b = doc(f"{d}/nb_colab.ipynb"), doc(nb_repo)
ca, cb = a["cells"], b["cells"]
giong = [x["cell_type"] == y["cell_type"] and "".join(x["source"]) == "".join(y["source"]) for x, y in zip(ca, cb)]
kiem(len(ca) == len(cb) and all(giong), f"mã và chữ trùng bản trong repo: {sum(giong)}/{len(cb)} ô")
ma = [c for c in ca if c["cell_type"] == "code"]
print("  execution_count các ô mã:", [c.get("execution_count") for c in ma])
print("  số ô mã có đầu ra:", sum(bool(c.get("outputs")) for c in ma), "/", len(ma))
kiem(not any(o.get("output_type") == "error" for c in ma for o in c.get("outputs", [])), "không ô nào báo lỗi")
van = ["".join("".join(o.get("text", [])) for o in c.get("outputs", []) if o.get("output_type") == "stream") for c in ma]
kiem("143 passed" in van[2], "ô test: 143 passed")
print("  dòng 'XONG BƯỚC 2' có trong bản đang lưu:", any("XONG BƯỚC 2" in t for t in van))

print("\n== B. Tệp biến thể")
tat_ca = sorted(load_jsonl(f"{repo}/data/processed/eval_main.jsonl"), key=lambda q: q.id)
cau_thu, chinh = split_pilot_main(tat_ca, 100, 12)
raw_m, raw_b = open(f"{d}/bien_the/{TEN}.jsonl", "rb").read(), open(f"{d}/bien_the/{TEN}__ban_sao.jsonl", "rb").read()
recs = [json.loads(l) for l in raw_m.decode("utf-8").splitlines()]
kiem(raw_m == raw_b, "bản sao trùng tệp chính từng byte")
kiem(len(recs) == len(chinh) == 4474 and raw_m.endswith(b"\n"), f"{len(recs)} dòng, kết thúc sạch")
kiem([r["id"] for r in recs] == [q.id for q in chinh], "id đúng thứ tự cố định của tập chính, không trùng, không thiếu")
kiem(all(r["fingerprint"] == question_fingerprint(q) for r, q in zip(recs, chinh)), "dấu vân tay khớp câu gốc")
tt = doc(f"{d}/bien_the/{TEN}__trang_thai.json")
kiem(tt["complete"] and tt["n_records"] == 4474 and tt["protocol"] == J["thong_tin"]["cach_tao"], "tệp trạng thái: đủ, cách tạo trùng tệp tổng hợp")
metas = {json.dumps({k: v for k, v in s["meta"].items()}, sort_keys=True, ensure_ascii=False) for s in tt["sessions"]}
kiem(len(metas) == 1, f"mọi phiên tạo có cùng môi trường ({len(tt['sessions'])} phiên ghi nhận)")
n_tt = sum(s["n_new_records"] for s in tt["sessions"])
ngay = Counter(s["started_at"][:10] for s in tt["sessions"] if s["n_new_records"])
print(f"  bản ghi do các phiên có ghi trạng thái tạo: {n_tt} (thiếu {4474 - n_tt} = số câu của đợt bị bấm dừng) | phiên theo ngày (UTC): {dict(ngay)}")
giay = np.array([r["seconds"] for r in recs]); tok = np.array([r["n_new_tokens"] for r in recs])
print(f"  tổng thời gian sinh theo từng bản ghi: {giay.sum() / 3600:.2f} giờ | TB {giay.mean():.3f} giây/câu | token TB {tok.mean():.2f}, lớn nhất {tok.max()} | chạm giới hạn: {sum(r['hit_limit'] for r in recs)}")

BT = load_paraphrases(TEN, chinh, f"{d}/bien_the")
KIEM = check_all(chinh, BT)
kj = dict(J["kiem_tung_cau"]) if isinstance(J["kiem_tung_cau"], list) else J["kiem_tung_cau"]
khac = [i for i in KIEM if KIEM[i] != kj.get(i)]
kiem(len(kj) == len(KIEM) == 4474 and not khac, f"kiểm tự động tính lại trên máy trùng tệp tổng hợp ở cả {len(KIEM)} câu (khác: {len(khac)})")
s = check_summary(KIEM)
dong = next(r for r in J["bang"]["kiem_tu_dong"] if r["tập"] == "chính")
kiem(s["n_ok"] == dong["đạt kiểm tự động"] == J["tien_do"]["n_dat_kiem_tu_dong"] and all(s["reasons"].get(r, 0) == dong[f"lỗi: {r}"] for r in REASONS)
     and abs(s["median_similarity_ok"] - dong["trung vị độ giống (biến thể đạt)"]) < 1e-12, f"bảng kiểm tự động: {s['n_ok']}/{s['n']} đạt, số lần từng lý do và trung vị độ giống trùng")
lo, hi = wilson_interval(s["n_ok"], s["n"])
print(f"  tỉ lệ đạt {s['n_ok'] / s['n']:.4f} (Wilson 95%: {lo:.4f} - {hi:.4f}) | trung vị độ giống {s['median_similarity_ok']:.4f}")
print("  lý do loại:", {r: s["reasons"].get(r, 0) for r in REASONS if s["reasons"].get(r, 0)})
n_ly_do = Counter(len(c["reasons"]) for c in KIEM.values() if not c["ok"])
print("  số biến thể bị loại theo số lý do:", dict(sorted(n_ly_do.items())), "| tổng bị loại:", sum(n_ly_do.values()))
cau_bt = variant_questions(chinh, BT, KIEM)
id_bt = [q.id for q in cau_bt]
kiem(id_bt == J["id_dem_cham"], f"danh sách {len(id_bt)} biến thể đem chấm trùng tệp tổng hợp, cùng thứ tự")
goc = {q.id: q for q in chinh}
for ten_bang, khoa in (("kiem_theo_mon", lambda q: q.subject), ("kiem_theo_nam", lambda q: q.year),
                       ("kiem_theo_dang_cau", lambda q: "câu hỏi" if q.question.strip().endswith("?") else "câu bỏ lửng")):
    dem_tat, dem_dat = Counter(khoa(q) for q in chinh), Counter(khoa(goc[i]) for i in id_bt)
    cot = [k for k in J["bang"][ten_bang][0] if k in ("môn", "năm", "dạng câu gốc")][0]
    kiem(all(r["số câu đủ điều kiện"] == dem_tat[r[cot]] and r["đạt kiểm tự động"] == dem_dat[r[cot]] for r in J["bang"][ten_bang])
         and len(J["bang"][ten_bang]) == len(dem_tat), f"bảng {ten_bang} trùng số đếm tính lại")

print("\n== C. Lượt chấm biến thể (không tính độ chính xác)")
perms = [tuple(p) for p in make_permutations("cyclic")]
can = {(q.id, p) for q in cau_bt for p in perms}
bt_q = {q.id: q for q in cau_bt}
khong_dung = {}
for v, ten_mh in VAI.items():
    ten = f"bt__{v}__fp16__cyclic__dapan_dam"
    rs = read_records(f"{d}/ket_qua/{ten}.jsonl")
    khoa = [(r["id"], tuple(r["perm"])) for r in rs]
    kiem(len(rs) == 7568 and len(set(khoa)) == 7568 and set(khoa) == can, f"{ten_mh}: 7568 lượt = 1892 biến thể x 4 phép dịch vòng, không trùng, không thừa")
    kiem(all(r["gold_orig"] == goc[r["id"]].answer and r["subject"] == goc[r["id"]].subject for r in rs), f"{ten_mh}: đáp án đúng và môn của từng lượt trùng câu gốc")
    ok = True
    for r in rs:
        p = np.exp(np.array(r["logp_pos"], dtype=float)); m = p.sum()
        ok &= abs(m - r["mass"]) < 1e-9 and np.allclose(p / m, r["p_pos"], atol=1e-9) and int(np.argmax(r["p_pos"])) == r["pred_pos"]
        ok &= r["perm"][r["gold_pos"]] == r["gold_orig"] and r["perm"][r["pred_pos"]] == r["pred_orig"]
    kiem(bool(ok), f"{ten_mh}: mỗi bản ghi tự nhất quán (khối XS, xác suất chuẩn hóa, vị trí chọn, phép hoán vị)")
    khoi = np.array([r["mass"] for r in rs]); dung = question_probs(rs, 0.5)
    kd = sorted(i for i, e in dung.items() if e["n_used"] == 0)
    khong_dung[(v, "bt")] = set(kd)
    dong = next(r for r in J["bang"]["suc_khoe_luot_cham"] if r["lượt chấm"] == "biến thể" and r["mô hình"] == ten_mh)
    kiem(abs(khoi.mean() - dong["khối XS TB"]) < 1e-9 and abs(khoi.min() - dong["khối XS nhỏ nhất"]) < 1e-12 and int((khoi < 0.5).sum()) == dong["lượt khối XS < 0.5"]
         and len(kd) == dong["câu không còn lượt nào dùng được"] and dong["đủ"] and dong["khớp generate"] == "20/20",
         f"{ten_mh}: bảng sức khỏe trùng số tính lại (khối TB {khoi.mean():.6f}, nhỏ nhất {khoi.min():.3g}, {int((khoi < 0.5).sum())} lượt < 0,5, {len(kd)} câu không còn lượt dùng được)")
    st = doc(f"{d}/ket_qua/{ten}__trang_thai.json")
    kiem(st["complete"] and st["n_records"] == st["n_expected"] == 7568 and st["n_other_records"] == 0 and st["protocol"] == J["thong_tin"]["cach_cham"][v], f"{ten_mh}: tệp trạng thái đủ, cách chấm trùng tệp tổng hợp")
    moi = {(s["meta"]["python"], s["meta"]["torch"], s["meta"]["transformers"], s["meta"]["flash_linear_attention"], s["meta"]["gpu"], s["meta"]["data_sha256"]) for s in st["sessions"]}
    print(f"     phiên chấm: {len(st['sessions'])}, môi trường: {moi}")
    dc = doc(f"{d}/ket_qua/{ten}__doi_chieu_generate.json")
    kiem(len(dc) == 20 and all(x["khop"] for x in dc) and [x["id"] for x in dc] == id_bt[:20], f"{ten_mh}: đối chiếu generate 20/20 trên 20 biến thể đầu")
    # Lượt chấm chính của đúng các câu này
    rg = [r for r in read_records(f"{dir04}/{v}__fp16__cyclic__dapan_dam.jsonl") if r["id"] in bt_q]
    kg = np.array([r["mass"] for r in rg]); dg = question_probs(rg, 0.5)
    kdg = sorted(i for i, e in dg.items() if e["n_used"] == 0)
    khong_dung[(v, "goc")] = set(kdg)
    dong = next(r for r in J["bang"]["suc_khoe_luot_cham"] if r["lượt chấm"].startswith("gốc, lượt chấm chính") and r["mô hình"] == ten_mh)
    kiem(len(rg) == 7568 and abs(kg.mean() - dong["khối XS TB"]) < 1e-9 and int((kg < 0.5).sum()) == dong["lượt khối XS < 0.5"] and len(kdg) == dong["câu không còn lượt nào dùng được"],
         f"{ten_mh}: câu gốc cùng tập (lượt chấm chính): 7568 lượt, khối TB {kg.mean():.6f}, {int((kg < 0.5).sum())} lượt < 0,5, {len(kdg)} câu không còn lượt dùng được")
ch = doc(f"{d}/ket_qua/bt__nhap__fp16__cyclic__dapan_dam__cau_hoi.json")
kiem(set(ch) == set(bt_q) and all(ch[i] == question_fingerprint(bt_q[i]) != question_fingerprint(goc[i]) for i in ch), "dấu vân tay câu đã chấm (0.8B) là của BIẾN THỂ, khác câu gốc")
bo = set().union(*khong_dung.values())
print("  câu không còn lượt nào dùng được, theo (mô hình, dạng):", {k: len(v) for k, v in khong_dung.items() if v})
print(f"  trùng nhau giữa hai dạng của Gemma: {len(khong_dung[('thu_ba', 'bt')] & khong_dung[('thu_ba', 'goc')])} | hợp: {len(bo)} | tập phân tích dự kiến của bước 3: {len(id_bt) - len(bo)} câu")
print("  môn của các câu bị bỏ:", dict(Counter(goc[i].subject for i in bo)))

print("\n== D. Phiếu soát")
mau = doc(f"{d}/ket_qua/mau_soat.json")
id_soat = review_sample(sorted(bt_q), 100, 12)
kiem(mau["n"] == 100 and mau["n_bien_the_dat"] == 1892 and [mau["id_theo_stt"][str(k)] for k in range(1, 101)] == id_soat, "mau_soat.json: 100 id trùng mẫu rút lại trên máy (seed 12), cùng thứ tự")
thu_tu = {}
for sv in REVIEWERS:
    p = f"{d}/phieu/d2b_soat_bien_the_chinh__{sv}.csv"
    rows = list(csv.DictReader(open(p, encoding="utf-8-sig", newline="")))
    ok = open(p, "rb").read().startswith(b"\xef\xbb\xbf") and list(rows[0]) == ["stt", "id", "mon", "de_bai_goc", "de_bai_moi", "A", "B", "C", "D", "dap_an", "hop_le", "ghi_chu"]
    ok &= len(rows) == 100 and [int(r["stt"]) for r in rows] == [k + 1 for k in reviewer_order(100, sv, 12)]
    for r in rows:
        q, b = goc[r["id"]], bt_q[r["id"]]
        ok &= r["id"] == id_soat[int(r["stt"]) - 1] and r["mon"] == q.subject and r["de_bai_goc"] == q.question and r["de_bai_moi"] == b.question
        ok &= [r[L] for L in LETTERS] == list(q.options) and r["dap_an"] == LETTERS[q.answer]
    kiem(bool(ok), f"phiếu {sv}: 100 dòng, đúng thứ tự riêng, nội dung trùng câu gốc và biến thể")
    thu_tu[sv] = [r["stt"] for r in rows]
    print(f"     ô hop_le đã điền: {sum(r['hop_le'].strip() != '' for r in rows)}/100 | ghi chú đã điền: {sum(r['ghi_chu'].strip() != '' for r in rows)}")
kiem(len({tuple(t) for t in thu_tu.values()}) == 3, "ba phiếu có thứ tự dòng khác nhau")
print("  mẫu soát theo môn:", dict(sorted(Counter(goc[i].subject for i in id_soat).items())))
print("  mẫu soát theo dạng câu:", dict(Counter("câu hỏi" if goc[i].question.strip().endswith("?") else "câu bỏ lửng" for i in id_soat)))

print("\n== E. Thư mục kết quả không chứa nội dung đề")
import os
blob = "".join(open(os.path.join(f"{d}/ket_qua", f), encoding="utf-8").read() for f in sorted(os.listdir(f"{d}/ket_qua")) if not f.endswith(".jsonl"))
blob_rec = "".join(open(os.path.join(f"{d}/ket_qua", f), encoding="utf-8").read() for f in sorted(os.listdir(f"{d}/ket_qua")) if f.endswith(".jsonl"))
lo_goc = sum(q.question in blob or q.question in blob_rec for q in chinh)
lo_bt = sum(BT[q.id]["text"] in blob or BT[q.id]["text"] in blob_rec for q in chinh if BT[q.id]["text"].strip())
kiem(lo_goc == 0 and lo_bt == 0, f"không tệp kết quả nào chứa đề bài gốc ({lo_goc}) hay đề bài mới ({lo_bt}) của 4474 câu")

print("\n== F. Đối chứng và tiến độ trong tệp tổng hợp")
kiem(all(x["n"] == 800 and x["n_missing"] == 0 and x["n_pred_changed"] == 0 and x["max_abs_p"] == 0.0 and x["complete"] for x in J["doi_chung"].values()), "đối chứng: 800/800 lượt ở mỗi mô hình, 0 lượt đổi lựa chọn, lệch xác suất lớn nhất 0")
td = J["tien_do"]
kiem(td["xong"] and td["du_sinh"] and td["du_cham_bien_the"] and td["du_cham_goc"] and td["da_xuat_phieu"] and td["doi_chung_dat"] is True and td["phia_goc_cho_buoc_3"] == "luot_cham_chinh", "tiến độ: xong, phía gốc cho bước 3 là lượt chấm chính")
print("\nKẾT QUẢ SOÁT:", "mọi phép kiểm đều đạt" if not LOI else f"{len(LOI)} phép kiểm HỎNG: {LOI}")
