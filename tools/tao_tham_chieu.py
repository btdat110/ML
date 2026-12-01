# Dựng tools/tham_chieu_tai_lap.json: các bảng số chính của năm tệp kết quả mà báo cáo đã dùng (D3, D5, D2a,
# D2b bước 1, D2b bước 3). `python3 tai_lap.py phan-tich` chạy lại các notebook CPU rồi so kết quả mới với tệp này.
#
# Không số nào được gõ tay: script chỉ CHÉP nguyên các nhánh liệt kê ở MUC từ tệp kết quả đã tải từ Drive.
# Tệp tải về là dữ liệu không tin cậy: chỉ đọc như JSON, chạy bằng `python3 -I`.
#
# Cách dùng:
#   python3 -I tools/tao_tham_chieu.py <thư mục gốc có results/ theo bố cục của Drive> tools/tham_chieu_tai_lap.json
# Tệp ra chỉ chứa số, tên mô hình và nhãn cột; không chứa nội dung đề hay mã câu.
import hashlib, json, sys
from pathlib import Path

# tệp kết quả -> các nhánh được chép (bảng số chính; đều là số tất định hoặc có seed cố định)
MUC = {
    "results/06_D3_phan_tich/d3.json": ["bang/khoi_thap", "bang/do_chinh_xac", "bang/mcnemar", "bang/conformal"],
    "results/11_D5_bat_dinh_va_tu_choi/d5.json": ["bang/quy_tac", "bang/hieu_chuan_ca_bo", "bang/tuong_quan_theo_mon"],
    "results/12_D2a_hoan_vi_phuong_an/d2a.json": ["bang/du_lieu", "bang/tom_tat_loi_the", "bang/bam_chu_cai_goc"],
    "results/14_D2b_chon_mo_hinh_sinh/d2b_chon.json": ["bang/ti_le_hop_le", "quyet_dinh_chinh_thuc"],
    "results/16_D2b_so_goc_bien_the/d2b_so_sanh.json": ["phieu/hong", "so_sanh", "cach_doc"],
}
MOI_TRUONG = ("python", "numpy", "pandas", "scipy", "statsmodels", "mapie", "data_sha256", "seed")


def lay(o, duong):
    for k in duong.split("/"):
        o = o[int(k)] if isinstance(o, list) else o[k]
    return o


def co_id_cau(o) -> bool:
    """Phòng xa: không nhánh nào được chứa mã câu (chuỗi kiểu 'thpt-2023-...-q007')."""
    if isinstance(o, dict):
        return any(co_id_cau(v) for v in o.values())
    if isinstance(o, list):
        return any(co_id_cau(v) for v in o)
    return isinstance(o, str) and "-q" in o and o.split("-")[0] in ("thpt", "dgnl")


goc, tep_ra = Path(sys.argv[1]), Path(sys.argv[2])
ra = {"ghi_chu": ("Các bảng số chính của lượt chạy trên Colab đã dùng trong báo cáo, chép nguyên từ tệp kết quả bằng "
                  "tools/tao_tham_chieu.py. Dùng để so khi chạy lại (python3 tai_lap.py phan-tich); không sửa tay."),
      "nguon": {}, "tep": {}}
for tep, cac_nhanh in MUC.items():
    p = goc / tep
    j = json.loads(p.read_text(encoding="utf-8"))
    ra["nguon"][tep] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                        "moi_truong": {k: j["thong_tin"][k] for k in MOI_TRUONG if k in j["thong_tin"]}}
    ra["tep"][tep] = {}
    for nhanh in cac_nhanh:
        gia_tri = lay(j, nhanh)
        assert not co_id_cau(gia_tri), f"{tep}:{nhanh} có mã câu"
        ra["tep"][tep][nhanh] = gia_tri
    n = sum(1 for nhanh in cac_nhanh for _ in json.dumps(ra["tep"][tep][nhanh]).split(","))
    print(f"{tep}: {len(cac_nhanh)} nhánh, khoảng {n} ô")
tep_ra.write_text(json.dumps(ra, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
print(f"Đã ghi {tep_ra} ({tep_ra.stat().st_size} byte)")
