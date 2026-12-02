"""Soát độc lập số liệu mục A3 (lượng tử hóa trọng số theo nhóm, notebook 02) trước khi viết báo cáo.

VIỆC. Tệp tải từ Drive (thư mục results/02_A3_luong_tu_hoa và hai bản notebook 02 đã chạy) là DỮ LIỆU KHÔNG
TIN CẬY: script chỉ đọc chúng như CSV/JSON/văn bản. Mọi con số được tính lại bằng mã viết riêng ở đây, từ các
tệp THEO TỪNG LỚP (weight_error_<vai trò>.csv, bnb_compare_<vai trò>.csv, output_error_<vai trò>.csv) và các
tệp e2e_*.json, census_*.json; không import gì của src, trừ đúng phần L (xem dưới). Các phần:
  A. Tệp tải về: đủ 37 tệp CSV/JSON, kích thước trùng trường fileSize của Drive (bảng liệt kê thư mục Drive
     ngày 30/11/2026 chép ngay trong script), in SHA-256; mốc thời gian của tệp cho biết tệp sinh ở lượt nào.
  B. Hai notebook đã chạy: ô nào đã chạy, lúc nào, có lỗi không; bản v2 khác bản đầu ở ô nào, có cùng mã với
     notebook trong repo không; Mục 7–8 chạy ở bản nào, trên đầu vào gì.
  C. Mục 9.1: tỉ lệ tham số nằm trong lớp tuyến tính được lượng tử hóa.
  D. Mục 9.2: sai số tương đối trên trọng số theo cấu hình (bảng chính: tháp ngôn ngữ; bảng phụ: theo tháp),
     kiểm tính nhất quán bên trong của từng dòng CSV.
  E. Tỉ số MSE/(Δ²/12) so với dự đoán (g−1)/g và (g−2)/g của mục B4.
  F. Số bit mỗi trọng số: công thức và số trong tệp.
  G. Mục 9.3: sai số theo độ sâu và theo loại lớp.
  H. Mục 9.4: đánh đổi giữa cỡ nhóm và sai số (4 bit đối xứng).
  I. Mục 9.5: đối chiếu bitsandbytes (INT8 và NF4).
  J. Mục 7 và 9.6: sai số đầu ra từng lớp, cận B4 (LƯỢT THỬ ĐƯỜNG ỐNG trên 4 câu mẫu).
  K. Mục 8 và 9.7: mức cả mô hình (LƯỢT THỬ ĐƯỜNG ỐNG trên 10 câu mẫu); bằng chứng cho việc còn chờ chạy lại.
  L. (cần repo, numpy, torch) Cài lại phép lượng tử hóa theo nhóm bằng NumPy theo quy ước đọc trong
     src/quant/ptq.py rồi so với src.quant.ptq (quantize, fake_quantize, error_stats, output_error_bound, pack)
     trên tensor ngẫu nhiên; |e| ≤ Δ/2; tỉ số MSE/(Δ²/12) với trọng số Gauss. Đây là phần DUY NHẤT import src và
     torch (để ĐỐI CHIẾU, không để tính số tham chiếu). Số của phần này là MÔ PHỎNG trên máy, không phải số đo
     trên mô hình.
  M. (cần repo) Tính nhất quán với bàn giao cũ và các mục báo cáo đã viết: B4, C1, C2, D4.
Mỗi phép kiểm in một dòng ĐẠT/HỎNG kèm số; dòng LỆCH là chỗ số tính lại khác lời ghi trong bàn giao cũ hoặc
tệp .tex (không tính là phép kiểm hỏng); cuối cùng in tổng số và thoát mã khác 0 nếu có phép kiểm hỏng.

CÁCH DÙNG.
  <python của môi trường ảo> -I tools/soat_a3.py <thư mục kết quả tải về> <thư mục có hai notebook đã chạy>
        [repo | -] [tệp .json để ghi các số đã tính lại | -] [env.json của lượt chạy đầu notebook 00]
Không có tham số thứ ba (hoặc là "-") thì bỏ phần L, M và các phép so với tệp trong repo. Tham số thứ năm
(không bắt buộc) là tệp results/00_kiem_tra_mo_hinh/env.json tải từ Drive: notebook 02 không in phiên bản thư
viện, tệp này (ghi cùng ngày, trước đó gần ba giờ) là chỗ duy nhất có ghi.

TỆP CẦN CÓ.
  <thư mục kết quả tải về>: 37 tệp của results/02_A3_luong_tu_hoa, giữ nguyên tên: config.json, census_*.json (3),
     weight_error_*.csv (3), bnb_compare_*.csv (3), output_error_*.csv (3), e2e_*.json (18), bang_*.csv (6).
     Ba tệp ref_logp_*.npy (mỗi tệp khoảng 10 MB) và ba hình hinh_*.png không cần.
  <thư mục notebook>: 02_A3_luong_tu_hoa.ipynb (bản chạy đầu) và 02_A3_luong_tu_hoa_v2.ipynb.
  Phần L cần numpy và torch; các phần khác chỉ cần thư viện chuẩn. Script không ghi gì vào repo.
"""
import csv, hashlib, json, math, os, re, statistics, sys
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from html.parser import HTMLParser

sys.dont_write_bytecode = True             # phần L import src: không để lại tệp .pyc trong repo
if len(sys.argv) < 3:
    print(__doc__)
    sys.exit(2)
kq_dir, nb_dir = sys.argv[1:3]
repo = sys.argv[3] if len(sys.argv) > 3 and sys.argv[3] != "-" else None
tep_ra = sys.argv[4] if len(sys.argv) > 4 and sys.argv[4] != "-" else None
tep_env00 = sys.argv[5] if len(sys.argv) > 5 and sys.argv[5] != "-" else None

VAI = ["nhap", "dich", "thu_ba"]
TEN_MH = {"nhap": "Qwen/Qwen3.5-0.8B", "dich": "Qwen/Qwen3.5-4B", "thu_ba": "google/gemma-4-E2B-it"}
CHINH = ["int8-sym-g64", "int8-asym-g64", "int4-sym-g64", "int4-asym-g64"]
CAU_HINH = CHINH + ["int8-sym-row", "int8-asym-row", "int4-sym-row", "int4-asym-row",
                    "int4-sym-g16", "int4-sym-g32", "int4-sym-g128", "int4-sym-g256"]
QUET = ["int4-sym-g16", "int4-sym-g32", "int4-sym-g64", "int4-sym-g128", "int4-sym-g256", "int4-sym-row"]
THAM_SO_NHOM_BIT = 16                      # mỗi tham số nhóm (Δ, w_min) tính 16 bit, như QTensor.storage_bits
VN = timezone(timedelta(hours=7))
LOI, LECH, RA = [], [], {}
DAT = [0]


def kiem(dk, ten):
    print(("  ĐẠT   " if dk else "  HỎNG  ") + ten)
    if dk:
        DAT[0] += 1
    else:
        LOI.append(ten)
    return bool(dk)


def lech(o_dau, cu, moi, muc_do, ghi_chu=""):
    """Chỗ số tính lại khác lời ghi cũ: in ra và ghi lại, KHÔNG tính là phép kiểm hỏng. muc_do: nang | vua | nhe."""
    print(f"  LỆCH  [{muc_do}] {o_dau}: ghi «{cu}»; tính lại: {moi}" + (f" ({ghi_chu})" if ghi_chu else ""))
    LECH.append({"o_dau": o_dau, "so_cu": cu, "so_tinh_lai": moi, "muc_do": muc_do, "ghi_chu": ghi_chu})


def gan(a, b, rel=1e-12, tuyet_doi=0.0):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) and math.isnan(a) or isinstance(b, float) and math.isnan(b):
        return isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b)
    if a == b:
        return True
    return abs(a - b) <= rel * max(abs(a), abs(b)) + tuyet_doi


def khop_in(s, x):
    """Chuỗi s mà pandas in trong notebook (làm tròn 6 chữ số thập phân rồi bỏ số 0 thừa) có khớp giá trị x không."""
    s = s.strip()
    if s in ("NaN", "nan", "None", ""):
        return x is None or (isinstance(x, float) and math.isnan(x))
    if x is None:
        return False
    try:
        v = float(s)
    except ValueError:
        return s == str(x) or (s.endswith("...") and str(x).startswith(s[:-3]))
    if isinstance(x, str):
        return False
    if "e" in s.lower():
        man, mu = s.lower().split("e")
        sai = 0.5 * 10 ** (-(len(man.split(".")[1]) if "." in man else 0)) * 10 ** int(mu)
    elif "." in s:
        sai = 0.5 * 10 ** (-max(len(s.split(".")[1]), 6))
    else:
        return v == x
    return abs(v - x) <= sai * (1 + 1e-6) + 1e-12 * abs(x)


def trung_vi(x):
    return statistics.median(x)


def tb(x):
    x = list(x)
    return math.fsum(x) / len(x)


def phan_vi(x, q):
    """Phân vị nội suy tuyến tính (quy ước mặc định của numpy.quantile), viết riêng."""
    s = sorted(x)
    vt = q * (len(s) - 1)
    lo, hi = math.floor(vt), math.ceil(vt)
    return s[lo] + (s[hi] - s[lo]) * (vt - lo)


def thap(ten):
    """Lớp thuộc tháp nào, suy từ tên (viết lại quy tắc của tower_of; không import src)."""
    t = ten.lower()
    if "language_model" in t or "text_model" in t:
        return "language"
    if "visual" in t or "vision" in t:
        return "vision"
    if "audio" in t:
        return "audio"
    return "other"


def mau_ten(ten):
    """Tên lớp bỏ chỉ số khối: '...layers.12.mlp.fc1' -> '...layers.N.mlp.fc1'."""
    return re.sub(r"\.\d+\.", ".N.", ten)


def doc_json(ten):
    return json.load(open(os.path.join(kq_dir, ten), encoding="utf-8"))


def doc_csv(ten):
    with open(os.path.join(kq_dir, ten), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def so(s):
    return None if s is None or s == "" else float(s)


def pt(x, nd=4):
    """Danh sách tỉ lệ -> chuỗi phần trăm 'a / b / c'."""
    return " / ".join(f"{100 * a:.{nd}f}" for a in x)


class BangHTML(HTMLParser):
    """Tách các bảng HTML (đầu ra DataFrame của notebook) thành danh sách hàng, mỗi hàng là danh sách ô."""
    def __init__(self):
        super().__init__()
        self.bang, self.hang, self.o = [], None, None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self.bang.append([])
        elif tag == "tr":
            self.hang = []
        elif tag in ("td", "th"):
            self.o = ""

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self.o is not None and self.hang is not None:
            self.hang.append(self.o.strip())
            self.o = None
        elif tag == "tr" and self.hang is not None and self.bang:
            self.bang[-1].append(self.hang)
            self.hang = None

    def handle_data(self, data):
        if self.o is not None:
            self.o += data


class Notebook:
    """Đọc một notebook đã chạy như JSON: ô mã, số thứ tự chạy, thời điểm, chữ in ra, bảng HTML."""
    def __init__(self, duong):
        self.nb = json.load(open(duong, encoding="utf-8"))
        self.o = self.nb["cells"]
        self.ma = [(i, c) for i, c in enumerate(self.o) if c["cell_type"] == "code"]

    def nguon(self, i):
        return "".join(self.o[i].get("source", []))

    def chu(self, i, loai=("stdout", "stderr")):
        ra = []
        for o in self.o[i].get("outputs", []):
            if o.get("output_type") == "stream" and o.get("name") in loai:
                ra.append("".join(o.get("text", [])))
        return re.sub(r"\x1b\[[0-9;]*m", "", "".join(ra))          # bỏ mã màu ANSI

    def chu_hien_thi(self, i):
        ra = []
        for o in self.o[i].get("outputs", []):
            d = o.get("data", {})
            if "text/plain" in d:
                ra.append("".join(d["text/plain"]))
        return "\n".join(ra)

    def bang(self, i):
        ra = []
        for o in self.o[i].get("outputs", []):
            d = o.get("data", {})
            if "text/html" in d:
                p = BangHTML()
                p.feed("".join(d["text/html"]))
                ra.extend(p.bang)
        return ra

    def loi(self, i):
        return [(o.get("ename"), o.get("evalue")) for o in self.o[i].get("outputs", []) if o.get("output_type") == "error"]

    def tg(self, i):
        """(bắt đầu, kết thúc, trạng thái) theo UTC của một ô; Colab ghi thời điểm KẾT THÚC và thời lượng (ms)."""
        ei = self.o[i].get("metadata", {}).get("executionInfo")
        if not ei or not ei.get("timestamp"):
            return None
        ket = datetime.fromtimestamp(ei["timestamp"] / 1000, tz=timezone.utc)
        return ket - timedelta(milliseconds=ei.get("elapsed", 0)), ket, ei.get("status")


def gio(t):
    return t.astimezone(VN).strftime("%d/%m/%Y %H:%M:%S")


def tg_drive(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc)


# Thư mục results/02_A3_luong_tu_hoa trên Drive (id 1IplQZEFbLGQEGX1soLtVyeHtSI-mTkUW), liệt kê qua connector ngày
# 30/11/2026 (hai lần, khoảng 03 giờ và 07 giờ 55, cho cùng kết quả): (tên, fileSize, id, createdTime, modifiedTime).
# 43 tệp, không có tệp bnb_compare_*_LOI.txt nào.
DRIVE = [
    ("bang_ca_mo_hinh.csv", 2239, "1xqqo9hj24UnaDsLyPgpWM5UJHIlsEfo-", "2026-11-17T12:21:30.645Z", "2026-11-17T12:58:13.894Z"),
    ("hinh_dau_ra_so_voi_trong_so.png", 154497, "1aK1XJiwjGthvSR0kByoD_GDkAuBnM7JU", "2026-11-17T12:21:29.816Z", "2026-11-17T12:58:08.926Z"),
    ("bang_sai_so_dau_ra.csv", 1308, "1zjZJ_L0frN_WgCOF2ECj-rsl6lCAaVIo", "2026-11-17T12:21:28.918Z", "2026-11-17T12:58:04.725Z"),
    ("bang_doi_chieu_bnb.csv", 488, "1yIZE3TYKFu23l92y1ZT0Hq5vYm6zzqnu", "2026-11-17T12:21:28.862Z", "2026-11-17T12:58:03.887Z"),
    ("hinh_danh_doi_co_nhom.png", 66707, "18xcvPtFc288jB1wuEtffbOY2l10J91Zh", "2026-11-17T12:21:28.572Z", "2026-11-17T12:57:58.901Z"),
    ("hinh_sai_so_theo_khoi.png", 115140, "1YfwYeEtXTcQAeB8WXu76Ybw4k3tY1_rb", "2026-11-17T12:21:27.572Z", "2026-11-17T12:57:58.847Z"),
    ("bang_sai_so_trong_so.csv", 6547, "1IojeRFXI5J4GyY73UNKnkbHCrb5QdPo5", "2026-11-17T12:21:26.385Z", "2026-11-17T12:57:54.886Z"),
    ("config.json", 745, "1ahbbr-yWKWk-Ts538RFn7TfP2Zaqa6Cv", "2026-11-17T12:02:05.034Z", "2026-11-17T12:57:54.238Z"),
    ("bang_census.csv", 362, "1VGttM5olzV1dLL-jV2nmj_8h1KvH0Ddd", "2026-11-17T12:21:26.138Z", "2026-11-17T12:57:53.898Z"),
    ("bang_sai_so_theo_thap.csv", 3101, "1hhe82NUQJOxjA5g2J1vEnkwyiGn1lEYb", "2026-11-17T12:57:49.436Z", "2026-11-17T12:57:49.436Z"),
    ("e2e_thu_ba_bnb-int4.json", 693, "1S708sr6njVj2Y8RLMdJpwOsSpBMTv_nd", "2026-11-17T12:21:25.504Z", "2026-11-17T12:21:25.504Z"),
    ("e2e_thu_ba_bnb-int8.json", 692, "1Mo4ny6tarGts1LN6zvHtM32kFoNXPxE2", "2026-11-17T12:20:34.972Z", "2026-11-17T12:20:34.972Z"),
    ("e2e_thu_ba_int4-asym-g64.json", 463, "1ukDvorM0p1H0eLoe0cA5XV5c4EnHcmIi", "2026-11-17T12:19:40.095Z", "2026-11-17T12:19:40.095Z"),
    ("e2e_thu_ba_int4-sym-g64.json", 463, "1gG3n-sbalghx4eORl_kV9TuQQWZjVWme", "2026-11-17T12:18:49.408Z", "2026-11-17T12:18:49.408Z"),
    ("e2e_thu_ba_int8-asym-g64.json", 472, "1qkdehpEoUGn7DWWC1ONndELuDOSfd8C7", "2026-11-17T12:17:58.958Z", "2026-11-17T12:17:58.958Z"),
    ("e2e_thu_ba_int8-sym-g64.json", 471, "1SpuQSOC7VvY_J-S2LJzoDKo5C3cJ_7Yw", "2026-11-17T12:17:08.895Z", "2026-11-17T12:17:08.895Z"),
    ("e2e_dich_bnb-int4.json", 643, "14gWBSz8-wJ6_xDDyP6c9qV1S5nT_QCFH", "2026-11-17T12:16:18.025Z", "2026-11-17T12:16:18.025Z"),
    ("e2e_dich_bnb-int8.json", 647, "1hv-KYFYJ7_-SHUlqqzK878x_C5oide5a", "2026-11-17T12:15:35.006Z", "2026-11-17T12:15:35.006Z"),
    ("e2e_dich_int4-asym-g64.json", 459, "1l4g5tGEzlhFfeOqRk0mndNEpfxUhETU-", "2026-11-17T12:14:44.636Z", "2026-11-17T12:14:44.636Z"),
    ("e2e_dich_int4-sym-g64.json", 458, "1Xw0hsSkqHTAW29ogU8BW2upYri7Yjqam", "2026-11-17T12:14:02.071Z", "2026-11-17T12:14:02.071Z"),
    ("e2e_dich_int8-asym-g64.json", 462, "1fN5Om1GPAgYIvOTfJqxXLRDWbf1sc8t7", "2026-11-17T12:13:19.592Z", "2026-11-17T12:13:19.592Z"),
    ("e2e_dich_int8-sym-g64.json", 460, "1ZCTwGaw-0DNMpS1lc_SfDy18RHlNUiDf", "2026-11-17T12:12:36.750Z", "2026-11-17T12:12:36.750Z"),
    ("e2e_nhap_bnb-int4.json", 639, "1oCfUuo2P3yn1INuH1M61lLIo3Q-HIIkG", "2026-11-17T12:11:53.840Z", "2026-11-17T12:11:53.840Z"),
    ("e2e_nhap_bnb-int8.json", 645, "1bt-3N-6vpriM_G1eEuc3TJM4wsFzAJ8g", "2026-11-17T12:11:48.915Z", "2026-11-17T12:11:48.915Z"),
    ("e2e_nhap_int4-asym-g64.json", 460, "1gKHhkstRWjvIg-FguDi5yv83Gl6y7UvG", "2026-11-17T12:11:42.051Z", "2026-11-17T12:11:42.051Z"),
    ("e2e_nhap_int4-sym-g64.json", 458, "1lcTJZOlvgnfAM8NTa35CmwD2a8u69FD2", "2026-11-17T12:11:37.837Z", "2026-11-17T12:11:37.837Z"),
    ("e2e_nhap_int8-asym-g64.json", 464, "1H4S7Jc_aWiE9LL6H35_I1isjjJJLCrph", "2026-11-17T12:11:32.709Z", "2026-11-17T12:11:32.709Z"),
    ("e2e_nhap_int8-sym-g64.json", 463, "1v66wx0qsdIEWMICnqArzMEJMnD72oF24", "2026-11-17T12:11:28.269Z", "2026-11-17T12:11:28.269Z"),
    ("ref_logp_thu_ba.npy", 10485888, "1YFuTN1xRjc6SdEWO0DaIMayKcM2J0h5i", "2026-11-17T12:11:18.014Z", "2026-11-17T12:11:18.014Z"),
    ("output_error_thu_ba.csv", 216159, "1WHjzRVTaDdg0rBxf_rzkiBTsP6UMGmLM", "2026-11-17T12:11:17.072Z", "2026-11-17T12:11:17.072Z"),
    ("bnb_compare_thu_ba.csv", 138817, "1U8sXZTl0jYm9WGjAbD0ptZnRMsRHaAA3", "2026-11-17T12:10:55.518Z", "2026-11-17T12:10:55.518Z"),
    ("weight_error_thu_ba.csv", 1835486, "1XprjsqEHXDh14d7Nj0acEYj23lCT2hy6", "2026-11-17T12:10:40.612Z", "2026-11-17T12:10:40.612Z"),
    ("census_thu_ba.json", 318, "14biXjYL2CmXskoI9h07w8uNSrsAEK7sG", "2026-11-17T12:09:55.845Z", "2026-11-17T12:09:55.845Z"),
    ("ref_logp_dich.npy", 9932928, "1sDMivs-nVwNMcuH9iUGZpTt8n3Wz9qvG", "2026-11-17T12:07:38.887Z", "2026-11-17T12:07:38.887Z"),
    ("output_error_dich.csv", 192255, "17LACV7V4hPRosq1BN0_ZL5AaWkR6PfSE", "2026-11-17T12:07:37.712Z", "2026-11-17T12:07:37.712Z"),
    ("bnb_compare_dich.csv", 89117, "1-j5hzAMTG_FNIA1ixXupAYgbHHEgg-wJ", "2026-11-17T12:07:00.218Z", "2026-11-17T12:07:00.218Z"),
    ("weight_error_dich.csv", 1175875, "12a1QSy_GhpfJi1wNE0BDmOFhC1TuOfqZ", "2026-11-17T12:06:36.171Z", "2026-11-17T12:06:36.171Z"),
    ("census_dich.json", 316, "1R2HfO6KcBz2aZ-kFGMW_zjtcs4A__ZUr", "2026-11-17T12:05:26.416Z", "2026-11-17T12:05:26.416Z"),
    ("ref_logp_nhap.npy", 9932928, "19STO71Je_6k31Cl_yeWTpxCEs4fF0hQS", "2026-11-17T12:02:57.048Z", "2026-11-17T12:02:57.048Z"),
    ("output_error_nhap.csv", 144874, "17YfD2wyXuqEaCWO7D4TlpTjTcJY9vBbN", "2026-11-17T12:02:55.367Z", "2026-11-17T12:02:55.367Z"),
    ("bnb_compare_nhap.csv", 60466, "1W2MXiMB1g7Fpmy54nzbbcGMwH3-d5ZVS", "2026-11-17T12:02:46.372Z", "2026-11-17T12:02:46.372Z"),
    ("weight_error_nhap.csv", 804322, "1fm6QYJrqmLmO1iyM8YvCjqNVEdCTr4vJ", "2026-11-17T12:02:40.286Z", "2026-11-17T12:02:40.286Z"),
    ("census_nhap.json", 313, "1Vkvc1V4_u3e9GAxHGdAGawxQ2_9LvU1n", "2026-11-17T12:02:27.932Z", "2026-11-17T12:02:27.932Z"),
]
# Hai notebook đã chạy trên Drive: (tên, fileSize, id, createdTime, modifiedTime, thư mục cha)
DRIVE_NB = [
    ("02_A3_luong_tu_hoa.ipynb", 823059, "1PggPQ7L8mIbz_4kmjsG3jQ_zeUMvFi4O", "2026-11-17T11:51:41.450Z", "2026-11-17T12:24:13.366Z",
     "Colab Notebooks (1ASz1HNbml1r_HZo2iOl8V0vfGqEhDvqJ), KHÔNG nằm ở thư mục gốc dự án"),
    ("02_A3_luong_tu_hoa_v2.ipynb", 425163, "1iN3VZg2Vw0m6PDTDpwPKR7bsn8polWAb", "2026-11-17T12:44:19.549Z", "2026-11-17T12:58:30.078Z",
     "thư mục gốc dự án de-tai-12 (1BStGmOHY9Pd5Asu3aW6U7z7t9Z5HSKsD)"),
]
# results/00_kiem_tra_mo_hinh/env.json (lượt chạy đầu của notebook 00): (fileSize, id, createdTime = modifiedTime)
DRIVE_ENV00 = (176, "11wCf-UYN5crMP4oadaPv_Tq-jiyOem9c", "2026-11-17T09:18:04.517Z")
TONG_HOP = {"bang_ca_mo_hinh.csv", "bang_sai_so_dau_ra.csv", "bang_doi_chieu_bnb.csv", "bang_sai_so_trong_so.csv", "bang_census.csv",
            "bang_sai_so_theo_thap.csv", "hinh_dau_ra_so_voi_trong_so.png", "hinh_danh_doi_co_nhom.png", "hinh_sai_so_theo_khoi.png"}


def nguon_goc(ten):
    """Tệp sinh từ mục nào của notebook 02 và do lượt chạy nào ghi (suy từ mã notebook và mốc thời gian trên Drive)."""
    if ten == "config.json":
        return "Mục 4 (ô cấu hình)", "bản đầu tạo, bản v2 ghi đè"
    for dau, muc in (("census_", "ô đo theo lớp, trước Mục 5 (param_census)"), ("weight_error_", "Mục 5"), ("bnb_compare_", "Mục 6"),
                     ("output_error_", "Mục 7 (4 câu mẫu)"), ("ref_logp_", "ô đo theo lớp, chuẩn tham chiếu FP16 cho Mục 8 (10 câu mẫu)"),
                     ("e2e_", "Mục 8 (10 câu mẫu)")):
        if ten.startswith(dau):
            return muc, "bản đầu (ghi một lần)"
    muc = {"bang_census.csv": "Mục 9.1", "bang_sai_so_trong_so.csv": "Mục 9.2", "bang_sai_so_theo_thap.csv": "Mục 9.2",
           "hinh_sai_so_theo_khoi.png": "Mục 9.3", "hinh_danh_doi_co_nhom.png": "Mục 9.4", "bang_doi_chieu_bnb.csv": "Mục 9.5",
           "bang_sai_so_dau_ra.csv": "Mục 9.6", "hinh_dau_ra_so_voi_trong_so.png": "Mục 9.6", "bang_ca_mo_hinh.csv": "Mục 9.7"}[ten]
    return muc, ("chỉ bản v2 tạo" if ten == "bang_sai_so_theo_thap.csv" else "bản đầu tạo, bản v2 ghi đè")


# ======================================================================================================
print("== A. Tệp tải về so với thư mục results/02_A3_luong_tu_hoa trên Drive")
RA["tep"] = []
can = [d for d in DRIVE if d[0].endswith((".csv", ".json"))]
thieu, sai_kt = [], []
for ten, kt, ma, tao, sua in can:
    p = os.path.join(kq_dir, ten)
    if not os.path.exists(p):
        thieu.append(ten)
        continue
    n = os.path.getsize(p)
    if n != kt:
        sai_kt.append((ten, n, kt))
    muc, luot = nguon_goc(ten)
    RA["tep"].append({"ten": ten, "duong_dan": os.path.abspath(p), "bytes": n, "bytes_drive": kt, "drive_id": ma, "created": tao, "modified": sua,
                      "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest(), "muc_notebook": muc, "luot_ghi": luot})
la = sorted(set(os.listdir(kq_dir)) - {d[0] for d in DRIVE})
kiem(len(can) == 37 and not thieu and not sai_kt,
     f"đủ {len(can) - len(thieu)}/37 tệp CSV/JSON, kích thước từng tệp trùng fileSize của Drive" + (f"; thiếu {thieu}; lệch {sai_kt}" if thieu or sai_kt else "")
     + (f"; tệp lạ trong thư mục (bỏ qua): {la}" if la else ""))
kiem(len(DRIVE) == 43 and len({d[0] for d in DRIVE}) == 43 and not any("_LOI" in d[0] for d in DRIVE)
     and sorted(os.path.splitext(d[0])[1] for d in DRIVE) == [".csv"] * 15 + [".json"] * 22 + [".npy"] * 3 + [".png"] * 3,
     "thư mục Drive có 43 tệp (15 CSV, 22 JSON, 3 PNG, 3 NPY); không có tệp bnb_compare_*_LOI.txt: phép đối chiếu bitsandbytes không báo lỗi")
RA["tep_khong_tai"] = [{"ten": d[0], "bytes_drive": d[1], "drive_id": d[2], "created": d[3], "modified": d[4], "muc_notebook": nguon_goc(d[0])[0],
                        "luot_ghi": nguon_goc(d[0])[1]} for d in DRIVE if not d[0].endswith((".csv", ".json"))]
for ten, kt, *_ in DRIVE:
    if ten.endswith(".npy"):                                  # tệp .npy: 128 byte tiêu đề + 10 prompt × cỡ từ vựng × 4 byte (float32)
        RA.setdefault("ref_logp", {})[ten] = {"bytes": kt, "so_phan_tu_float32": (kt - 128) // 4, "moi_prompt": (kt - 128) / 40}
kiem(all((kt - 128) % 40 == 0 for ten, kt, *_ in DRIVE if ten.endswith(".npy")),
     "ba tệp ref_logp_*.npy (không tải): (kích thước − 128 byte tiêu đề) chia hết cho 10 prompt × 4 byte; mỗi prompt "
     + ", ".join(f"{int(v['moi_prompt'])}" for v in RA["ref_logp"].values()) + " số float32 (suy từ kích thước tệp, không mở tệp)")
sua_cuoi = max(d[4] for d in DRIVE)
kiem(sua_cuoi == "2026-11-17T12:58:13.894Z" and max(d[4] for d in DRIVE_NB) == "2026-11-17T12:58:30.078Z",
     f"mốc sửa muộn nhất trong thư mục kết quả là {sua_cuoi} (bang_ca_mo_hinh.csv), của hai notebook là {max(d[4] for d in DRIVE_NB)}: "
     "từ tối 17/11/2026 (giờ Việt Nam) đến ngày liệt kê 30/11/2026 không tệp nào được tạo thêm hay ghi lại")
RA["drive"] = {"thu_muc_id": "1IplQZEFbLGQEGX1soLtVyeHtSI-mTkUW", "so_tep": len(DRIVE), "ngay_liet_ke": "2026-11-30", "moc_sua_muon_nhat": sua_cuoi,
               "moc_tao_som_nhat": min(d[3] for d in DRIVE)}
RA["nb_drive"] = []
for ten, kt, ma, tao, sua, cha in DRIVE_NB:
    p = os.path.join(nb_dir, ten)
    n = os.path.getsize(p) if os.path.exists(p) else None
    kiem(n == kt, f"{ten}: {n} byte, trùng fileSize của Drive ({kt}); nằm ở {cha}")
    RA["nb_drive"].append({"ten": ten, "duong_dan": os.path.abspath(p), "bytes": n, "bytes_drive": kt, "drive_id": ma, "created": tao, "modified": sua,
                           "thu_muc": cha, "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest() if n is not None else None})

# ======================================================================================================
print("\n== B. Hai notebook đã chạy: ô nào chạy, lúc nào, trên đầu vào gì")
NB1 = Notebook(os.path.join(nb_dir, "02_A3_luong_tu_hoa.ipynb"))
NB2 = Notebook(os.path.join(nb_dir, "02_A3_luong_tu_hoa_v2.ipynb"))
# chỉ số ô (trong danh sách mọi ô) của từng mục, giống nhau ở hai bản
O = {"pip": 2, "nap": 3, "test": 5, "vi_du": 7, "cau_hinh": 9, "do_lop": 11, "ca_mo_hinh": 13, "9.1": 15, "9.2": 17, "9.3": 19,
     "9.4": 21, "9.5": 23, "9.6": 25, "9.7": 27}
RA["notebook"] = {}
for ten, nb in (("v1", NB1), ("v2", NB2)):
    ec = [c.get("execution_count") for _, c in nb.ma]
    da_chay = [k for k, (i, c) in enumerate(nb.ma) if c.get("execution_count") is not None]
    loi = [(i, nb.loi(i)) for i, _ in nb.ma if nb.loi(i)]
    tg = [nb.tg(i) for i, _ in nb.ma if nb.tg(i)]
    bd, kt_ = min(t[0] for t in tg), max(t[1] for t in tg)
    RA["notebook"][ten] = {"so_o": len(nb.o), "so_o_ma": len(nb.ma), "execution_count": ec, "o_ma_khong_chay": [k + 1 for k in range(len(nb.ma)) if k not in da_chay],
                           "loi": loi, "bat_dau_utc": bd.isoformat(), "ket_thuc_utc": kt_.isoformat(), "bat_dau_vn": gio(bd), "ket_thuc_vn": gio(kt_),
                           "trang_thai": sorted({t[2] for t in tg}), "gpuType": nb.nb.get("metadata", {}).get("colab", {}).get("gpuType"),
                           "accelerator": nb.nb.get("metadata", {}).get("accelerator")}
n1, n2 = RA["notebook"]["v1"], RA["notebook"]["v2"]
kiem(len(NB1.o) == len(NB2.o) == 29 and n1["so_o_ma"] == n2["so_o_ma"] == 14 and all(NB1.o[i]["cell_type"] == "code" and NB2.o[i]["cell_type"] == "code" for i in O.values()),
     "hai bản đều có 29 ô, 14 ô mã, các mục nằm ở cùng vị trí")
kiem(n1["execution_count"] == list(range(1, 15)) and not n1["loi"] and n1["trang_thai"] == ["ok"],
     f"bản đầu (v1): cả 14 ô mã đã chạy theo thứ tự 1…14, không ô nào lỗi; từ {n1['bat_dau_vn']} đến {n1['ket_thuc_vn']} (giờ Việt Nam)")
kiem(n2["o_ma_khong_chay"] == [3, 6, 7] and [e for e in n2["execution_count"] if e is not None] == list(range(1, 12)) and not n2["loi"]
     and n2["trang_thai"] == ["ok"] and not any(NB2.o[O[k]].get("outputs") for k in ("test", "do_lop", "ca_mo_hinh")),
     f"bản v2: 11 ô mã chạy theo thứ tự, không lỗi, từ {n2['bat_dau_vn']} đến {n2['ket_thuc_vn']}; BA ô KHÔNG chạy và không có đầu ra: "
     "ô test (Mục 2), ô đo theo lớp (Mục 5–7), ô mức cả mô hình (Mục 8)")
o_khac = [i for i in range(29) if NB1.o[i]["cell_type"] != NB2.o[i]["cell_type"] or NB1.nguon(i) != NB2.nguon(i)]
kiem(o_khac == [9, 16, 17, 18, 19, 21, 25, 28] and "def tower_of(name):" in NB2.nguon(9) and "def tower_of(name):" not in NB1.nguon(9)
     and '["tower"] == "language"' in NB2.nguon(17) and "tower" not in NB1.nguon(17),
     f"hai bản khác nhau ở đúng các ô {o_khac}: ô cấu hình (v2 thêm tower_of dự phòng), phần tổng hợp 9.2–9.4 và 9.6 (v2 tách theo tháp, bảng chính "
     "chỉ lấy tháp ngôn ngữ; bản đầu gộp mọi tháp) và ô chữ cuối; mã của các ô ĐO (Mục 1–3, 5–8) và của ô 9.1, 9.5, 9.7 giống hệt nhau")
RA["notebook"]["o_khac_nhau_v1_v2"] = o_khac
if repo:
    goc = Notebook(os.path.join(repo, "notebooks", "02_A3_luong_tu_hoa.ipynb"))
    kiem(len(goc.o) == len(NB2.o) and all(goc.o[i]["cell_type"] == NB2.o[i]["cell_type"] and goc.nguon(i) == NB2.nguon(i) for i in range(len(goc.o))),
         "bản v2 trên Drive có mã và chữ của cả 29 ô trùng notebooks/02_A3_luong_tu_hoa.ipynb trong repo")
# mốc thời gian tệp trên Drive so với hai lượt chạy
bd1, kt1 = datetime.fromisoformat(n1["bat_dau_utc"]), datetime.fromisoformat(n1["ket_thuc_utc"])
bd2, kt2 = datetime.fromisoformat(n2["bat_dau_utc"]), datetime.fromisoformat(n2["ket_thuc_utc"])
du = timedelta(seconds=60)                 # Drive nhận tệp trễ vài giây so với lúc ô chạy xong
tho = [d for d in DRIVE if d[0] not in TONG_HOP and d[0] != "config.json"]
kiem(len(tho) == 33 and all(d[3] == d[4] and bd1 <= tg_drive(d[4]) <= kt1 + du for d in tho),
     f"33 tệp số đo (census, weight_error, bnb_compare, output_error, ref_logp, e2e) đều được ghi MỘT lần trong lượt chạy bản đầu "
     f"({min(d[4] for d in tho)[11:19]}–{max(d[4] for d in tho)[11:19]} UTC ngày 17/11/2026) và không bị ghi lại sau đó")
th = [d for d in DRIVE if d[0] in TONG_HOP or d[0] == "config.json"]
kiem(len(th) == 10 and all(bd2 <= tg_drive(d[4]) <= kt2 + du for d in th) and all(bd1 <= tg_drive(d[3]) <= kt1 + du for d in th if d[0] != "bang_sai_so_theo_thap.csv")
     and [d[3] for d in th if d[0] == "bang_sai_so_theo_thap.csv"] == [d[4] for d in th if d[0] == "bang_sai_so_theo_thap.csv"],
     f"6 bảng bang_*.csv, 3 hình và config.json mang mốc sửa của lượt chạy v2 ({min(d[4] for d in th)[11:19]}–{max(d[4] for d in th)[11:19]} UTC): "
     "là bản do v2 ghi đè; bang_sai_so_theo_thap.csv chỉ do v2 tạo")
# thời điểm của hai ô đo ở bản đầu
for khoa, o_ in (("do_lop", O["do_lop"]), ("ca_mo_hinh", O["ca_mo_hinh"])):
    t_ = NB1.tg(o_)
    RA["notebook"]["v1"][f"o_{khoa}"] = {"bat_dau_vn": gio(t_[0]), "ket_thuc_vn": gio(t_[1]), "giay": (t_[1] - t_[0]).total_seconds()}
# đầu ra của bản đầu: test, số lớp, thời gian từng mục, môi trường
t_test = NB1.chu(O["test"])
m = re.search(r"(\d+) passed(?:, (\d+) skipped)?(?:, (\d+) failed)? in ([\d.]+)s", t_test)
kiem(bool(m) and m.group(1) == "79" and not m.group(2) and not m.group(3) and "failed" not in t_test and "skipped" not in t_test,
     f"bản đầu, Mục 2 (Colab, 17/11): pytest tests/test_quant.py in «{m.group(0) if m else '?'}», không test nào bị bỏ qua hay hỏng "
     "(tệp test lúc đó có 79 test; tệp hiện nay có 91); bản v2 không chạy ô này")
RA["notebook"]["v1"]["pytest"] = m.group(0) if m else None
t_do = NB1.chu(O["do_lop"])
so_lop_in = {v: int(n) for v, n in re.findall(r"\[(\w+)\] (\d+) lớp tuyến tính sẽ được lượng tử hóa", t_do)}
tg_muc = {(v, k): int(s) for v, k, s in re.findall(r"\[(\w+)\] (sai số trọng số|đối chiếu bitsandbytes|sai số đầu ra): xong sau (\d+) s", t_do)}
kiem(len(tg_muc) == 9 and "KHÔNG đối chiếu được" not in t_do and "LỖI" not in t_do and "LỖI" not in NB1.chu(O["ca_mo_hinh"]),
     "bản đầu: ô đo theo lớp chạy đủ ba mục cho ba mô hình, không có dòng «KHÔNG đối chiếu được» hay «LỖI»; thời gian (giây) trọng số / bitsandbytes / đầu ra: "
     + "; ".join(f"{v} {tg_muc.get((v, 'sai số trọng số'))}/{tg_muc.get((v, 'đối chiếu bitsandbytes'))}/{tg_muc.get((v, 'sai số đầu ra'))}" for v in VAI))
RA["notebook"]["v1"]["giay_tung_muc"] = {f"{v}|{k}": s for (v, k), s in tg_muc.items()}
thieu_fla = "`flash-linear-attention` is not installed" in t_do
thieu_cc = "`causal_conv1d` is not installed" in t_do
so_tensor = sorted({int(x) for x in re.findall(r"Loading weights:\s+0%\|\s*\| 0/(\d+)", NB1.chu_hien_thi(O["do_lop"]))})
in_phien_ban = bool(re.search(r"(torch|transformers|bitsandbytes)[ =:]+\d+\.\d+", " ".join(NB1.chu(i) + NB1.chu_hien_thi(i) for i, _ in NB1.ma)))
kiem(n1["gpuType"] == "T4" and thieu_fla and thieu_cc and not in_phien_ban and NB1.nguon(O["pip"]).strip() == "!pip -q install -U transformers accelerate bitsandbytes"
     and not NB1.o[O["pip"]].get("outputs"),
     f"môi trường lượt chạy bản đầu: notebook ghi gpuType = {n1['gpuType']}, accelerator = {n1['accelerator']}; có cảnh báo «flash-linear-attention is not installed» và "
     f"«causal_conv1d is not installed» (lớp Gated DeltaNet chạy bằng bản tham chiếu PyTorch); số tensor tải mỗi mô hình: {so_tensor}; ô cài đặt là «pip install -U …» không có "
     "đầu ra và KHÔNG ô nào in phiên bản torch/transformers/bitsandbytes")
RA["notebook"]["v1"].update(thieu_flash_linear_attention=thieu_fla, thieu_causal_conv1d=thieu_cc, so_tensor_tai=so_tensor, co_in_phien_ban=in_phien_ban)
if tep_env00:
    env00 = json.load(open(tep_env00, encoding="utf-8"))
    cach = (bd1 - tg_drive(DRIVE_ENV00[2])).total_seconds() / 3600
    kiem(os.path.getsize(tep_env00) == DRIVE_ENV00[0] and env00.get("gpu_name") == "Tesla T4" and 0 < cach < 6,
         f"env.json của lượt chạy đầu notebook 00 ({os.path.getsize(tep_env00)} byte, trùng Drive; ghi lúc {DRIVE_ENV00[2]}, trước lượt chạy notebook 02 {cach:.1f} giờ, cùng ngày): "
         f"{env00.get('gpu_name')}, {env00.get('gpu_total_gb')} GB, torch {env00.get('torch')}, transformers {env00.get('transformers')}, bitsandbytes {env00.get('bitsandbytes')} "
         "— KHÔNG phải bản ghi của chính lượt chạy notebook 02 (ô pip -U có thể đã đổi phiên bản)")
    RA["env_nb00_lan_dau"] = dict(env00, drive_id=DRIVE_ENV00[1], created=DRIVE_ENV00[2], gio_truoc_luot_chay_nb02=cach,
                                  sha256=hashlib.sha256(open(tep_env00, "rb").read()).hexdigest(), duong_dan=os.path.abspath(tep_env00), bytes=os.path.getsize(tep_env00))
# đầu vào của Mục 7–8
CFG = doc_json("config.json")
ng = NB1.nguon(O["cau_hinh"])
kiem(CFG["data"].startswith("data/samples/mcq_10.jsonl") and "câu mẫu" in CFG["data"] and CFG["n_probe_prompts"] == 4 and CFG["n_prompts"] == 10
     and "N_PROBE_PROMPTS = 4" in ng and 'BASE_DIR / "data" / "samples" / "mcq_10.jsonl"' in ng and ng.count("load_jsonl(") == 1
     and "PROMPTS[:N_PROBE_PROMPTS]" in NB1.nguon(O["do_lop"]) and "HFLetterScorer(model, processor)" in NB1.nguon(O["ca_mo_hinh"])
     and "build_inputs(processor, p, model.device)" in NB1.nguon(O["do_lop"]) and "answer_prefix" not in NB1.nguon(O["do_lop"]) + NB1.nguon(O["ca_mo_hinh"]),
     f"ĐẦU VÀO của Mục 7–8 là CÂU MẪU: config.json ghi data = «{CFG['data']}», n_probe_prompts = {CFG['n_probe_prompts']}, n_prompts = {CFG['n_prompts']}; "
     "mã chỉ nạp data/samples/mcq_10.jsonl; Mục 7 dùng 4 prompt đầu, Mục 8 dùng cả 10; bộ chấm và build_inputs gọi KHÔNG có tiền tố trả lời "
     "(lượt chấm chính về sau dùng tiền tố «Đáp án: **»)")
cau_thu = "chỉ để thử đường ống"
kiem(all(cau_thu in nb.nguon(i) for nb in (NB1, NB2) for i in (0, 24, 26))
     and all("phải chạy lại với dữ liệu thật của Phần D trước khi đưa vào báo cáo" in nb.nguon(0) and "chạy lại Mục 7–8 với dữ liệu Phần D" in nb.nguon(28) for nb in (NB1, NB2)),
     "cả hai bản notebook tự ghi: «Mục 7 và 8 dùng 10 câu mẫu tự đặt làm đầu vào, chỉ để thử đường ống; phải chạy lại với dữ liệu thật của Phần D trước khi đưa vào báo cáo» "
     "(ô đầu, ô chữ của 9.6 và 9.7, bảng cuối)")
kiem(CFG["roles"] == VAI and CFG["models"] == TEN_MH and CFG["weight_configs"] == CAU_HINH and CFG["main_configs"] == CHINH and CFG["seed"] == 12
     and CFG["bnb_modes"] == ["int8", "int4"] and "CHỐT TRƯỚC" in ng,
     "config.json: ba vai trò, ba mô hình, 12 cấu hình đo trên trọng số, 4 cấu hình chính, seed 12; ô cấu hình của bản đầu đã ghi «cỡ nhóm 64 được CHỐT TRƯỚC»")
RA["config"] = CFG
# ví dụ tính tay của Mục 3 (véc-tơ của bài C2), tính lại bằng phân số
w_c2 = [Fraction(12, 100), Fraction(-1, 2), Fraction(31, 100), Fraction(24, 10)]
d_sym = max(abs(x) for x in w_c2) / 7
q_sym = [round(x / d_sym) for x in w_c2]
mse_sym = sum((x - d_sym * q) ** 2 for x, q in zip(w_c2, q_sym)) / 4
lo = min(w_c2)
d_asym = (max(w_c2) - lo) / 15
q_asym = [round((x - lo) / d_asym) for x in w_c2]
mse_asym = sum((x - lo - d_asym * q) ** 2 for x, q in zip(w_c2, q_asym)) / 4
for ten, nb in (("v1", NB1), ("v2", NB2)):
    t = nb.chu(O["vi_du"])
    ma_in = [json.loads(x) for x in re.findall(r"mã q\s+: (\[.*?\])", t)]
    mse_in = [float(x) for x in re.findall(r"MSE\s+: ([\d.e-]+)", t)]
    d_in = [float(x) for x in re.findall(r"Δ = ([\d.]+)", t)]
    bit_in = re.findall(r"(int\d-\w+-\w+)\s+([\d.]+) bit/trọng số; phần mã sau khi gói: (\d+) byte cho (\d+) trọng số", t)
    # notebook tính ở float32 nên MSE in ra lệch giá trị đúng cỡ 1e-6 tương đối (đo được: 6,8e-8 và 2,1e-6): so với dung sai 1e-5
    kiem(ma_in == [q_sym, q_asym] and len(mse_in) == 2 and gan(mse_in[0], float(mse_sym), rel=1e-5) and gan(mse_in[1], float(mse_asym), rel=1e-5)
         and gan(d_in[0], float(d_sym), tuyet_doi=5e-7) and gan(d_in[1], float(d_asym), tuyet_doi=5e-7)
         and bit_in == [("int4-sym-g64", "4.250", "131072", "262144"), ("int4-asym-g64", "4.500", "131072", "262144"), ("int8-sym-row", "8.016", "262144", "262144")]
         and gan(8 + 16 / 1024, 8.015625),
         f"{ten}, Mục 3: ví dụ w = (0,12; −0,5; 0,31; 2,4) ở 4 bit trùng phép tính bằng phân số: đối xứng Δ = {float(d_sym):.6f}, mã {q_sym}, MSE {float(mse_sym):.6f}; "
         f"bất đối xứng Δ = {float(d_asym):.6f}, mã {q_asym}, MSE {float(mse_asym):.7f} (số in ở float32, lệch tương đối "
         f"{abs(mse_in[0] - float(mse_sym)) / float(mse_sym):.1e} và {abs(mse_in[1] - float(mse_asym)) / float(mse_asym):.1e}); 4,250 / 4,500 / 8,016 bit mỗi trọng số và "
         "131072 byte mã 4 bit cho ma trận 256 × 1024 (262144 trọng số)")
RA["vi_du_c2"] = {"delta_sym": float(d_sym), "ma_sym": q_sym, "mse_sym": float(mse_sym), "delta_asym": float(d_asym), "ma_asym": q_asym, "mse_asym": float(mse_asym)}

# ======================================================================================================
print("\n== C. Mục 9.1: bao nhiêu tham số nằm trong lớp tuyến tính được lượng tử hóa")
W, CEN = {}, {}
COT_SO = ["w_std", "w_absmax", "absmax_over_std", "bits_per_weight", "mse", "max_abs", "rel_fro", "sqnr_db", "mse_theory", "max_over_half_step"]
for v in VAI:
    rows = doc_csv(f"weight_error_{v}.csv")
    for r in rows:
        for c in COT_SO:
            r[c] = float(r[c])
        r["n_params"], r["bits"] = int(r["n_params"]), int(r["bits"])
        r["shape"] = json.loads(r["shape"])
        r["block"] = None if r["block"] == "" else int(float(r["block"]))
        r["thap"] = thap(r["layer"])
    W[v] = rows
    CEN[v] = doc_json(f"census_{v}.json")
bang_census = {r[""]: r for r in doc_csv("bang_census.csv")}
html_census = {h[0]: h for h in NB2.bang(O["9.1"])[0][1:]}
html_census1 = {h[0]: h for h in NB1.bang(O["9.1"])[0][1:]}
RA["census"] = {}
for v in VAI:
    c = CEN[v]
    lop = [r for r in W[v] if r["config"] == CHINH[0]]
    tong_lop = sum(r["n_params"] for r in lop)
    ti_le = tong_lop / c["tong"]
    cot = ["tong", "n_linear_layers", "ti_le_linear_luong_tu_hoa", "ti_le_embedding", "ti_le_linear_bo_qua", "ti_le_khac"]
    ok = (c["tong"] == c["linear_luong_tu_hoa"] + c["embedding"] + c["linear_bo_qua"] + c["khac"] and tong_lop == c["linear_luong_tu_hoa"]
          and len(lop) == c["n_linear_layers"] == so_lop_in.get(v) and gan(ti_le, c["ti_le_linear_luong_tu_hoa"])
          and gan(c["embedding"] / c["tong"], c["ti_le_embedding"]) and gan(c["khac"] / c["tong"], c["ti_le_khac"]) and c["ti_le_linear_bo_qua"] == 0 and c["linear_bo_qua"] == 0
          and all(gan(float(bang_census[v][k]), float(c[k])) for k in cot)
          and all(khop_in(html_census[v][1 + j], float(c[k])) and khop_in(html_census1[v][1 + j], float(c[k])) for j, k in enumerate(cot)))
    kiem(ok, f"{v}: tổng {c['tong']:,} tham số = {tong_lop:,} trong {len(lop)} lớp tuyến tính được lượng tử hóa (cộng từ weight_error_{v}.csv) "
             f"+ {c['embedding']:,} embedding + {c['khac']:,} khác; tỉ lệ lượng tử hóa {100 * ti_le:.4f}%, embedding {100 * c['embedding'] / c['tong']:.4f}%, "
             f"khác {100 * c['khac'] / c['tong']:.4f}%; lớp tuyến tính bị bỏ qua: 0; trùng census_{v}.json, bang_census.csv và bảng in ở hai notebook")
    RA["census"][v] = {"tong": c["tong"], "linear_luong_tu_hoa": tong_lop, "embedding": c["embedding"], "khac": c["khac"], "linear_bo_qua": c["linear_bo_qua"],
                       "n_linear_layers": len(lop), "ti_le_linear": ti_le, "ti_le_embedding": c["embedding"] / c["tong"], "ti_le_khac": c["khac"] / c["tong"],
                       "fp16_gib": 2 * c["tong"] / 2 ** 30}
cu = [69.8, 85.9, 45.8]
kiem([round(100 * RA["census"][v]["ti_le_linear"], 1) for v in VAI] == cu,
     "so với bàn giao cũ (69,8% / 85,9% / 45,8%): tính lại " + pt([RA["census"][v]["ti_le_linear"] for v in VAI]) + " (%), làm tròn một chữ số thì trùng")

# ======================================================================================================
print("\n== D. Mục 9.2: sai số tương đối trên trọng số (rel_fro = ‖W − Ŵ‖_F / ‖W‖_F của từng lớp)")
# D1. cấu trúc và tính nhất quán bên trong của từng dòng
for v in VAI:
    rows = W[v]
    lop = [r["layer"] for r in rows if r["config"] == CHINH[0]]
    theo_lop = {}
    for r in rows:
        theo_lop.setdefault(r["layer"], []).append(r)
    cau_truc = (len(rows) == 12 * len(lop) and len(set(lop)) == len(lop) and all([r["config"] for r in g] == CAU_HINH for g in theo_lop.values())
                and all(len({(tuple(r["shape"]), r["n_params"], r["w_std"], r["w_absmax"], r["kind"], r["block"]) for r in g}) == 1 for g in theo_lop.values())
                and all(r["n_params"] == r["shape"][0] * r["shape"][1] and len(r["shape"]) == 2 and r["kind"] == r["layer"].rsplit(".", 1)[-1] for r in rows)
                and all(r["config"] == f"int{r['bits']}-{r['scheme']}-" + (f"g{r['group']}" if r["group"].isdigit() else r["group"]) for r in rows)
                and "tower" not in rows[0])
    kiem(cau_truc, f"{v}: {len(rows)} dòng = {len(lop)} lớp × 12 cấu hình, không lớp nào trùng, thông tin lớp giống nhau ở mọi cấu hình, tên cấu hình khớp bits/scheme/group; "
                   "tệp KHÔNG có cột tower (tháp được suy từ tên lớp khi tổng hợp)")
    # sqnr_db = −20·log10(rel_fro); absmax_over_std = w_absmax / w_std
    sai_sqnr = max((abs(r["sqnr_db"] + 20 * math.log10(r["rel_fro"])) for r in rows if r["rel_fro"] > 0 and math.isfinite(r["sqnr_db"])), default=0.0)
    vo_cung = [r for r in rows if not math.isfinite(r["sqnr_db"]) or r["rel_fro"] == 0]
    sai_ams = max(abs(r["absmax_over_std"] - r["w_absmax"] / r["w_std"]) / r["absmax_over_std"] for r in rows)
    # trung bình bình phương của trọng số suy từ mỗi dòng (mse / rel_fro²) phải như nhau ở 12 cấu hình của cùng một lớp
    lech_msq, bo, duoi_std = 0.0, 0, 0
    for g in theo_lop.values():
        x = [r["mse"] / r["rel_fro"] ** 2 for r in g if r["rel_fro"] > 1e-5]
        bo += len(g) - len(x)
        if len(x) > 1:
            lech_msq = max(lech_msq, (max(x) - min(x)) / statistics.fmean(x))
            n = g[0]["n_params"]
            duoi_std += statistics.fmean(x) < g[0]["w_std"] ** 2 * (n - 1) / n * (1 - 1e-4)
    # không trọng số nào lệch quá nửa bước: so với bước lớn nhất có thể (Δ ≤ absmax/Q hoặc ≤ 2·absmax/(2^b − 1))
    def buoc_max(r):
        return r["w_absmax"] / (2 ** (r["bits"] - 1) - 1) if r["scheme"] == "sym" else 2 * r["w_absmax"] / (2 ** r["bits"] - 1)
    vuot = [r for r in rows if r["max_abs"] > buoc_max(r) / 2 * (1 + 1e-4) or r["mse_theory"] > buoc_max(r) ** 2 / 12 * (1 + 1e-6) or r["mse"] > r["max_abs"] ** 2 * (1 + 1e-9)]
    moh = max(r["max_over_half_step"] for r in rows)
    kiem(sai_sqnr < 1e-9 and sai_ams < 1e-12 and lech_msq < 1e-6 and duoi_std == 0 and not vuot and moh <= 1 + 1e-4,
         f"{v}: từng dòng nhất quán: sqnr_db = −20·log10(rel_fro) (lệch lớn nhất {sai_sqnr:.1e} dB); mse / rel_fro² (trung bình bình phương trọng số) giống nhau ở 12 cấu hình "
         f"của cùng lớp (lệch tương đối lớn nhất {lech_msq:.1e}; bỏ {bo} dòng có rel_fro < 1e-5) và không nhỏ hơn w_std²; max_abs không vượt nửa bước lớn nhất có thể; "
         f"max_over_half_step lớn nhất {moh:.7f} ≤ 1 + 1e-4" + (f"; {len(vo_cung)} dòng có sai số bằng 0" if vo_cung else ""))
    RA.setdefault("nhat_quan", {})[v] = {"max_over_half_step_max": moh, "lech_msq": lech_msq, "so_dong_rel_fro_duoi_1e-5": bo, "so_dong": len(rows)}


def tom_tat(g):
    te = max(g, key=lambda r: r["rel_fro"])                    # lớp đầu tiên đạt giá trị lớn nhất, như idxmax
    return {"so_lop": len(g), "bit_moi_trong_so": tb(r["bits_per_weight"] for r in g), "rel_fro_trung_vi": trung_vi(r["rel_fro"] for r in g),
            "rel_fro_max": te["rel_fro"], "sqnr_db_trung_vi": trung_vi(r["sqnr_db"] for r in g),
            "ti_le_mse_ly_thuyet": trung_vi(r["mse"] / r["mse_theory"] for r in g), "max_over_half_step": max(r["max_over_half_step"] for r in g),
            "lop_te_nhat": te["layer"]}


def gop_nang_luong(g):
    """Sai số tương đối GỘP cả nhóm lớp: căn(Σ‖W − Ŵ‖² / Σ‖W‖²), mỗi lớp góp theo năng lượng của nó (mse·n và mse·n/rel_fro²)."""
    g = [r for r in g if r["rel_fro"] > 0]
    return math.sqrt(math.fsum(r["mse"] * r["n_params"] for r in g) / math.fsum(r["mse"] * r["n_params"] / r["rel_fro"] ** 2 for r in g))


# D2. bảng chính (chỉ tháp ngôn ngữ) so với bang_sai_so_trong_so.csv và bảng in ở v2; bảng của bản đầu (mọi tháp)
B_TS = {(r["mo_hinh"], r["cau_hinh"]): r for r in doc_csv("bang_sai_so_trong_so.csv")}
H2 = NB2.bang(O["9.2"])
H_TS2 = {(h[1], h[2]): dict(zip(H2[0][0][1:], h[1:])) for h in H2[0][1:]}
H1 = NB1.bang(O["9.2"])
H_TS1 = {(h[1], h[2]): dict(zip(H1[0][0][1:], h[1:])) for h in H1[0][1:]}
RA["trong_so"] = {}
cot_so = ["so_lop", "bit_moi_trong_so", "rel_fro_trung_vi", "rel_fro_max", "sqnr_db_trung_vi", "ti_le_mse_ly_thuyet", "max_over_half_step"]
for v in VAI:
    ok_csv = ok_in2 = ok_in1 = True
    for c in CAU_HINH:
        g = [r for r in W[v] if r["config"] == c and r["thap"] == "language"]
        t = tom_tat(g)
        b = B_TS[(v, c)]
        ok_csv = ok_csv and all(gan(float(b[k]), float(t[k])) for k in cot_so) and b["lop_te_nhat"] == t["lop_te_nhat"]
        h = H_TS2[(v, c)]
        ok_in2 = ok_in2 and all(khop_in(h[k], float(t[k]) if k != "so_lop" else t[k]) for k in cot_so) and khop_in(h["lop_te_nhat"], t["lop_te_nhat"])
        ca = [r for r in W[v] if r["config"] == c]
        t1 = tom_tat(ca)                                        # bản đầu gộp mọi tháp, bảng không có cột so_lop
        h1 = H_TS1[(v, c)]
        ok_in1 = ok_in1 and all(khop_in(h1[k], float(t1[k])) for k in cot_so[1:]) and khop_in(h1["lop_te_nhat"], t1["lop_te_nhat"])
        x = sorted(r["rel_fro"] for r in g)
        RA["trong_so"][f"{v}|{c}"] = dict(t, rel_fro_min=x[0], rel_fro_tb=tb(x), rel_fro_p10=phan_vi(x, 0.1), rel_fro_p90=phan_vi(x, 0.9),
                                          rel_fro_gop_theo_nang_luong=gop_nang_luong(g), so_tham_so=sum(r["n_params"] for r in g),
                                          rel_fro_trung_vi_moi_thap=t1["rel_fro_trung_vi"], rel_fro_max_moi_thap=t1["rel_fro_max"],
                                          lop_te_nhat_moi_thap=t1["lop_te_nhat"], rel_fro_gop_moi_thap=gop_nang_luong(ca), so_lop_moi_thap=len(ca))
    kiem(len(B_TS) == 36 and ok_csv and ok_in2,
         f"{v}: 12 dòng của bảng chính (tháp ngôn ngữ, {RA['trong_so'][v + '|' + CHINH[0]]['so_lop']} lớp) tính lại trùng bang_sai_so_trong_so.csv (7 cột số và lớp tệ nhất) "
         "và trùng bảng in ở notebook v2")
    kiem(ok_in1, f"{v}: bảng 9.2 in ở bản đầu (gộp MỌI tháp, {len([r for r in W[v] if r['config'] == CHINH[0]])} lớp) cũng tái lập được từ cùng tệp theo lớp")
print("         sai số tương đối: TRUNG VỊ (không gia quyền) của rel_fro qua các lớp tuyến tính của THÁP NGÔN NGỮ (%), nháp / đích / Gemma")
print("         [trong ngoặc vuông: gộp theo năng lượng cả tháp; trong ngoặc nhọn: trung vị qua MỌI tháp như bảng của bản đầu]:")
CU = {"int8-sym-g64": ([0.62, 0.61, 0.63], 2), "int8-asym-g64": ([0.54, 0.54, 0.55], 2), "int4-sym-g64": ([11.3, 11.0, 11.4], 1), "int4-asym-g64": ([9.3, 9.1, 9.4], 1)}
for c in CHINH:
    x = [RA["trong_so"][f"{v}|{c}"]["rel_fro_trung_vi"] for v in VAI]
    gop = [RA["trong_so"][f"{v}|{c}"]["rel_fro_gop_theo_nang_luong"] for v in VAI]
    moi = [RA["trong_so"][f"{v}|{c}"]["rel_fro_trung_vi_moi_thap"] for v in VAI]
    kiem([round(100 * a, CU[c][1]) for a in x] == CU[c][0],
         f"{c}: {pt(x)} [{pt(gop)}] {{{pt(moi)}}}; bàn giao cũ ghi {' / '.join(str(a).replace('.', ',') for a in CU[c][0])}: làm tròn số của tháp ngôn ngữ thì trùng")
moi_thap_lam_tron = {c: [round(100 * RA["trong_so"][f"{v}|{c}"]["rel_fro_trung_vi_moi_thap"], CU[c][1]) for v in VAI] for c in CHINH}
kiem(any(moi_thap_lam_tron[c] != CU[c][0] for c in CHINH),
     "số của bàn giao cũ là số của bảng v2 (tháp ngôn ngữ): trung vị qua mọi tháp (bảng của bản đầu) làm tròn ra "
     + "; ".join(f"{c} {' / '.join(str(a) for a in moi_thap_lam_tron[c])}" for c in CHINH if moi_thap_lam_tron[c] != CU[c][0]) + ", khác bàn giao")
# tỉ số giữa các cấu hình: 4 bit so với 8 bit phải gần tỉ số bước 127/7 và 255/15; bất đối xứng so với đối xứng
RA["ti_so_cau_hinh"] = {}
for v in VAI:
    t = {c: RA["trong_so"][f"{v}|{c}"]["rel_fro_trung_vi"] for c in CHINH}
    RA["ti_so_cau_hinh"][v] = {"int4/int8 sym": t["int4-sym-g64"] / t["int8-sym-g64"], "int4/int8 asym": t["int4-asym-g64"] / t["int8-asym-g64"],
                               "asym/sym 8 bit": t["int8-asym-g64"] / t["int8-sym-g64"], "asym/sym 4 bit": t["int4-asym-g64"] / t["int4-sym-g64"],
                               # Δ_asym / Δ_sym = [(max − min)/(2^b − 1)] / [2·absmax/(2Q)]: chia tỉ số sai số cho 2Q/(2^b − 1) (254/255 ở 8 bit, 14/15 ở
                               # 4 bit) thì phần còn lại không phụ thuộc số bit: (max − min)/(2·absmax) hiệu dụng của nhóm nhân √(62/63) (phần tử đặt Δ)
                               "asym/sym chia ti so so muc 8 bit": t["int8-asym-g64"] / t["int8-sym-g64"] / (254 / 255),
                               "asym/sym chia ti so so muc 4 bit": t["int4-asym-g64"] / t["int4-sym-g64"] / (14 / 15)}
kiem(all(abs(RA["ti_so_cau_hinh"][v]["int4/int8 sym"] - 127 / 7) < 0.1 and abs(RA["ti_so_cau_hinh"][v]["int4/int8 asym"] - 17) < 0.1 for v in VAI),
     "sai số 4 bit / 8 bit (trung vị): đối xứng " + " / ".join(f"{RA['ti_so_cau_hinh'][v]['int4/int8 sym']:.3f}" for v in VAI) + f" (tỉ số bước 127/7 = {127 / 7:.3f}); bất đối xứng "
     + " / ".join(f"{RA['ti_so_cau_hinh'][v]['int4/int8 asym']:.3f}" for v in VAI) + " (255/15 = 17)")
kiem(all(abs(RA["ti_so_cau_hinh"][v]["asym/sym chia ti so so muc 8 bit"] - RA["ti_so_cau_hinh"][v]["asym/sym chia ti so so muc 4 bit"]) < 0.005 for v in VAI),
     "bất đối xứng / đối xứng (trung vị rel_fro): 8 bit " + " / ".join(f"{RA['ti_so_cau_hinh'][v]['asym/sym 8 bit']:.4f}" for v in VAI)
     + "; 4 bit " + " / ".join(f"{RA['ti_so_cau_hinh'][v]['asym/sym 4 bit']:.4f}" for v in VAI) + "; chia cho tỉ số số mức (254/255 và 14/15) thì ra gần cùng một số ở hai số bit: "
     + " / ".join(f"{RA['ti_so_cau_hinh'][v]['asym/sym chia ti so so muc 8 bit']:.3f} và {RA['ti_so_cau_hinh'][v]['asym/sym chia ti so so muc 4 bit']:.3f}" for v in VAI)
     + " — phần lợi của kiểu bất đối xứng đến từ khoảng (max − min) của nhóm 64 hẹp hơn 2·absmax; ở 4 bit thêm phần dùng 16 mức thay cho 15")
# D3. bảng phụ theo tháp
B_TH = {(r["mo_hinh"], r["thap"], r["cau_hinh"]): r for r in doc_csv("bang_sai_so_theo_thap.csv")}
H_TH = {(h[1], h[2], h[3]): dict(zip(H2[1][0][1:], h[1:])) for h in H2[1][1:]}
RA["theo_thap"] = {}
ok = True
for v in VAI:
    tong = sum(r["n_params"] for r in W[v] if r["config"] == CHINH[0])
    for th_ in ("language", "vision", "audio", "other"):
        for c in CHINH:
            g = [r for r in W[v] if r["config"] == c and r["thap"] == th_]
            if not g:
                ok = ok and (v, th_, c) not in B_TH
                continue
            t = {"so_lop": len(g), "ti_le_tham_so": sum(r["n_params"] for r in g) / tong, "rel_fro_trung_vi": trung_vi(r["rel_fro"] for r in g),
                 "rel_fro_max": max(r["rel_fro"] for r in g), "absmax_over_std_trung_vi": trung_vi(r["absmax_over_std"] for r in g)}
            b, h = B_TH[(v, th_, c)], H_TH[(v, th_, c)]
            ok = ok and all(gan(float(b[k]), float(t[k])) for k in t) and all(khop_in(h[k], float(t[k]) if k != "so_lop" else t[k]) for k in t)
            RA["theo_thap"][f"{v}|{th_}|{c}"] = dict(t, ti_le_mse_trung_vi=trung_vi(r["mse"] / r["mse_theory"] for r in g), so_tham_so=sum(r["n_params"] for r in g))
kiem(ok and len(B_TH) == 28 == len(RA["theo_thap"]), "28 dòng của bảng phụ theo tháp (4 cấu hình chính × 7 cặp mô hình–tháp) tính lại trùng bang_sai_so_theo_thap.csv và bảng in ở v2")
for v in VAI:
    print(f"         {v}: " + "; ".join(f"{th_} {RA['theo_thap'][f'{v}|{th_}|{CHINH[0]}']['so_lop']} lớp, {100 * RA['theo_thap'][f'{v}|{th_}|{CHINH[0]}']['ti_le_tham_so']:.2f}% tham số được lượng tử hóa, "
                                       f"rel_fro trung vị int4-sym-g64 {100 * RA['theo_thap'][f'{v}|{th_}|int4-sym-g64']['rel_fro_trung_vi']:.2f}%, int4-asym-g64 "
                                       f"{100 * RA['theo_thap'][f'{v}|{th_}|int4-asym-g64']['rel_fro_trung_vi']:.2f}%"
                                       for th_ in ("language", "vision", "audio") if f"{v}|{th_}|{CHINH[0]}" in RA["theo_thap"]))
kiem(not any(r["thap"] == "other" for v in VAI for r in W[v]), "không lớp nào rơi vào nhóm «other»: mọi lớp tuyến tính thuộc tháp ngôn ngữ, thị giác hoặc âm thanh")

# ======================================================================================================
print("\n== E. Tỉ số MSE / (trung bình Δ²/12) so với dự đoán của B4: (g−1)/g (đối xứng), (g−2)/g (bất đối xứng)")
RA["ti_so_mse"] = {}
for c in CAU_HINH:
    if c.endswith("-row"):
        continue
    g_ = int(c.rsplit("g", 1)[1])
    lt = (g_ - (1 if "-sym-" in c else 2)) / g_
    tv = [RA["trong_so"][f"{v}|{c}"]["ti_le_mse_ly_thuyet"] for v in VAI]
    chi_tiet = {}
    for v in VAI:
        x = [r["mse"] / r["mse_theory"] for r in W[v] if r["config"] == c and r["thap"] == "language"]
        chi_tiet[v] = {"trung_vi": trung_vi(x), "min": min(x), "max": max(x), "so_lop": len(x), "trong_0.005": sum(abs(a - lt) <= 0.005 for a in x),
                       "trong_0.97_0.99": sum(0.97 <= a <= 0.99 for a in x)}
    RA["ti_so_mse"][c] = {"ly_thuyet": lt, "theo_mo_hinh": chi_tiet}
    kiem(all(abs(a - lt) <= 0.002 for a in tv),
         f"{c}: trung vị qua các lớp ngôn ngữ {' / '.join(f'{a:.4f}' for a in tv)}; lý thuyết {lt:.4f}; khoảng theo từng lớp "
         + " / ".join(f"[{chi_tiet[v]['min']:.3f}; {chi_tiet[v]['max']:.3f}]" for v in VAI)
         + "; số lớp lệch lý thuyết không quá 0,005: " + " / ".join(f"{chi_tiet[v]['trong_0.005']}/{chi_tiet[v]['so_lop']}" for v in VAI))
for c in [x for x in CAU_HINH if x.endswith("-row")]:
    k = 1 if "-sym-" in c else 2
    tv, hieu = [], []
    for v in VAI:
        g = [r for r in W[v] if r["config"] == c and r["thap"] == "language"]
        tv.append(trung_vi(r["mse"] / r["mse_theory"] for r in g))
        hieu.append(trung_vi(r["mse"] / r["mse_theory"] - (r["shape"][1] - k) / r["shape"][1] for r in g))
    RA["ti_so_mse"][c] = {"trung_vi": dict(zip(VAI, tv)), "trung_vi_hieu_voi_ly_thuyet_tung_lop": dict(zip(VAI, hieu))}
    print(f"         {c} (nhóm = một hàng, g = số cột của lớp): trung vị {' / '.join(f'{a:.4f}' for a in tv)}; trung vị của (tỉ số − (g−{k})/g) {' / '.join(f'{a:+.4f}' for a in hieu)}")
tv12 = [RA["trong_so"][f"{v}|{c}"]["ti_le_mse_ly_thuyet"] for c in CHINH for v in VAI]
kiem(all(round(a, 2) in (0.97, 0.98, 0.99) for a in tv12),
     f"12 trung vị của bốn cấu hình chính (tháp ngôn ngữ) nằm trong [{min(tv12):.4f}; {max(tv12):.4f}]: làm tròn hai chữ số thì thuộc 0,97–0,99 như bàn giao cũ và mục B4 ghi")
tung_lop = [r["mse"] / r["mse_theory"] for v in VAI for r in W[v] if r["config"] in CHINH and r["thap"] == "language"]
ngoai = sum(not (0.965 <= a < 0.995) for a in tung_lop)
RA["ti_so_mse"]["tung_lop_ngon_ngu_4_cau_hinh"] = {"min": min(tung_lop), "max": max(tung_lop), "so_dong": len(tung_lop), "ngoai_0.965_0.995": ngoai,
                                                   "trung_vi_min": min(tv12), "trung_vi_max": max(tv12)}
lech("bàn giao cũ («Kết quả đã có», A3) và B4_quant_error.tex (Nhận xét sau Định lý B4mse)", "MSE/(Δ²/12) ≈ 0,97–0,99 trên trọng số thật",
     f"đúng cho TRUNG VỊ qua các lớp ngôn ngữ ({min(tv12):.4f}–{max(tv12):.4f}); theo TỪNG lớp ngôn ngữ thì từ {min(tung_lop):.3f} đến {max(tung_lop):.3f} "
     f"({ngoai}/{len(tung_lop)} dòng lớp–cấu hình nằm ngoài [0,965; 0,995))", "nhe", "không sai số, nhưng phải viết rõ là trung vị qua các lớp của tháp ngôn ngữ")
am = {c: RA["theo_thap"][f"thu_ba|audio|{c}"]["ti_le_mse_trung_vi"] for c in CHINH}
print("         tháp âm thanh của Gemma (135 lớp, không thuộc bảng chính): trung vị tỉ số " + "; ".join(f"{c} {a:.4f}" for c, a in am.items())
      + " — giả thiết sai số phân phối đều KHÔNG đúng ở tháp này")
# tháp âm thanh của Gemma: bao nhiêu lớp có trọng số nằm sẵn trên lưới 16 mức đều theo từng hàng
am_row = {r["layer"]: r for r in W["thu_ba"] if r["config"] == "int4-asym-row" and r["thap"] == "audio"}
tren_luoi = sorted(n for n, r in am_row.items() if r["max_over_half_step"] < 0.01)
khac_ = [r for v in VAI for r in W[v] if r["config"] == "int4-asym-row" and (v != "thu_ba" or r["thap"] != "audio")]
kiem(len(am_row) == 135 and len(tren_luoi) > 0 and all(r["max_over_half_step"] > 0.99 for r in khac_)
     and all(r["max_over_half_step"] > 0.99 for n, r in am_row.items() if n not in tren_luoi),
     f"tháp âm thanh của Gemma: {len(tren_luoi)}/135 lớp được 4 bit bất đối xứng THEO HÀNG khôi phục gần như chính xác (max|e|/(Δ/2) < 0,01; lớn nhất "
     f"{max(am_row[n]['max_over_half_step'] for n in tren_luoi):.1e}, rel_fro lớn nhất {max(am_row[n]['rel_fro'] for n in tren_luoi):.1e}): trọng số của các lớp này "
     f"vốn chỉ nhận tối đa 16 mức cách đều trên mỗi hàng; ở {len(khac_) + 135 - len(tren_luoi)} lớp còn lại của cả ba mô hình tỉ số ấy đều > 0,99")
RA["am_thanh_gemma"] = {"so_lop": 135, "so_lop_tren_luoi_16_muc_theo_hang": len(tren_luoi), "ti_so_mse_trung_vi": am,
                        "max_over_half_step_max_tren_luoi": max(am_row[n]["max_over_half_step"] for n in tren_luoi),
                        "rel_fro_max_tren_luoi_int4_asym_row": max(am_row[n]["rel_fro"] for n in tren_luoi),
                        "loai_lop_tren_luoi": sorted({mau_ten(n) for n in tren_luoi}),
                        "loai_lop_khong_tren_luoi": sorted({mau_ten(n) for n in am_row if n not in tren_luoi})}

# ======================================================================================================
print("\n== F. Số bit mỗi trọng số (mỗi tham số nhóm tính 16 bit)")
def bit_ly_thuyet(r):
    n = r["n_params"]
    if r["group"] == "row":
        so_nhom = r["shape"][0]
    elif r["group"] == "tensor":
        so_nhom = 1
    else:
        so_nhom = math.ceil(n / min(int(r["group"]), n))
    return (n * r["bits"] + so_nhom * (1 if r["scheme"] == "sym" else 2) * THAM_SO_NHOM_BIT) / n
sai_bit = [(v, r["layer"], r["config"]) for v in VAI for r in W[v] if not gan(r["bits_per_weight"], bit_ly_thuyet(r), rel=1e-15)]
kiem(not sai_bit, f"cả {sum(len(W[v]) for v in VAI)} dòng: bits_per_weight = b + (số nhóm × số tham số nhóm × 16) / số trọng số, với số nhóm = ⌈n/g⌉ (nhóm g) hoặc số hàng (nhóm theo hàng), "
                  "số tham số nhóm = 1 (đối xứng: Δ) hoặc 2 (bất đối xứng: Δ và w_min)")
chia_het = all(r["n_params"] % 256 == 0 for v in VAI for r in W[v])
gt = {c: sorted({r["bits_per_weight"] for v in VAI for r in W[v] if r["config"] == c}) for c in CAU_HINH if not c.endswith("-row")}
mong = {"int8-sym-g64": 8.25, "int8-asym-g64": 8.5, "int4-sym-g64": 4.25, "int4-asym-g64": 4.5, "int4-sym-g16": 5.0, "int4-sym-g32": 4.5,
        "int4-sym-g128": 4.125, "int4-sym-g256": 4.0625}
kiem(chia_het and all(gt[c] == [mong[c]] for c in mong) and 4 + 16 / 64 == 4.25 and 4 + 2 * 16 / 64 == 4.5 and 8 + 16 / 64 == 8.25 and 8 + 2 * 16 / 64 == 8.5,
     "mọi lớp có số trọng số chia hết cho 256 nên không nhóm nào bị thiếu; ở MỌI lớp: nhóm 64 cho đúng 4,25 (4 bit đối xứng), 4,5 (4 bit bất đối xứng), "
     "8,25 và 8,5 (8 bit); nhóm 16/32/128/256 ở 4 bit đối xứng cho 5 / 4,5 / 4,125 / 4,0625")
RA["bit_moi_trong_so"] = dict(mong)
RA["bit_theo_hang"] = {f"{v}|{c}": RA["trong_so"][f"{v}|{c}"]["bit_moi_trong_so"] for v in VAI for c in CAU_HINH if c.endswith("-row")}
print("         nhóm theo hàng, trung bình qua các lớp ngôn ngữ: " + "; ".join(f"{c} " + " / ".join(f"{RA['bit_theo_hang'][f'{v}|{c}']:.4f}" for v in VAI) for c in CAU_HINH if c.endswith("-row")))
E2E = {}
for v in VAI:
    for tag in CHINH + ["bnb-int8", "bnb-int4"]:
        E2E[(v, tag)] = doc_json(f"e2e_{v}_{tag}.json")
ok = True
for v in VAI:
    for c in CHINH:
        g = [r for r in W[v] if r["config"] == c]
        n = sum(r["n_params"] for r in g)
        bit = sum(round(r["bits_per_weight"] * r["n_params"]) for r in g)
        e = E2E[(v, c)]
        ok = ok and e["n_weights"] == n and e["n_layers"] == len(g) and gan(e["bits_per_weight"], bit / n, rel=1e-15) and e["bits_per_weight"] == mong[c] and e["config"] == c
kiem(ok, "12 tệp e2e của bản tự cài: n_layers, n_weights và bits_per_weight của CẢ mô hình (mọi tháp) trùng số cộng từ tệp theo lớp: 8,25 / 8,5 / 4,25 / 4,5")
# mức lưu trữ nếu đóng gói thật (SUY RA, không phải số đo): phần lớp tuyến tính ở b bit, phần còn lại ở FP16
RA["luu_tru_neu_dong_goi"] = {f"{v}|{c}": (RA["census"][v]["ti_le_linear"] * mong[c] + (1 - RA["census"][v]["ti_le_linear"]) * 16) / 16 for v in VAI for c in CHINH}
print("         (suy ra, không đo) dung lượng cả mô hình so với FP16 nếu đóng gói thật, phần ngoài lớp tuyến tính giữ FP16: "
      + "; ".join(f"{c} " + " / ".join(f"{RA['luu_tru_neu_dong_goi'][f'{v}|{c}']:.4f}" for v in VAI) for c in CHINH))

# ======================================================================================================
print("\n== G. Mục 9.3: sai số theo độ sâu và theo loại lớp (tháp ngôn ngữ)")
RA["theo_khoi"], RA["theo_loai"], RA["top10"] = {}, {}, {}
for v in VAI:
    for c in CHINH:
        kh = {}
        for r in W[v]:
            if r["config"] == c and r["thap"] == "language" and r["block"] is not None:
                kh.setdefault(r["block"], []).append(r["rel_fro"])
        t = {b: tb(x) for b, x in sorted(kh.items())}
        bmin, bmax = min(t, key=t.get), max(t, key=t.get)
        RA["theo_khoi"][f"{v}|{c}"] = {"so_khoi": len(t), "tb_khoi_min": t[bmin], "khoi_min": bmin, "tb_khoi_max": t[bmax], "khoi_max": bmax,
                                       "khoi_dau": t[min(t)], "khoi_cuoi": t[max(t)], "max_tren_min": t[bmax] / t[bmin], "so_lop_moi_khoi": sorted({len(x) for x in kh.values()}),
                                       "tb_tung_khoi": [t[b] for b in sorted(t)]}
    k = RA["theo_khoi"][f"{v}|int4-sym-g64"]
    khong_khoi = [r["layer"] for r in W[v] if r["config"] == CHINH[0] and r["thap"] == "language" and r["block"] is None]
    kiem(sorted(kh) == list(range(len(kh))) and all(RA["theo_khoi"][f"{v}|{c}"]["max_tren_min"] < 1.25 for c in CHINH),
         f"{v}: {k['so_khoi']} khối (0…{k['so_khoi'] - 1}), {k['so_lop_moi_khoi']} lớp mỗi khối; int4-sym-g64, trung bình rel_fro trong khối từ {100 * k['tb_khoi_min']:.2f}% (khối {k['khoi_min']}) đến "
         f"{100 * k['tb_khoi_max']:.2f}% (khối {k['khoi_max']}), tỉ số lớn/nhỏ {k['max_tren_min']:.3f}; ở cả bốn cấu hình chính tỉ số ấy là "
         + " / ".join(f"{RA['theo_khoi'][f'{v}|{c}']['max_tren_min']:.3f}" for c in CHINH) + ": gần như phẳng theo độ sâu"
         + (f"; lớp ngôn ngữ không thuộc khối nào: {khong_khoi}" if khong_khoi else ""))
    RA["theo_khoi"][f"{v}|lop_khong_khoi"] = khong_khoi
# bảng theo loại lớp và 10 lớp sai số lớn nhất, so với chữ in ở v2
t93 = NB2.chu(O["9.3"])
in_loai, in_top, che_do, vai_ = {}, {}, None, None
for dong in t93.splitlines():
    m1 = re.match(r"=== (\w+): int4-sym-g64 theo loại lớp \(mô hình ngôn ngữ\) ===", dong)
    m2 = re.match(r"10 lớp sai số lớn nhất, mọi tháp \((\w+)\):", dong)
    if m1:
        che_do, vai_ = "loai", m1.group(1)
        continue
    if m2:
        che_do, vai_ = "top", m2.group(1)
        continue
    p = dong.split()
    if che_do == "loai" and len(p) == 5 and p[1].isdigit():
        in_loai.setdefault(vai_, []).append(p)
    m3 = re.match(r"\s*(\w+)\s+(\S+)\s+\[(\d+), (\d+)\]\s+([\d.]+)\s+([\d.]+)\s*$", dong)
    if che_do == "top" and m3:
        in_top.setdefault(vai_, []).append(m3.groups())
for v in VAI:
    d = [r for r in W[v] if r["config"] == "int4-sym-g64"]
    loai = {}
    for r in d:
        if r["thap"] == "language":
            loai.setdefault(r["kind"], []).append(r)
    bang = sorted(({"kind": k, "so_lop": len(g), "rel_fro_tb": tb(r["rel_fro"] for r in g), "rel_fro_max": max(r["rel_fro"] for r in g),
                    "absmax_over_std_tb": tb(r["absmax_over_std"] for r in g), "hinh_dang": sorted({tuple(r["shape"]) for r in g})} for k, g in loai.items()),
                  key=lambda x: -x["rel_fro_tb"])
    top = sorted(d, key=lambda r: -r["rel_fro"])[:10]            # sắp xếp ổn định: lớp đứng trước trong tệp thắng khi bằng nhau
    ok_loai = len(in_loai.get(v, [])) == len(bang) and all(p[0] == b["kind"] and int(p[1]) == b["so_lop"] and khop_in(p[2], b["rel_fro_tb"]) and khop_in(p[3], b["rel_fro_max"])
                                                           and khop_in(p[4], b["absmax_over_std_tb"]) for p, b in zip(in_loai.get(v, []), bang))
    ok_top = len(in_top.get(v, [])) == 10 and all(p[0] == r["thap"] and p[1] == r["layer"] and [int(p[2]), int(p[3])] == r["shape"] and khop_in(p[4], r["rel_fro"])
                                                  and khop_in(p[5], r["absmax_over_std"]) for p, r in zip(in_top.get(v, []), top))
    kiem(ok_loai and ok_top, f"{v}: bảng theo loại lớp ({len(bang)} loại) và 10 lớp sai số lớn nhất ở int4-sym-g64 trùng chữ in ở notebook v2; loại sai số trung bình lớn nhất: "
                             f"{bang[0]['kind']} {100 * bang[0]['rel_fro_tb']:.2f}% (lớn nhất {100 * bang[0]['rel_fro_max']:.2f}%), nhỏ nhất: {bang[-1]['kind']} {100 * bang[-1]['rel_fro_tb']:.2f}%; "
                             f"lớp tệ nhất mọi tháp: {top[0]['layer']} ({top[0]['thap']}) {100 * top[0]['rel_fro']:.2f}%")
    RA["theo_loai"][v] = bang
    RA["top10"][v] = [{"thap": r["thap"], "layer": r["layer"], "shape": r["shape"], "rel_fro": r["rel_fro"], "absmax_over_std": r["absmax_over_std"]} for r in top]
    RA["top10"][v + "|so_lop_ngon_ngu_trong_top10"] = sum(r["thap"] == "language" for r in top)

# ======================================================================================================
print("\n== H. Mục 9.4: đánh đổi giữa cỡ nhóm và sai số (4 bit đối xứng, tháp ngôn ngữ)")
RA["co_nhom"] = {}
for c in QUET:
    RA["co_nhom"][c] = {v: {"bit": RA["trong_so"][f"{v}|{c}"]["bit_moi_trong_so"], "rel_fro_trung_vi": RA["trong_so"][f"{v}|{c}"]["rel_fro_trung_vi"]} for v in VAI}
    print(f"         {c:14s}: bit/trọng số " + " / ".join(f"{RA['co_nhom'][c][v]['bit']:.4f}" for v in VAI) + "; rel_fro trung vị (%) "
          + pt([RA["co_nhom"][c][v]["rel_fro_trung_vi"] for v in VAI], 3))
kiem(all(RA["co_nhom"][a][v]["rel_fro_trung_vi"] < RA["co_nhom"][b][v]["rel_fro_trung_vi"] and RA["co_nhom"][a][v]["bit"] > RA["co_nhom"][b][v]["bit"]
         for v in VAI for a, b in zip(QUET, QUET[1:])),
     "ở cả ba mô hình: nhóm càng nhỏ thì sai số càng nhỏ và số bit mỗi trọng số càng lớn (g16 < g32 < g64 < g128 < g256 < theo hàng về sai số)")
kiem(all(RA["trong_so"][f"{v}|int4-asym-g64"]["rel_fro_trung_vi"] < RA["trong_so"][f"{v}|int4-sym-g32"]["rel_fro_trung_vi"] for v in VAI),
     "cùng 4,5 bit mỗi trọng số: bất đối xứng nhóm 64 (" + pt([RA["trong_so"][f"{v}|int4-asym-g64"]["rel_fro_trung_vi"] for v in VAI], 2)
     + " %) sai số nhỏ hơn đối xứng nhóm 32 (" + pt([RA["trong_so"][f"{v}|int4-sym-g32"]["rel_fro_trung_vi"] for v in VAI], 2) + " %)")
RA["co_nhom"]["g16_so_voi_g64"] = {v: RA["co_nhom"]["int4-sym-g16"][v]["rel_fro_trung_vi"] / RA["co_nhom"]["int4-sym-g64"][v]["rel_fro_trung_vi"] for v in VAI}
RA["co_nhom"]["row_so_voi_g64"] = {v: RA["co_nhom"]["int4-sym-row"][v]["rel_fro_trung_vi"] / RA["co_nhom"]["int4-sym-g64"][v]["rel_fro_trung_vi"] for v in VAI}
print("         so với nhóm 64: nhóm 16 có sai số bằng " + " / ".join(f"{RA['co_nhom']['g16_so_voi_g64'][v]:.3f}" for v in VAI) + " lần (đổi lại thêm 0,75 bit mỗi trọng số); "
      "nhóm theo hàng bằng " + " / ".join(f"{RA['co_nhom']['row_so_voi_g64'][v]:.3f}" for v in VAI) + " lần (bớt khoảng 0,24 bit)")

# ======================================================================================================
print("\n== I. Mục 9.5: đối chiếu bitsandbytes trên cùng từng ma trận trọng số")
print("         «trùng» (frac_codes_equal) = tỉ lệ PHẦN TỬ của một ma trận có mã nguyên 8 bit của bản tự cài (đối xứng, MỖI HÀNG một nhóm, tức int8-sym-row, tính ở float32)")
print("         bằng mã mà bitsandbytes.functional.int8_vectorwise_quant trả về; đo trên MỌI lớp tuyến tính được lượng tử hóa (mọi tháp), bảng tổng hợp lấy nhỏ nhất qua các lớp")
BNB = {}
B_BNB = {r["mo_hinh"]: r for r in doc_csv("bang_doi_chieu_bnb.csv")}
H_BNB2 = {h[0]: h[1:] for h in NB2.bang(O["9.5"])[0][1:]}
H_BNB1 = {h[0]: h[1:] for h in NB1.bang(O["9.5"])[0][1:]}
RA["bnb"] = {}
for j, v in enumerate(VAI):
    rows = doc_csv(f"bnb_compare_{v}.csv")
    for r in rows:
        for c in r:
            if c != "layer":
                r[c] = float(r[c])
        r["thap"] = thap(r["layer"])
    BNB[v] = rows
    t = {"so_lop": len(rows), "int8_frac_codes_equal_min": min(r["frac_codes_equal"] for r in rows), "int8_max_code_diff": max(r["max_code_diff"] for r in rows),
         "int8_mse_tu_cai/bnb_tv": trung_vi(r["mse_ours"] / r["mse_bnb"] for r in rows), "nf4_frac_close_min": min(r["nf4_frac_close"] for r in rows),
         "nf4_mse_tai_hien/bnb_tv": trung_vi(r["mse_ours_nf4_codebook"] / r["mse_bnb_nf4"] for r in rows),
         "mse_sym/nf4_tv": trung_vi(r["mse_ours_sym"] / r["mse_bnb_nf4"] for r in rows), "mse_asym/nf4_tv": trung_vi(r["mse_ours_asym"] / r["mse_bnb_nf4"] for r in rows)}
    b = B_BNB[v]
    lop_w = [r["layer"] for r in W[v] if r["config"] == CHINH[0]]
    n_w = {r["layer"]: r["n_params"] for r in W[v] if r["config"] == CHINH[0]}
    sym64 = {r["layer"]: r["mse"] for r in W[v] if r["config"] == "int4-sym-g64"}
    asym64 = {r["layer"]: r["mse"] for r in W[v] if r["config"] == "int4-asym-g64"}
    row8 = {r["layer"]: r["mse"] for r in W[v] if r["config"] == "int8-sym-row"}
    ok = ([r["layer"] for r in rows] == lop_w and all(r["n_params"] == n_w[r["layer"]] for r in rows) and all(gan(float(b[k]), float(t[k])) for k in t)
          and all(khop_in(H_BNB2[k][j], t[k]) and khop_in(H_BNB1[k][j], t[k]) for k in t) and H_BNB2["mo_hinh"][j] == v)
    kiem(ok, f"{v}: {len(rows)} lớp (cùng danh sách, thứ tự và số tham số với weight_error); 8 số của bang_doi_chieu_bnb.csv tính lại trùng tệp và trùng bảng in ở hai notebook")
    kiem(all(sym64[r["layer"]] == r["mse_ours_sym"] and asym64[r["layer"]] == r["mse_ours_asym"] and row8[r["layer"]] == r["mse_ours"] for r in rows),
         f"{v}: MSE của bản tự cài trong bnb_compare (4 bit nhóm 64 đối xứng và bất đối xứng, 8 bit đối xứng theo hàng) trùng TỪNG CHỮ SỐ với weight_error ở mọi lớp "
         "(hai lần tính riêng trên cùng trọng số)")
    theo_thap = {}
    for th_ in ("language", "vision", "audio"):
        x = [r["frac_codes_equal"] for r in rows if r["thap"] == th_]
        if x:
            theo_thap[th_] = {"so_lop": len(x), "min": min(x), "trung_vi": trung_vi(x), "max": max(x), "duoi_0.9996": sum(a < 0.9996 for a in x), "bang_1": sum(a == 1 for a in x),
                              "lop_min": min((r for r in rows if r["thap"] == th_), key=lambda r: r["frac_codes_equal"])["layer"]}
    te = min(rows, key=lambda r: r["frac_codes_equal"])
    RA["bnb"][v] = dict(t, theo_thap=theo_thap, lop_trung_it_nhat=te["layer"], thap_lop_trung_it_nhat=te["thap"],
                        phan_bo_max_code_diff={str(int(k)): sum(r["max_code_diff"] == k for r in rows) for k in sorted({r["max_code_diff"] for r in rows})},
                        max_absmax_rel_diff=max(r["max_absmax_rel_diff"] for r in rows),
                        mse_tu_cai_tren_bnb_min=min(r["mse_ours"] / r["mse_bnb"] for r in rows), mse_tu_cai_tren_bnb_max=max(r["mse_ours"] / r["mse_bnb"] for r in rows),
                        nf4_max_abs_diff_over_absmax_max=max(r["nf4_max_abs_diff_over_absmax"] for r in rows),
                        nf4_mse_tai_hien_tren_bnb_min=min(r["mse_ours_nf4_codebook"] / r["mse_bnb_nf4"] for r in rows),
                        nf4_mse_tai_hien_tren_bnb_max=max(r["mse_ours_nf4_codebook"] / r["mse_bnb_nf4"] for r in rows),
                        so_lop_nf4_frac_close_bang_1=sum(r["nf4_frac_close"] == 1.0 for r in rows),
                        so_lop_asym_tot_hon_nf4=sum(r["mse_ours_asym"] < r["mse_bnb_nf4"] for r in rows), so_lop_sym_tot_hon_nf4=sum(r["mse_ours_sym"] < r["mse_bnb_nf4"] for r in rows),
                        ngon_ngu_so_lop_asym_tot_hon_nf4=sum(r["mse_ours_asym"] < r["mse_bnb_nf4"] for r in rows if r["thap"] == "language"),
                        ngon_ngu_so_lop_sym_tot_hon_nf4=sum(r["mse_ours_sym"] < r["mse_bnb_nf4"] for r in rows if r["thap"] == "language"),
                        ngon_ngu_mse_sym_tren_nf4_tv=trung_vi(r["mse_ours_sym"] / r["mse_bnb_nf4"] for r in rows if r["thap"] == "language"),
                        ngon_ngu_mse_asym_tren_nf4_tv=trung_vi(r["mse_ours_asym"] / r["mse_bnb_nf4"] for r in rows if r["thap"] == "language"),
                        ngon_ngu_nf4_mse_tai_hien_tren_bnb_tv=trung_vi(r["mse_ours_nf4_codebook"] / r["mse_bnb_nf4"] for r in rows if r["thap"] == "language"))
    print(f"         {v}: tỉ lệ mã INT8 trùng, theo tháp: " + "; ".join(
        f"{th_} {x['so_lop']} lớp, nhỏ nhất {100 * x['min']:.4f}%, trung vị {100 * x['trung_vi']:.4f}%, {x['duoi_0.9996']} lớp dưới 99,96%, {x['bang_1']} lớp trùng 100%" for th_, x in theo_thap.items()))
kiem(all(RA["bnb"][v]["phan_bo_max_code_diff"].keys() <= {"0", "1"} and RA["bnb"][v]["int8_max_code_diff"] == 1 and RA["bnb"][v]["max_absmax_rel_diff"] < 2e-7 for v in VAI)
     and all(abs(RA["bnb"][v][k] - 1) < 1e-5 for v in VAI for k in ("mse_tu_cai_tren_bnb_min", "mse_tu_cai_tren_bnb_max")),
     "INT8: ở mọi lớp của ba mô hình, chỗ mã lệch nhau lệch ĐÚNG 1 mức (số lớp có lệch lớn nhất 0 / 1 mức: "
     + "; ".join(f"{v} {RA['bnb'][v]['phan_bo_max_code_diff'].get('0', 0)}/{RA['bnb'][v]['phan_bo_max_code_diff'].get('1', 0)}" for v in VAI)
     + f"); absmax từng hàng trùng tới {max(RA['bnb'][v]['max_absmax_rel_diff'] for v in VAI):.2e} (tương đối); MSE của bản tự cài / của bitsandbytes nằm trong "
     + f"[{min(RA['bnb'][v]['mse_tu_cai_tren_bnb_min'] for v in VAI):.7f}; {max(RA['bnb'][v]['mse_tu_cai_tren_bnb_max'] for v in VAI):.7f}]")
kiem(all(RA["bnb"][v]["theo_thap"][th_]["min"] >= 0.9996 for v in ("nhap", "dich") for th_ in RA["bnb"][v]["theo_thap"])
     and all(RA["bnb"][v]["thap_lop_trung_it_nhat"] == "vision" for v in ("nhap", "dich")) and RA["bnb"]["thu_ba"]["theo_thap"]["language"]["min"] >= 0.9996,
     "INT8: tỉ lệ mã trùng ≥ 99,96% ở MỌI lớp của hai mô hình Qwen (nhỏ nhất "
     + " và ".join(f"{100 * RA['bnb'][v]['int8_frac_codes_equal_min']:.4f}%" for v in ("nhap", "dich")) + f", đều ở tháp thị giác) và ở tháp ngôn ngữ của Gemma (nhỏ nhất "
     f"{100 * RA['bnb']['thu_ba']['theo_thap']['language']['min']:.4f}%); riêng tháp ngôn ngữ của ba mô hình: nhỏ nhất " + pt([RA["bnb"][v]["theo_thap"]["language"]["min"] for v in VAI]) + " (%)")
g_th, g_am = RA["bnb"]["thu_ba"]["theo_thap"]["vision"], RA["bnb"]["thu_ba"]["theo_thap"]["audio"]
kiem(RA["bnb"]["thu_ba"]["thap_lop_trung_it_nhat"] == "audio" and round(100 * g_am["min"]) == 86,
     f"INT8, Gemma: lớp trùng ít nhất là {RA['bnb']['thu_ba']['lop_trung_it_nhat']} (tháp âm thanh), {100 * g_am['min']:.2f}% (bàn giao cũ ghi 86%)")
lech("bàn giao cũ, «A3, đối chiếu bitsandbytes»", "mã INT8 trùng ≥ 99,96% (trừ tháp âm thanh của Gemma, 86%)",
     f"tháp THỊ GIÁC của Gemma cũng có {g_th['duoi_0.9996']}/{g_th['so_lop']} lớp dưới 99,96% (nhỏ nhất {100 * g_th['min']:.4f}%, trung vị {100 * g_th['trung_vi']:.4f}%); "
     f"tháp âm thanh: {g_am['duoi_0.9996']}/{g_am['so_lop']} lớp dưới 99,96%, nhỏ nhất {100 * g_am['min']:.2f}%, trung vị {100 * g_am['trung_vi']:.2f}%, lớn nhất {100 * g_am['max']:.2f}%",
     "vua", "ngưỡng 99,96% chỉ đúng cho hai mô hình Qwen và tháp ngôn ngữ của Gemma; ngoại lệ là cả tháp thị giác lẫn tháp âm thanh của Gemma")
# tháp âm thanh: các lớp có trọng số trên lưới 16 mức theo hàng đều trùng mã thấp
am_b = {r["layer"]: r["frac_codes_equal"] for r in BNB["thu_ba"] if r["thap"] == "audio"}
x_luoi, x_khac = [am_b[n] for n in tren_luoi], sorted(a for n, a in am_b.items() if n not in tren_luoi)
nhom_khac = [sum(a < 0.96 for a in x_khac), sum(0.96 <= a < 0.99 for a in x_khac), sum(a >= 0.99 for a in x_khac)]
kiem(max(x_luoi) < 0.96 and min(x_luoi) == g_am["min"] and nhom_khac == [5, 12, 15] and min(a for a in x_khac if a >= 0.99) > 0.999,
     f"tháp âm thanh của Gemma: cả {len(x_luoi)} lớp có trọng số trên lưới 16 mức theo hàng trùng mã từ {100 * min(x_luoi):.2f}% đến {100 * max(x_luoi):.2f}% (đều dưới 96%, gồm cả lớp thấp nhất); "
     f"{len(x_khac)} lớp còn lại: {nhom_khac[0]} lớp {100 * x_khac[0]:.2f}–{100 * x_khac[nhom_khac[0] - 1]:.2f}%, {nhom_khac[1]} lớp "
     f"{100 * x_khac[nhom_khac[0]]:.2f}–{100 * x_khac[nhom_khac[0] + nhom_khac[1] - 1]:.2f}%, {nhom_khac[2]} lớp từ {100 * x_khac[-nhom_khac[2]]:.3f}% trở lên "
     "(đây là mô tả số đo; NGUYÊN NHÂN mã lệch chưa được kiểm chứng)")
RA["am_thanh_gemma"].update(trung_ma_tren_luoi_min=min(x_luoi), trung_ma_tren_luoi_max=max(x_luoi), trung_ma_con_lai=x_khac, trung_ma_con_lai_theo_nhom=nhom_khac)
kiem(all(RA["bnb"][v]["nf4_frac_close_min"] == 1.0 and RA["bnb"][v]["so_lop_nf4_frac_close_bang_1"] == RA["bnb"][v]["so_lop"]
         and RA["bnb"][v]["nf4_max_abs_diff_over_absmax_max"] < 1e-3 for v in VAI),
     "NF4: ở cả " + " + ".join(str(RA["bnb"][v]["so_lop"]) for v in VAI) + " lớp, bản tái hiện bằng bảng mức của thư viện (codebook_quantize, khối 64) có 100% trọng số lệch không quá "
     "10⁻³·max|W| so với bitsandbytes; lệch lớn nhất " + " / ".join(f"{RA['bnb'][v]['nf4_max_abs_diff_over_absmax_max']:.2e}" for v in VAI)
     + "·max|W|; MSE tái hiện / MSE thư viện trong [" + f"{min(RA['bnb'][v]['nf4_mse_tai_hien_tren_bnb_min'] for v in VAI):.5f}; {max(RA['bnb'][v]['nf4_mse_tai_hien_tren_bnb_max'] for v in VAI):.5f}]")
print("         MSE lượng tử hóa đều (tự cài, nhóm 64) / MSE của NF4, trung vị qua mọi lớp: đối xứng " + " / ".join(f"{RA['bnb'][v]['mse_sym/nf4_tv']:.4f}" for v in VAI)
      + "; bất đối xứng " + " / ".join(f"{RA['bnb'][v]['mse_asym/nf4_tv']:.4f}" for v in VAI)
      + "; riêng tháp ngôn ngữ: " + " / ".join(f"{RA['bnb'][v]['ngon_ngu_mse_sym_tren_nf4_tv']:.4f}" for v in VAI) + " và " + " / ".join(f"{RA['bnb'][v]['ngon_ngu_mse_asym_tren_nf4_tv']:.4f}" for v in VAI))
kiem(all(RA["bnb"][v]["ngon_ngu_so_lop_sym_tot_hon_nf4"] == 0 for v in VAI),
     "ở MỌI lớp của tháp ngôn ngữ, NF4 (16 mức không đều) có MSE nhỏ hơn lượng tử hóa đều đối xứng 4 bit cùng khối 64; số lớp ngôn ngữ mà kiểu bất đối xứng (4,5 bit) có MSE nhỏ hơn NF4: "
     + " / ".join(f"{RA['bnb'][v]['ngon_ngu_so_lop_asym_tot_hon_nf4']}/{RA['bnb'][v]['theo_thap']['language']['so_lop']}" for v in VAI))

# ======================================================================================================
print("\n== J. Mục 7 và 9.6: sai số ĐẦU RA từng lớp, cận B4 — LƯỢT THỬ ĐƯỜNG ỐNG trên 4 câu mẫu, KHÔNG phải kết quả cho báo cáo")
B_DR = {(r["mo_hinh"], r["cau_hinh"]): r for r in doc_csv("bang_sai_so_dau_ra.csv")}
H_DR2 = {(h[1], h[2]): dict(zip(NB2.bang(O["9.6"])[0][0][1:], h[1:])) for h in NB2.bang(O["9.6"])[0][1:]}
H_DR1 = {(h[1], h[2]): dict(zip(NB1.bang(O["9.6"])[0][0][1:], h[1:])) for h in NB1.bang(O["9.6"])[0][1:]}
in_thap = {m.group(1): json.loads(m.group(2).replace("'", '"')) for m in re.finditer(r"(\w+) - số lớp được gọi theo tháp: (\{.*?\})", NB2.chu(O["9.6"]))}
RA["dau_ra_cau_mau"] = {}
for v in VAI:
    rows = doc_csv(f"output_error_{v}.csv")
    for r in rows:
        for c in ("out_rel_err", "out_mse", "x_abs_max", "x_peak_over_rms", "bound_ratio_max", "bound_tightness"):
            r[c] = float(r[c])
    lop = sorted({r["layer"] for r in rows})
    lop_nn = sorted(r["layer"] for r in W[v] if r["config"] == CHINH[0] and r["thap"] == "language")
    ok = lop == lop_nn and len(rows) == 4 * len(lop) and in_thap.get(v) == {"language": len(lop)}
    for c in CHINH:
        g = [r for r in rows if r["config"] == c]
        t = {"so_lop": len(g), "out_rel_err_trung_vi": trung_vi(r["out_rel_err"] for r in g), "out_rel_err_max": max(r["out_rel_err"] for r in g),
             "bound_ratio_max": max(r["bound_ratio_max"] for r in g), "bound_tightness_trung_vi": trung_vi(r["bound_tightness"] for r in g)}
        ok = ok and all(gan(float(B_DR[(v, c)][k]), float(t[k])) for k in t) and all(khop_in(H[(v, c)][k], float(t[k]) if k != "so_lop" else t[k]) for k in t for H in (H_DR2, H_DR1))
        RA["dau_ra_cau_mau"][f"{v}|{c}"] = t
    kiem(ok and max(r["bound_ratio_max"] for r in rows) <= 1.0,
         f"{v}: output_error chỉ có {len(lop)} lớp của tháp ngôn ngữ (tháp khác không được gọi với prompt chữ); 4 dòng của bang_sai_so_dau_ra.csv tính lại trùng tệp và bảng in; "
         f"|e_i| / cận B4 lớn nhất {max(r['bound_ratio_max'] for r in rows):.4f} ≤ 1")
print("         (số của lượt thử, chỉ để biết đường ống chạy được) sai số đầu ra tương đối trung vị, int4-sym-g64: "
      + pt([RA["dau_ra_cau_mau"][f"{v}|int4-sym-g64"]["out_rel_err_trung_vi"] for v in VAI], 2)
      + " %; sai số thật / cận B4 (trung vị): " + " / ".join(f"{RA['dau_ra_cau_mau'][f'{v}|int4-sym-g64']['bound_tightness_trung_vi']:.4f}" for v in VAI))

# ======================================================================================================
print("\n== K. Mục 8 và 9.7: mức cả mô hình — LƯỢT THỬ ĐƯỜNG ỐNG trên 10 câu mẫu, KHÔNG phải kết quả cho báo cáo")
B_CA = {(r["role"], r["tag"]): r for r in doc_csv("bang_ca_mo_hinh.csv")}
H_CA2 = {(h[1], h[2]): dict(zip(NB2.bang(O["9.7"])[0][0][1:], h[1:])) for h in NB2.bang(O["9.7"])[0][1:]}
H_CA1 = {(h[1], h[2]): dict(zip(NB1.bang(O["9.7"])[0][0][1:], h[1:])) for h in NB1.bang(O["9.7"])[0][1:]}
in_kl = {(v, tag): (float(a), float(b), float(c)) for v, tag, a, b, c in
         re.findall(r"\[(\w+) \| ([\w\-]+)\] KL = ([\d.e+-]+), cùng token đầu: ([\d.]+), cùng chữ cái: ([\d.]+)", NB1.chu(O["ca_mo_hinh"]))}
dap_an = None
if repo:
    dap_an = "".join(json.loads(l)["answer"] for l in open(os.path.join(repo, "data", "samples", "mcq_10.jsonl"), encoding="utf-8") if l.strip())
cot = ["bits_per_weight", "kl_mean", "kl_max", "top1_agree", "letter_agree", "acc", "acc_fp16", "param_gb", "peak_gpu_gb"]
ok_bang = ok_tinh = ok_kl = True
RA["ca_mo_hinh_cau_mau"] = {}
for (v, tag), e in E2E.items():
    b = B_CA[(v, tag)]
    ok_bang = ok_bang and b["kind"] == e["kind"] and all(gan(so(b[k]), e.get(k)) for k in cot) \
        and all(khop_in(H[(v, tag)][k], e.get(k)) for k in cot for H in (H_CA2, H_CA1)) and H_CA2[(v, tag)]["kind"] == e["kind"]
    trung = sum(a == c for a, c in zip(e["pred"], e["pred_fp16"])) / 10
    ok_tinh = ok_tinh and e["n_prompts"] == 10 and len(e["pred"]) == len(e["pred_fp16"]) == 10 and gan(e["letter_agree"], trung) and e["model"] == TEN_MH[v] \
        and e["pred_fp16"] == E2E[(v, CHINH[0])]["pred_fp16"] and e["acc_fp16"] == E2E[(v, CHINH[0])]["acc_fp16"]
    if dap_an:
        ok_tinh = ok_tinh and gan(e["acc"], sum(a == c for a, c in zip(e["pred"], dap_an)) / 10) and gan(e["acc_fp16"], sum(a == c for a, c in zip(e["pred_fp16"], dap_an)) / 10)
    if e["kind"] == "bitsandbytes":
        ok_tinh = ok_tinh and gan(e["param_gb"], sum(e["bytes_by_module_class"].values()) / 2 ** 30)
    k_ = in_kl.get((v, tag))
    ok_kl = ok_kl and k_ is not None and f"{e['kl_mean']:.2e}" == f"{k_[0]:.2e}" and f"{e['top1_agree']:.2f}" == f"{k_[1]:.2f}" and f"{e['letter_agree']:.2f}" == f"{k_[2]:.2f}"
    RA["ca_mo_hinh_cau_mau"][f"{v}|{tag}"] = {k: e.get(k) for k in ["kind", "bits_per_weight", "kl_mean", "kl_max", "top1_agree", "letter_agree", "acc", "acc_fp16",
                                                                   "param_gb", "peak_gpu_gb", "pred", "pred_fp16", "n_prompts"]}
kiem(len(B_CA) == 18 and ok_bang, "18 dòng của bang_ca_mo_hinh.csv trùng 18 tệp e2e_*.json và trùng bảng in ở hai notebook")
kiem(ok_tinh, "18 tệp e2e: n_prompts = 10; letter_agree tính lại từ hai chuỗi dự đoán pred, pred_fp16 trùng tệp; chuỗi pred_fp16 của một mô hình giống nhau ở cả sáu tệp"
              + ("; acc và acc_fp16 tính lại từ đáp án của data/samples/mcq_10.jsonl trùng tệp" if dap_an else "")
              + "; param_gb của bản bitsandbytes = tổng bytes_by_module_class / 2³⁰")
kiem(len(in_kl) == 18 and ok_kl, "18 dòng «KL = …, cùng token đầu: …, cùng chữ cái: …» in ở bản đầu trùng 18 tệp e2e")
t97 = NB2.chu(O["9.7"])
ok = True
for v in VAI:
    for mode in ("int4", "int8"):
        e = E2E[(v, f"bnb-{mode}")]
        tong = sum(e["bytes_by_module_class"].values())
        top = {k: f"{x / 2**30:.2f} GB ({x / tong:.0%})" for k, x in list(e["bytes_by_module_class"].items())[:5]}
        ok = ok and f"{v} bnb-{mode} {top}" in t97
kiem(ok, "6 dòng «byte tham số theo loại mô-đun» của bản bitsandbytes in ở v2 trùng số trong e2e_*_bnb-*.json")
# phần KHÔNG phụ thuộc prompt: byte tham số của bản bitsandbytes so với census
RA["bnb_bo_nho"] = {}
ok = True
for v in VAI:
    c = RA["census"][v]
    for mode, lop_, byte_ in (("int8", "Linear8bitLt", 1.0), ("int4", "Linear4bit", 0.5)):
        e = E2E[(v, f"bnb-{mode}")]
        bm = e["bytes_by_module_class"]
        emb = sum(x for k, x in bm.items() if "Embedding" in k)
        du_doan = (c["linear_luong_tu_hoa"] * byte_ + 2 * (c["tong"] - c["linear_luong_tu_hoa"])) / 2 ** 30
        ok = ok and emb == 2 * c["embedding"] and abs(bm[lop_] / c["linear_luong_tu_hoa"] - byte_) < 1e-3 and abs(e["param_gb"] / du_doan - 1) < 1e-3
        RA["bnb_bo_nho"][f"{v}|{mode}"] = {"param_gib": e["param_gb"], "ti_so_voi_fp16": e["param_gb"] / c["fp16_gib"], "byte_lop_luong_tu": bm[lop_],
                                           "byte_moi_trong_so_lop_luong_tu": bm[lop_] / c["linear_luong_tu_hoa"], "byte_embedding": emb,
                                           "ti_le_embedding_trong_byte": emb / sum(bm.values()), "peak_gpu_gib_10_cau_mau": e["peak_gpu_gb"], "param_gib_du_doan_tu_census": du_doan}
kiem(ok, "bản bitsandbytes: byte của bảng embedding = 2 × số tham số embedding của census (embedding giữ ở FP16); byte của lớp lượng tử / số trọng số lớp tuyến tính = 1,000 (INT8) và 0,500 (INT4) "
         "trong 0,1% (byte tham số KHÔNG gồm thống kê absmax của khối); param_gb khớp (trọng số lớp tuyến tính × 1 hoặc 0,5 byte + phần còn lại × 2 byte) trong 0,1%; so với FP16 "
         "(2 byte × tổng tham số), INT8 / INT4: " + "; ".join(f"{v} {RA['bnb_bo_nho'][f'{v}|int8']['ti_so_voi_fp16']:.4f} / {RA['bnb_bo_nho'][f'{v}|int4']['ti_so_voi_fp16']:.4f}" for v in VAI))
print("         FP16 (2 byte × tổng tham số): " + " / ".join(f"{RA['census'][v]['fp16_gib']:.4f} GiB" for v in VAI)
      + "; tỉ lệ byte embedding trong bản INT4: " + pt([RA["bnb_bo_nho"][f"{v}|int4"]["ti_le_embedding_trong_byte"] for v in VAI], 1) + " %")
kiem(all(E2E[(v, c)]["kind"] == "tu_cai_mo_phong" and E2E[(v, c)]["peak_gpu_gb"] > RA["census"][v]["fp16_gib"] for v in VAI for c in CHINH)
     and all(E2E[(v, f"bnb-{m_}")]["peak_gpu_gb"] < RA["census"][v]["fp16_gib"] for v in VAI for m_ in ("int8", "int4")),
     "bản tự cài là lượng tử hóa MÔ PHỎNG: đỉnh bộ nhớ GPU của cả 12 lượt tự cài (" + " / ".join(f"{E2E[(v, 'int4-sym-g64')]['peak_gpu_gb']:.2f}" for v in VAI)
     + " GiB ở int4-sym-g64) lớn hơn dung lượng FP16 của tham số (" + " / ".join(f"{RA['census'][v]['fp16_gib']:.2f}" for v in VAI) + " GiB), còn 6 lượt bitsandbytes thì nhỏ hơn")
print("         (số của lượt thử 10 câu mẫu) KL trung bình so với FP16, int8-sym / int8-asym / int4-sym / int4-asym / bnb-int8 / bnb-int4:")
for v in VAI:
    print(f"           {v}: " + " / ".join(f"{E2E[(v, tag)]['kl_mean']:.2e}" for tag in CHINH + ["bnb-int8", "bnb-int4"])
          + "; cùng chữ cái: " + " / ".join(f"{E2E[(v, tag)]['letter_agree']:.1f}" for tag in CHINH + ["bnb-int8", "bnb-int4"]))
# bằng chứng cho việc còn treo: Mục 7–8 chỉ chạy một lần, trên câu mẫu
kiem(n2["o_ma_khong_chay"] == [3, 6, 7] and all(d[3] == d[4] and tg_drive(d[4]) <= kt1 + du for d in DRIVE if d[0].startswith(("output_error_", "e2e_", "ref_logp_")))
     and CFG["data"].startswith("data/samples/mcq_10.jsonl") and all(e["n_prompts"] == 10 for e in E2E.values()),
     "VIỆC CÒN TREO: Mục 7 và Mục 8 mới chạy ĐÚNG MỘT lần (bản đầu, 17/11/2026), trên câu mẫu (4 và 10 câu); bản v2 không chạy lại hai mục này; 24 tệp output_error_*, e2e_*, "
     "ref_logp_* trên Drive đều mang mốc của lượt đó; ô 9.6 và 9.7 ở cả hai bản chỉ tổng hợp lại chính các tệp ấy → CHƯA có số đo nào trên câu hỏi thật")
RA["con_treo"] = {"muc_7_8_so_lan_chay": 1, "luot": "bản đầu, 17/11/2026", "dau_vao": CFG["data"], "so_cau_muc_7": CFG["n_probe_prompts"], "so_cau_muc_8": CFG["n_prompts"],
                  "v2_chay_lai": False}

# ======================================================================================================
if repo:
    print("\n== L. Cài lại bằng NumPy theo quy ước của src/quant/ptq.py, so với src.quant.ptq trên tensor ngẫu nhiên (MÔ PHỎNG trên máy)")
    import numpy as np
    sys.path.insert(0, repo)
    import torch
    from src.quant import ptq as PTQ                           # phần DUY NHẤT dùng mã của dự án: để ĐỐI CHIẾU, không để tính số tham chiếu

    def lth_numpy(w, bits, scheme, group):
        """Lượng tử hóa theo nhóm, viết lại bằng vòng lặp từng nhóm. Quy ước đọc từ ptq.py: tính ở float32; đối xứng Δ = max|w| / Q,
        Q = 2^(b−1) − 1, mã q ∈ [−Q, Q]; bất đối xứng Δ = (max − min) / (2^b − 1), gốc w_min (số thực), mã q ∈ [0, 2^b − 1]; q = làm tròn
        về số nguyên gần nhất (0,5 về số chẵn); ŵ = gốc + Δ·q; nhóm hằng (Δ = 0) cho q = 0. Nhóm: g trọng số liên tiếp của tensor trải
        phẳng theo hàng (khối cuối có thể thiếu), "row" = mỗi hàng, "tensor" = cả tensor. Trả về (mã, ŵ, Δ của từng trọng số)."""
        w32 = np.asarray(w, dtype=np.float32)
        phang = w32.reshape(-1)
        n = phang.size
        g = n if group == "tensor" else (n // w32.shape[0] if group == "row" else min(int(group), n))
        ma, w_mu, buoc = np.empty(n, np.int64), np.empty(n, np.float32), np.empty(n, np.float32)
        for d in range(0, n, g):
            k = phang[d:d + g]
            if scheme == "sym":
                q_max = 2 ** (bits - 1) - 1
                q_min = -q_max
                delta = np.float32(np.abs(k).max()) / np.float32(q_max)
                goc = np.float32(0.0)
            else:
                q_min, q_max = 0, 2 ** bits - 1
                goc = np.float32(k.min())
                delta = (np.float32(k.max()) - goc) / np.float32(q_max)
            chia = delta if delta > 0 else np.float32(1.0)
            q = np.clip(np.rint((k - goc) / chia), q_min, q_max)
            ma[d:d + g] = q.astype(np.int64)
            w_mu[d:d + g] = goc + delta * q.astype(np.float32)
            buoc[d:d + g] = delta
        return ma, w_mu.reshape(w32.shape), buoc.reshape(w32.shape)

    def lth_numpy_nhanh(w, bits, scheme, g):
        """Cùng phép tính, viết theo ma trận (số nhóm, g) cho nhanh; chỉ dùng khi số phần tử chia hết cho g. Được so với lth_numpy ở dưới."""
        w32 = np.asarray(w, dtype=np.float32)
        x = w32.reshape(-1, g)
        if scheme == "sym":
            q_max = 2 ** (bits - 1) - 1
            q_min = -q_max
            delta = np.abs(x).max(axis=1, keepdims=True) / np.float32(q_max)
            goc = np.zeros_like(delta)
        else:
            q_min, q_max = 0, 2 ** bits - 1
            goc = x.min(axis=1, keepdims=True)
            delta = (x.max(axis=1, keepdims=True) - goc) / np.float32(q_max)
        chia = np.where(delta > 0, delta, np.float32(1.0))
        q = np.clip(np.rint((x - goc) / chia), q_min, q_max).astype(np.float32)
        return (goc + delta * q).reshape(w32.shape), np.broadcast_to(delta, x.shape).reshape(w32.shape)

    rng = np.random.default_rng(12)
    def tensor_thu():
        yield "Gauss 512×64", (rng.standard_normal((512, 64)) * 0.02).astype(np.float32)
        yield "Gauss 12×80 (khối cuối thiếu)", (rng.standard_normal((12, 80)) * 0.02).astype(np.float32)
        yield "Gauss 7×37 (số lẻ)", (rng.standard_normal((7, 37)) * 0.05).astype(np.float32)
        yield "đuôi nặng (Student 3 bậc tự do) 96×256", (rng.standard_t(3, (96, 256)) * 0.01).astype(np.float32)
        x = (rng.standard_normal((64, 128)) * 0.02).astype(np.float32)
        x[3, 5], x[40, 100] = 1.5, -2.0
        yield "Gauss có hai giá trị ngoại lai", x
        yield "lệch một phía (|Gauss| + 0,05)", (np.abs(rng.standard_normal((32, 64))) * 0.02 + 0.05).astype(np.float32)
        x = (rng.standard_normal((16, 64)) * 0.02).astype(np.float32)
        x[2, :] = 0.0
        x[5, :] = 0.0123
        yield "có một hàng toàn 0 và một hàng hằng", x
        yield "giá trị FP16 (như trọng số thật) 128×192", (rng.standard_normal((128, 192)) * 0.02).astype(np.float16).astype(np.float32)

    def thong_ke_numpy(x, w_mu, buoc):
        """Các thước đo của error_stats, tính lại: hiệu ở float32, cộng dồn ở float64."""
        d = x.astype(np.float32) - w_mu.astype(np.float32)
        err2, ref2 = float((d * d).sum(dtype=np.float64)), float((x * x).sum(dtype=np.float64))
        ra = {"mse": err2 / d.size, "max_abs": float(np.abs(d).max()), "rel_fro": math.sqrt(err2 / ref2) if ref2 > 0 else 0.0,
              "sqnr_db": 10 * math.log10(ref2 / err2) if err2 > 0 and ref2 > 0 else math.inf,
              "mse_theory": float((buoc * buoc).mean(dtype=np.float64)) / 12}
        co = buoc > 0
        ra["max_over_half_step"] = float((np.abs(d)[co] / (buoc[co] / 2)).max()) if co.any() else 0.0
        return ra

    so_ca, lech_ma, lech_w, lech_buoc, vuot_nua, bit_sai, lech_tk, lech_nhanh, so_nhanh = 0, 0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0
    so_can, vuot_can, lech_can, goi_sai = 0, 0.0, 0.0, 0
    for ten, x in tensor_thu():
        t = torch.from_numpy(x.copy())
        dau_vao = (np.random.default_rng(34).standard_normal((9, x.shape[1])) * (1 + 49 * (np.arange(x.shape[1]) == 3))).astype(np.float32)   # có một cột ngoại lai (×50)
        for bits in (8, 4, 2):
            for scheme in ("sym", "asym"):
                for group in (16, 64, 256, "row", "tensor"):
                    ma, w_mu, buoc = lth_numpy(x, bits, scheme, group)
                    qt = PTQ.quantize(t, bits, scheme, group)
                    ma_src = qt.q.reshape(-1)[: x.size].numpy().astype(np.int64)
                    lech_ma += int((ma != ma_src).sum())
                    lech_w = max(lech_w, float(np.abs(w_mu - qt.dequantize().numpy()).max()), float(np.abs(w_mu - PTQ.fake_quantize(t, bits, scheme, group).numpy()).max()))
                    lech_buoc = max(lech_buoc, float(np.abs(buoc - qt.step().numpy()).max()))
                    e = np.abs(x.astype(np.float64) - w_mu.astype(np.float64))
                    co = buoc > 0
                    if co.any():
                        vuot_nua = max(vuot_nua, float((e[co] / (buoc[co].astype(np.float64) / 2)).max()))
                    if (~co).any():
                        vuot_nua = max(vuot_nua, 1.0 if float(e[~co].max()) > 0 else 0.0)
                    n = x.size
                    g = n if group == "tensor" else (n // x.shape[0] if group == "row" else min(group, n))
                    bit = (n * bits + math.ceil(n / g) * (1 if scheme == "sym" else 2) * 16) / n
                    bit_sai += not gan(qt.bits_per_weight(), bit, rel=1e-15)
                    # các thước đo sai số của src so với bản tính lại
                    s_src, s_np = PTQ.error_stats(t, qt.dequantize(), qt.step()), thong_ke_numpy(x, w_mu, buoc)
                    for k_ in s_np:
                        if math.isfinite(s_np[k_]) or math.isfinite(s_src[k_]):
                            lech_tk = max(lech_tk, abs(s_src[k_] - s_np[k_]) / max(abs(s_np[k_]), 1e-30))
                    # bản viết theo ma trận trùng bản vòng lặp
                    if n % g == 0:
                        w2, b2 = lth_numpy_nhanh(x, bits, scheme, g)
                        lech_nhanh = max(lech_nhanh, float(np.abs(w2 - w_mu).max()), float(np.abs(b2 - buoc).max()))
                        so_nhanh += 1
                    # cận B4 với đầu vào có cột ngoại lai: |(Ŵ − W)x| ≤ Σ_j (Δ_j/2)|x_j|
                    sai_ra = np.abs(dau_vao.astype(np.float64) @ (w_mu.astype(np.float64) - x.astype(np.float64)).T)
                    can = np.abs(dau_vao.astype(np.float64)) @ (buoc.astype(np.float64) / 2).T
                    co_can = can > 0
                    if co_can.any():
                        vuot_can = max(vuot_can, float((sai_ra[co_can] / can[co_can]).max()))
                    can_src = PTQ.output_error_bound(qt, torch.from_numpy(dau_vao)).numpy().astype(np.float64)
                    lech_can = max(lech_can, float((np.abs(can_src - can) / np.maximum(can, 1e-30)).max()))
                    so_can += 1
                    # đóng gói: số byte và khôi phục đúng mã
                    goi = PTQ.pack(qt)
                    q_min = -(2 ** (bits - 1) - 1) if scheme == "sym" else 0
                    ma_duong = (qt.q.reshape(-1).numpy().astype(np.int64) - q_min)
                    if bits <= 4:
                        if ma_duong.size % 2:
                            ma_duong = np.append(ma_duong, 0)
                        goi_np = (ma_duong[0::2] << 4) | ma_duong[1::2]
                    else:
                        goi_np = ma_duong
                    goi_sai += int(goi.numel() != math.ceil(qt.q.numel() * (4 if bits <= 4 else 8) / 8) or not np.array_equal(goi.numpy().astype(np.int64), goi_np)
                                   or not torch.equal(PTQ.unpack(goi, qt), qt.q))
                    so_ca += 1
    kiem(lech_ma == 0 and lech_w == 0.0 and lech_buoc == 0.0,
         f"{so_ca} trường hợp (8 tensor × 3 số bit {{8, 4, 2}} × 2 kiểu × 5 cách chia nhóm {{16, 64, 256, hàng, cả tensor}}): mã nguyên của bản NumPy trùng src.quant.ptq.quantize ở mọi phần tử "
         f"(lệch {lech_ma}); ŵ trùng dequantize và fake_quantize (lệch lớn nhất {lech_w:.1e}); Δ trùng step() (lệch lớn nhất {lech_buoc:.1e})")
    kiem(vuot_nua <= 1 + 1e-4, f"|w − ŵ| ≤ Δ/2 ở mọi phần tử của {so_ca} trường hợp: max |e| / (Δ/2) = {vuot_nua:.7f} (phần dư so với 1 là sai số làm tròn float32); nhóm hằng được khôi phục chính xác")
    kiem(bit_sai == 0, f"bits_per_weight() của src trùng công thức b + ⌈n/g⌉ × (1 hoặc 2) × 16 / n ở cả {so_ca} trường hợp (kể cả khi khối cuối thiếu)")
    kiem(lech_tk < 1e-6 and lech_nhanh == 0.0 and so_nhanh > 100,
         f"error_stats của src (mse, max_abs, rel_fro = ‖W − Ŵ‖_F/‖W‖_F, sqnr_db, mse_theory = trung bình Δ²/12, max_over_half_step) trùng bản tính lại bằng NumPy ở {so_ca} trường hợp "
         f"(lệch tương đối lớn nhất {lech_tk:.1e}); bản NumPy viết theo ma trận trùng bản vòng lặp ở {so_nhanh} trường hợp chia hết")
    kiem(vuot_can <= 1 + 1e-4 and lech_can < 1e-5,
         f"cận B4 trên {so_can} trường hợp, 9 véc-tơ đầu vào Gauss có một tọa độ ngoại lai (×50): max |(Ŵ − W)x| / Σ_j(Δ_j/2)|x_j| = {vuot_can:.4f} ≤ 1; output_error_bound của src trùng "
         f"cận tính bằng NumPy (lệch tương đối lớn nhất {lech_can:.1e})")
    kiem(goi_sai == 0, f"đóng gói (pack/unpack) ở {so_ca} trường hợp: số byte = ⌈số mã × 4/8⌉ (từ 4 bit trở xuống) hoặc số mã (8 bit), dãy byte trùng bản gói bằng NumPy, mở gói ra đúng mã cũ")
    RA["numpy_so_voi_src"] = {"so_truong_hop": so_ca, "so_ma_lech": lech_ma, "lech_w_mu_max": lech_w, "lech_buoc_max": lech_buoc, "max_e_tren_nua_buoc": vuot_nua,
                              "lech_error_stats_max": lech_tk, "max_sai_so_dau_ra_tren_can_b4": vuot_can, "lech_can_b4_max": lech_can, "so_truong_hop_goi_sai": goi_sai}
    # véc-tơ của bài C2 qua src: trùng phép tính bằng phân số
    t_c2 = torch.tensor([0.12, -0.5, 0.31, 2.4])
    q1, q2 = PTQ.quantize(t_c2, 4, "sym", "tensor"), PTQ.quantize(t_c2, 4, "asym", "tensor")
    kiem(q1.q.flatten().tolist() == q_sym and q2.q.flatten().tolist() == q_asym and abs(float(q1.scale) - float(d_sym)) < 1e-7 and abs(float(q2.scale) - float(d_asym)) < 1e-7
         and abs(float(q2.offset) + 0.5) < 1e-7 and float(q1.offset) == 0.0
         and abs(PTQ.error_stats(t_c2, q1.dequantize())["mse"] - float(mse_sym)) / float(mse_sym) < 1e-5
         and abs(PTQ.error_stats(t_c2, q2.dequantize())["mse"] - float(mse_asym)) / float(mse_asym) < 1e-5,
         f"src.quant.ptq trên véc-tơ của bài C2 (chạy trên máy này): mã {q1.q.flatten().tolist()} và {q2.q.flatten().tolist()}, Δ = {float(q1.scale):.6f} và {float(q2.scale):.6f}, "
         "gốc 0 và −0,5: trùng phép tính bằng phân số và trùng số in ở Mục 3 của notebook")
    # tỉ số MSE / (Δ²/12) và sai số tương đối với trọng số Gauss (σ = 0,02): N_MP ma trận 512 × 1024 cho nhóm 64, 5 ma trận cho nhóm 16 và 256
    N_MP = 20
    RA["mo_phong_gauss"] = {}
    for g in (64, 16, 256):
        for bits in (8, 4):
            for scheme in ("sym", "asym"):
                ti, ti_src, rel = [], [], []
                for lan in range(N_MP if g == 64 else 5):
                    x = (np.random.default_rng(1200 + lan).standard_normal((512, 1024)) * 0.02).astype(np.float32)
                    if lan < 2:
                        _, w_mu, buoc = lth_numpy(x, bits, scheme, g)
                    else:
                        w_mu, buoc = lth_numpy_nhanh(x, bits, scheme, g)
                    s_ = thong_ke_numpy(x, w_mu, buoc)
                    ti.append(s_["mse"] / s_["mse_theory"])
                    rel.append(s_["rel_fro"])
                    if g == 64 and lan < 5:
                        qt = PTQ.quantize(torch.from_numpy(x), bits, scheme, g)
                        s = PTQ.error_stats(torch.from_numpy(x), qt.dequantize(), qt.step())
                        ti_src.append(s["mse"] / s["mse_theory"])
                lt = (g - (1 if scheme == "sym" else 2)) / g
                m_, s_ = statistics.fmean(ti), statistics.stdev(ti)
                RA["mo_phong_gauss"][f"int{bits}-{scheme}-g{g}"] = {"trung_binh": m_, "do_lech_chuan": s_, "sai_so_chuan": s_ / math.sqrt(len(ti)), "ly_thuyet": lt, "tung_lan": ti,
                                                                   "n_lan": len(ti), "kich_thuoc": [512, 1024], "rel_fro_trung_binh": statistics.fmean(rel), "rel_fro_do_lech_chuan": statistics.stdev(rel)}
                if g == 64:
                    kiem(abs(m_ - lt) < 0.0015 and max(abs(a - b) for a, b in zip(ti, ti_src)) < 1e-6,
                         f"Gauss, nhóm 64, {bits} bit {'đối xứng' if scheme == 'sym' else 'bất đối xứng'}: MSE/(Δ²/12) = {m_:.4f} ± {s_:.4f} ({len(ti)} ma trận 512 × 1024; sai số chuẩn của trung bình "
                         f"{s_ / math.sqrt(len(ti)):.4f}), lý thuyết {'63/64' if scheme == 'sym' else '62/64'} = {lt:.4f}; error_stats của src cho cùng số ở 5 ma trận đầu (lệch lớn nhất "
                         f"{max(abs(a - b) for a, b in zip(ti, ti_src)):.1e}); rel_fro trung bình {100 * statistics.fmean(rel):.3f}%")
    kiem(all(abs(v["trung_binh"] - v["ly_thuyet"]) < 0.004 for k, v in RA["mo_phong_gauss"].items()),
         "Gauss, nhóm 16 và 256 (5 ma trận): " + "; ".join(f"{k} {v['trung_binh']:.4f} (lý thuyết {v['ly_thuyet']:.4f})" for k, v in RA["mo_phong_gauss"].items() if not k.endswith("g64")))
    mp = RA["mo_phong_gauss"]
    that = {c: [RA["trong_so"][f"{v}|{c}"]["rel_fro_trung_vi"] for v in VAI] for c in CHINH}
    kiem(all(min(that[c]) > mp[c]["rel_fro_trung_binh"] for c in CHINH),
         "mốc so sánh: với trọng số Gauss cùng cấu hình, rel_fro = " + "; ".join(f"{c} {100 * mp[c]['rel_fro_trung_binh']:.3f}%" for c in CHINH)
         + "; trung vị trên trọng số thật (tháp ngôn ngữ) lớn hơn ở cả bốn cấu hình, gấp " + "; ".join(
             f"{c} " + " / ".join(f"{a / mp[c]['rel_fro_trung_binh']:.3f}" for a in that[c]) for c in CHINH) + " lần")
    RA["that_so_voi_gauss"] = {c: [a / mp[c]["rel_fro_trung_binh"] for a in that[c]] for c in CHINH}
    # đúng ma trận của test_b4_mse_ratio_reflects_exact_group_extremes (torch, seed 21): một ma trận nên dao động cỡ ±0,002
    w21 = torch.randn(512, 1024, generator=torch.Generator().manual_seed(21)) * 0.02
    RA["gauss_seed_21"] = {}
    for bits in (8, 4):
        for scheme in ("sym", "asym"):
            _, w_mu, buoc = lth_numpy(w21.numpy(), bits, scheme, 64)
            s_ = thong_ke_numpy(w21.numpy(), w_mu, buoc)
            RA["gauss_seed_21"][f"int{bits}-{scheme}-g64"] = s_["mse"] / s_["mse_theory"]
    print("         (một ma trận 512 × 1024 của test_b4_mse_ratio_reflects_exact_group_extremes, torch seed 21, torch " + torch.__version__ + "): tỉ số "
          + "; ".join(f"{k} {a:.4f}" for k, a in RA["gauss_seed_21"].items()))
    RA["phien_ban_tren_may"] = {"python": sys.version.split()[0], "numpy": np.__version__, "torch": torch.__version__}

    # ==================================================================================================
    print("\n== M. Tính nhất quán với ghi chép nội bộ ngày 27/11/2026 và các mục báo cáo đã viết (đọc tệp như văn bản; cả hai chỉ có trên máy của nhóm)")
    def van_ban(*duong):
        return re.sub(r"\s+", " ", open(os.path.join(repo, *duong), encoding="utf-8").read())
    def tex(ten):
        return van_ban("report", "sections", ten)
    bg = van_ban("BAN_GIAO_cu_2026-11-27.md")
    cau_bg = ["int8-sym 0,62 / 0,61 / 0,63%; int8-asym 0,54 / 0,54 / 0,55%; int4-sym 11,3 / 11,0 / 11,4%; int4-asym 9,3 / 9,1 / 9,4%",
              "MSE/($\\Delta^2$/12) ≈ 0,97–0,99", "mã INT8 trùng ≥ 99,96% (trừ tháp âm thanh của Gemma, 86%); NF4 tái hiện được ở mọi lớp",
              "Tỉ lệ tham số trong lớp tuyến tính: 69,8% / 85,9% / 45,8%", "Tham số nhóm tính 16 bit: 4,25 và 4,5 bit/trọng số",
              "Bảng chính chỉ lấy tháp ngôn ngữ (`tower_of`)", "`test_quant` 91", "notebook 02 (Mục 7–8)", "Nhóm 64 trọng số. Bỏ qua `lm_head` và embedding"]
    kiem(all(c in bg for c in cau_bg), "BAN_GIAO_cu_2026-11-27.md có đúng các câu về A3 mà script này lấy làm «số cũ» (" + str(len(cau_bg)) + " câu)"
         + ("" if all(c in bg for c in cau_bg) else "; thiếu: " + str([c for c in cau_bg if c not in bg])))
    b4, c1, c2, d4 = tex("B4_quant_error.tex"), tex("C1_bo_nho.tex"), tex("C2_luong_tu_hoa_tay.tex"), tex("D4_trien_khai.tex")
    tron3 = {k: f"{mp[k]['trung_binh']:.3f}" for k in CHINH}
    co_cau = "cho $0{,}984$ (đối xứng) và $0{,}969$ (bất đối xứng) ở cả $8$ bit và $4$ bit" in b4
    if co_cau and tron3 == {"int8-sym-g64": "0.984", "int4-sym-g64": "0.984", "int8-asym-g64": "0.969", "int4-asym-g64": "0.969"}:
        kiem(True, "B4: câu «mô phỏng với trọng số Gauss, g = 64, cho 0,984 và 0,969 ở cả 8 bit và 4 bit» khớp mô phỏng ở phần L ("
             + ", ".join(f"{mp[k]['trung_binh']:.4f}" for k in ("int8-sym-g64", "int4-sym-g64", "int8-asym-g64", "int4-asym-g64")) + f"; trung bình {N_MP} ma trận)")
    else:
        kiem(co_cau and all(abs(mp[k]["trung_binh"] - (0.984 if "-sym-" in k else 0.969)) < 0.0015 for k in CHINH),
             "B4 có câu «mô phỏng với trọng số Gauss, g = 64, cho 0,984 và 0,969 ở cả 8 bit và 4 bit»; mô phỏng ở phần L lệch các số ấy dưới 0,0015")
        lech("B4_quant_error.tex, Nhận xét «Khi nào giả thiết phân phối đều hợp lý»", "mô phỏng Gauss, g = 64, cho 0,984 (đối xứng) và 0,969 (bất đối xứng) ở cả 8 bit và 4 bit",
             f"trung bình {N_MP} ma trận 512 × 1024: " + "; ".join(f"{k} {mp[k]['trung_binh']:.4f} ± {mp[k]['sai_so_chuan']:.4f}" for k in CHINH)
             + "; một ma trận đơn lẻ dao động cỡ ±0,002 (ví dụ seed 21 của bộ test: " + ", ".join(f"{a:.4f}" for a in RA["gauss_seed_21"].values()) + ")",
             "nhe", "chữ số thứ ba phụ thuộc bộ số ngẫu nhiên; nên viết «khoảng 0,98 và 0,97» hoặc ghi rõ số ma trận lấy trung bình")
    kiem("Trên trọng số thật ở A3 tỉ số này nằm trong khoảng $0{,}97$--$0{,}99$" in b4, "B4 có câu «Trên trọng số thật ở A3 tỉ số này nằm trong khoảng 0,97–0,99» (xem dòng LỆCH ở phần E)")
    cho = "[CHỜ CHẠY LẠI notebook 02, Mục 7--8]" in b4
    kiem(cho and "\\texttt{OutputErrorProbe} kiểm cận này ở từng lớp. Sai số đầu ra từng lớp trên dữ liệu thật: \\textbf{[CHỜ CHẠY LẠI notebook 02, Mục 7--8]}" in b4,
         "B4 vẫn còn chỗ giữ chỗ «[CHỜ CHẠY LẠI notebook 02, Mục 7--8]» cho sai số đầu ra từng lớp trên dữ liệu thật")
    RA["b4_con_cho_giu_cho"] = cho
    kiem("$\\Delta = \\max|w| / Q$ hoặc $\\Delta = (w_{\\max} - w_{\\min})/(2^b - 1)$" in b4 and "với $o = 0$ ở kiểu đối xứng và $o = w_{\\min}$ ở kiểu bất đối xứng" in b4
         and "\\texttt{output\\_error\\_bound} ở A3 tính" in b4,
         "B4 mô tả đúng quy ước của A3: Δ = max|w|/Q hoặc (w_max − w_min)/(2^b − 1), gốc 0 hoặc w_min; cận theo từng nhóm là cận của output_error_bound")
    kiem("$4 + 16/64 = 4{,}25$ bit mỗi trọng số" in c1 and "$7 \\times 10^{9} \\times 4{,}25 / 8 = 3{,}719$ GB" in c1 and f"{7e9 * 4.25 / 8 / 1e9:.3f}" == "3.719"
         and "nhóm $64$ trọng số, mỗi nhóm một bước lượng tử hóa $16$ bit" in c1,
         "C1: «nhóm 64 trọng số, mỗi nhóm một bước 16 bit, 4 + 16/64 = 4,25 bit mỗi trọng số, 7·10⁹ × 4,25/8 = 3,719 GB» đúng quy ước và số của A3")
    kiem("$64 \\cdot 4 + 16 = 272$ bit ($4{,}25$ bit mỗi trọng số)" in c2 and "$63 \\cdot 4 + 16 + 16 + 6 = 290$ bit ($4{,}53$ bit mỗi trọng số)" in c2
         and 64 * 4 + 16 == 272 and 272 / 64 == 4.25 and 63 * 4 + 16 + 16 + 6 == 290 and f"{290 / 64:.2f}" == "4.53"
         and "$\\Delta = 2{,}4 / 7 = 12/35 \\approx 0{,}3429$" in c2 and d_sym == Fraction(12, 35) and "= 0{,}010043" in c2 and f"{float(mse_sym):.6f}" == "0.010043",
         "C2: 272 bit = 4,25 bit mỗi trọng số, 290 bit = 4,53; Δ = 12/35 và MSE 0,010043 trùng ví dụ của Mục 3 notebook 02")
    r_c1 = (RA["bnb_bo_nho"]["dich|int8"]["ti_so_voi_fp16"], RA["bnb_bo_nho"]["dich|int4"]["ti_so_voi_fp16"])
    kiem("bằng $0{,}571$ và $0{,}356$ lần ở FP16" in c1 and f"{r_c1[0]:.3f}" == "0.571" and f"{r_c1[1]:.3f}" == "0.356",
         f"C1: «dung lượng tham số INT8 và INT4 bằng 0,571 và 0,356 lần FP16» (đo ở notebook 08) trùng số của notebook 02 cho Qwen3.5-4B: {r_c1[0]:.4f} và {r_c1[1]:.4f}")
    kiem("lượng tử hóa $346$ ma trận trọng số của các lớp tuyến tính và giữ $377$ tensor tham số còn lại" in d4 and RA["census"]["dich"]["n_linear_layers"] == 346
         and 723 in so_tensor and 723 - 346 == 377,
         "D4: «346 ma trận trọng số được lượng tử hóa, 377 tensor còn lại» khớp census_dich (346 lớp) và dòng «Loading weights … 0/723» của notebook 02")
    kiem("Phần tự cài ở A3 không dùng được cho phép đo này: nó lượng tử hóa mô phỏng" in d4 and all(E2E[(v, c)]["kind"] == "tu_cai_mo_phong" for v in VAI for c in CHINH)
         and all(E2E[(v, c)]["peak_gpu_gb"] > E2E[(v, "bnb-int8")]["peak_gpu_gb"] for v in VAI for c in CHINH),
         "D4: «phần tự cài ở A3 là lượng tử hóa mô phỏng, không giảm bộ nhớ» khớp tệp e2e: đỉnh bộ nhớ GPU của bản tự cài ("
         + " / ".join(f"{E2E[(v, 'int4-sym-g64')]['peak_gpu_gb']:.2f}" for v in VAI) + " GiB) lớn hơn bản bitsandbytes INT8 ("
         + " / ".join(f"{E2E[(v, 'bnb-int8')]['peak_gpu_gb']:.2f}" for v in VAI) + " GiB)")
    # mã nguồn A3 trong repo: các quy ước mà báo cáo sẽ nêu
    ma_ptq, ma_model = open(os.path.join(repo, "src", "quant", "ptq.py"), encoding="utf-8").read(), open(os.path.join(repo, "src", "quant", "model.py"), encoding="utf-8").read()
    kiem("scale = absmax / qmax" in ma_ptq and "scale = (hi - lo) / (qmax - qmin)" in ma_ptq and "offset = lo" in ma_ptq and "group: Group = 64" in ma_ptq
         and "def storage_bits(self, param_bits: int = 16)" in ma_ptq and 'DEFAULT_SKIP = ("lm_head",)' in ma_model
         and "m.weight.copy_(qt.dequantize().to(m.weight.dtype))" in ma_model and 'qt = quantize(w32, 8, "sym", "row")' in ma_model
         and "w_code = codebook_quantize(w32, state.code, blocksize)" in ma_model and "nf4_frac_close" in ma_model and "1e-3 * scale" in ma_model,
         "mã trong repo đúng các quy ước sẽ nêu: Δ = absmax/Q, Δ = (max − min)/(2^b − 1) với gốc w_min, nhóm mặc định 64, tham số nhóm 16 bit, bỏ qua lm_head, "
         "quantize_model_ ghi ŵ lại theo kiểu dữ liệu của mô hình (mô phỏng), đối chiếu INT8 dùng 8 bit đối xứng THEO HÀNG, đối chiếu NF4 dùng bảng mức của thư viện với ngưỡng 10⁻³·max|W|")
else:
    print("\n(bỏ phần L và M: không có tham số repo)")

# ======================================================================================================
RA["lech"] = LECH
RA["tong"] = {"dat": DAT[0], "hong": len(LOI), "lech": len(LECH), "co_repo": bool(repo)}
print(f"\nTỔNG: {DAT[0]} phép kiểm ĐẠT, {len(LOI)} phép kiểm HỎNG; {len(LECH)} chỗ LỆCH so với bàn giao cũ hoặc tệp .tex (xem các dòng LỆCH ở trên)")
if LOI:
    print("CÁC PHÉP KIỂM HỎNG:\n  " + "\n  ".join(LOI))
if tep_ra:
    json.dump(RA, open(tep_ra, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("đã ghi các số tính lại vào", tep_ra)
sys.exit(1 if LOI else 0)
