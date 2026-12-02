"""Kiểm việc rút gọn một mục báo cáo: nội dung rút khỏi thân bài phải được chuyển NGUYÊN VĂN sang phụ lục.

CÁCH DÙNG (từ thư mục gốc của repo)
  python3 tools/kiem_rut_gon.py                      # mọi mục
  python3 tools/kiem_rut_gon.py B1_conformal ...     # các mục nêu tên (không đuôi .tex)
  thêm --chi-tiet để in từng dòng mới của thân bài

So ba tệp của mỗi mục: bản đầy đủ report/sections_day_du_2026-11-30/<mục>.tex (bản trước khi rút gọn), thân bài
report/sections/<mục>.tex và phụ lục report/appendix/<mục>.tex (nếu có). Chỉ xét dòng KHÔNG phải chú thích.
  1. MẤT: dòng của bản đầy đủ không còn ở thân bài lẫn phụ lục (phải bằng 0, trừ dòng trống và các dòng cấu trúc
     như \\begin{itemize} bị dư khi tách khối).
  2. TRÙNG: dòng có nội dung (dài từ 25 ký tự) xuất hiện ở cả thân bài lẫn phụ lục.
  3. MỚI: dòng của thân bài không có trong bản đầy đủ (câu tóm tắt, câu dẫn sang phụ lục). Mọi con số trong các
     dòng mới phải có trong bản đầy đủ của CHÍNH mục đó (bắt lỗi gõ số khi viết câu tóm tắt); số nguyên từ 0 đến
     12 và số trong \\ref, \\label được bỏ qua.
  4. Nhãn (\\label) không được trùng giữa thân bài và phụ lục; thân bài không được \\ref tới nhãn nằm ở phụ lục
     (tắt phụ lục thì thân bài vẫn phải đủ tham chiếu).
Mã thoát khác 0 nếu có dòng mất, số lạ, nhãn trùng hoặc tham chiếu sang phụ lục. Các dòng sửa có chủ ý ghi ở SUA_CO_CHU_Y, phần viết thêm vào phụ lục ghi ở VIET_THEM;\nlệnh \\cite được bỏ qua khi so dòng (trích dẫn được gắn sau khi rút gọn).
"""
import re
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
DAY_DU = REPO / "report" / "sections_day_du_2026-11-30"
THAN = REPO / "report" / "sections"
PHU_LUC = REPO / "report" / "appendix"
SO = re.compile(r"\d+(?:\\,\d{3})*(?:\{,\}\d+)?")
# Dòng của bản đầy đủ được SỬA CÓ CHỦ Ý sau khi rút gọn (30/11/2026): mục -> (cụm nhận ra từng dòng gốc, số mới được phép)
SUA_CO_CHU_Y = {
    # LAC 0,036 và APS ngẫu nhiên hóa 0,037; chỗ "[CHỜ CHẠY D3]" điền bằng số đếm của tools/soat_a2.py (phần E)
    "B1_conformal": (("Độ lệch chuẩn của độ phủ giữa các lần lặp", "[CHỜ CHẠY D3]"), {"0{,}037", "5\\,713"}),
    "B2_specdec": (("logit có cache lệch không quá",), set()),                 # thêm "của mô hình đích"
    "B6_mcnemar": (("[CHỜ CHẠY D3]",), set()),                                 # trỏ tới bảng tab:D3-mcnemar
    # nguồn của hai mốc dữ liệu: model card đã mở ngày 30/11/2026 (Gemma ghi mốc 1/2025; kho Qwen3.5-4B tạo ngày 27/2/2026)
    # 30/11/2026 tối: thêm hai dòng của chỗ chờ D2(b) (nhóm trả lời: SV2 và SV3 chấm cùng nhau ở phiếu bước chọn mô hình sinh)
    "D2_ghi_nho": (("[NHÓM ĐIỀN: nguồn của hai ngày này", "[NHÓM ĐIỀN: hai cột SV2 và SV3",
                    "đó, ghi chú của hai cột trùng nguyên văn ở $10/10$ dòng mà cả hai cùng ghi.]}"), {"27", "30"}),
    "D1_du_lieu": (("[NHÓM ĐIỀN: hai người gắn nhãn là ai.]",), set()),      # nhóm trả lời 30/11/2026: Đạt và Nhẫn
    # 30/11/2026 tối, sau khi notebook 18 chạy xong: đoạn "Chưa đo" của A3 thay bằng đoạn có số đo (số lấy từ phần viết thêm
    # ở phụ lục, xem VIET_THEM); câu chờ ở phụ lục B4 điền kết quả kiểm cận trên mô hình thật (tests/test_report_a3.py dò
    # từng số); câu "tất định" của D3 sửa cho khớp với lần chấm lại không trùng từng bit.
    "A3_luong_tu_hoa": (("\\paragraph{Chưa đo.}", "Sai số trên \\emph{đầu ra} của từng lớp và ảnh hưởng lên cả mô hình trên câu hỏi thật:",
                         "[CHỜ CHẠY LẠI notebook 02, Mục 7--8]", "ống, nên không có số nào của chúng ở đây", "đo với bitsandbytes ở Mục"), set()),
    "B4_quant_error": (("kiểm cận này ở từng lớp. Sai số đầu ra từng lớp trên", "dữ liệu thật: \\textbf{[CHỜ CHẠY LẠI notebook 02"),
                       {"0{,}014", "0{,}021", "0{,}55", "0{,}75", "0{,}9", "0{,}9995", "18", "186", "1\\,104", "248", "276", "36", "44", "92"}),
    "D3_danh_gia": (("Cách chấm là tất định, nên chạy lại cho đúng các con số cũ",), set()),
    # 02/12/2026: câu "FP16 vừa bộ nhớ" của D4 ghi thêm đỉnh khi sinh ($9{,}2$ GiB, tức $9{,}169$ của bảng tab:D4-do làm
    # tròn), vì $8{,}5$ GiB chỉ là bộ nhớ sau khi tải; dòng gốc đã khai ở SUA_DOC_SOAT_2026_12_01.
    "D4_trien_khai": ((), {"9{,}2"}),
    # 02/12/2026 (lượt đọc bản in): cột "Khử thiên lệch" của Bảng tab:A1-vi-tri đã áp quy tắc khối dưới 0,5 (Gemma 0,599,
    # không phải 0,600), nên câu "Từ D3 trở đi" của A1 nói thêm "Ở Bảng ... và".
    # 02/12/2026: báo cáo xưng "nhóm", không xưng "chúng tôi" (người dùng yêu cầu).
    "A1_khung_danh_gia": (("câu dạng một chữ số trong $100$ câu thử đều có khối trên $0{,}97$. Từ D3 trở đi",
                           "một chữ cái''. Chúng tôi không cho mô hình sinh văn bản rồi dò chữ cái"), set()),
}
# Dòng của bản đầy đủ được SỬA sau lượt đọc soát thân bài ngày 01/12/2026 (ký hiệu chưa định nghĩa, câu cụt, lời văn mạnh hơn
# số liệu, chữ "tháng phát hành" ở D2(c), viết tắt, gọi tên bảng, chú giải thuật ngữ, ...): mục -> cụm nhận ra từng dòng gốc.
SUA_DOC_SOAT_2026_12_01 = {
    "A1_khung_danh_gia": (
        "\\caption{Lượt chấm chính (FP16). ``Gốc'': chỉ chấm thứ tự phương án của ",
        "lớn nhất và nhỏ nhất theo vị trí của đáp án đúng. $\\chi^2$: tần suất chọ",
        "chấm là tất định.",
    ),
    "A2_conformal": (
        "thành phần hiệu chuẩn ($n$ câu) và phần kiểm tra. Với hàm điểm $s$, đặt ",
        "\\item \\emph{LAC}: $s(x, y) = 1 - \\hat p(y \\mid x)$. Tập dự đoán gồm mọi ",
        "\\item \\emph{APS}: xếp các phương án theo xác suất giảm dần;",
        "($U = 1$) cũng được cài để so sánh.",
        "từng phương án. Phép đối chiếu này chỉ phủ LAC. Với APS, chúng tôi so vớ",
    ),
    "A3_luong_tu_hoa": (
        "\\caption{Sai số tái tạo trên trọng số, nhóm $64$: trung vị qua các lớp c",
        "kiểu đối xứng và $17{,}0$ lần ở kiểu bất đối xứng, đúng bằng tỉ số của b",
        "Phép so làm trên cùng từng ma trận trọng số, với bitsandbytes.",
        "hình, lệch không quá $3{,}5 \\times 10^{-4}$ lần $\\max |W|$. NF4 có sai s",
        "bit đối xứng đều ở mọi lớp ngôn ngữ (trung vị tỉ số MSE $1{,}45$; $1{,}4",
    ),
    "A4_specdec": (
        "câu trả lời, xác suất lớn nhất $0{,}40$), $500$ lần lấy mẫu với $\\gamma ",
        "khác $p$ ($\\chi^2 = 7{,}0$, $4$ bậc tự do, $p = 0{,}136$) và khác hẳn $q",
        "\\caption{Cặp FP16--FP16, nhiệt độ $0$, Tesla T4. $\\hat a$: (token được n",
        "bước của mô hình đích, trong khi lý thuyết cần $c$ nhỏ hơn hẳn $\\hat a$.",
        "Các số trên đo trên câu mẫu ngắn. Phép đo trên câu thi thật, mức phân hó",
    ),
    "B4_quant_error": (
        "Đặt $e_i = w_i - \\hat w_i$. Theo bất đẳng thức tam giác rồi Bổ đề~\\ref{l",
        "Bất đẳng thức thứ hai thành đẳng thức khi $|e_i| = \\Delta/2$ ở mọi $i$ c",
        "thức thứ nhất thành đẳng thức khi mọi số hạng $e_i x_i$ khác $0$ cùng dấ",
        "Cận của Định lý~\\ref{thm:B4bound} đạt được, nhưng chỉ khi mọi sai số đều",
        "$x$. Sai số điển hình theo Định lý~\\ref{thm:B4typical} là",
        "cận xấu nhất nó thêm $(\\Delta/2) M$; trong sai số điển hình nó thêm $M^2",
        "tức tác động theo \\emph{bình phương}.",
        "và cận chỉ còn $(\\Delta/2) \\sum_{i \\notin O} |x_i|$. Theo mô tả của LLM.",
        "2022), chế độ INT8 của bitsandbytes làm đúng việc này: các cột có kích h",
    ),
    "B5_kv_cache": (
        "$n_{\\text{ctx}}$ token, bộ nhớ cần là",
        "M = 2 \\cdot n_{\\text{layer}} \\cdot n_{\\text{ctx}} \\cdot n_{\\text{kv}} \\c",
        "\\quad \\text{byte}.",
    ),
    "B6_mcnemar": (
        "Ước lượng của hiệu hai độ chính xác là $\\hat D = (n_{10} - n_{01})/n$ tr",
        "nhau là ở phương sai của nó.",
        "$A_i - B_i$ của từng câu. Phương sai của $\\hat D$ nhỏ đi $1 - \\rho$ lần,",
    ),
    "C1_bo_nho": (
        "$16 \\times 10^{9}$ byte; trường hợp $16$ GiB được xét riêng ở phần kết l",
        "\\item \\textbf{INT8 và INT4 vừa}, còn dư $6{,}853$ GB và $10{,}353$ GB. P",
    ),
    "D1_du_lieu": (
        "\\textbf{Mức độ.} Bộ GD\\&ĐT không công bố mức độ của từng câu. Theo mô tả",
        "Hệ quả: phân tích theo mức độ ở D3 được chạy hai lần, có và không có Địa",
    ),
    "D2_ghi_nho": (
        "Cả ba phần đã làm xong; kết luận chung ở cuối mục.",
        "trên $95\\%$ của $D$ là $0{,}8\\%$ / $1{,}1\\%$ / $1{,}5\\%$: nếu có kiểu nh",
        "tham gia phép so. Còn lại $4\\,474$ câu, gọi là \\emph{tập chính}.",
        "nối tiếp được vào đề bài); chép lại phương án; bị cắt cụt. Trên tập chín",
        "\\paragraph{Bộ biến thể không phải mẫu ngẫu nhiên của tập chính.}",
        "``không khác có ý nghĩa''. Hai mô hình dùng để thử, Qwen3.5-0.8B và Gemm",
        "\\item Kết luận chỉ áp cho $1\\,892$ câu mà mô hình sinh viết lại được, tứ",
        "Viết lại đề bài, giữ nguyên phương án và đáp án, không làm hai mô hình d",
        "Gemma 4 E2B có mốc dữ liệu công bố là tháng $1/2025$. Qwen3.5 không công",
        "$3/2026$, làm \\emph{cận trên} của mốc.",
        "Trên $1\\,072$ câu của đề 2025--2026, không mô hình nào làm kém hơn ở các",
        "lớn. Với Qwen3.5, nó dựa trên giả định về mốc thật. Và nó nói về đề 2025",
        "cho mô hình lợi thế nào, với cận trên từ $0{,}8\\%$ đến $1{,}5\\%$ số câu;",
        "làm độ chính xác giảm; (c) trên đề 2025--2026, mô hình không làm kém hơn",
        "của nó. Ba phép thử bù cho nhau. Phần (a) và (b) thấy được hiệu cỡ $0{,}",
    ),
    "D3_danh_gia": (
        "báo ở hai chỗ có ngẫu nhiên thật: khoảng tin cậy Wilson cho việc bộ câu ",
        "xác đổi $+0{,}0009$ / $+0{,}0011$ / $+0{,}0007$ (thứ tự ba mô hình như t",
        "Cả ba hiệu đều có ý nghĩa: Qwen3.5-4B hơn Gemma 4 E2B, và Gemma 4 E2B hơ",
        "\\item \\textbf{Độ phủ đạt mục tiêu trên cả bộ.} Cả $12$ độ phủ trung bình",
        "dòng nào. Bản APS ngẫu nhiên hóa còn để trống một phần nhỏ số câu (nhiều",
        "\\item \\textbf{Lịch sử và Địa lí bị phủ thiếu} ở $10$ trên $12$ ô của hai",
    ),
    "D4_trien_khai": (
        "phương pháp delta.}",
        "với INT4, $0{,}24$ với INT8. Với INT4, $c < \\hat a$ mà vẫn chậm đi, vì m",
        "\\item \\textbf{Khuyến nghị cho GPU $16$ GB.} FP16 vừa bộ nhớ ($8{,}5$ GiB",
    ),
    "D5_tu_choi": (
        "ngang hoặc nhỉnh hơn quy tắc (cột ``Mốc''). Cái quy tắc có thêm là một n",
    ),
}
for _ten, _cum in SUA_DOC_SOAT_2026_12_01.items():
    _c0, _s0 = SUA_CO_CHU_Y.get(_ten, ((), set()))
    SUA_CO_CHU_Y[_ten] = (tuple(_c0) + tuple(_cum), _s0)
# Phần VIẾT THÊM vào phụ lục sau khi rút gọn (không có trong bản đầy đủ): mục -> nhãn của \subsection viết thêm. Từ dòng
# \subsection mang nhãn đó tới hết tệp là nội dung mới, có test dò số riêng; các con số của nó được coi là số gốc, nên câu
# tóm tắt ở thân bài vẫn bị bắt nếu gõ một số không có trong phần viết thêm.
VIET_THEM = {"A3_luong_tu_hoa": "\\label{sec:A3-pl-that}"}
CITE = re.compile(r"~?\\cite(?:\[[^\]]*\])?\{[^}]*\}")
CAU_TRUC = re.compile(r"^\\(begin|end)\{(itemize|enumerate|center|remark|table|tabular)\}|^\\(centering|small|toprule|midrule|bottomrule)$|^\}$|^\\resizebox")


def dong(path: Path) -> list:
    if not path.exists():
        return []
    # \cite được thêm sau khi rút gọn (30/11/2026): bỏ khỏi dòng trước khi so, để việc gắn trích dẫn không bị coi là sửa nội dung
    return [CITE.sub("", l).strip() for l in path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.lstrip().startswith("%")]


def so_trong(text: str) -> set:
    text = re.sub(r"\\(ref|label|eqref)\{[^}]*\}", " ", text)
    return set(SO.findall(text))


def kiem(ten: str, chi_tiet: bool) -> bool:
    goc, than, pl = dong(DAY_DU / f"{ten}.tex"), dong(THAN / f"{ten}.tex"), dong(PHU_LUC / f"{ten}.tex")
    if not goc:
        print(f"{ten}: không có bản đầy đủ để so (mục viết sau khi rút gọn): bỏ qua"); return True
    con = Counter(than) + Counter(pl)
    mat = [l for l, n in (Counter(goc) - con).items() if not CAU_TRUC.match(l) for _ in range(n)]
    trung = [l for l in set(than) & set(pl) if len(l) >= 25 and not CAU_TRUC.match(l)]
    moi = [l for l in than if l not in set(goc)]
    moi_pl = [l for l in pl if l not in set(goc)]
    cum, so_them = SUA_CO_CHU_Y.get(ten, ((), set()))
    da_sua = [l for l in mat if any(c in l for c in cum)]
    if len(da_sua) == len(cum):
        mat = [l for l in mat if l not in da_sua]
    so_goc = so_trong("\n".join(goc)) | so_them
    if ten in VIET_THEM:
        vt = pl.index(VIET_THEM[ten]) - 1
        assert pl[vt].startswith("\\subsection"), "nhãn của phần viết thêm phải đứng ngay sau \\subsection"
        so_goc |= so_trong("\n".join(pl[vt:]))
    la = sorted({s for l in moi + moi_pl for s in so_trong(l) if s not in so_goc and not (s.isdigit() and int(s) <= 12)})
    nhan = lambda ls: set(re.findall(r"\\label\{([^}]*)\}", "\n".join(ls)))
    nhan_trung = sorted(nhan(than) & nhan(pl))
    ref_sang_pl = sorted(set(re.findall(r"\\ref\{([^}]*)\}", "\n".join(than))) & nhan(pl))
    ok = not mat and not la and not nhan_trung and not ref_sang_pl
    print(f"{'ĐẠT ' if ok else 'HỎNG'} {ten}: bản đầy đủ {len(goc)} dòng; thân bài {len(than)} (mới {len(moi)}); phụ lục {len(pl)} (mới {len(moi_pl)}); "
          f"mất {len(mat)}{f' (ngoài {len(da_sua)} dòng sửa có chủ ý)' if da_sua else ''}; trùng {len(trung)}; số lạ {la or 'không'}; nhãn trùng {nhan_trung or 'không'}; thân bài \\ref sang phụ lục {ref_sang_pl or 'không'}")
    for l in mat[:40]:
        print("     MẤT  ", l[:150])
    for l in trung[:10]:
        print("     TRÙNG", l[:150])
    if chi_tiet:
        for l in moi:
            print("     MỚI  ", l[:200])
    return ok


def main() -> None:
    ten = [a for a in sys.argv[1:] if not a.startswith("--")] or sorted(p.stem for p in THAN.glob("*.tex"))
    ket_qua = [kiem(t, "--chi-tiet" in sys.argv) for t in ten]
    sys.exit(0 if all(ket_qua) else 1)


if __name__ == "__main__":
    main()
