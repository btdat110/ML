"""Dựng BẢN RÚT GỌN của báo cáo (khoảng 45 trang): thân bài như bản chính, danh mục tài liệu khoảng 10 mục,
phụ lục chỉ gồm mục khai báo dùng AI và các bảng chính.

CÁCH DÙNG (chạy từ thư mục gốc của repo; cần lệnh tectonic để biên dịch)
  python3 tools/dung_ban_45.py            # sinh report/main_45.tex và report/ban_45/, rồi biên dịch ra report/main_45.pdf
  python3 tools/dung_ban_45.py --khong-bien-dich

Script KHÔNG sửa báo cáo chính: nó đọc report/main.tex, report/sections/, report/appendix/ rồi ghi bản sao đã biến đổi.
Sửa báo cáo chính xong thì chạy lại script này để bản rút gọn theo kịp. Bản rút gọn (main_45.tex, ban_45/) là phần báo
cáo duy nhất đưa lên GitHub; nguồn chung chỉ giữ trên máy của nhóm. Ba thứ được biến đổi (thứ ba chỉ là trình bày,
xem KHAI_BAO_THEM, HAI_DONG, COT_HEP: chữ số trong công thức cùng phông với văn bản, và tám bảng bớt bị co):

1. TRÍCH DẪN. Chỉ giữ các khóa trong GIU (tài liệu thuộc danh sách của Đề tài 12 mà báo cáo có dùng, cộng nguồn của
   hàm điểm LAC và hai nguồn dữ liệu). Lệnh \\cite tới khóa khác bị gỡ; vài câu chỉ tồn tại để dẫn nguồn thì được
   viết lại hoặc bỏ theo bảng SUA_CAU (mỗi dòng phải khớp đúng một lần, nếu không script dừng).
2. PHỤ LỤC. Chỉ giữ mục khai báo dùng AI và các bảng có nhãn trong BANG, lấy nguyên văn từ report/appendix/. Bản rút gọn phải
   tự đủ: mọi chỗ thân bài trỏ sang phụ lục được đổi thành số bảng (nếu bảng còn giữ) hoặc bị gỡ, theo bảng TRO_PHU_LUC.
"""
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
R = REPO / "report"
OUT = R / "ban_45"

GIU = {
    # thuộc danh sách tài liệu của Đề tài 12 trong danh mục bài tập lớn
    "vovk2005algorithmic", "angelopoulos2023conformal", "romano2020classification", "leviathan2023fast",
    "chen2023accelerating", "dettmers2022llmint8", "ainslie2023gqa", "mcnemar1947note",
    # nguồn của hàm điểm chính và của hai bộ dữ liệu
    "sadinle2019least", "dao2023vnhsge", "nguyen2023evaluating",
}

# (tệp, đoạn cũ, đoạn mới): câu chỉ để dẫn nguồn, viết lại cho khỏi cụt sau khi gỡ \cite
SUA_CAU = [
    ("A1_khung_danh_gia", "đã được mô tả trong~\\cite{zheng2024large}.", "đã được ghi nhận trong các nghiên cứu trước."),
    ("A3_luong_tu_hoa", "(kiểu INT8, $8$ bit, theo~\\cite{dettmers2022llmint8}; kiểu NF4, $4$ bit, theo~\\cite{dettmers2023qlora}).",
     "(kiểu INT8, $8$ bit, theo~\\cite{dettmers2022llmint8}; kiểu NF4, $4$ bit)."),
    ("B5_kv_cache", "(MHA:~\\cite{vaswani2017attention}; MQA:~\\cite{shazeer2019fast}; GQA:~\\cite{ainslie2023gqa}.)",
     "(GQA được đề xuất trong~\\cite{ainslie2023gqa}.)"),
    ("B6_mcnemar", "; cách dùng nó để so hai bộ phân loại theo~\\cite{dietterich1998approximate}.", "."),
    ("C2_luong_tu_hoa_tay", "(Ý lưu riêng trọng số ngoại lai ở độ chính xác cao có trong~\\cite{dettmers2023spqr}.)\n", ""),
    ("D5_tu_choi", "; bài toán trả lời có quyền từ chối:\n\\cite{elyaniv2010foundations,geifman2017selective}.)", ".)"),
]
# đoạn của D2 chỉ gồm hai câu dẫn nguồn: bỏ cả đoạn
BO_DOAN = [("D2_ghi_nho", "Thiên lệch theo vị trí phương án đã được mô tả trong~\\cite{zheng2024large};", "(ở đó là thứ tự các ví dụ trong bộ dữ liệu, ở đây là thứ tự phương án).\n")]

# Bảng giữ lại ở phụ lục: (tệp phụ lục, nhãn, tiêu đề nhóm)
BANG = [
    ("A1_khung_danh_gia", "tab:A1-tien-to", "Bảng bổ sung cho A1 và A3"),
    ("A3_luong_tu_hoa", "tab:A3-ca-mo-hinh", None),
    ("C4_conformal_tay", "tab:C4diem", "Bảng bổ sung cho C4"),
    ("D1_du_lieu", "tab:D1-nguon", "Bảng bổ sung cho D1 và D2"),
    ("D1_du_lieu", "tab:D1-loc", None),
    ("D2_ghi_nho", "tab:D2c-du-lieu", None),
    ("D2_ghi_nho", "tab:D2c-acc", None),
    ("D3_danh_gia", "tab:D3-cp-mon", "Bảng bổ sung cho D3 và D5"),
    ("D5_tu_choi", "tab:D5-mon", None),
]

# Bản rút gọn phải TỰ ĐỦ: mọi chỗ thân bài trỏ sang phụ lục hoặc trỏ tới một bảng còn giữ (ghi số bảng), hoặc bị gỡ.
# (tệp, đoạn cũ, đoạn mới); khoảng trắng và xuống dòng trong đoạn cũ được so khớp lỏng; mỗi dòng phải khớp đúng một lần.
TRO_PHU_LUC = [
    ("00_mo_dau", " (Phụ lục, bổ sung cho A3)", ""),
    ("00_mo_dau", "Phụ lục giữ nguyên văn các nhận xét, bảng và phép kiểm bổ sung đã rút khỏi thân bài cho vừa giới hạn trang.",
     "Phụ lục gồm mục khai báo sử dụng công cụ AI và các bảng bổ sung."),
    ("A1_khung_danh_gia", "(bảng số liệu ở Phụ lục, phần bổ sung cho A1)", "(Bảng~\\ref{tab:A1-tien-to} ở Phụ lục)"),
    ("A2_conformal", " (chi tiết ở Phụ lục, phần bổ sung cho A2)", ""),
    ("A3_luong_tu_hoa", "Đánh đổi theo cỡ nhóm và sai số theo độ sâu: xem Phụ lục, phần bổ sung cho A3.", ""),
    ("A3_luong_tu_hoa", "(bảng và cách đo ở Phụ lục, phần bổ sung cho A3)", "(Bảng~\\ref{tab:A3-ca-mo-hinh} ở Phụ lục)"),
    ("B1_conformal", " Chi tiết, các nhận xét khác và phần đối chiếu với cài đặt ở A2 nằm ở Phụ lục (phần bổ sung cho B1).", ""),
    ("B2_specdec", " Chứng minh hai ý này, tính tối ưu, điều kiện khi cài đặt và phần đối chiếu với A4 nằm ở Phụ lục (phần bổ sung cho B2).", ""),
    ("B3_tokens_per_round", " Chứng minh, các nhận xét khác và phần đối chiếu với số đo ở A4, D4 (phần số token mỗi lượt của lý thuyết đúng, phần chi phí thì không) nằm ở Phụ lục (phần bổ sung cho B3).", ""),
    ("B4_quant_error", "Mô phỏng, cách xử lý cột ngoại lai và phần đối chiếu với cài đặt ở A3 (kể cả phép kiểm cận trên từng lớp của mô hình thật) nằm ở Phụ lục (phần bổ sung cho B4).", ""),
    ("B5_kv_cache", " Bảng theo từng mô hình, ví dụ số và phần đối chiếu với số đo (chỉ Qwen3.5-4B đã được đo) nằm ở Phụ lục (phần bổ sung cho B5).", ""),
    ("B6_mcnemar", " Công thức giá trị xác suất, ví dụ và mô phỏng (số giả định), lưu ý khi áp dụng ở D3 và phần đối chiếu với cài đặt nằm ở Phụ lục (phần bổ sung cho B6).", ""),
    ("C1_bo_nho", "Phụ lục (phần bổ sung cho C1) nêu hai nhận xét:", "Hai nhận xét:"),
    ("C1_bo_nho", "và $14$; $7$; $3{,}5$ GB là", "và các mức $14$, $7$, $3{,}5$ GB là"),      # dấu chấm phẩy dễ đọc lẫn với ý
    ("C2_luong_tu_hoa_tay", "Phụ lục (phần bổ sung cho C2) nêu ba nhận xét: vì sao MSE giảm nhiều như vậy; cái giá của việc tách (phải lưu thêm giá trị ngoại lai); vì sao tách chứ không cắt.", ""),
    ("C3_tang_toc", "; chi tiết ở Phụ lục (phần bổ sung cho C3).", "."),
    ("C4_conformal_tay", "Cách lấy và bảng $20$ điểm theo từng câu (môn, thứ hạng) ở Phụ lục (phần bổ sung cho C4).",
     "Danh sách $20$ điểm theo từng câu (môn, thứ hạng): Bảng~\\ref{tab:C4diem} ở Phụ lục."),
    # ý thứ tư chỉ là tên một kết quả nằm ở phụ lục của bản đầy đủ: bỏ, còn ba nhận xét có nội dung
    ("C4_conformal_tay", "Bốn nhận xét được trình bày ở Phụ lục (phần bổ sung cho C4):", "Ba nhận xét:"),
    ("C4_conformal_tay", "; mức $\\alpha$ nhỏ hơn cần nhiều điểm hơn; và kết quả áp cùng ngưỡng cho năm câu hỏi mới liên tiếp.",
     "; và mức $\\alpha$ nhỏ hơn cần nhiều điểm hơn."),
    ("D1_du_lieu", "Bảng nguồn ở Phụ lục (phần bổ sung cho D1).", "Bảng nguồn: Bảng~\\ref{tab:D1-nguon} ở Phụ lục."),
    ("D1_du_lieu", "(bảng ở Phụ lục)", "(Bảng~\\ref{tab:D1-loc} ở Phụ lục)"),
    ("D1_du_lieu", " (cách ước lượng ở Phụ lục)", ""),
    ("D1_du_lieu", " (căn cứ của hai ngưỡng ở Phụ lục)", ""),
    ("D1_du_lieu", "Hệ quả: phân tích theo mức độ (Phụ lục, phần bổ sung cho D3) được chạy hai lần, có và không có Địa lí; nhãn PH phải đọc là", "Hệ quả: nhãn PH phải đọc là"),
    ("D1_du_lieu", "\\item Các giới hạn khác và chi tiết về tập đề 2025--2026 ở Phụ lục.", ""),
    ("D2_ghi_nho", " Chi tiết ở Phụ lục (phần bổ sung cho D2).", ""),
    ("D2_ghi_nho", "(với một giả thiết độc lập nêu ở Phụ lục)", "(với giả thiết chữ cái đáp án gốc độc lập với cách mô hình phản ứng theo vị trí)"),
    ("D2_ghi_nho", " Các điều khác và các giới hạn của phép thử ở Phụ lục.", ""),
    ("D2_ghi_nho", "; hai bảng theo từng đề ở Phụ lục.", "; hai bảng theo từng đề là Bảng~\\ref{tab:D2c-du-lieu} và Bảng~\\ref{tab:D2c-acc} ở Phụ lục."),
    ("D3_danh_gia", "bảng theo môn ở Phụ lục (phần bổ sung cho D3).", "bảng theo môn là Bảng~\\ref{tab:D3-cp-mon} ở Phụ lục."),
    ("D3_danh_gia", " Chi tiết ở Phụ lục (phần bổ sung cho D3).", ""),
    ("D4_trien_khai", " Chi tiết ở Phụ lục (phần bổ sung cho D4).", ""),
    ("D4_trien_khai", "Phép kiểm bổ sung (Phụ lục) cho thấy", "Phép kiểm bổ sung cho thấy"),
    ("D4_trien_khai", "; giới hạn đầy đủ ở Phụ lục.", "."),
    # Bảng D5-mon chỉ có Lịch sử, Địa lí và cả bộ: dẫn tới nó ở câu về Địa lí, không ở câu về các môn phủ thừa
    ("D5_tu_choi", " (bảng ở Phụ lục)", ""),
    ("D5_tu_choi", "cao hơn $\\alpha$ (dù chưa quá hai sai số chuẩn)", "cao hơn $\\alpha$ (dù chưa quá hai sai số chuẩn; Bảng~\\ref{tab:D5-mon} ở Phụ lục)"),
    ("D5_tu_choi", " Chi tiết ở Phụ lục (phần bổ sung cho D5).", ""),
]


# TRÌNH BÀY RIÊNG CỦA BẢN RÚT GỌN (nhóm chọn ngày 02/12/2026: chỉ áp dụng ở bản này; báo cáo chính giữ nguyên vì thân bài
# của nó chỉ còn dư khoảng hai dòng, mà hai sửa dưới đây làm thân bài dài thêm khoảng nửa trang).
# 1. Chữ số, dấu phẩy và dấu chấm trong công thức lấy từ phông chữ chính. fontspec mặc định để chúng ở Computer Modern cỡ
#    12pt, nên "0,82" trong công thức khác nét và nhỏ hơn "FP16" ngoài công thức. Chỉ với XeLaTeX (trình biên dịch của
#    Tectonic); với pdfLaTeX thì khối này bị bỏ qua. Lệnh \haidong{dòng 1\\dòng 2} là ô hai dòng của bảng.
KHAI_BAO_THEM = r"""% --- trình bày riêng của bản rút gọn (tools/dung_ban_45.py, KHAI_BAO_THEM) ---
\ifPDFTeX\else
  \AddToHook{begindocument/end}{%
    \mathcode`0="7030 \mathcode`1="7031 \mathcode`2="7032 \mathcode`3="7033 \mathcode`4="7034
    \mathcode`5="7035 \mathcode`6="7036 \mathcode`7="7037 \mathcode`8="7038 \mathcode`9="7039
    \mathcode`,="602C \mathcode`.="002E \mathcode`/="002F \mathcode`;="603B }
\fi
\newcommand{\haidong}[2][r]{\begin{tabular}[t]{@{}#1@{}}#2\end{tabular}}
\usepackage{array}                 % cột p{} căn trái ở bảng nguồn dữ liệu
\exhyphenpenalty=10000             % không xuống dòng ở gạch nối của tên như Qwen3.5-0.8B
\setlength{\emergencystretch}{1.5em}   % cho phép giãn thêm thay vì để dòng lố lề
\titleformat*{\paragraph}{\normalfont\normalsize\bfseries\boldmath}   % số trong tiêu đề đoạn in đậm như chữ
\makeatletter
% tiêu đề đoạn (kiểu chạy liền) đứng ngay trước một danh sách: không ngắt trang giữa tiêu đề và dòng đầu của danh sách
\pretocmd{\@trivlist}{\if@noskipsec\@beginparpenalty\@M\fi}{}{}
\makeatother
"""
#    Thêm sau lượt đọc bản in 02/12 chiều: gói fix-cm (chèn trước \documentclass) cho chữ Computer Modern trong công
#    thức đúng cỡ 13pt như chữ số (trước đó CM bị thay bằng cỡ 12pt); dấu / và ; trong công thức cũng lấy từ phông chính;
#    tiêu đề đoạn và chữ đậm có công thức thì công thức cũng đậm; tiêu đề đoạn không đứng trơ cuối trang trước danh sách.
# 2. Tám bảng ở thân bài bị \resizebox co còn 66--79% cỡ chữ: tách tiêu đề cột (và một nhãn dòng dài) thành hai dòng cho
#    bảng hẹp lại. Chỉ đổi cách xuống dòng, không đổi chữ. (tệp, đoạn cũ, đoạn mới), mỗi đoạn phải khớp đúng một lần.
HAI_DONG = [
    ("C1_bo_nho",
     "Cấu hình & Trọng số (GB) & KV cache (GB) & Tổng (GB) & Tổng (GiB) & Cache / tổng & Còn lại trong $16$ GB (GB) \\\\",
     "Cấu hình & \\haidong{Trọng số\\\\(GB)} & \\haidong{KV cache\\\\(GB)} & \\haidong{Tổng\\\\(GB)} & \\haidong{Tổng\\\\(GiB)} & "
     "\\haidong{Cache /\\\\tổng} & \\haidong{Còn lại trong\\\\$16$ GB (GB)} \\\\"),
    ("D2_ghi_nho",
     "Mô hình & Số câu & Chênh vị trí & $D$ & Khoảng tin cậy $95\\%$ & $p$ Bonf. & $|z|$ của $D$ & $|z|$ giả dược & Phát hiện được \\\\",
     "Mô hình & \\haidong{Số\\\\câu} & \\haidong{Chênh\\\\vị trí} & $D$ & \\haidong[c]{Khoảng tin cậy\\\\$95\\%$} & \\haidong{$p$\\\\Bonf.} & "
     "\\haidong{$|z|$\\\\của $D$} & \\haidong{$|z|$\\\\giả dược} & \\haidong{Phát hiện\\\\được} \\\\"),
    ("D2_ghi_nho",
     "Mô hình & $\\mathrm{acc}_{\\text{gốc}}$ & $\\mathrm{acc}_{\\text{biến thể}}$ & $\\Delta$ & Khoảng tin cậy $95\\%$ & Mất & Được & $p$ & $p$ Bonf. & Phát hiện được \\\\",
     "Mô hình & $\\mathrm{acc}_{\\text{gốc}}$ & $\\mathrm{acc}_{\\text{biến thể}}$ & $\\Delta$ & \\haidong[c]{Khoảng tin cậy\\\\$95\\%$} & Mất & Được & $p$ & "
     "\\haidong{$p$\\\\Bonf.} & \\haidong{Phát hiện\\\\được} \\\\"),
    ("D2_ghi_nho",
     "Mô hình & $n^{\\text{trước}}$ & $n^{\\text{sau}}$ & $\\mathrm{acc}_{\\text{trước}}$ & $\\mathrm{acc}_{\\text{sau}}$ & $\\Delta$ & Khoảng tin cậy $95\\%$ & $p$ & $p$ Bonf. & Phát hiện được \\\\",
     "Mô hình & $n^{\\text{trước}}$ & $n^{\\text{sau}}$ & $\\mathrm{acc}_{\\text{trước}}$ & $\\mathrm{acc}_{\\text{sau}}$ & $\\Delta$ & "
     "\\haidong[c]{Khoảng tin cậy\\\\$95\\%$} & $p$ & \\haidong{$p$\\\\Bonf.} & \\haidong{Phát hiện\\\\được} \\\\"),
    ("D3_danh_gia",
     "A & B & $n_{10}$ & $n_{01}$ & Hiệu A $-$ B & Khoảng tin cậy & $p$ Bonf. & SE ghép cặp & SE độc lập \\\\",
     "A & B & $n_{10}$ & $n_{01}$ & \\haidong{Hiệu\\\\A $-$ B} & \\haidong[c]{Khoảng\\\\tin cậy} & \\haidong{$p$\\\\Bonf.} & "
     "\\haidong{SE\\\\ghép cặp} & \\haidong{SE\\\\độc lập} \\\\"),
    ("D4_trien_khai",
     "Chế độ & Một lượt chấm (ms) & TTFT (ms) & Giải mã (ms/token) & So với FP16 & Sau khi tải (GiB) & Đỉnh khi sinh (GiB) \\\\",
     "Chế độ & \\haidong{Một lượt\\\\chấm (ms)} & \\haidong{TTFT\\\\(ms)} & \\haidong{Giải mã\\\\(ms/token)} & \\haidong{So với\\\\FP16} & "
     "\\haidong{Sau khi\\\\tải (GiB)} & \\haidong{Đỉnh khi\\\\sinh (GiB)} \\\\"),
    ("D4_trien_khai", "\nFP16, đo lại cuối phiên & ", "\n\\haidong[l]{FP16, đo lại\\\\cuối phiên} & "),
    ("D4_trien_khai",
     "Đích & $\\gamma$ & $\\hat a$ & Token mỗi vòng & $c$ & Thường (ms/token) & Speculative (ms/token) & Tăng tốc & Trùng dãy token \\\\",
     "Đích & $\\gamma$ & $\\hat a$ & \\haidong{Token\\\\mỗi vòng} & $c$ & \\haidong{Thường\\\\(ms/token)} & \\haidong{Speculative\\\\(ms/token)} & "
     "\\haidong{Tăng\\\\tốc} & \\haidong{Trùng dãy\\\\token} \\\\"),
    ("D5_tu_choi",
     "Mô hình & $\\alpha$ & $c$ & Tỉ lệ trả lời & Chính xác khi trả lời & Mốc & Sai / tổng & Lỗi tránh được & Đúng bị từ chối \\\\",
     "Mô hình & $\\alpha$ & $c$ & \\haidong{Tỉ lệ\\\\trả lời} & \\haidong{Chính xác\\\\khi trả lời} & Mốc & \\haidong{Sai /\\\\tổng} & "
     "\\haidong{Lỗi\\\\tránh được} & \\haidong{Đúng bị\\\\từ chối} \\\\"),
]
# Bảng vẫn còn co dưới 95% sau khi tách tiêu đề (vì ô dữ liệu như khoảng tin cậy mới là chỗ rộng nhất): khoảng cách giữa
# hai cột thu từ 6pt xuống 4pt. (tệp, dòng mở bảng); dòng mở bảng phải khớp đúng một lần trong tệp.
COT_HEP = [
    ("D2_ghi_nho", "\\begin{tabular}{lrrrcrrrr}"),         # Bảng D2(a)
    ("D2_ghi_nho", "\\begin{tabular}{lrrrcrrrrr}"),        # Bảng D2(b)
    ("D2_ghi_nho", "\\begin{tabular}{lrrrrrcrrr}"),        # Bảng D2(c)
    ("D3_danh_gia", "\\begin{tabular}{llrrrcrrr}"),        # McNemar
    ("D4_trien_khai", "\\begin{tabular}{lrrrrrr}"),        # độ trễ và bộ nhớ
    ("D5_tu_choi", "\\begin{tabular}{lcrrrrrrr}"),         # quy tắc từ chối
]

# Công thức hiển thị: ở bản chính có chỗ phải thu nhỏ chữ cho vừa lề; bản rút gọn còn chỗ nên tách hai dòng ở cỡ thường.
# Hai chỗ (B6, C1) bắt buộc phải tách vì với fix-cm công thức to lên đúng 13pt và tràn lề 9--11pt. (tệp, cũ, mới).
# KHÔNG tách hai công thức "Sai số" của C2: thêm hai dòng ở đó đẩy một bảng nổi sang trang sau, thân bài dài thêm
# khoảng 250pt và bản này thành 46 trang (đo 02/12/2026); chúng giữ cỡ \footnotesize như ở bản chính.
CONG_THUC = [
    ("B2_specdec",
     "\\begingroup\\footnotesize% thu nhỏ công thức cho khỏi tràn lề\n\\[\n"
     "  \\sum_{x} (p(x) - q(x))_+ \\;=\\; \\sum_{x} (q(x) - p(x))_+ \\;=\\; d_{\\mathrm{TV}}(p, q),\n  \\qquad\n"
     "  \\sum_{x} \\min\\{p(x), q(x)\\} \\;=\\; 1 - d_{\\mathrm{TV}}(p, q).\n\\]\n\\endgroup\n",
     "\\begin{gather*}\n"
     "  \\sum_{x} (p(x) - q(x))_+ \\;=\\; \\sum_{x} (q(x) - p(x))_+ \\;=\\; d_{\\mathrm{TV}}(p, q),\\\\\n"
     "  \\sum_{x} \\min\\{p(x), q(x)\\} \\;=\\; 1 - d_{\\mathrm{TV}}(p, q).\n\\end{gather*}\n"),
    # dòng chữ kết thúc bằng công thức dài này lố lề 0,7pt khi công thức đúng cỡ 13pt: đưa thành công thức hiển thị
    ("B2_specdec",
     "\\ref{lem:tv}:\n$\\Pr(\\text{chấp nhận}) = \\sum_x \\min\\{p(x), q(x)\\} = 1 - d_{\\mathrm{TV}}(p, q)$.",
     "\\ref{lem:tv}:\n\\[\\Pr(\\text{chấp nhận}) = \\sum_x \\min\\{p(x), q(x)\\} = 1 - d_{\\mathrm{TV}}(p, q).\\]"),
    ("B6_mcnemar",
     "\\[\n  \\medmuskip=3mu plus 1mu minus 2mu \\thickmuskip=4mu plus 2mu  % công thức dài: thu khoảng cách cho vừa lề\n"
     "  \\mathrm{Var}(\\hat D) = \\frac{p_{10} + p_{01} - (p_{10} - p_{01})^2}{n}\n"
     "  = \\frac{\\mathrm{acc}_A (1 - \\mathrm{acc}_A) + \\mathrm{acc}_B (1 - \\mathrm{acc}_B) - 2\\,\\mathrm{Cov}(A_i, B_i)}{n},\n\\]\n",
     "\\begin{align*}\n"
     "  \\mathrm{Var}(\\hat D) &= \\frac{p_{10} + p_{01} - (p_{10} - p_{01})^2}{n}\\\\\n"
     "  &= \\frac{\\mathrm{acc}_A (1 - \\mathrm{acc}_A) + \\mathrm{acc}_B (1 - \\mathrm{acc}_B) - 2\\,\\mathrm{Cov}(A_i, B_i)}{n},\n\\end{align*}\n"),
    ("C1_bo_nho",
     "\\[\n  M_w^{\\text{FP16}} = 7 \\times 10^{9} \\times 2 = 14 \\times 10^{9}\\ \\text{byte} = 14\\ \\text{GB},\n  \\qquad\n"
     "  M_w^{\\text{INT8}} = 7\\ \\text{GB},\n  \\qquad\n  M_w^{\\text{INT4}} = 3{,}5\\ \\text{GB}.\n\\]\n",
     "\\begin{gather*}\n  M_w^{\\text{FP16}} = 7 \\times 10^{9} \\times 2 = 14 \\times 10^{9}\\ \\text{byte} = 14\\ \\text{GB},\\\\\n"
     "  M_w^{\\text{INT8}} = 7\\ \\text{GB},\n  \\qquad\n  M_w^{\\text{INT4}} = 3{,}5\\ \\text{GB}.\n\\end{gather*}\n"),
]


# Chỗ ngắt trang xấu của riêng bản này (đo 02/12/2026; sửa báo cáo chính thì xem lại): (tệp, cũ, mới).
# - D4: hai chữ "kiểm chứng." đứng một mình đầu trang; cấm hẳn dòng lẻ (\widowpenalty) thì bản thành 46 trang, nên chỉ cho
#   trang đó dài thêm một dòng. Nếu ngắt trang đổi, lệnh này chỉ làm một trang dài thêm một dòng, không hỏng gì.
NGAT_TRANG = [
    ("D4_trien_khai", "  \\item \\textbf{Nguyên nhân bên trong phép tính",
     "  \\item \\enlargethispage{\\baselineskip}\\textbf{Nguyên nhân bên trong phép tính"),
]


# Khối chú thích đầu report/main_45.tex. Bản 45 trang và thư mục ban_45/ là phần báo cáo DUY NHẤT trên GitHub (nhóm
# chọn 02/12/2026); nguồn chung (main.tex, sections/, appendix/, bản đầy đủ trước rút gọn) chỉ giữ trên máy của nhóm.
DAU_TEP_45 = """% BÁO CÁO ĐỀ TÀI 12, BẢN NỘP: 45 trang (2 trang bìa; 38 trang đánh số từ mục lục đến hết tài liệu tham khảo; phụ lục 5 trang).
%
% BIÊN DỊCH:  cd report && tectonic main_45.tex      (hoặc Overleaf, trình biên dịch XeLaTeX)
% Cần các tệp: main_45.tex, ban_45/sections/*.tex, ban_45/phu_luc.tex, refs.bib, hinh/logo_utc.png.
%
% Tệp này và thư mục ban_45/ được SINH TỰ ĐỘNG bởi tools/dung_ban_45.py từ nguồn chung của nhóm (report/main.tex,
% report/sections/, report/appendix/), nguồn đó giữ trên máy của nhóm và không đưa lên GitHub. Đừng sửa tay: sửa nguồn
% chung rồi chạy lại script, để các test dò số và công cụ đo trang vẫn kiểm được. Script bỏ mọi dòng chú thích của
% nguồn chung (ghi chú nội bộ lúc soạn) khi sinh các tệp này.

"""


def thay_long(s: str, cu: str, moi: str, ten: str) -> str:
    """Thay đoạn cũ bằng đoạn mới, coi mọi dãy khoảng trắng (kể cả xuống dòng và thụt đầu dòng) là như nhau."""
    dau_cach = cu.startswith(" ")
    mau = r"\s+".join(re.escape(t) for t in cu.split())
    if dau_cach:
        mau = r"\s+" + mau
    tim = re.findall(mau, s)
    assert len(tim) == 1, f"{ten}: chỗ trỏ sang phụ lục phải khớp đúng một lần, thấy {len(tim)}: {cu[:60]}"
    return re.sub(mau, lambda m: moi, s)


CITE = re.compile(r"(~?)\\cite\{([^}]*)\}")


def loc_cite(text: str) -> str:
    def thay(m):
        con = [k.strip() for k in m.group(2).split(",") if k.strip() in GIU]
        return f"{m.group(1)}\\cite{{{','.join(con)}}}" if con else ""
    return CITE.sub(thay, text)


def dam_ca_cong_thuc(s: str) -> str:
    """\\textbf{...} có công thức bên trong: thêm \\boldmath để chữ số và ký hiệu cũng in đậm."""
    ra, i = [], 0
    while True:
        j = s.find("\\textbf{", i)
        if j < 0:
            return "".join(ra) + s[i:]
        k, sau = j + len("\\textbf{"), 1
        while sau:
            sau += {"{": 1, "}": -1}.get(s[k], 0) if s[k - 1] != "\\" else 0
            k += 1
        trong = s[j + len("\\textbf{"):k - 1]
        ra.append(s[i:j] + ("\\textbf{\\boldmath " + trong + "}" if "$" in trong else s[j:k]))
        i = k


def ngat_dong(s: str) -> str:
    """Không xuống dòng giữa tên Gemma 4 E2B, và không để dấu / của dãy "a / b / c" mở đầu một dòng."""
    return re.sub(r"\$\s+/\s+\$", "$~/ $", s.replace("Gemma 4 E2B", "Gemma~4~E2B"))


def bo_chu_thich(s: str) -> str:
    """Bỏ mọi dòng chỉ có chú thích LaTeX (ghi chú nội bộ lúc soạn, nhiều dòng đã cũ) khỏi bản nộp đưa lên GitHub.

    Một dòng chú thích nguyên dòng không đổi kết quả biên dịch: TeX bỏ cả dòng lẫn dấu xuống dòng của nó. Chú thích ở
    cuối một dòng có mã thì giữ dấu % và bỏ chữ sau nó, nên kết quả cũng không đổi.
    """
    s = "\n".join(l for l in s.split("\n") if not l.lstrip().startswith("%"))
    # chú thích cuối dòng: giữ dấu % (nó nuốt dấu xuống dòng, bỏ đi có thể sinh khoảng trắng), chỉ bỏ chữ sau nó
    s = re.sub(r"(?<!\\)%[^\n]*", "%", s)
    return re.sub(r"\n{3,}", "\n\n", s)


def mot_lan(s: str, cu: str, moi: str, ten: str) -> str:
    assert s.count(cu) == 1, f"{ten}: đoạn cần sửa phải khớp đúng một lần, thấy {s.count(cu)}: {cu[:60]}"
    return s.replace(cu, moi)


def main() -> None:
    (OUT / "sections").mkdir(parents=True, exist_ok=True)
    for p in sorted((R / "sections").glob("*.tex")):
        s = p.read_text(encoding="utf-8")
        for ten, cu, moi in SUA_CAU:
            if ten == p.stem:
                s = mot_lan(s, cu, moi, ten)
        for ten, dau, cuoi in BO_DOAN:
            if ten == p.stem:
                a, b = s.index(dau), s.index(cuoi) + len(cuoi)
                s = s[:a] + s[b:]
        for ten, cu, moi in TRO_PHU_LUC:
            if ten == p.stem:
                s = thay_long(s, cu, moi, ten)
        for ten, cu, moi in HAI_DONG:
            if ten == p.stem:
                s = mot_lan(s, cu, moi, ten)
        for ten, cu, moi in CONG_THUC:
            if ten == p.stem:
                s = mot_lan(s, cu, moi, ten)
        for ten, cu, moi in NGAT_TRANG:
            if ten == p.stem:
                s = mot_lan(s, cu, moi, ten)
        for ten, mo_bang in COT_HEP:
            if ten == p.stem:
                s = mot_lan(s, "\n" + mo_bang + "\n", "\n\\setlength{\\tabcolsep}{4pt}" + mo_bang + "\n", ten)
        con = [l for l in s.split("\n") if not l.lstrip().startswith("%") and re.search(r"[Pp]hụ\s+lục", l) and "Bảng~\\ref" not in l and "Phụ lục gồm" not in l]
        assert not con, f"{p.stem}: còn chỗ trỏ sang phụ lục chưa xử lý: {con[:2]}"
        (OUT / "sections" / p.name).write_text(bo_chu_thich(ngat_dong(dam_ca_cong_thuc(loc_cite(s)))), encoding="utf-8")

    # phụ lục rút gọn
    khai_bao = thay_long((R / "appendix" / "00_khai_bao_AI.tex").read_text(encoding="utf-8"),
                         "(xem các mục đối chiếu của Phần A và phần bổ sung cho Phần B)", "(xem các mục đối chiếu của Phần A)",
                         "00_khai_bao_AI")         # bản rút gọn không có phần bổ sung cho Phần B
    pl = [khai_bao]
    for tep, nhan, tieu_de in BANG:
        s = (R / "appendix" / f"{tep}.tex").read_text(encoding="utf-8")
        khoi = [m.group(0) for m in re.finditer(r"\\begin\{table\}.*?\\end\{table\}", s, re.S) if f"\\label{{{nhan}}}" in m.group(0)]
        assert len(khoi) == 1, f"không tìm thấy đúng một bảng mang nhãn {nhan}"
        dau_bang = "\\begin{table}[htbp]\n" + (f"{{\\large\\bfseries {tieu_de}\\par}}\\vspace{{8pt}}\n" if tieu_de else "")
        bang = mot_lan(loc_cite(khoi[0]), "\\begin{table}[h]\n", dau_bang, nhan)
        bang = re.sub(r"\\begin\{tabular\}\{[^\n]*", lambda m: m.group(0).replace("p{", ">{\\raggedright\\arraybackslash}p{"),
                      bang)       # cột p{} (ô chữ nhiều dòng): căn trái, không dàn đều hai bên
        pl.append(ngat_dong(bang))
    (OUT / "phu_luc.tex").write_text(bo_chu_thich("\n\n".join(pl)) + "\n", encoding="utf-8")

    # tệp chính của bản rút gọn
    m = (R / "main.tex").read_text(encoding="utf-8")
    dau = m.index("\\begin{document}")
    than = m[dau:].replace("{sections/", "{ban_45/sections/")
    than = mot_lan(than, "Phần này giữ nguyên văn các nhận xét, bảng và phép kiểm đã rút khỏi thân bài cho vừa giới hạn trang. Thân bài\nđọc được mà không cần phụ lục.\n",
                   "Phụ lục gồm mục khai báo sử dụng công cụ AI tạo sinh và các bảng bổ sung mà thân bài dẫn tới.\n"
                   "\\input{ban_45/phu_luc}\n", "main.tex")
    than = re.sub(r"\\IfFileExists\{appendix/[^}]*\}\{\\input\{appendix/[^}]*\}\}\{\}\n", "", than)
    assert "\\input{appendix/" not in than, "còn dòng nạp phụ lục đầy đủ trong bản rút gọn"
    # khối chú thích đầu main.tex nói về bản chính: thay bằng khối của bản nộp
    dong = m[:dau].split("\n")
    i = 0
    while i < len(dong) and (dong[i].startswith("%") or not dong[i].strip()):
        i += 1
    khai_bao = mot_lan("\n".join(dong[i:]), "\\documentclass", "\\RequirePackage{fix-cm}   % CM trong công thức đúng cỡ 13pt\n\\documentclass", "main.tex")
    (R / "main_45.tex").write_text(DAU_TEP_45 + bo_chu_thich(khai_bao + KHAI_BAO_THEM + than), encoding="utf-8")
    print("đã sinh report/main_45.tex và report/ban_45/")

    if "--khong-bien-dich" in sys.argv:
        return
    r = subprocess.run(["tectonic", "--keep-logs", "main_45.tex"], cwd=R, capture_output=True, text=True)
    log = (R / "main_45.log").read_text(encoding="utf-8", errors="ignore") if (R / "main_45.log").exists() else ""
    (R / "main_45.log").unlink(missing_ok=True)
    (R / "main_45.blg").unlink(missing_ok=True)
    if r.returncode:
        sys.exit("tectonic báo lỗi:\n" + r.stderr[-2000:])
    than_bai = re.findall(r"THANBAI (\d+) ([0-9.]+)pt ([0-9.]+)pt", log)
    tong = re.findall(r"Output written on .*?\((\d+) pages", log)
    canh_bao = [l for l in (r.stderr + log).split("\n") if "Overfull \\hbox" in l or "undefined" in l.lower()]
    print("thân bài (dòng THANBAI):", than_bai[-1] if than_bai else "?", "| tổng số trang:", tong[-1] if tong else "?", "| cảnh báo tràn lề/tham chiếu:", len(canh_bao))


if __name__ == "__main__":
    main()
