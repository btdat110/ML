# Datasheet – Bộ đề trắc nghiệm của Đề tài 12

> Tệp này mô tả bộ dữ liệu theo các mục thường có của một datasheet: mục đích, thành phần, quy trình thu thập và tiền xử lý, phạm vi sử dụng, phân phối và bảo trì, cách tái lập. Viết 30/11/2026.
>
> Mọi con số trong tệp này đếm từ tệp thật hoặc chép từ hai báo cáo soát ngày 29/11/2026 trong thư mục `data/`. `tests/test_report_d1.py` dò lại các số đó.
>
> Tệp này không chứa nội dung đề.

Bộ dữ liệu gồm hai tập, đều là câu trắc nghiệm bốn phương án chỉ có chữ:

- **Tập đánh giá chính:** 5 713 câu của đề thi tốt nghiệp THPT 2017–2023 (`data/processed/eval_main.jsonl`).
- **Tập đề 2025–2026:** 1 072 câu, gồm 665 câu THPT và 407 câu đánh giá năng lực (ĐGNL), ở `data/processed/sau_moc/`.

## 1. Mục đích

- **Lập để làm gì.** Bộ dữ liệu phục vụ Phần D của bài tập: đo độ chính xác của mô hình ngôn ngữ mã nguồn mở trên đề trắc nghiệm tiếng Việt, dựng tập dự đoán conformal và quy tắc từ chối trả lời, so các chế độ lượng tử hóa, và kiểm soát nhiễm dữ liệu. Đề bài yêu cầu tối thiểu 3 000 câu của kỳ thi tốt nghiệp THPT và đề minh họa đánh giá năng lực; bộ này có 6 785 câu.
- **Vì sao cần hai tập.** Tập đánh giá chính (đề 2017–2023) đủ lớn để có khoảng tin cậy hẹp, nhưng là đề công khai đã lâu, mô hình có thể đã gặp khi huấn luyện. Tập đề 2025–2026 nhỏ hơn nhiều, được lập riêng để có những câu công bố sau mốc dữ liệu huấn luyện của mô hình.
- **Ai lập.** Nhóm ba sinh viên thực hiện Đề tài 12 (tên ở trang bìa báo cáo), tháng 11/2026.
- **Nhóm không viết câu hỏi nào.** Mọi câu là câu của đề do Bộ GD&ĐT, ĐHQG-HCM và ĐHQGHN công bố. Việc của nhóm là số hóa, lọc, đối chiếu đáp án và gắn nhãn.

## 2. Thành phần

### 2.1. Các tệp

| Tệp | Nội dung | Số bản ghi |
|---|---|---|
| `data/processed/questions.jsonl` | mọi câu phân biệt của đề 2017–2023, đủ các trường | 6 244 |
| `data/processed/eval_main.jsonl` | tập đánh giá chính | 5 713 |
| `data/processed/rejects.jsonl` | dòng bị loại khi dựng, kèm lý do | 1 597 |
| `data/processed/sau_moc/questions_bo_sung.jsonl` | mọi bản ghi của đề 2025–2026, đủ các trường | 1 168 |
| `data/processed/sau_moc/eval_sau_moc.jsonl` | câu của đề 2025–2026 công bố từ năm 2025 trở đi | 562 |
| `data/processed/sau_moc/eval_doi_chung.jsonl` | câu của đề 2025–2026 công bố trong năm 2024 (nhóm đối chứng) | 510 |
| `data/processed/sau_moc/nhom.json` | đề, đợt công bố và ngày công bố của từng câu trong hai tệp trên | |

- Mỗi bản ghi là một câu trắc nghiệm bốn phương án, một đáp án đúng, chỉ có chữ. Công thức giữ dạng LaTeX.
- **Không có dữ liệu cá nhân.** Bộ dữ liệu không chứa bài làm hay thông tin của thí sinh. Phiếu gắn nhãn và phiếu soát ở `data/annotation/` chỉ ghi ký hiệu của người chấm, và không thuộc bộ dữ liệu.
- **Biến thể diễn đạt lại** của phần D2(b), do mô hình viết, nằm riêng ở `data/processed/bien_the/` và không thuộc bộ dữ liệu này.

### 2.2. Các trường của một bản ghi

Ba tệp `eval_*.jsonl` dùng cho việc chấm chỉ có tám trường:

| Trường | Ý nghĩa |
|---|---|
| `id` | mã câu, tạo từ nguồn gốc của câu, ví dụ `thpt-2023-chinhthuc-toan-101-q007` (kỳ thi, năm, loại đề, môn, mã đề, số câu) |
| `question` | đề bài; đoạn văn hoặc chỉ dẫn dùng chung của một nhóm câu được ghép vào trước |
| `options` | bốn phương án, theo thứ tự của đề |
| `answer` | chữ cái của đáp án đúng: A, B, C hoặc D |
| `subject` | môn |
| `year` | năm của kỳ thi |
| `level` | mức độ ước lượng: `CB`, `PH`, hoặc để trống (Mục 2.4) |
| `shuffle_ok` | sai nếu phương án nhắc tới vị trí của phương án khác, khi đó không được hoán vị |

Hai tệp `questions*.jsonl` giữ thêm các trường về nguồn gốc và các cờ dùng khi lọc:

- **Nguồn gốc:** `exam_type` (THPT hay đánh giá năng lực), `exam_kind` (chính thức, tham khảo, minh họa, thử nghiệm), `organizer`, `exam_code` (mã đề), `exam_round`, `qnum` (số câu), `n_exam` (số câu của đề), `section`, `published` (ngày công bố), `source`, `source_id`, `source_url`, `license`.
- **Nội dung:** `context` (đoạn văn hoặc chỉ dẫn dùng chung, để riêng), `format`.
- **Nhãn:** `level_source` (nhãn mức độ lấy từ đâu; trong bộ này chỉ có "theo vị trí" hoặc để trống).
- **Cờ lọc:** `has_image` (cần hình), `needs_atlas` (cần Atlat), `mentions_figure` (có nhắc tới hình, để người xem lại), `content_key` (mã băm nội dung, để tìm câu trùng), `dup_of`, `near_dup_of`, `cross_checked` (hai nguồn cùng ghi một đáp án), `notes`.
- Tệp của đề 2025–2026 có thêm `period`: đợt công bố 0, 1 hoặc 2 (Mục 2.6).

### 2.3. Tập đánh giá chính theo môn, năm và mức độ

| Môn | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | Tổng | CB | PH | Trống |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Toán | 172 | 81 | 170 | 269 | 274 | 190 | 79 | 1 235 | 723 | 328 | 184 |
| Vật lí | 146 | 67 | 74 | 104 | 105 | 71 | 73 | 640 | 423 | 118 | 99 |
| Hóa học | 151 | 74 | 76 | 117 | 120 | 78 | 77 | 693 | 424 | 164 | 105 |
| Sinh học | 139 | 75 | 67 | 114 | 106 | 73 | 68 | 642 | 413 | 137 | 92 |
| Lịch sử | 160 | 80 | 80 | 116 | 120 | 153 | 80 | 789 | 469 | 204 | 116 |
| Địa lí | 118 | 42 | 45 | 60 | 50 | 69 | 35 | 419 | 186 | 149 | 84 |
| Giáo dục công dân | 160 | 80 | 80 | 120 | 117 | 145 | 79 | 781 | 461 | 206 | 114 |
| Tiếng Anh | 0 | 0 | 50 | 127 | 148 | 139 | 50 | 514 | 0 | 0 | 514 |
| **Tổng** | 1 046 | 499 | 642 | 1 027 | 1 040 | 918 | 541 | 5 713 | 3 099 | 1 306 | 1 308 |

- Tiếng Anh chỉ có từ 2019, vì chỉ một trong hai nguồn có môn này. Không có đề năm 2024.
- Cả 5 713 câu là câu của đề thi tốt nghiệp THPT.

### 2.4. Nhãn mức độ và cách kiểm nhãn

Bộ GD&ĐT không công bố mức độ của từng câu. Nhãn trong bộ dữ liệu là **nhãn ước lượng theo vị trí**: câu thứ q của một đề n câu là `CB` (cơ bản) nếu q/n ≤ 0,60, là `PH` (phân hóa) nếu q/n > 0,75, còn lại để trống. Căn cứ là mô tả của báo chí và phân tích đề của giáo viên rằng đề giai đoạn này xếp câu từ dễ đến khó (các bài cụ thể ghi ở `data/sources.json`, mục `muc_do`).

- **Kết quả:** 3 099 câu CB, 1 306 câu PH, 1 308 câu để trống (514 câu Tiếng Anh và 794 câu ở vùng giữa hai ngưỡng).
- **Không gắn nhãn** cho Tiếng Anh (đề xếp theo dạng bài) và cho tập đề 2025–2026 (không có căn cứ rằng câu xếp từ dễ đến khó).
- **Kiểm bằng mẫu gắn tay.** Mẫu gồm 210 câu, rút phân tầng: bảy môn, hai mức, mỗi ô 15 câu. Phiếu không ghi năm, số câu hay nhãn vị trí. Hai người gắn nhãn độc lập.
  - Hai người trùng nhau 168/210 câu (80,0%), kappa của Cohen 0,595.
  - Nhãn vị trí khớp nhãn hai người cùng chọn ở 151/168 câu (89,9%), kappa 0,797: nhãn CB khớp 83/87, nhãn PH khớp 68/81.
  - Riêng nhãn PH của Địa lí chỉ khớp 6/12.
  - So với từng người trên cả 210 câu, nhãn vị trí khớp 82,4% và 81,4%.
- **Cách đọc:** nhãn PH nghĩa là "câu ở cuối đề", không phải mức độ khó đã được xác nhận. Mọi phân tích theo mức độ trong báo cáo được chạy hai lần, có và không có Địa lí.

### 2.5. Thống kê mô tả của tập đánh giá chính

- **Loại đề:** 3 178 câu đề chính thức, 2 015 câu đề tham khảo, 262 câu đề minh họa, 258 câu đề thử nghiệm (hai loại sau chỉ có ở năm 2017). Tính riêng từng mã đề thì có 163 đề.
- **Phân bố đáp án:** A 1 521, B 1 414, C 1 401, D 1 377. Kiểm định khi-bình phương so với phân bố đều cho χ² = 8,52 với ba bậc tự do, p = 0,036: đáp án hơi dồn về A. Một mô hình thiên về chữ A sẽ được lợi, và đây là thêm một lý do để chấm với bốn phép dịch vòng.
- **Hoán vị được:** không câu nào có phương án nhắc tới vị trí (kiểu "cả A và B"), nên cả 5 713 câu đều hoán vị được thứ tự phương án.
- **Độ dài:** đề bài, kể cả đoạn văn dùng chung, có trung vị 116 ký tự, dài nhất 2 617 ký tự. 399 câu có đoạn văn hoặc chỉ dẫn dùng chung với câu khác.

Phân bố theo môn, năm và mức độ: bảng ở Mục 2.3.

### 2.6. Tập đề 2025–2026 theo đề

| Đề | Công bố | Đợt | Số câu | Tệp |
|---|---|---|---|---|
| THPT 2025, đề tham khảo | 10/2024 | 0 | 211 | `eval_doi_chung.jsonl` |
| ĐGNL ĐHQG-HCM 2025, đề minh họa | 11/2024 | 0 | 113 | `eval_doi_chung.jsonl` |
| ĐGNL ĐHQGHN 2025, đề tham khảo | 8/2024 | 0 | 186 | `eval_doi_chung.jsonl` |
| THPT 2025, đề chính thức | 6/2025 | 1 | 228 | `eval_sau_moc.jsonl` |
| ĐGNL ĐHQG-HCM 2026, đề minh họa | 1/2026 | 1 | 108 | `eval_sau_moc.jsonl` |
| THPT 2026, đề chính thức | 6/2026 | 2 | 226 | `eval_sau_moc.jsonl` |

- Đợt công bố xếp theo hai mốc dữ liệu dùng ở D2(c): tháng 1/2025 và tháng 3/2026. Đợt 0 là trước cả hai mốc, đợt 2 là sau cả hai.
- Với đề THPT chỉ lấy Phần I, là phần trắc nghiệm bốn phương án. Tập này có môn và năm nhưng không có nhãn mức độ.
- Mỗi ô (đề, môn) chỉ có 6 đến 49 câu.

## 3. Quy trình thu thập và tiền xử lý

### 3.1. Nguồn

| Nguồn | Nội dung | Cách lấy | Đáp án | Số câu vào đánh giá |
|---|---|---|---|---|
| ViGEText_17to23 | đề của Bộ 2017–2023, bảy môn (không có Tiếng Anh), chỉ câu không cần hình | tự động, qua API của nơi lưu trữ | theo nguồn | 4 466 |
| VNHSGE | 74 đề của Bộ 2019–2023, tám môn | tự động, bằng `git` | theo nguồn | 1 247 |
| Đề tham khảo THPT 2025 | 11 đề, chỉ Phần I | gõ tay | bảng đáp án kèm đề, lấy qua bản đăng lại | 211 |
| Đề chính thức THPT 2025, 2026 | 22 đề, chỉ Phần I | gõ tay | bảng đáp án của Bộ | 454 |
| Đề ĐGNL | ĐHQG-HCM 2025, 2026 (minh họa); ĐHQGHN 2025 (tham khảo) | gõ tay | chưa tìm được đáp án chính thức; nhóm xác định | 407 |

Hai dòng đầu là tập đánh giá chính; ba dòng sau là tập đề 2025–2026. Hai bộ đầu là dữ liệu nghiên cứu đã có người số hóa: nhóm không gõ lại và không sửa câu nào trong đó.

### 3.2. Chuẩn hóa

- Mỗi câu được đưa về một dòng JSON theo lược đồ ở `src/data/schema.py`. Văn bản đưa về Unicode dựng sẵn (NFC).
- **Mã câu tạo từ nguồn gốc**, nên hai bản gõ của cùng một câu ở hai nguồn mang cùng một mã. Với đề tổ hợp (ba môn in liền 120 câu), số câu được quy về số thứ tự trong phần môn.
- **Không sửa tay.** Dòng không có đúng bốn phương án khác nhau hoặc thiếu đáp án bị loại, kèm lý do, vào `rejects.jsonl`.

### 3.3. Từ dữ liệu thô đến tập đánh giá chính

| Bước | Số dòng |
|---|---|
| Dòng đọc từ hai nguồn (ViGEText_17to23: 4 522; VNHSGE: 3 319) | 7 841 |
| bỏ: câu tự luận Ngữ văn | −30 |
| bỏ: lỗi gõ ở nguồn (không tách được bốn phương án, hai phương án giống hệt, …) | −109 |
| Bản ghi hợp lệ | 7 702 |
| bỏ: bản thứ hai của câu có ở cả hai nguồn, hai nguồn cùng đáp án | −1 394 |
| bỏ: câu hai nguồn ghi khác đáp án (32 câu, loại cả hai bản) | −64 |
| Câu phân biệt theo nguồn gốc | 6 244 |
| bỏ: câu cần hình | −256 |
| bỏ: câu Địa lí cần Atlat | −121 |
| bỏ: câu trùng nội dung với một câu khác | −154 |
| Tập đánh giá chính | 5 713 |

- **Trùng nội dung.** Các mã đề của một môn dùng chung câu hỏi và chỉ đảo thứ tự phương án. Hai câu bị coi là trùng khi đề bài và tập bốn phương án giống nhau sau khi bỏ dấu và hoa thường; chỉ giữ một bản. Có 166 câu trùng; 12 câu trong đó đã bị loại vì cần hình hoặc cần Atlat, nên bảng ghi 154. Không làm bước này thì cỡ mẫu bị thổi phồng, và cùng một câu có thể rơi vào cả tập hiệu chuẩn lẫn tập kiểm tra của conformal.
- **Gần giống.** 142 câu của tập chính giống một câu khác trên 85% (độ tương tự Jaccard của các bộ bốn ký tự). Chúng chỉ được đánh dấu, không bị loại: hai mã đề Toán thường chỉ khác con số, tức là hai câu khác nhau.
- **Câu cần hình** tập trung ở Toán (208 trong 256 câu).
- **Còn cần người xem lại:** 65 câu của tập chính có nhắc tới hình hoặc bảng nhưng không bị nguồn đánh dấu là cần hình.

### 3.4. Đối chiếu đáp án giữa hai nguồn

Hai nguồn gõ lại độc lập, nên câu có ở cả hai nguồn là dịp kiểm đáp án. Đáp án được so theo nội dung của phương án được chọn chứ không theo chữ cái, vì có nguồn xếp phương án khác thứ tự.

- Trong 1 426 câu có ở cả hai nguồn, 32 câu (2,2%) bị ghi khác đáp án. Không biết nguồn nào đúng nên cả hai bản bị loại.
- Trong tập chính, 1 390 câu (24,3%) đã qua phép đối chiếu này. **4 323 câu còn lại (75,7%) chỉ có ở một nguồn và chưa được kiểm đáp án.**
- **Ước lượng đáp án sai còn sót.** Nếu mỗi nguồn ghi sai đáp án của một câu với xác suất e, độc lập với nguồn kia, thì hai nguồn lệch nhau với xác suất xấp xỉ 2e. Từ 32/1 426 suy ra e ≈ 1,1% (khoảng 0,8% đến 1,6%), tức khoảng 50 câu trong 4 323 câu chỉ có ở một nguồn. Nếu hai nguồn cùng chép một bảng đáp án sai thì e thật lớn hơn.
- Đáp án của tập chính **chưa được so với bảng đáp án của Bộ**.

### 3.5. Điều khoản sử dụng, giấy phép và robots.txt

#### Hai bộ dữ liệu nghiên cứu (tải tự động)

| Bộ | Nơi lưu trữ | Kênh tải | Ngày tải | Giấy phép |
|---|---|---|---|---|
| ViGEText_17to23 | Hugging Face, `uitnlp/ViGEText_17to23` | API đọc dòng của nơi lưu trữ | 26/11/2026, đủ 4 522 dòng | Thẻ dữ liệu không khai báo giấy phép; tóm tắt bài báo đi kèm ghi bộ dữ liệu chỉ dùng cho nghiên cứu |
| VNHSGE | GitHub, `Xdao85/VNHSGE` | `git`, chỉ lấy các tệp `MET_*.json` | 26/11/2026, commit `04c845dc` | Kho không có tệp giấy phép |

- **Không cào trang web.** Cả hai bộ được lấy qua kênh mà nơi lưu trữ dành cho chương trình.
- **Mã tải** (`src/data/fetch.py`) kiểm robots.txt trước mỗi yêu cầu, nghỉ 2 giây giữa hai yêu cầu, gửi tên chương trình không chứa thông tin cá nhân, và ghi nhật ký gồm địa chỉ, thời điểm, mã băm của từng tệp (`data/raw/vigetext_manifest.jsonl`, `data/raw/vnhsge_manifest.jsonl`).
- **Bộ đọc robots.txt là mã tự cài**, vì robots.txt của cổng Bộ GD&ĐT dùng luật có ký tự đại diện (`Disallow: /*.pdf$`) mà thư viện chuẩn ở các bản Python cũ không hiểu. Bản tự cài được đối chiếu với thư viện chuẩn trong `tests/test_data.py`.
- **Bản chụp robots.txt** của 12 máy chủ, lấy ngày 26/11/2026, nằm ở `data/robots/2026-11-26/`.
- **Không phát hành lại.** Vì không bộ nào kèm giấy phép cho phép phát hành lại, nhóm chỉ dùng chúng trong phạm vi bài tập. `data/raw/`, `data/processed/` và `data/annotation/` không nằm trong Git; các tệp kết quả chỉ ghi mã câu và số liệu.

#### Cổng của Bộ GD&ĐT và các nguồn bị loại

- robots.txt của `moet.gov.vn` cấm chương trình tự động tải tệp PDF, nên bảng đáp án và đề trên cổng này được mở bằng trình duyệt.
- Hai trang tổng hợp đề bị loại khỏi danh sách nguồn ngày 26/11/2026: `toanmath.com` (robots.txt cấm các thư mục chứa tệp đề) và `hoatieu.vn` (máy chủ từ chối chương trình tự động).

#### Đề 2025–2026 (tải bằng trình duyệt, gõ tay)

Thành viên nhóm tải tệp đề bằng trình duyệt rồi gõ lại. Mỗi tệp trong 36 tệp gõ tay ghi địa chỉ trang (`@source_url`) và tên tệp gốc (`@source_file`). Số tệp theo máy chủ:

| Máy chủ | Loại trang | Số tệp |
|---|---|---|
| `cetqa.vnuhcm.edu.vn` | đơn vị tổ chức (ĐHQG-HCM) | 2 |
| `resource.hsa.edu.vn` | đơn vị tổ chức (ĐHQGHN) | 1 |
| `xaydungchinhsach.chinhphu.vn` | trang của Chính phủ | 5 |
| `laodong.vn` | báo điện tử | 11 |
| `nhandan.vn` | báo điện tử | 1 |
| `thuvienphapluat.vn` | trang pháp luật | 1 |
| `vietjack.com` | trang luyện thi | 7 |
| `prepmoon.com` | trang luyện thi | 4 |
| `loigiaihay.com` | trang luyện thi | 2 |
| `scribd.com` | trang chia sẻ tài liệu | 1 |
| `diemthi.giaphugroup.com` | chưa phân loại | 1 |

Những điều phải nói rõ:

- **Chỉ ba đề ĐGNL lấy từ trang của đơn vị tổ chức.** Đề THPT lấy từ các trang đăng lại tệp đề của Bộ, không phải từ cổng của Bộ.
- **Sổ nguồn chưa khớp thực tế.** `data/sources.json` (ghi ngày 26/11/2026) xếp `vietjack.com` và các trang luyện thi vào mục "không dùng"; các tệp gõ tay về sau lại ghi nguồn ở chính các trang này. Sổ nguồn chưa được cập nhật.
- **robots.txt của các máy chủ trong bảng trên chưa được lưu lại**, trừ `xaydungchinhsach.chinhphu.vn` và `thuvienphapluat.vn`.
- **Bảng đáp án của đề tham khảo THPT 2025** lấy từ bản đăng lại trên trang pháp luật, báo và trang luyện thi (địa chỉ ghi ở dòng `@rem` của từng tệp), chưa so với bản trên cổng của Bộ.
- **Để soát lời đề**, ngày 29/11/2026 chín tệp PDF đề đúng mã được tải từ `static.prepmoon.com`. Chúng chỉ dùng để đối chiếu và không nằm trong bộ dữ liệu.

- **Ngày truy cập từng trang không được ghi lại.** Khi tải đề, nhóm không ghi ngày truy cập; chỉ biết 36 tệp gõ tay hoàn tất ngày 29/11/2026.
- **Nhóm chưa đọc điều khoản sử dụng của các trang luyện thi và trang chia sẻ tài liệu** (`vietjack.com`, `prepmoon.com`, `loigiaihay.com`, `scribd.com`), nên chưa biết các trang này cho phép dùng lại nội dung tới đâu. Đây là một giới hạn về tuân thủ của tập đề 2025–2026; tập này chỉ dùng trong bài tập và không được phát hành lại (Mục 5).

### 3.6. Các lớp kiểm của tập đề 2025–2026

Nhóm gõ lại 36 tệp đề: 11 đề tham khảo THPT 2025, 11 đề chính thức THPT 2025, 11 đề chính thức THPT 2026 và 3 đề ĐGNL. Trong 1 191 câu đã gõ, 23 câu bị gác lại bằng dòng `@skip`, còn 1 168 bản ghi; loại tiếp 96 câu cần hình, còn 1 072 câu. Gõ tay dễ sai hơn dùng dữ liệu có sẵn, nên tập này qua năm lớp kiểm.

1. **Định dạng.** `python3 -m src.data.check_manual` chạy trên từng tệp. Nó báo lỗi khi một câu không đủ bốn phương án khác nhau, thiếu đáp án, hoặc đề thiếu ngày công bố ghi tới tháng; nó cảnh báo khi nhảy số câu hoặc khi câu nhắc tới hình mà chưa đánh dấu cần hình. Cả 36 tệp không còn lỗi.
2. **Đáp án của 22 đề chính thức** được so từng ô với bảng đáp án Bộ công bố, đúng mã đề: khớp 488/488 câu (244 câu của năm 2025 và 244 câu của năm 2026, tính cả câu cần hình).
3. **Lời đề** được so từng câu với ảnh hoặc tệp PDF của đề gốc đúng mã:

   | Nhóm đề | Số đề đã so | Còn lại |
   |---|---|---|
   | THPT 2026 chính thức | 11/11 | |
   | THPT 2025 tham khảo | 11/11 | |
   | THPT 2025 chính thức | 9/11 | Giáo dục kinh tế và pháp luật mã 1037 (24 câu) và Sinh học mã 0439 (15 câu): chưa tìm được đề gốc đúng mã |
   | ĐGNL (3 đề) | chưa so theo cách này | |

   Tính theo câu vào đánh giá: 626 trong 665 câu THPT đã so, 39 câu chưa.
4. **Giải độc lập.** Mỗi câu được một trợ lý AI giải mà không cho xem đáp án; trợ lý này không thuộc ba mô hình được đánh giá. Ở lượt đầu, lời giải khớp đáp án 660/665 câu THPT. Cả 5 chỗ lệch được lần ra là lỗi gõ lời đề chứ không phải lỗi đáp án, và đã sửa theo đề gốc. Sau mỗi đợt sửa, các câu vừa đổi được giải lại: khớp 60/60, 43/43, 126/126 và 71/71.

   Trợ lý đó là Claude của Anthropic, dùng qua Claude Code. Theo nhật ký các phiên làm việc ngày 28–29/11/2026, mô hình là Claude Fable 5.2 và Claude Opus 5.5; một số bước phụ dùng Claude Sonnet 5.5 và Claude Haiku 5.5. Nhóm không dùng trợ lý AI nào khác cho việc gõ và soát đề.
5. **Đáp án ĐGNL.** Nhóm không tìm được đáp án do đơn vị tổ chức công bố, nên điểm xuất phát là bảng đáp án tham khảo trên trang luyện thi và trang pháp luật. Mỗi câu lệch giữa bảng đó và lời giải độc lập được giải thêm ba lần.
   - **6 đáp án được đổi**, đều ở đề ĐHQG-HCM 2025 (câu 16, 35, 66, 67, 87, 111) và đều là câu có lời giải khách quan (tính toán, ngữ pháp, dữ kiện tra cứu được) mà cả bốn lần giải trùng nhau.
   - **16 câu không xác định được đáp án thì gác lại:** 6 câu của đề ĐHQG-HCM 2025, 5 câu của đề ĐHQG-HCM 2026, 5 câu của đề ĐHQGHN 2025. Lý do ghi ở dòng `@skip` của từng câu (hai phương án cùng bảo vệ được, đề thiếu dữ kiện, hoặc câu đọc hiểu mà lời giải lệch bảng tham khảo).
   - **Với câu đọc hiểu và cảm thụ, đáp án không được đổi theo lời giải của trợ lý.** Làm vậy sẽ làm bộ đề thiên về chính các mô hình ngôn ngữ.

Bảy câu còn lại trong 23 câu gác lại: 5 câu của đề tham khảo THPT 2025 có phương án là hình, và 2 câu của đề ĐHQG-HCM 2026 lặp lại câu của đề 2025.

Còn mở: câu 16 của đề Sinh học mã 0439 có cách đánh số gợi ý đề gốc có hình phả hệ, chưa đối chiếu được.

Chi tiết từng lần sửa ghi trong hai báo cáo soát của nhóm ngày 29/11/2026 (giữ trên máy của nhóm, không đưa lên kho).

## 4. Phạm vi sử dụng

**Đã dùng cho:** mọi kết quả của Phần D trong báo cáo. Tập đánh giá chính dùng ở D2(a), D2(b), D3, D4, D5; tập đề 2025–2026 chỉ dùng ở D2(c).

**Dùng được cho:** đánh giá mô hình ngôn ngữ trên câu trắc nghiệm tiếng Việt bốn phương án, trong phạm vi nghiên cứu và học tập, bởi người đã có quyền dùng hai bộ dữ liệu nguồn.

**Không nên dùng cho:**

- **Làm bảng đáp án chuẩn.** Ba phần tư số câu của tập chính chưa được kiểm đáp án (Mục 3.4); đáp án ĐGNL do nhóm xác định; đáp án đề tham khảo 2025 lấy từ bản đăng lại.
- **Kết luận về cả đề thi.** Câu cần hình và câu cần Atlat đã bị loại, nên bộ đề thiếu phần đồ thị, hình học có hình của Toán và phần Atlat của Địa lí; không có đề 2024; không có Tiếng Anh trước 2019. Điểm của một mô hình trên bộ này không phải điểm thi của nó.
- **Coi nhãn mức độ là độ khó thật.** Nhãn là ước lượng theo vị trí (Mục 2.4).
- **Huấn luyện hoặc tinh chỉnh mô hình.** Làm vậy sẽ làm hỏng chính mục đích đánh giá, và hai bộ dữ liệu nguồn không cho phép phát hành lại.
- **Coi tập đề 2025–2026 là tập "sạch" đủ lớn.** Tập này nhỏ, 39 câu THPT chưa so được với đề gốc, và đáp án ĐGNL không phải đáp án chính thức. Với hai mô hình Qwen3.5, mốc dữ liệu chỉ biết cận trên.
- **So độ khó giữa các năm hoặc giữa hai tập.** Tập hợp câu còn lại sau khi lọc khác nhau theo năm và theo môn.

**Điều người dùng cần biết thêm:** đề 2017–2023 là đề công khai, có nhiều bản đăng lại trên mạng. Báo cáo (mục D2) không tìm thấy dấu hiệu ghi nhớ ở ba mô hình đã thử, với độ nhạy có giới hạn; điều đó không bảo đảm cho mô hình khác.

## 5. Phân phối và bảo trì

- **Không phát hành.** Hai bộ dữ liệu nguồn không kèm giấy phép cho phép phát hành lại, và đề 2025–2026 lấy từ nhiều trang có điều khoản riêng (Mục 3.5). `data/raw/`, `data/processed/` và `data/annotation/` vì vậy không nằm trong Git. Kho mã chỉ chứa mã tải và mã dựng lại, tệp này, sổ nguồn `data/sources.json`, bản chụp robots.txt và mẫu gõ đề.
- **Nơi lưu.** Nhóm giữ dữ liệu trên máy của thành viên và trong thư mục Google Drive của nhóm (`MyDrive/de-tai-12/data/`), nơi các notebook đọc.
- **Tệp kết quả không chứa nội dung đề.** Các tệp trong `results/` chỉ ghi mã câu và số liệu.
- **Tập đánh giá chính đã đóng băng.** Mọi kết quả đã chấm gắn với đúng một tệp qua mã băm (Mục 6). Lỗi phát hiện sau ngày dựng không được sửa vào tệp này; chúng được ghi thành giới hạn (Mục 3.3, 3.4) để các con số trong báo cáo vẫn truy được về đúng dữ liệu đã chấm.
- **Sửa đề gõ tay.** Mỗi lần sửa một tệp trong `data/raw/manual/` thêm một dòng `@rem` ghi ngày và nội dung sửa; từng đợt sửa có báo cáo trong `data/` (hai tệp nêu ở cuối Mục 3.6). Sau khi sửa, các câu vừa đổi được giải lại độc lập và tệp được dựng lại bằng `src.data.after_cutoff`.
- **Việc còn mở** khi viết tệp này: điều khoản sử dụng của các trang luyện thi và trang chia sẻ tài liệu chưa được đọc (Mục 3.5); sổ nguồn chưa khớp nguồn thật của 36 tệp gõ tay; robots.txt của phần lớn máy chủ ở Mục 3.5 chưa được lưu; 39 câu THPT và ba đề ĐGNL chưa so với đề gốc; bản `data/raw/manual` trên Drive còn 31 tệp cũ (Mục 6).

## 6. Tái lập

Dữ liệu thô và tệp đã dựng không nằm trong Git. Dựng lại theo thứ tự:

```bash
python3 -m src.data.fetch vigetext --raw data/raw
python3 -m src.data.fetch vnhsge --raw data/raw
python3 -m src.data.check_manual data/raw/manual/*.txt
python3 -m src.data.build --raw data/raw --out data/processed
python3 -m src.data.after_cutoff --raw data/raw --base data/processed --out data/processed/sau_moc
```

- **Lệnh `build` ghi đè `eval_main.jsonl`.** Mọi kết quả đã chấm gắn với đúng tệp 5 713 câu hiện có; thêm đề mới rồi dựng lại vào cùng thư mục sẽ làm đổi thứ tự xáo cố định của bộ câu. Vì vậy đề 2025–2026 được dựng thành tệp riêng bằng `after_cutoff`.
- **`after_cutoff` chỉ đọc tập chính.** Nó từ chối ghi nếu dữ liệu thô không còn tái tạo được đúng từng dòng của `eval_main.jsonl`.
- **Tệp kê khai** `manifest.json` ghi mã băm SHA-256 của từng tệp đầu vào và đầu ra.

| Tệp | Dựng lúc (UTC) | SHA-256 |
|---|---|---|
| `data/processed/eval_main.jsonl` | 26/11/2026 09:16 | `0e881523f6d2316596094e9879a7c4fff604b06ed7bb0d6604c9f31dbb3aa420` |
| `data/processed/sau_moc/eval_sau_moc.jsonl` | 29/11/2026 15:12 | `8feb49f3d9e1024da7bccbd488823dbe016c50268eb8f5420a09d058d5f07de3` |
| `data/processed/sau_moc/eval_doi_chung.jsonl` | 29/11/2026 15:12 | `b12da9c5382c3124e47acef0838cbd50fa34dc99708b0994576813c3d6255d5a` |

- **Truy ngược từ kết quả về dữ liệu.** Mã băm của `eval_main.jsonl` được ghi trong tệp trạng thái của lượt chấm chính (trường `data_sha256`) và trong tệp tổng hợp của D2(c).
- **Mẫu gắn nhãn mức độ** được rút lại bằng `python3 -m src.data.levels sample` (mỗi ô 15 câu, seed 12) và chấm bằng `python3 -m src.data.levels score`.
- **Lưu ý:** bản `data/raw/manual` trên Google Drive của nhóm còn 31 tệp ở trạng thái trước các lần sửa ngày 29/11/2026; mã băm trong `manifest.json` của `sau_moc` là của bản đã sửa.

Kiểm nhanh cả mục này bằng một lệnh: `python3 tai_lap.py du-lieu --dung-lai` so mã băm của ba tệp trong bảng trên, rồi dựng lại hai tệp của đề 2025–2026 từ `data/raw` vào một thư mục tạm và so từng byte (không ghi gì vào `data/processed`).
