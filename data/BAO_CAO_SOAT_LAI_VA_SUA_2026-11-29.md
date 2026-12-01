# Soát lại và sửa 36 tệp gõ tay (chiều 29/11/2026)

Tiếp theo [BAO_CAO_SUA_GOI_LAN_3_2026-11-29.md](BAO_CAO_SUA_GOI_LAN_3_2026-11-29.md) (bản sửa lúc 01:36).
Số câu ghi trong báo cáo là số câu in trên đề.

- **Bản đã sửa:** `data/raw/manual/`. Bốn đợt trong ngày: chiều (Mục 3–6), tối (Mục 8), đêm (Mục 9), khuya (Mục 10). Mỗi tệp đổi có dòng `@rem: 29/11/2026 (chiều)`, `(tối)`, `(đêm)` hoặc `(khuya)`.
- **Số liệu mới nhất ở Mục 10.4.** Các mục trước ghi lại tình trạng tại thời điểm của từng đợt.
- **Bản trên Drive** (`data/raw/manual`) vẫn là bản 01:36, chưa có các sửa đổi này (31 trong 36 tệp nay khác bản trên Drive).
- **`data/processed` chưa dựng lại.**

## 1. Vì sao phải soát lại

Bản 01:36 qua được bộ kiểm tra và khớp bảng đáp án của Bộ 488/488, nhưng hai phép kiểm đó không nhìn thấy câu gõ sai nội dung. Lần này làm thêm hai việc:

1. **Giải mù 665 câu THPT** vào đánh giá chính (người giải không thấy đáp án): khớp 660/665. Bốn câu lệch là do nội dung gõ sai, một câu (Địa tham khảo câu 15) có hai phương án đều bảo vệ được.
2. **So lời đề với ảnh đề gốc** của ba đề 2026 gõ từ ảnh chụp: Sinh 0401 (18 câu), Tin 0525 (24 câu), KTPL 1001 (24 câu), từng câu một.

## 2. Kết quả sau khi sửa

- `check_manual`: 36/36 tệp không lỗi.
- Dựng thử (thư mục tạm): 1 070 câu gõ tay vào đánh giá chính (trước là 1 072; hai câu chuyển `@skip`). 5 713 câu cũ giữ nguyên từng dòng.
- Sau mốc: Gemma 560 câu (trước 562), Qwen 226 câu (không đổi).
- 49 bản ghi đổi nội dung, không bản ghi nào đổi đáp án.
- Giải mù lại 60 câu của ba đề 2026 sau khi sửa: xem Mục 6.

## 3. Ba đề 2026 đã soát từng câu theo ảnh đề gốc

Ảnh đề: trang ghi ở `@source_url` của từng tệp (vietjack), đúng mã đề.

### Sinh học 0401 (8 câu sửa)
| Câu | Sửa |
|---|---|
| 3 | Phương án A, B, D gõ sai chỉ số allele. Theo bản gõ cũ thì D mới đúng, trái bảng Bộ (B) |
| 17 | Xóa một câu không có trong đề ("Thí nghiệm cho thấy… mào đỏ…"); "DC" thành "ĐC" |
| 2, 7, 8, 14, 16, 18 | Vài từ bị thêm, bớt hoặc đổi ("vị trí", "loài/loại", "sau đây", "Bắc cực", "nương (rẫy)", "sử dụng/dùng") |

### Tin học 0525 (14 câu sửa)
| Câu | Sửa |
|---|---|
| 16 | Phương án B, C, D gõ sai. Theo bản gõ cũ không có phương án đúng; bảng Bộ ghi B |
| 10, 11, 20, 22 | Đề bài bị viết lại khác đề (câu 22 đổi hẳn đối tượng hỏi; câu 10 thiếu cột "Giá vé") |
| 7 | Phương án B bị thay bằng một câu gần trùng phương án D |
| 14 | Thiếu "liền nhau màu đen"; phương án A và D đổi chỗ |
| 12 | Bản C++ thiếu ngoặc của vòng lặp trong và thừa dòng `cout` |
| 1, 5, 6, 8, 15, 19 | Thiếu thẻ `html`/`head`, thiếu "đoạn", vài từ trong phương án |

### KTPL 1001 (14 câu sửa)
Ảnh chụp nghiêng, có chữ viết tay. Bản gõ cũ viết lại nhiều câu theo ý, đáp án vẫn giữ nên giải mù không phát hiện được.

| Câu | Sửa |
|---|---|
| 12 | Đề hỏi "thi hành pháp luật", bản cũ gõ "hành vi hợp pháp" (thành nhiều phương án đúng); phương án C |
| 13 | Đề bài bị cắt cụt; phương án B, C (C bị đổi "giảm" thành "tăng") |
| 14, 15 | Đoạn thông tin sai một câu; đề bài câu 14, phương án 14 A, 14 B, 15 D |
| 16 | Đề bài và phương án A, B, C |
| 6, 7, 17, 20, 24 | Đề bài (câu 24 "quyền sử dụng tài sản" bị gõ thành "quyền sử dụng đất") |
| 8, 9, 18, 21 | Phương án 8 C, 9 D, 18 B, 18 C, 21 B, 21 D |

Chưa phân biệt được "hàng tháng" hay "hằng tháng" trên ảnh (câu 2, 6, đoạn thông tin 4–5): giữ "hằng tháng".

## 4. Hai câu 2025 chuyển `@skip` (chưa có đề gốc đúng mã)

| Câu | Theo lời đang gõ | Bảng Bộ | Ghi chú |
|---|---|---|---|
| Hóa 0338 câu 13 | A (3 carbocation) | B | Ảnh mã 0314 có bộ tiểu phân khác: câu có biến thể theo mã |
| Tin 0501 câu 15 | A (xanh lá cây, in đậm) | B | Ảnh một mã khác dùng `#mau` và `.mau`; "maub" nhiều khả năng là lỗi nhận dạng chữ |

Khi có đề gốc mã 0338 và 0501: sửa nội dung rồi bỏ dòng `@skip`.

**Cập nhật (đợt khuya, Mục 10):** đã có tệp PDF đề đúng mã; cả hai câu đã sửa theo đề và bỏ `@skip`, đáp án của Bộ (B và B) khớp nội dung đề.

## 5. Sửa nhỏ

- **Tin 0501 câu 7, 11:** xóa thẻ rác `<escape>…</escape>` ở tám phương án.
- **Tiếng Anh tham khảo:** lỗi nhận dạng chữ ở câu 24 ("extinet", "paragraph |"), câu 34 B ("ahigher"), câu 37 C ("publie").
- **Ba bảng ĐGNL** gõ lại theo quy ước ` | `, số liệu giữ nguyên: HCM 2025 ngữ cảnh câu 99–102 và 109–111; HSA câu 101.

## 6. Giải mù lại sau khi sửa

Một lượt giải mù mới trên 60 câu vào đánh giá chính của ba đề đã sửa: khớp bảng đáp án 60/60 (Sinh 0401 12/12, Tin 0525 24/24, KTPL 1001 24/24). Không câu nào bị báo thiếu dữ kiện, không có hoặc có hai phương án đúng. Hai chỗ người giải thấy lạ đều đúng như ảnh đề gốc: "đậu Ps" (Sinh câu 4) và "chống phá giá" (KTPL câu 18 B).

## 7. Chưa làm, cần nhóm hoặc cần đề gốc

- ~~Hai câu Tiếng Anh 1101 (2025) hỏi "underlined sentence" mà bài đọc mất gạch chân: câu 10, 24.~~ Đã sửa ở đợt khuya (Mục 10). (1116 câu 25 sửa ở đợt tối; tham khảo câu 27, 38 sửa ở đợt đêm, Mục 9.)
- **Đề chính thức 2025:** 9/11 đề đã so với đề gốc đúng mã (Toán 0119 ở đợt đêm, tám đề khác ở đợt khuya, Mục 10). **Còn GDKTPL 1037 và Sinh 0439 chưa có nguồn đúng mã** (42 câu in trên đề, 39 câu vào đánh giá chính). Các chỗ giải mù từng báo nghi gõ sai: Địa 0901 câu 16 và Công nghệ 0735 câu 16 đúng là gõ sai, đã sửa (Mục 10); Địa 0921 câu 8 D đã sửa ở đợt tối; Hóa 0338 câu 16 phương án B, C (cấu hình electron viết lạ) đúng như đề in; còn Sinh 0439 câu 2 phương án A chưa kiểm được.
- **Mã Python mất thụt lề khi dựng** (`normalize.py` dòng 48 cắt khoảng trắng đầu dòng): ảnh hưởng Tin 0525 câu 8, 12, 16, cả ba đều có bản C++ đi kèm. Không sửa được bằng cách bỏ hẳn bước cắt: thử trong thư mục tạm thì 38 trong 5 713 câu cũ đổi nội dung.
- Các mục còn mở từ báo cáo trước: Sinh 0439 câu 16 (nghi có hình phả hệ); 16 câu ĐGNL đang `@skip` vì chưa có đáp án chính thức.

## 8. Đợt tối: so nốt 156 câu còn lại của THPT 2026

So từng câu với ảnh hoặc tệp PDF đề gốc đúng mã. Đáp án không đổi ở câu nào.

| Đề | Câu vào đánh giá chính | Nguồn đối chiếu | Kết quả |
|---|---:|---|---|
| Lịch sử 0801 | 24 | ảnh đề, vietjack | Khớp từng chữ cả 24 câu |
| Địa lí 0921 | 17 | ảnh đề, vietjack | Sửa câu 8 D ("cần nhiệt" thành "cận nhiệt"), câu 14 ("tác động" thành "tình trạng"); thêm dòng nguồn số liệu ở câu 10 |
| Công nghệ 0734 | 24 | ảnh đề, vietjack | Sửa câu 17 (thiếu chữ "thấy"); 23 câu khớp |
| Hóa học 0301 | 16 | ảnh đề, vietjack | Sửa đoạn thông tin câu 8–9 (hai cụm từ) và công thức Lys ở câu 16 |
| Vật lí 0214 | 18 | ảnh đề, xaydungchinhsach.chinhphu.vn | Sửa câu 7 B (thừa "cường độ"), câu 13 C ("không thay đổi" thành "không đổi") |
| Tiếng Anh 1116 | 40 | ảnh đề, xaydungchinhsach.chinhphu.vn | Xem dưới |
| Công nghệ 0601 | 17 | tệp PDF đề mã 0601 tải từ prepmoon.com (và bản chữ của trang) | Khớp từng chữ cả 24 câu |

**Tiếng Anh 1116** (lời câu hỏi và phương án khớp, trừ một từ; lỗi nằm ở cách trình bày bài đọc):
- Thêm dòng chỉ dẫn của câu 1–5, bản cũ không có.
- Chia lại đoạn của ba bài đọc đúng như đề: bài 6–10 có 3 đoạn; bài 11–20 và 21–28 có 4 đoạn. Bản cũ ngắt thành 5–6 dòng nên các câu hỏi "in paragraph N" trỏ lệch đoạn.
- Gạch chân câu được hỏi ở câu 25.
- "Your project includes" thành "Our project includes" (bài 29–34); "note-taking" thành "notetaking" (câu 21 C); dòng nguồn của bài 21–28.

Ngoài ra Địa 0921 câu 4 (có cờ hình, ngoài đánh giá chính) được sửa "Cho biểu đồ sau:" và thêm dòng nguồn.

**Sau đợt tối:** `check_manual` 36/36; dựng thử vẫn 1 070 câu gõ tay vào đánh giá chính, 5 713 câu cũ giữ nguyên từng dòng; sau mốc Gemma 560, Qwen 226; 44 bản ghi đổi nội dung, không bản ghi nào đổi đáp án. Giải mù lại 43 câu vừa đổi (trong đánh giá chính): khớp bảng đáp án 43/43.

**Tập sau mốc của Qwen (226 câu THPT 2026) hiện nay:** cả 226 câu đã so từng câu với đề gốc đúng mã (ảnh đề hoặc tệp PDF đề; Toán 0102 so ngày 27/11).

## 9. Đợt đêm: đề tham khảo 2025 và đề chính thức 2025

### 9.1. Đề tham khảo 2025: 10/11 đề đã so từng câu với ảnh đề gốc

Nguồn ảnh: bài đăng đề tham khảo của xaydungchinhsach.chinhphu.vn (Sử, GDKTPL, Địa, Hóa, Tin, Tiếng Anh, Vật lí câu 18) và bản scan trong thư mục `REPORTS/evidence_lan30` của gói lần 31 (Toán, Vật lí, Sinh, Công nghệ công nghiệp). Mỗi đề do một lượt đọc ảnh riêng so từng câu; kết quả được đối chứng với bản chữ của cùng đề trên prepmoon.com, chỗ hai nguồn nói khác nhau thì tôi tự xem lại ảnh. Đáp án không đổi ở câu nào.

| Đề tham khảo | Kết quả |
|---|---|
| Tiếng Anh | **Nặng nhất.** Bài đọc bị viết lại ở 8 chỗ ("that’s all going to change", "One month later", "Innovation Champion", "humanlike robot", "reduces air quality"…), thiếu một câu mở đầu đoạn, thiếu dòng chỉ dẫn câu 13–17 và 9 dòng nguồn, thừa dòng "The correct arrangement is:" ở 4 câu, mất chỗ trống ở câu 24, 26, 33, mất gạch chân ở 8 câu. Phương án của 40 câu khớp |
| Địa lí | Câu 15 A gõ "ngày càng tăng", đề in "ngày càng giảm" (bản cũ làm câu có hai phương án đúng); câu 4 B "cảng"; dấu câu ở 5 câu |
| Công nghệ công nghiệp | Câu 16: đề bài bị viết lại và bốn phương án là hình bị gọi tên thành chữ; trả lời đề gốc và chuyển `@skip`. Câu 6: bốn phương án, D thừa "là" |
| Sinh học | Câu 3 "đuôi chó" (đề: "đuôi chồn"); câu 6 thừa "nào sau đây?"; câu 10 đề in "alternaflora" |
| Tin học | Câu 1 thừa "phải"; câu 3 D; câu 17 đoạn HTML; câu 18 tiêu đề cột |
| Hóa học | Thiếu câu dẫn của bảng thế điện cực (ngữ cảnh 17–18); dấu câu ở 5 câu |
| Vật lí | Ngữ cảnh câu 3–4 "Dùng" (đề: "Sử dụng"); câu 17 D "chặn" (đề: "chắn"); câu 8 thừa gạch chéo ngược; dấu câu |
| GDKTPL | Câu 12 A ("đ" thay vì "đồng"); dòng chỉ dẫn và đoạn thông tin câu 22–24 |
| Lịch sử | Câu 13 C: đề in "vụ trụ" (lỗi in của đề), bản cũ tự sửa thành "vũ trụ"; trả lại như đề kèm `@note`. Dấu câu ở 2 câu |
| Toán | Lời đề, số liệu, phương án khớp; chỉ thêm một dấu chấm nhân ở câu 1 D |
| Công nghệ nông nghiệp | Đợt đêm chưa so (chỉ có tệp PDF); **đã so ở đợt khuya, Mục 10** |

Ngoài ra đã nối 21 chỗ đề bài bị ngắt dòng giữa câu, và bỏ các dấu vết markdown không có trên đề (dấu `, hàng rào ```, dòng kẻ bảng `|---|`) ở 7 tệp.

**Đính chính:** ở Mục 7 (bản trước) tôi ghi hai bài đọc của đề Tiếng Anh tham khảo ngắt đoạn sai. Điều đó không đúng: phép đếm khi ấy tính nhầm dòng chỉ dẫn là một đoạn; theo ảnh đề, cả hai bài ngắt đúng 4 đoạn.

### 9.2. Đề chính thức 2025: mới so được 1/11 đề theo ảnh (tình trạng cuối đợt đêm; xem tiếp Mục 10)

- **Toán 0119:** so với ảnh đề mã 0119 trên nhandan.vn, khớp cả 12 câu.
- **Chín đề khác** (Sử 0802, Địa 0901, Vật lí 0201, Tiếng Anh 1101, Hóa 0338, Tin 0501, Công nghệ 0625, Công nghệ nông nghiệp 0735, và đề tham khảo Công nghệ nông nghiệp): không tìm được ảnh đề đúng mã để xem trên web. prepmoon.com có tệp PDF đề đúng mã (1,7–2,8 MB mỗi tệp) nhưng phải tải về.
- **GDKTPL 1037 và Sinh 0439:** chưa tìm được nguồn nào đúng mã. Thử so với mã khác cùng môn thì nhiều câu là biến thể khác nhau, không dùng được.

**Bản chữ trên prepmoon.com không đủ tin để sửa theo.** Nó chỉ ra đúng nhiều chỗ lệch thật, nhưng cũng có lỗi riêng, đã kiểm bằng ảnh: bỏ sót chữ "được" (Sử tham khảo câu 3), ghi "hình dưới" trong khi đề in "hình bên" (Toán 0119 câu 2, 3), ghi "hydroxy" trong khi đề in "hydroxyl" (Hóa tham khảo câu 15). Vì vậy các chỗ dưới đây mới là **nghi lệch, chưa sửa**, chờ tệp PDF:

| Tệp | Chỗ nghi lệch (tệp gõ tay → bản chữ đúng mã) |
|---|---|
| Hóa 0338 câu 13 (đang `@skip`) | Bộ tiểu phân: bản chữ có một gốc tự do •CH3 và một carbanion, tức 2 carbocation, khớp đáp án B của Bộ |
| Tin 0501 câu 15 (đang `@skip`) | Bản chữ: `.mau{…}`, `#mau{…}`, thẻ `<p id="mau">`, cho "màu vàng, in nghiêng", khớp đáp án B của Bộ |
| Địa 0901 | Câu 6 D "chuyển canh" → "chuyên canh"; câu 16 "miền núi và Đồng bằng Bắc Bộ" → "miền Bắc và Đông Bắc Bắc Bộ"; câu 1 lời dẫn biểu đồ và dòng nguồn |
| Sử 0802 | Câu 12 C "kì nguyên" → "kỉ nguyên" |
| Tin 0501 | Câu 4 D thiếu "X-quang"; câu 21 số ô `<th>`; câu 23 thiếu "đối"; câu 24 thiếu "chính" |
| Công nghệ 0625 | Câu 5 C "Ampere" → "Ampe"; câu 11 "pit tông" → "pít tông" |
| Công nghệ nông nghiệp 0735 | Câu 6 (phương án thiếu "chọn"), câu 7 D "Máy cày" → "Máy cấy", câu 9 A, câu 10 C, câu 12, câu 16 ("quanh ổ" → "quá nồng độ"), câu 20 (đề bài bị rút gọn) |
| Hóa 0338, Tiếng Anh 1101 | 33 và 52 chỗ lệch tự động (Hóa phần lớn do cách gõ công thức); chưa phân loại |
| Vật lí 0201, Toán 0119 | Không có chỗ lệch thật |

### 9.3. Kiểm tra sau đợt đêm

- `check_manual`: 36/36 tệp không lỗi.
- Dựng thử: vẫn 1 070 câu gõ tay vào đánh giá chính; 5 713 câu cũ giữ nguyên từng dòng; sau mốc Gemma 560, Qwen 226.
- 136 bản ghi đổi nội dung (phần lớn do ngữ cảnh bài đọc Tiếng Anh và việc nối dòng), không bản ghi nào đổi đáp án.
- Giải mù lại 126 câu vừa đổi (trong đánh giá chính; 58 câu Tiếng Anh và 68 câu các môn khác): khớp bảng đáp án 126/126. Địa tham khảo câu 15, câu duy nhất lệch ở lượt giải mù đầu, nay giải ra đúng đáp án C.

## 10. Đợt khuya: tám đề chính thức 2025 và đề tham khảo Công nghệ nông nghiệp, so theo tệp PDF đề đúng mã

### 10.1. Nguồn và cách làm

- Chín tệp PDF đề tải từ `static.prepmoon.com` (người dùng cho phép tải; khoảng 19,6 MB). Mã đề in ở chân trang của từng tệp đúng là mã của tệp gõ tay: 0802, 0901, 0201, 1101, 0338, 0501, 0625, 0735.
- Các tệp PDF là ảnh chụp, không có lớp chữ. Mỗi trang được dựng thành ba dải ảnh; mỗi đề do một lượt đọc ảnh riêng so từng câu và ghi lại từng chỗ khác.
- Kết quả đọc ảnh được đối chứng với bản chữ cùng mã trên prepmoon.com. Những chỗ ảnh hưởng tới nội dung câu hỏi tôi tự xem lại trên ảnh: Hóa câu 11, 13, 15; Tin câu 15, 20, 21; Địa câu 1, 6, 16; Công nghệ 0625 câu 5, 8; Công nghệ 0735 câu 6, 16; Tiếng Anh bài 6–13, chỉ dẫn câu 14–18, bài 29–40; đề tham khảo Công nghệ nông nghiệp câu 24.
- Vài tệp PDF có nét bút khoanh đáp án của người dùng trước. Không lấy đáp án từ đó; đáp án vẫn là bảng của Bộ.

### 10.2. Kết quả từng đề

Đáp án không đổi ở câu nào.

| Đề | Khớp từng chữ | Đã sửa |
|---|---:|---|
| Vật lí 0201 | 18/18 | Không sửa gì |
| Lịch sử 0802 | 21/24 | Câu 6 (dấu chấm phẩy), câu 12 C ("kỉ nguyên"), tư liệu câu 20–22 (xuống dòng như đề) |
| Địa lí 0901 | 15/18 | **Câu 16:** đề in "miền Bắc và Đông Bắc Bắc Bộ", tệp gõ "miền núi và Đồng bằng Bắc Bộ". Câu 6 D "chuyên canh" (tệp gõ "chuyển canh"). Câu 1 (có cờ hình): lời dẫn, tên biểu đồ, dòng nguồn |
| Công nghệ công nghiệp 0625 | 21/24 | Câu 5 C "Ampe (A)"; câu 11 "pít tông"; câu 21 ô góc bảng có thêm nhãn "Loại đèn" |
| Công nghệ nông nghiệp 0735 | 16/24 | **Tám câu bị gõ khác đề:** câu 6 (bốn phương án: "chọn chặt…", "chặt…"); câu 7 D "Máy cấy" (tệp gõ "Máy cày"); câu 9 A "Lạnh đông"; câu 10 C "để khô ráo" (tệp gõ "để thoát nước"); câu 12 thiếu chữ "tôm"; câu 16 ý (c) "quá nồng độ" (tệp gõ "quanh ổ") và lời hỏi; câu 17 C "chíp"; câu 20 câu dẫn bị viết gọn |
| Tin học 0501 | 18/24 | **Câu 15:** đề dùng `.mau{…}`, `#mau{…}` và thẻ `<p id="mau">`; tệp gõ `.maub` và `class="maub"`. **Câu 21:** hàng tiêu đề có ba thẻ `<th>`, tệp gõ thiếu một. Câu 4 D thiếu "X-quang"; câu 20 thiếu ngoặc kép; câu 23 thiếu "đối"; câu 24 thiếu "chính" |
| Hóa học 0338 | 13/18 | **Câu 13:** bốn tiểu phân trên đề là một carbocation bậc ba, một carbanion, một gốc tự do •CH3 và một carbocation bậc hai; tệp gõ thành ba carbocation và CH3⁻. Câu 11: thêm t° trên mũi tên, đơn vị "mol L⁻¹". Câu 15: bỏ t° thừa, đơn vị "kJ mol⁻¹". Câu 6: CH3–NH2. Câu 7: bỏ dấu hai chấm thừa |
| Tiếng Anh 1101 | 35/40 | Xem dưới |
| Đề tham khảo Công nghệ nông nghiệp | 21/24 | Câu 13 A "xử lý"; câu 23 thêm dòng nguồn dưới đồ thị; câu 24 ô góc bảng và "3g", "5g" viết liền như đề |

**Tiếng Anh 1101** (lời hỏi và phương án của 40 câu khớp; lỗi nằm ở chỉ dẫn và cách trình bày bài đọc):
- Câu 14–17 có dòng "Arrange the sentences:" không có trên đề: đã bỏ. Chỉ dẫn của nhóm câu 14–18 bị cắt cụt và gắn riêng vào câu 18: đã gõ đủ và đặt một lần trước câu 14.
- Bài 1–5: thiếu dấu phẩy ("risk, whether"); ba đoạn bị gộp thành một.
- Bài 6–13: "real-time data"; dòng nguồn ghi sai.
- Bài 19–28: thiếu dòng chỉ dẫn.
- Bài 29–34: ba đoạn bị gộp; thiếu dòng "For more information, visit …" và dòng nguồn.
- Bài 35–40: năm gạch đầu dòng bị gộp thành một đoạn; thiếu dòng nguồn.
- Mất gạch chân ở 7 câu: các từ được hỏi ở câu 7, 8, 9, 22, 23 và hai câu được hỏi ở câu 10, 24. Câu 9 hỏi chữ "it" trong đoạn 3, mà đoạn 4 cũng có một chữ "it".

### 10.3. Hai câu `@skip` của Mục 4 đã được giải quyết

| Câu | Trên đề đúng mã | Đáp án của Bộ | Xử lý |
|---|---|---|---|
| Hóa 0338 câu 13 | 2 carbocation trong 4 tiểu phân | B (2) | Sửa bộ tiểu phân, bỏ `@skip` |
| Tin 0501 câu 15 | Bộ chọn `#mau` áp vào thẻ `<p id="mau">`: màu vàng, in nghiêng | B | Sửa đoạn mã, bỏ `@skip` |

Bảng đáp án của Bộ đúng từ đầu; chỗ sai là nội dung gõ.

### 10.4. Kiểm tra sau đợt khuya (số liệu mới nhất)

- Script sửa được chạy thử trên một bản sao trước, rồi mới áp vào `data/raw/manual/`; hai bản giống nhau từng byte.
- `check_manual`: 36/36 tệp không lỗi.
- Dựng thử (thư mục tạm): **1 072 câu gõ tay vào đánh giá chính** (trước đợt này 1 070; hai câu hết `@skip`). 5 713 câu cũ giữ nguyên từng dòng. Sau mốc: Gemma 562, Qwen 226.
- So với bản dựng sau đợt đêm: 69 bản ghi đổi nội dung và 2 bản ghi mới; không bản ghi nào đổi đáp án. Dòng `@answers` của chín tệp không đổi.
- Giải mù lại 71 câu đó (người giải không thấy đáp án): khớp bảng đáp án **71/71** (Tiếng Anh 40/40, các môn khác 31/31). Không câu nào bị báo thiếu dữ kiện, mơ hồ hay có hai phương án đúng.
- 9 tệp đổi trong đợt này; tính cả ngày, 31 trong 36 tệp khác bản trên Drive.

### 10.5. Tình trạng đối chiếu với đề gốc đúng mã

| Nhóm | Số đề đã so từng câu với đề gốc | Còn lại |
|---|---|---|
| THPT 2026 chính thức | 11/11 | |
| Đề tham khảo 2025 | 11/11 | |
| THPT 2025 chính thức | 9/11 | GDKTPL 1037 và Sinh 0439: chưa tìm được ảnh hay tệp PDF đúng mã (39 câu vào đánh giá chính) |
| ĐGNL (3 tệp) | Chưa so theo cách này | Không có đáp án chính thức; xem báo cáo trước |

Chưa xác nhận được trên ảnh (ảnh mờ hoặc bị cắt mép), giữ nguyên: Công nghệ 0625 câu 13, và chữ cuối dòng ở câu 8 (bản chữ ghi "an toàn", trùng với tệp).

Các tệp PDF đang nằm trong thư mục tạm của phiên làm việc và sẽ mất khi máy dọn thư mục tạm. Nếu nhóm muốn giữ làm bằng chứng thì cần chép ra nơi khác; không đưa vào Git.

Tính theo câu vào đánh giá chính: 665 câu THPT gõ tay, trong đó 626 câu đã so với đề gốc đúng mã, 39 câu chưa (GDKTPL 1037: 24, Sinh 0439: 15). Tập sau mốc của Gemma (562 câu) gồm 228 câu THPT 2025 chính thức, 226 câu THPT 2026 và 108 câu ĐGNL HCM 2026.
