# Hướng dẫn gõ đề (D1)

Dùng cho các đề chưa có bản số hóa: đề THPT 2024–2026 và đề minh họa đánh giá năng lực.
Đây là nguồn duy nhất của tập "sau mốc dữ liệu" ở D2, nên gõ đúng quan trọng hơn gõ nhiều.

Tệp liên quan:

- `data/templates/vi_du.txt`: ví dụ đầy đủ (câu tự đặt), đọc tệp này trước.
- `data/templates/mau_thpt.txt`, `data/templates/mau_dgnl.txt`: mẫu trống để chép.
- `python -m src.data.check_manual <tệp>`: lệnh kiểm tra, chạy sau mỗi lần gõ.

## 1. Gõ đề nào trước

| Ưu tiên | Đề | Vai trò | `@published` |
|---|---|---|---|
| 1 | THPT 2026, đề chính thức | Sau mốc của cả Gemma 4 (1/2025) và Qwen3.5 (3/2026) | `2026-06` (thi 11–12/6/2026 theo báo chí) |
| 2 | THPT 2025, đề chính thức | Sau mốc của Gemma 4, trước mốc của Qwen3.5 | tháng thi năm 2025 (tự tra) |
| 3 | THPT 2025, đề tham khảo | Cùng định dạng mới nhưng công bố TRƯỚC cả hai mốc: nhóm đối chứng | `2024-10-18` (theo báo chí, tự kiểm) |
| 4 | ĐGNL ĐHQG-HCM, đề minh họa 2026 và 2025 | Yêu cầu của D1 | bản 2026: tự tra ngày chính xác, vì sát mốc 3/2026 |
| 5 | HSA 2025 (ĐHQG Hà Nội), đề tham khảo | Yêu cầu của D1 | `2024-08-09` (theo báo chí, tự kiểm) |
| 6 | THPT 2024, đề chính thức và tham khảo | Lấp năm 2024, định dạng cũ, trước mốc | tự tra |

Ghi chú:

- Đề THPT từ 2025 chỉ gõ **Phần I** (trắc nghiệm 4 phương án). Số câu Phần I mỗi mã đề đã xác minh:
  Toán 12, Vật lí 18, Địa lí 18, Lịch sử 24, Ngoại ngữ 40. Môn khác: đếm khi gõ.
- Mỗi môn gõ **một mã đề** trước. Các mã đề khác phần lớn là cùng câu hỏi đảo thứ tự; chỉ gõ thêm
  khi đã xác nhận nội dung khác.
- `@published` là ngày đề được công khai: với đề chính thức là ngày thi môn đó, với đề minh họa là ngày
  đơn vị tổ chức công bố. Không chắc ngày thì ghi tới tháng (`2026-06`); không được chỉ ghi năm.

## 2. Quy trình

1. **Tải đề gốc và đáp án chính thức bằng trình duyệt** (không dùng script với moet.gov.vn: robots.txt
   cấm tải tệp PDF tự động). Lưu tệp gốc, ghi lại URL và ngày tải.
2. **Chép mẫu** sang `data/raw/manual/` và đặt tên theo quy ước:
   `thpt-2026-chinhthuc-lichsu-0101.txt`, `dgnl-dhqghcm-2026-minhhoa-nhieumon-x.txt`
   (kỳ thi, đơn vị tổ chức nếu là ĐGNL, năm, loại đề, môn, mã đề).
3. **Điền các dòng `@` ở đầu tệp**, gõ bảng `@answers` từ đáp án chính thức của đúng mã đề.
4. **Gõ câu hỏi** theo Mục 3 và Mục 4.
5. **Chạy lệnh kiểm tra**, sửa cho tới khi không còn LỖI và đã xem hết CẢNH BÁO.
6. **Người thứ hai soát lại** (Mục 6), rồi chép tệp lên Drive.

## 3. Cấu trúc tệp

```
@exam_type: thpt
@kind: chinh_thuc
@year: 2026
@subject: Lịch sử
@code: 0101
@published: 2026-06
@source_url: https://...
@source_file: lich-su-2026-ma-0101.pdf
@answers: 1B 2D 3A

Câu 1. Nội dung câu hỏi
A. phương án thứ nhất
B. phương án thứ hai
C. phương án thứ ba
D. phương án thứ tư

Câu 2. ...
```

Mỗi câu bắt đầu bằng `Câu N.` (hoặc `Question N:`). Mỗi phương án một dòng, bắt đầu bằng `A.`, `B.`, `C.`, `D.`
(chữ in hoa, có dấu chấm). Dòng tiêu đề đề thi trước câu 1 và dòng `--- HẾT ---` tự bị bỏ qua.

| Chỉ dẫn | Đặt ở đâu | Ý nghĩa |
|---|---|---|
| `@exam_type` | đầu tệp, bắt buộc | `thpt` hoặc `dgnl` |
| `@kind` | đầu tệp, bắt buộc | `chinh_thuc`, `tham_khao`, `minh_hoa`, `thu_nghiem` |
| `@year` | đầu tệp, bắt buộc | năm của kỳ thi |
| `@published` | đầu tệp, bắt buộc | ngày công khai: `YYYY-MM-DD` hoặc `YYYY-MM` |
| `@organizer` | đầu tệp, bắt buộc với ĐGNL | `dhqghcm`, `dhqghn`, `dhbkhn`, `dhsphn` (đề của Bộ thì bỏ trống) |
| `@code`, `@round` | đầu tệp | mã đề; đợt thi (nếu năm đó có nhiều đợt) |
| `@source_url`, `@source_file` | đầu tệp | URL trang tải đề và tên tệp gốc đã lưu |
| `@n_exam` | đầu tệp | tổng số câu của đề gốc (đề ĐGNL nên ghi) |
| `@answers` | bất kỳ đâu | bảng đáp án: `1B 2D 3A` hoặc chuỗi liền `BDA...` tính từ câu 1 |
| `@subject` | trước nhóm câu | môn của các câu phía sau; đề nhiều môn thì khai báo lại khi sang môn khác |
| `@section` | trước nhóm câu | tên phần in trên đề (ĐGNL) |
| `@context` … `@end` | trước nhóm câu | đoạn văn, chỉ dẫn, bảng dùng chung cho các câu phía sau |
| `@nocontext` | sau nhóm câu | hết phần dùng chung |
| `@answer: B` | sau một câu | đáp án riêng của câu đó (ưu tiên hơn `@answers`) |
| `@flags` | sau một câu | `image` (cần hình), `atlas` (cần Atlat), `noshuffle` (không được đảo phương án) |
| `@level` | sau một câu | `NB`, `TH`, `VD`, `VDC` nếu nhóm gắn mức độ bằng tay |
| `@note` | sau một câu | ghi chú lưu kèm câu hỏi (đề in mờ, nghi lỗi in...) |
| `@skip: lý do` | sau dòng `Câu N.` | bỏ câu này (không phải trắc nghiệm 4 phương án) |
| `@rem: ...` | bất kỳ đâu | ghi chú của người gõ, không đưa vào dữ liệu |

Tên môn hợp lệ: Toán, Vật lí, Hóa học, Sinh học, Lịch sử, Địa lí, Giáo dục công dân,
Giáo dục kinh tế và pháp luật, Tiếng Anh, Tin học, Công nghệ; riêng ĐGNL có thêm Tiếng Việt,
Tư duy logic, Khoa học.

## 4. Quy ước gõ nội dung

Gõ theo cùng kiểu với dữ liệu 2017–2023 đã có (kiểu của bộ ViGEText, chiếm 78% số câu). Lý do: D2 so
sánh kết quả trước và sau mốc dữ liệu; nếu hai tập gõ khác kiểu thì khác biệt có thể đến từ cách gõ.

| Nội dung | Cách gõ | Ví dụ |
|---|---|---|
| Công thức, biến số | LaTeX trong `$...$` | `$y=x^3$`, `$\frac{1}{2}$`, `$\sqrt{2}$`, `$\int_0^1{f(x)\,dx}$` |
| Số thập phân trong công thức | dấu chấm | `$2.5$` (đề in `2,5`) |
| Đơn vị | `~\pu{...}` sau số | `$5~\pu{m/s}$`, `$32~\pu{gam}$` |
| Phần trăm, độ | `\pu\%`, `\pu\degree` | `$20\pu\%$`, `$30\pu\degree$` |
| Công thức và phương trình hóa học | `\ce{...}` | `$\ce{H2SO4}$`, `$\ce{2H2 + O2 -> 2H2O}$` |
| Vectơ, hệ phương trình | `\vec{...}`, `cases` | `$\vec{u}=(1;2;3)$`, `$\begin{cases}x=1+t\\y=2t\end{cases}$` |
| Chữ gạch chân | `\underline{...}` | `want\underline{ed}` |
| Chỗ trống cần điền | 7 dấu gạch dưới | `She _______ to school.` |
| Các phát biểu I, II hoặc (a), (b) | mỗi ý một dòng trong thân câu hỏi | xem câu 9 của `vi_du.txt` |
| Phương án | không có dấu chấm cuối | `A. Hà Nội` |

Nguyên tắc chung:

- Gõ **đúng như đề**: không sửa câu chữ, không đổi thứ tự phương án, không thêm lời giải, không đánh
  dấu đáp án vào phương án. Đề in sai thì vẫn gõ như đề và thêm `@note`.
- Dòng "Cho biết nguyên tử khối của các nguyên tố…" ở đầu đề Hóa học: không gõ (dữ liệu 2017–2023
  không có dòng này).
- Không cần lo dấu tiếng Việt gõ kiểu nào: chương trình tự chuẩn hóa Unicode.

## 5. Trường hợp đặc biệt

| Trường hợp | Cách xử lý |
|---|---|
| Câu cần hình, đồ thị, biểu đồ | Gõ phần chữ, thêm `@flags: image`. Câu vẫn được đếm nhưng không vào đánh giá chính. |
| Phương án là hình | `Câu N.` rồi `@skip: phương án là hình` |
| Bảng số liệu nhỏ | Gõ thành chữ trong thân câu hỏi, mỗi hàng một dòng, các ô cách nhau bằng ` \| `. Bảng phức tạp thì coi như hình. |
| Câu Địa lí dùng Atlat | Gõ bình thường; chữ "Atlat" được tự nhận ra và câu bị loại khỏi đánh giá chính. |
| Đoạn đọc hiểu, bài điền từ | Chỉ dẫn và đoạn văn đặt trong `@context … @end`. Bài điền từ: mỗi câu chỉ gồm `Question N:` và 4 phương án. |
| Phương án nhắc tới phương án khác | "Cả A và B" được tự nhận ra. Kiểu khác ("Cả ba chất trên") thì thêm `@flags: noshuffle`. |
| Câu đúng/sai, trả lời ngắn | `@skip: đúng/sai` hoặc không gõ cả phần đó (đề từ 2025: Phần II, III). |
| Đề tổ hợp 2024 (KHTN, KHXH) | Mỗi môn một tệp, cùng mã đề. Giữ số câu như trên đề (Hóa học là câu 41–80); chương trình tự quy về 1–40. |

## 6. Kiểm tra và soát chéo

```bash
python -m src.data.check_manual data/raw/manual/thpt-2026-chinhthuc-lichsu-0101.txt
```

```bash
python -m src.data.check_manual data/raw/manual/thpt-2026-chinhthuc-lichsu-0101.txt --show 5
```

Lệnh thứ nhất báo LỖI (phải sửa), CẢNH BÁO (phải xem), số câu đọc được và phân bố đáp án. Lệnh thứ
hai in câu 5 đúng như mô hình sẽ đọc, dùng để soát công thức và ngữ cảnh.

Người soát (khác người gõ) làm ba việc:

1. So số câu đọc được với số câu trên đề.
2. So bảng `@answers` với đáp án chính thức, từng câu một. Đáp án sai là lỗi nặng nhất: ở dữ liệu
   2017–2023, hai nguồn có sẵn mâu thuẫn đáp án ở 2,2% số câu chung.
3. Đọc lại từng câu bằng `--show` bên cạnh đề gốc.

Sau khi soát xong, dựng lại bộ dữ liệu. Câu gõ tay mang nguồn `tu_so_hoa`, và dòng "Sau mốc …" trong
báo cáo sẽ khác 0:

```bash
python -m src.data.build --raw data/raw --out data/processed
```

## 7. Lưu trữ

`data/raw/` không đưa lên Git (xem `.gitignore`), nên **tệp gõ tay và tệp đề gốc phải chép lên Drive**
(`MyDrive/de-tai-12/data/raw/manual/`). Mất các tệp này là mất toàn bộ công gõ.
