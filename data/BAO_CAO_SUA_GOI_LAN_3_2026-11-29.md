# Sửa gói lần 3 (36 tệp gõ tay) cho đạt: những gì đã làm

Ngày: 29/11/2026. Dựa trên [BAO_CAO_KIEM_TRA_LAN_3_2026-11-29.md](BAO_CAO_KIEM_TRA_LAN_3_2026-11-29.md).

- **Bản đã sửa:** `data/raw/manual/` (36 tệp, nằm trong `.gitignore`).
- **Bản gốc của nhóm:** giữ nguyên ở `~/Downloads/ALL_DATASET_VIGETEXT_LAN_31/` và tệp `.zip` cùng tên.
- **Ghi chú trong tệp:** mỗi tệp được sửa có thêm dòng `@rem: 29/11/2026: …` ghi rõ đã sửa gì.

## Kết quả

- `check_manual`: 36/36 tệp không lỗi.
- Dựng toàn bộ bộ dữ liệu (thư mục tạm): 0 câu gõ tay bị loại, 1072 câu gõ tay vào đánh giá chính (bản nhóm gửi là 1141).
- Số câu sau mốc: Gemma 562, Qwen 226 (bản nhóm gửi: 575 và 230).
- So với `data/processed` hiện tại: 5713 câu chính cũ giữ nguyên từng dòng, chỉ thêm 1072 câu.

| Nhóm | Câu vào đánh giá chính |
|---|---:|
| THPT 2026 chính thức | 226 |
| THPT 2025 chính thức | 228 |
| Đề tham khảo 2025 | 211 |
| ĐGNL HCM 2025 | 113 |
| ĐGNL HCM 2026 | 108 |
| HSA 2025 | 186 |

**`data/processed` chưa được dựng lại.** Lý do: thứ tự câu đổi, nên bước nào lấy "N câu đầu" hoặc xáo với seed cố định trên tập chính (notebook 15) sẽ chọn ra tập câu khác. Lệnh dựng (cần môi trường có numpy):

```bash
python3 -m src.data.build --raw data/raw --out data/processed
```

## 1. Trả lời đề gốc và cờ hình (53 câu)

Nhóm đã tự viết lời tả hình, hoặc xóa chữ nhắc tới hình rồi gỡ cờ. Đã trả lại lời đề gốc (theo bản lần 2, PDF hoặc trang đề) và gắn `@flags: image`.

| Tệp | Câu |
|---|---|
| HSA | 10, 11, 12, 16, 19, 22, 25, 106, 107, 108, 110, 111, 112, 115–117, 210, 211, 215–217, 510 |
| Đề tham khảo Công nghệ | 10, 11, 12, 15, 16, 20, 24 |
| Đề tham khảo Công nghệ bản 2 | 23 (đồ thị bị đổi thành bảng) |
| Đề tham khảo Hóa | 13, 16 |
| Đề tham khảo Sinh | 3, 5, 6, 13, 16 |
| Đề tham khảo Địa | 14 |
| Đề tham khảo Toán | 11 |
| Đề tham khảo Vật lí | 3, 4, 10, 11, 14 |
| Toán 0119 | 2, 10 |
| Hóa 0338 | 2 |
| Công nghệ 0625 | 18 |
| Công nghệ 0601 (2026) | 3, 19 (trả lại cụm "có sơ đồ như hình dưới đây", "như hình bên") |
| Toán 0102 (2026) | 1 |
| Sinh 0401 (2026) | 1 |
| ĐGNL HCM 2025 | 105 (đề mất đồ thị ΔrG°–T) |

Lưu ý: 15 câu thuộc loại "chỉ xóa chữ nhắc tới hình" trả lời được mà không cần hình (ví dụ vectơ trong hình hộp). Tôi gắn cờ theo cách thận trọng, như bản lần 2. Nhóm có thể xét bỏ cờ từng câu, nhưng phải giữ lời đề gốc.

## 2. Đáp án ĐGNL

Cả ba đề ĐGNL chỉ có đáp án từ trang tham khảo (tuyensinh247, thuvienphapluat), không có đáp án chính thức. Cách làm:
- Giải mù cả 446 câu: người giải không thấy đáp án.
- Mỗi câu lệch bảng được giải thêm 3 lần độc lập, theo góc nhìn thí sinh, người phản biện và người ra đề.

**Đổi đáp án (lời giải khách quan, cả 4 lần giải trùng nhau), chỉ ở HCM 2025:**

| Câu | Bảng | Đúng | Lý do |
|---|---|---|---|
| 16 | D | A | "thâm sâu cùng cốc" dùng sai thành ngữ "thâm sơn cùng cốc" (đã đối chiếu PDF) |
| 35 | C | B | "huge amounts of food", vì food không đếm được |
| 66 | C | B | 2 tiệm cận, $x=-2$ và $y=0$ |
| 67 | A | B | $\max_{[0;3]}f=f(1)=9$ |
| 87 | A | D | $\tan\widehat{SAB}=2$, góc $\approx63^\circ26'$ |
| 111 | D | B | Hyoscyamus là cây ngày dài |

**Bỏ qua bằng `@skip` (16 câu: đáp án chưa xác định, lý do ghi trong tệp):**
- HCM 2025:
  - câu 29: hai phương án bảo vệ được;
  - câu 60: câu đọc hiểu, 4/4 lần giải lệch bảng;
  - câu 106–108: đáp án phụ thuộc cách hiểu "công suất", và bảng trộn hai cách hiểu;
  - câu 117: mơ hồ.
- HCM 2026:
  - câu 9: câu cảm thụ, 4/4 lần giải ra B;
  - câu 21, 112: hai phương án bảo vệ được;
  - câu 37: câu như đang gõ không có lỗi ở phương án nào;
  - câu 63: không rõ gửi đầu hay cuối tháng.
- HSA:
  - câu 68, 71, 85, 633: câu đọc hiểu, 4/4 lần giải lệch bảng;
  - câu 505: hai phương án đúng.

Câu đọc hiểu và cảm thụ không được đổi theo ý mô hình, vì như vậy bộ đề sẽ thiên vị chính mô hình. Khi có đáp án chính thức thì bỏ dòng `@skip` và điền đáp án.

HCM 2026 câu 24, 38, 65 (nhóm đổi ở lần 3) đã được xác nhận đúng.

## 3. Lỗi chữ và công thức

- **HCM 2025:**
  - gõ LaTeX ngữ cảnh câu 67–69, 74–77, 81–87, phương án câu 83, 84, 87, 103;
  - câu 81 thêm vectơ;
  - ngữ cảnh 85–87 sửa thành $a\sqrt3$;
  - khôi phục số mũ ở câu 106–108;
  - bỏ phần đề chép lại ngữ cảnh ở câu 74–77, 88, theo PDF đề.
- **HCM 2026:**
  - khôi phục số mũ câu 106–108;
  - bỏ phần đề lặp ngữ cảnh ở câu 75, 79, 80;
  - gõ LaTeX câu 90, 103;
  - bảng câu 65 theo quy ước ` | `.
- **Số mũ:** gõ theo kiểu ViGEText, `\times10^{n}` và `\pu{…}`.
- **Sinh 0439:** xóa chú thích "[Câu có hình minh họa]" ở câu 7, 13, 18.
- **HSA câu 64:** bỏ cờ hình gắn nhầm. Bộ kiểm tra vẫn cảnh báo vì gặp chữ "hình dung"; đây là báo nhầm.
- **Hóa 0301 câu 16:** sửa `@note` cho khớp cờ.

## 4. Đã kiểm, chưa sửa (cần đề gốc)

- **Sinh 0439 câu 16:** cách đánh số I-1, II-3 gợi ý đề gốc có hình phả hệ. Chưa tìm được đề để đối chiếu, nên câu vẫn đang vào đánh giá chính.
- **HSA câu 101:** bảng giờ tàu chưa gõ theo quy ước ` | `.
- **Câu chữ nhóm sửa "theo bản scan"** ở Vật lí 0214, Công nghệ 0735 và Hóa 0301 chưa đối chiếu được với PDF.
- **Công nghệ 0625 câu 3 và 13:** đã đối chiếu với trang đề, cụm "(vàng kim)" và "(Hệ thống truyền động)" có trong đề gốc.

## 5. Đã kiểm gì

- Ba agent soát chéo độc lập trên bản diff. Mọi lỗi họ báo đã được sửa, trừ các mục ở phần 4.
- Đối chiếu đáp án THPT chính thức với bảng Bộ: 488/488. Riêng mã 0601 khớp 24/24.
- Quét lại toàn bộ gói: mất số mũ (0 chỗ), ký tự font Symbol, đoạn văn dính phương án, ngữ cảnh sai câu, câu "như sau:" mà phía sau trống.
