# Đề tài 12 – Đánh giá có bảo đảm thống kê, lượng tử hóa và suy luận hiệu quả cho mô hình ngôn ngữ

Bài tập lớn môn Học máy cơ bản của Nhóm 10, lớp CNTTVA 1 - K64, Trường Đại học Giao thông Vận tải (Đinh Văn Việt Hoàng, Bùi Trọng Đạt, Nguyễn Văn Nhẫn). Kho mã gồm phần tự cài (Phần A), lời giải lý thuyết và bài tập (Phần B, C, trong báo cáo), và phần đánh giá ba mô hình mã nguồn mở trên đề trắc nghiệm tiếng Việt (Phần D).

| Tài liệu | Ở đâu |
|---|---|
| Báo cáo (bản nộp, 45 trang) | `report/main_45.tex` → `report/main_45.pdf`; biên dịch: `cd report && tectonic main_45.tex` hoặc Overleaf (XeLaTeX) |
| Datasheet của bộ dữ liệu | `data/DATASHEET.md` |
| Model card | `MODEL_CARD.md` |
| Thư viện và phiên bản | `requirements.txt` |
| Script tái lập | `tai_lap.py` |
| Ứng dụng web trình diễn (không sinh số liệu của báo cáo) | `src/demo/app.py`, chạy trên Colab bằng `notebooks/19_demo_web.ipynb` |

## Bố cục

| Thư mục | Nội dung |
|---|---|
| `src/` | mã: `eval/` (chấm, phân tích), `conformal/`, `quant/`, `specdec/`, `data/` (tải, chuẩn hóa, dựng dữ liệu), `utils/` |
| `tests/` | test đơn vị và test dò từng con số ghi trong báo cáo, datasheet, model card |
| `notebooks/` | notebook 00–18 của các phép đo và notebook 19 của ứng dụng web, bản không có đầu ra; bản đã chạy nằm trên Google Drive của nhóm |
| `tools/` | script sinh notebook, soát độc lập kết quả, dựng tài liệu tham khảo (xem `tools/README.md`) |
| `report/` | báo cáo LaTeX, bản nộp 45 trang: `main_45.tex` (tệp chính), `ban_45/sections/` (thân bài, mỗi mục một tệp), `ban_45/phu_luc.tex` (phụ lục), `refs.bib`, `hinh/` |
| `data/` | datasheet, sổ nguồn, bản chụp robots.txt, mẫu gõ đề; **không có nội dung đề** |

Không nằm trong Git: `data/raw/`, `data/processed/`, `data/annotation/` (nội dung đề và phiếu chấm; hai bộ dữ liệu nguồn không kèm giấy phép phát hành lại) và `results/` (tệp kết quả, lưu trên Drive của nhóm ở `MyDrive/de-tai-12/results/`).

## Tái lập

```bash
pip install -r requirements.txt
```

```bash
python3 tai_lap.py tat-ca
```

`tat-ca` chạy lần lượt bảy bước dưới đây và in bảng tổng kết; mỗi bước cũng gọi riêng được. Bước nào thiếu đầu vào thì báo BỎ QUA kèm tên tệp còn thiếu.

| Lệnh | Việc | Cần gì |
|---|---|---|
| `python3 tai_lap.py moi-truong` | so phiên bản đang cài với `requirements.txt` | |
| `python3 tai_lap.py du-lieu --dung-lai` | kiểm mã băm của ba tệp dữ liệu; dựng lại từ `data/raw` vào thư mục tạm và so | `data/processed`, `data/raw` |
| `python3 tai_lap.py test` | chạy bộ test | |
| `python3 tai_lap.py gpu` | in thứ tự chạy 19 notebook và hai bước chấm phiếu, kiểm kết quả từng bước đã có chưa | `results/` |
| `python3 tai_lap.py phan-tich` | chạy lại năm notebook CPU (D3, D5, D2a, D2b) từ bản ghi chấm, so với số của báo cáo | `data/processed`, `data/annotation`, `results/` |
| `python3 tai_lap.py soat` | tính lại D3, D5, D4, D2c từ số đo thô bằng mã viết riêng | `results/` |
| `python3 tai_lap.py bao-cao` | biên dịch báo cáo (Tectonic) và chạy các test dò số (test dò số cần nguồn chung của báo cáo, chỉ có trên máy của nhóm; trên bản clone từ GitHub chúng tự bỏ qua) | `report/` |

Thêm `--goc <thư mục>` nếu dữ liệu và kết quả nằm ở nơi khác (thư mục đó phải có `src/`, `tests/`, `data/`, `results/` như thư mục Drive của nhóm).

Từng mức tái lập, và mức nào đã được thử:

1. **Từ bản ghi chấm đến mọi con số của D2a, D2b, D3, D5** (`phan-tich`): tái lập được trên máy chỉ có CPU. Mã của năm notebook được chạy trong một thư mục làm việc riêng, không ghi đè kết quả cũ. Đã thử ngày 30/11/2026 trên máy khác môi trường Colab (python 3.14.5, numpy 2.5.5, pandas 3.1.1): cả năm tệp kết quả trùng bản Colab ở mọi ô số, độ lệch lớn nhất 6,9 × 10⁻¹⁸. Riêng phần đối chiếu MAPIE của notebook 06 cần cài `mapie`.
2. **Từ số đo thô đến các con số của D4 và D2c** (`soat`): độ trễ, bộ nhớ và lượt chấm trên GPU không đo lại được trên CPU, nhưng mọi con số suy ra từ số đo đã lưu được tính lại bằng mã không dùng mã của dự án.
3. **Từ dữ liệu thô đến tệp dữ liệu** (`du-lieu --dung-lai`): dựng lại cho đúng từng byte hai tệp của đề 2025–2026 và xác nhận dữ liệu thô còn tái tạo được tập đánh giá chính. Dữ liệu thô gồm hai bộ dữ liệu tải được bằng `src/data/fetch.py` và 36 tệp đề do nhóm gõ tay (chỉ có ở nơi nhóm lưu).
4. **Chấm lại trên GPU**: chạy các notebook trên Google Colab T4 theo thứ tự mà `python3 tai_lap.py gpu` in ra. Cách chấm không có bước ngẫu nhiên: chấm lại 800 lượt ở một phiên Colab khác cho log-xác suất trùng từng bit (mục A1 của báo cáo); một lần chấm lại khác (notebook 18) thì hai mô hình Qwen lệch nhẹ và đổi lựa chọn ở 3 trên 500 câu (phụ lục A3). Số đo thời gian thì phụ thuộc máy. Riêng INT8 của bitsandbytes cho logit phụ thuộc cách gom token vào lượt gọi (mục D4).

Chỗ chưa kín của việc tái lập được ghi ở đầu `requirements.txt` (notebook 00–03 không ghim phiên bản) và ở Mục 6 của `data/DATASHEET.md` (36 tệp gõ tay trên Drive còn bản cũ).

## Quy ước

- Seed 12 ở mọi nơi. Cách chấm không có bước ngẫu nhiên; dao động được báo bằng khoảng Wilson, bằng 5 cách chia hiệu chuẩn/kiểm tra của conformal, và bằng 5 lượt đo thời gian.
- Siêu tham số không chọn trên số liệu dùng để báo cáo: tiền tố trả lời chọn trên 100 câu thử bằng khối xác suất chứ không bằng độ chính xác (100 câu này vẫn nằm trong 5 713 câu của D3; báo cáo có phép thử bỏ chúng ra), số token nháp mỗi vòng chọn trên 3 câu validation rồi đo trên 6 câu khác.
- Con số trong các bảng và lời văn của báo cáo, datasheet và model card có test dò (`tests/test_report_*.py`, `tests/test_goi_tai_lap.py`): sửa số ở một nơi mà không sửa nơi kia thì `python3 tai_lap.py bao-cao` báo lỗi.
