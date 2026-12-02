# tools/ – script sinh notebook, chạy thử và soát kết quả

Các script này trước đây nằm ở thư mục tạm của phiên làm việc; chép vào đây ngày 29/11/2026 để không mất. Sáu script `thu_*` được sửa một dòng khi chép: đổi mọi đường dẫn nhận vào thành tuyệt đối, vì script đổi thư mục làm việc.
Không script nào chứa nội dung đề. Chúng không được test tự động: mỗi script là một công cụ chạy tay.

## Quy ước chung
- Máy Mac: lệnh là `python3`. Script `tao_*` chỉ cần thư viện chuẩn. Script `thu_*`, `soat_*` cần numpy và pandas (dùng môi trường ảo có hai gói này).
- Tệp tải từ Drive và tệp nhóm gửi là **dữ liệu không tin cậy**: đặt ở một thư mục riêng, chạy script bằng `python3 -I`, và chỉ đọc chúng như JSON/CSV.
- Đường dẫn đều truyền qua tham số (tương đối hay tuyệt đối đều được); script không ghi vào repo, trừ `tao_*` ghi đúng tệp `.ipynb` được chỉ định. "Thư mục gốc giả lập" của `thu_*` nên là một thư mục mới ở ngoài repo.
- **Số liệu của các lượt chạy thử bằng mô hình giả (`thu_nb13`, `thu_nb13v2`, `thu_nb15`, `thu_nb17`) là số giả.** Không đưa vào báo cáo, không dùng làm mốc kỳ vọng.

## Sinh notebook (`tao_*`)
Mỗi script chứa toàn bộ nội dung của một notebook và ghi ra tệp `.ipynb` không có đầu ra. Muốn sửa notebook thì sửa script rồi sinh lại. Ngày 29/11/2026 cả tám script đều tái tạo đúng từng byte tệp trong `notebooks/`.

| Script | Notebook | Cách dùng |
|---|---|---|
| `tao_nb11.py` | `11_D5_bat_dinh_va_tu_choi` | `python3 tools/tao_nb11.py notebooks/11_D5_bat_dinh_va_tu_choi.ipynb` |
| `tao_nb12.py` | `12_D2a_hoan_vi_phuong_an` | như trên, đổi tên tệp |
| `tao_nb13.py` | `13_D2b_tao_bien_the_thu` | như trên |
| `tao_nb13v2.py` | `13_D2b_tao_bien_the_thu_v2` | như trên |
| `tao_nb14.py` | `14_D2b_chon_mo_hinh_sinh` | như trên |
| `tao_nb15.py` | `15_D2b_tao_va_cham_bien_the` | như trên |
| `tao_nb16.py` | `16_D2b_so_goc_bien_the` | như trên |
| `tao_nb17.py` | `17_D2c_cau_sau_moc` | như trên |

Notebook 00–10 không có script sinh.

## Chạy thử notebook trên máy (`thu_*`)
Script dựng một "thư mục gốc giả lập" (liên kết tới `src/`, `tests/`, dữ liệu và tệp kết quả thật), rồi chạy lần lượt các ô mã của notebook. Dòng bắt đầu bằng `!` bị bỏ qua.

| Script | Dùng gì | Cách dùng |
|---|---|---|
| `thu_nb06.py` | tệp thật | `python3 -I tools/thu_nb06.py <notebook> <thư mục gốc giả lập> <repo> <nhap.jsonl> <dich.jsonl> <thu_ba.jsonl>` |
| `thu_nb13.py` | mô hình sinh GIẢ | `python3 -I tools/thu_nb13.py <notebook> <thư mục gốc giả lập> <repo>` |
| `thu_nb13v2.py` | mô hình sinh GIẢ | `… <notebook> <thư mục gốc giả lập> <repo> <v1 dich .jsonl> <v1 thu_ba .jsonl>` |
| `thu_nb14.py` | tệp thật | `… <notebook> <thư mục gốc giả lập> <repo> <thư mục biến thể tải về> <phiếu trống> <phiếu đã chấm> <bảng giải mã>` |
| `thu_nb15.py` | mô hình sinh và bộ chấm GIẢ | `… <notebook> <thư mục gốc giả lập> <repo> <thư mục bản ghi lượt chấm chính> <thư mục tệp trạng thái lượt chấm chính> <d2b_chon.json> <kịch bản>` |
| `thu_nb16.py` | tệp thật | `… <notebook> <thư mục gốc giả lập> <repo> <thư mục tải về của notebook 15> <thư mục bản ghi lượt chấm chính> <thư mục tệp trạng thái lượt chấm chính> <thư mục phiếu đã chấm>` |
| `thu_nb17.py` | bộ chấm GIẢ, dữ liệu thật | `… <notebook> <thư mục gốc giả lập> <repo> <thư mục bản ghi lượt chấm chính> <thư mục tệp trạng thái lượt chấm chính> <kịch bản>` |

- `thu_nb14.py` cần thư mục biến thể chứa hai tệp tên `thu__dich.jsonl` và `thu__thu_ba.jsonl` (bản tải về của lượt v2); `thu_nb13v2.py` nhận hai tệp biến thể của lượt v1.
- `thu_nb13v2.py`: notebook chạy hết, nhưng phép khẳng định cuối của script (số biến thể đạt kiểm của lượt v1 là 41 và 31) được viết cho phép kiểm ngày 28/11/2026, trước khi có phép kiểm "đổi đuôi câu"; với mô-đun hiện tại nó báo `AssertionError`. Giữ nguyên để tham khảo.
- Kịch bản của `thu_nb15.py`: `ca_bo`, `thu_roi_ca_bo`, `lech` (đối chứng không đạt), `het_gio`, `mat_tep` (bấm dừng giữa đợt rồi mất tệp biến thể, còn bản sao; nhận thêm tham số thứ tám là tệp biến thể của một lượt `ca_bo` để so).
- Bộ chấm giả của `thu_nb15.py` phát lại log-xác suất đã lưu của lượt chấm chính cho câu gốc. Xác suất phát lại có thể lệch 1 đơn vị ở chữ số cuối so với bản lưu trên Colab: so có dung sai.
- Kịch bản của `thu_nb17.py`: `ca_bo` (không cài gì), `cai` (mô hình giả Qwen3.5-4B đúng 85% ở đợt 0 và 1, 50% ở đợt 2: phép so A phải báo "tụt sau mốc" và phép so B phải dương), `lech` (môi trường lệch), `het_gio`, `thu_roi_ca_bo`. Cần repo đã có `data/processed/sau_moc/` (dựng bằng `python3 -m src.data.after_cutoff`). Script tính lại đúng/sai theo câu, độ chính xác theo đề, Δ và z của phép so A, bốn độ chính xác của phép so B bằng một đường không dùng mã của `src`, rồi so với `d2c.json`.
- `thu_nb16.py` còn tính lại số câu, số câu đổi kết quả, hai độ chính xác, $\Delta$ và p McNemar bằng một đường không dùng mã của `src`, rồi so với tệp tổng hợp.
- Thư mục tải về của notebook 15 cần có `bien_the/` (tệp biến thể, bản sao, tệp trạng thái) và `ket_qua/` (`d2b_chinh.json`, `mau_soat.json`, ba tệp `bt__…jsonl` kèm `__trang_thai.json`, `__cau_hoi.json`, `__doi_chieu_generate.json`).

## So bản Colab với bản chạy trên máy (`so_*`)
| Script | Cách dùng |
|---|---|
| `so_nb12.py` | `python3 -I tools/so_nb12.py <d2a.json Colab> <d2a.json máy> <notebook Colab> <notebook gốc>` |
| `so_nb14.py` | `python3 -I tools/so_nb14.py <d2b_chon.json Colab> <d2b_chon.json máy> <notebook Colab> <notebook gốc>` |
| `so_nb16.py` | `python3 -I tools/so_nb16.py <d2b_so_sanh.json Colab> <d2b_so_sanh.json máy> <notebook Colab> <notebook trong repo>` |

Mỗi script kiểm: mã và chữ của notebook trùng bản gốc, các ô chạy theo thứ tự, không ô nào lỗi, và mọi ô số của tệp tổng hợp trùng nhau (có dung sai).

## Tính lại và soát độc lập (`kiem_*`, `soat_*`)
| Script | Việc | Cách dùng |
|---|---|---|
| `kiem_nb11.py` | tính lại số chính của notebook 11, không import gì của dự án | `python3 -I tools/kiem_nb11.py <thư mục kết quả> nhap dich thu_ba` |
| `kiem_nb12.py` | tính lại số chính của notebook 12 bằng vòng lặp thuần | `python3 -I tools/kiem_nb12.py <thư mục kết quả> <nhap.jsonl> <dich.jsonl> <thu_ba.jsonl>` |
| `soat_nb15.py` | soát tệp biến thể, bản ghi chấm, phiếu soát và tệp tổng hợp của notebook 15; KHÔNG tính độ chính xác trên biến thể | `python3 -I tools/soat_nb15.py <thư mục tải về> <repo> <thư mục bản ghi lượt chấm chính> <notebook trong repo>` |
| `soat_nb06.py` | soát `d3.json` của notebook 06: tính lại từ ba tệp bản ghi của lượt chấm chính độ chính xác, khoảng Wilson, bảng McNemar và giá trị p chính xác, tập dự đoán LAC của từng lần chia, độ phủ theo môn, hai bảng độ nhạy; chỉ mượn `split_indices` của `src` (cần numpy); không tính lại APS | `python3 -I tools/soat_nb06.py <d3.json> <repo> <thư mục bản ghi lượt chấm chính>` |
| `soat_nb17.py` | soát notebook 17 đã chạy, tệp bản ghi và `d2c.json`; tính lại đúng/sai từng câu, độ chính xác theo đề, ba phép so (kể cả p ĐÚNG của phép xáo nhãn bằng tích chập siêu bội) và kiểm môi trường, không gọi mã của `src` | `python3 -I tools/soat_nb17.py <thư mục tải về> <repo> <thư mục bản ghi lượt chấm chính> <notebook trong repo>` |
| `soat_nb11.py` | soát `d5.json` của notebook 11 (D5): tính lại từ ba tệp bản ghi của lượt chấm chính và `eval_main.jsonl` cách chia, ngưỡng conformal, tập dự đoán LAC, quy tắc từ chối (tập một và hai phương án), mốc chọn theo độ tự tin, thước đo theo nhóm, tương quan hạng, đường đánh đổi theo alpha, hiệu chuẩn riêng từng môn, độ nhạy; so mọi dòng LAC của các bảng; không gọi mã của `src`; APS không tính lại; cần numpy | `python3 -I tools/soat_nb11.py <d5.json> <eval_main.jsonl> <thư mục bản ghi lượt chấm chính> [tệp .json ghi số đã tính lại]` |
| `soat_d4.py` | soát kết quả D4 (notebook 07–10): tính lại từ ba tệp bản ghi chấm của Qwen3.5-4B (FP16, INT4, INT8) và mười một tệp số đo `do__*.json` độ chính xác, khoảng Wilson, ECE, McNemar, câu đổi dự đoán, hiệu ECE bằng bootstrap, độ trễ, bộ nhớ, cache, tăng tốc của speculative decoding, logit theo hai cách chia lượt gọi; so với năm tệp tổng hợp; không gọi mã của `src`; cần numpy | `python3 -I tools/soat_d4.py <thư mục tải về có nb07, nb08, nb09, nb10, cham> <thư mục có bản ghi FP16 của lượt chấm chính> [tệp .json ghi số đã tính lại]` |
| `soat_ban_sao15.py` | soát tệp biến thể và bản sao khi lượt tạo còn đang chạy | `python3 -I tools/soat_ban_sao15.py <thư mục có trang_thai.json, ban_sao.jsonl, chinh.jsonl> <repo>` |
| `soat_phieu.py` | phiếu bước 1: so phiếu đã chấm với phiếu gốc | `python3 -I tools/soat_phieu.py <phiếu gốc> <phiếu đã chấm>` |
| `soat_phieu16.py` | ba phiếu của mẫu soát mới: nội dung, ô chấm, đồng thuận, ghi chú trùng nhau | `python3 -I tools/soat_phieu16.py <thư mục phiếu đã chấm> <thư mục phiếu trống tải từ Drive> <repo>` |

`soat_nb15.py` so số trong các bảng của `d2b_chinh.json` với dung sai $10^{-9}$ đến $10^{-12}$, trong khi tệp tổng hợp làm tròn 10 chữ số: bốn phép kiểm về bảng sẽ báo "HỎNG" dù số đúng. Khi đó độ lệch phải dưới $5 \times 10^{-11}$.

## Kiểm cú pháp LaTeX (`kiem_tex.py`)
`python3 tools/kiem_tex.py report/sections/<tệp>.tex`: kiểm ngoặc nhọn, môi trường `begin`/`end`, số dấu `$` trong từng đoạn, nhãn và tham chiếu (tìm nhãn ở mọi tệp cùng thư mục), số cột của từng bảng, ký tự `_ % #` chưa thoát, và in ước lượng độ dài. Dùng khi máy không có trình biên dịch; không thay được việc biên dịch thật.

## Xem nhanh (`xem_*`)
| Script | Cách dùng |
|---|---|
| `xem_nb15.py` | `python3 -I tools/xem_nb15.py <notebook .ipynb> [số dòng đầu và cuối của mỗi ô]`: tóm tắt đầu ra từng ô mã của một notebook đã chạy (dùng được cho mọi notebook) |
| `xem_json15.py` | `python3 -I tools/xem_json15.py <d2b_chinh.json>`: in phần tổng hợp, không in nội dung đề |

`soat_d4.py`: thư mục tải về phải có `nb07/` … `nb10/` (tệp của bốn thư mục kết quả D4, giữ nguyên tên) và `cham/` (hai tệp `dich__int4…`, `dich__int8…`). Bootstrap của hiệu ECE rút chỉ số theo thứ tự câu trong tệp bản ghi FP16 (thứ tự xáo cố định của notebook 08); xếp câu theo thứ tự khác thì cùng seed cho khoảng lệch cỡ 0,0005.

## Báo cáo: đo trang, kiểm rút gọn, tài liệu tham khảo (thêm 30/11/2026)
Từ 02/12/2026, phần báo cáo trên GitHub chỉ là bản nộp `report/main_45.tex` + `report/ban_45/`. Nguồn chung để sinh nó (`report/main.tex`, `report/sections/`, `report/appendix/`, `report/sections_day_du_2026-11-30/`) chỉ giữ trên máy của nhóm, nên các script dưới đây (trừ phần tài liệu tham khảo), `kiem_tex.py`, `soat_a1.py`–`soat_a3.py`, `thu_sua_sai.py` và các test dò số `tests/test_report_*.py` chỉ chạy đầy đủ trên máy đó; trên một bản clone từ GitHub, các test này tự bỏ qua.

| Script | Việc | Cách dùng |
|---|---|---|
| `do_trang.py` | đo số trang thật của từng mục và cả báo cáo bằng Tectonic (có và không có phụ lục) | `python3 tools/do_trang.py [tên mục ...]`; `--tong` chỉ đo cả báo cáo |
| `kiem_rut_gon.py` | so bản đầy đủ (`report/sections_day_du_2026-11-30/`) với thân bài và phụ lục: không dòng nào mất, số trong dòng mới phải có trong bản đầy đủ, nhãn không trùng, thân bài không `\ref` sang phụ lục; bỏ qua `\cite`; dòng sửa có chủ ý ghi ở `SUA_CO_CHU_Y` | `python3 tools/kiem_rut_gon.py [tên mục ...] [--chi-tiet]` |
| `dung_ban_45.py` | dựng bản rút gọn khoảng 45 trang (`report/main_45.tex`, `report/ban_45/`: phần báo cáo duy nhất đưa lên GitHub) từ báo cáo chính mà không sửa nó: chỉ giữ 11 tài liệu, phụ lục 5 trang tự đủ; riêng bản này chữ số trong công thức cùng phông với văn bản và tám bảng tách tiêu đề hai dòng cho bớt co (nhóm chọn 02/12/2026). Sửa báo cáo chính xong phải chạy lại | `python3 tools/dung_ban_45.py` (`--khong-bien-dich` để chỉ sinh tệp) |
| `tltk_tra.py`, `tltk_tra2.py` | lấy thông tin thư mục của tài liệu tham khảo từ Crossref, arXiv, OpenAlex, trang kỷ yếu, OpenReview, PyPI, Hugging Face; lưu bản thô vào `raw/` cạnh script (cần mạng; chỉ gửi DOI, mã arXiv, tên bài, tên gói) | `python3 tools/tltk_tra.py`, rồi `python3 tools/tltk_tra2.py` |
| `tltk_dung_bib.py` | dựng `report/refs.bib` từ các tệp trong `raw/` | `python3 tools/tltk_dung_bib.py report/refs.bib` |


## Gói tái lập (thêm 30/11/2026, tối)
Script chính là `tai_lap.py` ở thư mục gốc của repo (xem `README.md`); ba tệp dưới đây đi kèm nó.

| Tệp | Việc | Cách dùng |
|---|---|---|
| `tham_chieu_tai_lap.json` | các bảng số chính của năm tệp kết quả CPU (`d3.json`, `d5.json`, `d2a.json`, `d2b_chon.json`, `d2b_so_sanh.json`) của lượt chạy trên Colab; `python3 tai_lap.py phan-tich` so kết quả chạy lại với tệp này. Chỉ có số, tên mô hình và nhãn cột | không sửa tay |
| `tao_tham_chieu.py` | dựng lại tệp trên: chép nguyên các nhánh liệt kê ở `MUC` từ tệp kết quả tải từ Drive | `python3 -I tools/tao_tham_chieu.py <thư mục gốc có results/ theo bố cục của Drive> tools/tham_chieu_tai_lap.json` |
| `thu_sua_sai.py` | thử sửa sai từng con số trong một tệp văn bản trên một BẢN SAO của repo, để xem test dò số có bắt được không | `python3 tools/thu_sua_sai.py MODEL_CARD.md tests/test_goi_tai_lap.py`; `python3 tools/thu_sua_sai.py data/DATASHEET.md tests/test_report_d1.py`; `python3 tools/thu_sua_sai.py requirements.txt tests/test_goi_tai_lap.py --chi-ghim` |

- `thu_sua_sai.py` cần môi trường có pytest và numpy; mỗi con số chạy lại tệp test một lần (model card: 207 con số, khoảng 2 phút). Kết quả ngày 30/11/2026: model card 200/207, datasheet 282/323, `requirements.txt` 9/10 (chỗ sót là số nằm trong dòng chú thích). Các chỗ sót còn lại không phải số đo: số thứ tự, tên chế độ ("8 bit"), giờ dựng tệp, số câu được đổi đáp án ở đề ĐGNL.
- `python3 tai_lap.py soat` gọi bốn script `soat_nb06.py`, `soat_nb11.py`, `soat_d4.py`, `soat_nb17.py` với đúng tham số, từ một thư mục gốc có bố cục của Drive: không cần tự xếp thư mục `nb07` … `nb10`, `cham` như mô tả ở trên.

## Notebook 18: A3 trên câu hỏi thật (thêm 30/11/2026, tối)
Notebook 02 ghi cứng 10 câu mẫu cho Mục 7–8; notebook 18 làm lại hai mục đó trên 500 câu của `eval_main.jsonl` (vị trí 101–600 của thứ tự xáo cố định; 16 câu đầu cho phần đầu ra từng lớp), ghi vào thư mục mới `results/18_A3_dau_ra_cau_that`.

| Script | Việc | Cách dùng |
|---|---|---|
| `tao_nb18.py` | sinh notebook 18 | `python3 tools/tao_nb18.py notebooks/18_A3_dau_ra_cau_that.ipynb` |
| `thu_nb18.py` | chạy thử trên máy với torch THẬT và một mô hình nhỏ GIẢ (số liệu là số giả) | `<python có torch> tools/thu_nb18.py <notebook> <thư mục gốc giả lập> <repo> <ca_bo|thu_roi_ca_bo|ngat> [thư mục bản ghi lượt chấm chính]` |
| `soat_nb18.py` | soát kết quả: tính lại mọi con số tổng hợp từ tệp theo từng lớp và theo từng câu, chỉ dùng thư viện chuẩn | `python3 -I tools/soat_nb18.py <results/18_A3_dau_ra_cau_that> <eval_main.jsonl> [thư mục bản ghi lượt chấm chính | -] [results/02_A3_luong_tu_hoa | -] [hậu tố]` |

- `soat_nb18.py` KHÔNG coi độ lệch của phép kiểm môi trường là lỗi (nó chỉ kiểm rằng notebook tính đúng độ lệch đó): khi dùng số, phải tự xem `lech_logp_lon_nhat` và `n_doi_lua_chon` ở phần B.

## Sau khi notebook 18 chạy xong (30/11/2026 tối)
- `tao_tham_chieu_a3.py`: `python3 -I tools/tao_tham_chieu_a3.py <thư mục results/18 tải về> <thư mục bản ghi lượt chấm chính> tools/tham_chieu_a3_cau_that.json`. Chép ba bảng của `a3_cau_that.json` (đã được `soat_nb18.py` tính lại) và tính thêm vài số từ tệp theo từng lớp, từng câu (phân bố độ lệch khi kiểm môi trường, khoảng cách giữa hai phương án dẫn đầu ở các câu đổi lựa chọn, lớp có tỉ số |e|/cận lớn nhất). Tệp ra không chứa mã câu hỏi; `tests/test_report_a3.py` đọc nó để dò hai bảng và lời văn của A3, B4.
- `kiem_rut_gon.py` có thêm bảng `VIET_THEM`: phần viết thêm vào phụ lục sau khi rút gọn (hiện chỉ có mục đo trên câu hỏi thật của A3). Số trong phần đó được coi là số gốc của mục, nên câu tóm tắt ở thân bài vẫn bị bắt khi ghi một số không có ở đó.
- `tao_nb18.py`: ô "Kết quả sau khi chạy" đã điền; bản đã chạy trên Drive giữ nguyên, mười ô mã của hai bản trùng nhau.

## Ứng dụng web trình diễn (notebook 19)

Không sinh số liệu nào của báo cáo. Phần lõi ở `src/demo/app.py` (đọc tệp tải lên, chấm bốn thứ tự phương án, tập dự đoán LAC, quy tắc từ chối), test ở `tests/test_demo_app.py`.

| Tệp | Làm gì | Cách chạy |
|---|---|---|
| `tao_nb19.py` | sinh notebook 19 (nạp Qwen3.5-4B, tính ngưỡng từ lượt chấm chính, bật giao diện Gradio trên Colab) | `python3 tools/tao_nb19.py notebooks/19_demo_web.ipynb` |
| `python3 -m src.demo.app` | xem thử giao diện trên máy không có GPU, bằng bộ chấm giả (mọi số là số giả; cần cài `gradio`) | `python3 -m src.demo.app 7860` |

