# Model card – Ba mô hình ngôn ngữ mã nguồn mở trên đề trắc nghiệm tiếng Việt (Đề tài 12)

> Nhóm **không huấn luyện và không tinh chỉnh** mô hình nào. Tài liệu này mô tả ba mô hình có sẵn **như chúng được nạp, chấm và triển khai trong bài tập này**: cách chấm, kết quả đo được, cấu hình khuyến nghị và giới hạn. Thông tin về kiến trúc và dữ liệu huấn luyện thuộc về model card gốc của từng mô hình.
>
> Mọi con số đo được trong tệp này chép từ báo cáo (`report/`, mục ghi trong ngoặc); `tests/test_goi_tai_lap.py` dò từng số với báo cáo. Thứ tự bộ ba luôn là Qwen3.5-0.8B / Qwen3.5-4B / Gemma 4 E2B.

## 1. Mô hình

| Vai trò trong mã | Mô hình trên Hugging Face | Số tham số | Giấy phép | Kho tạo ngày | Bản (commit) |
|---|---|---|---|---|---|
| `nhap`: mô hình nháp của speculative decoding | `Qwen/Qwen3.5-0.8B` | 873 438 784 | Apache-2.0 | 28/2/2026 | `2fc06364715b` |
| `dich`: mô hình đích; cũng là mô hình viết biến thể ở D2(b) | `Qwen/Qwen3.5-4B` | 4 659 865 088 | Apache-2.0 | 27/2/2026 | `851bf6e806ef` |
| `thu_ba`: mô hình thứ ba | `google/gemma-4-E2B-it` | 5 123 178 051 | Apache-2.0 | 2/3/2026 | `4adf15748de9` |

- **Nguồn của bảng:** siêu dữ liệu của ba kho trên Hugging Face, đọc ngày 30/11/2026. Số tham số là tổng số phần tử của tệp trọng số, tính cả các phần không phải tháp ngôn ngữ.
- **Bản đã dùng không được notebook ghi lại.** Mô hình được nạp theo tên, tức bản mới nhất lúc chạy (25–29/11/2026). Ba mã commit ở trên là bản hiện hành ngày 30/11/2026; cả ba kho có ngày sửa cuối (2/3/2026, 2/3/2026, 3/11/2026) trước lượt chạy đầu tiên, nên đó cũng là bản đã dùng. Muốn chạy lại cho chắc thì truyền `revision=<commit>` khi nạp.
- **Cả ba là mô hình đa phương thức;** bài tập này chỉ dùng đầu vào chữ.
- **Kiến trúc** (đọc từ cấu hình mô hình): Qwen3.5 cứ bốn lớp thì ba lớp Gated DeltaNet và một lớp attention kiểu GQA; Gemma 4 E2B dùng attention kiểu MQA, phần lớn các lớp có cửa sổ trượt. Hệ quả cho bộ nhớ cache: mục B5 của báo cáo.
- **Mốc dữ liệu huấn luyện:** model card của `google/gemma-4-E2B-it` ghi dữ liệu tiền huấn luyện có mốc tháng 1/2025. Model card của hai mô hình Qwen3.5 không nêu mốc; bài tập dùng tháng 3/2026 (sau ngày tạo kho) làm cận trên (mục D2).

### Cách nạp và cách chấm

- **Nạp:** `src/utils/models.py`, hàm `load_model(model_id, mode)`: `AutoProcessor` và `AutoModelForMultimodalLM`, toàn bộ mô hình trên một GPU. Ba chế độ: `fp16`; `int8` là `BitsAndBytesConfig(load_in_8bit=True)` (LLM.int8); `int4` là NF4 với phép tính ở FP16. Chế độ suy nghĩ tắt (`enable_thinking=False`).
- **Chấm một câu trắc nghiệm** (mục A1): mô hình đọc câu hỏi và bốn phương án, lượt trả lời được mở sẵn bằng tiền tố `Đáp án: **`; điểm của mỗi phương án là xác suất của chữ cái A, B, C, D ở token kế tiếp, chuẩn hóa trên bốn chữ cái. Mỗi câu được chấm bốn lần với bốn phép dịch vòng thứ tự phương án; xác suất dùng để dự đoán là trung bình của bốn lượt sau khi đưa về phương án gốc ("khử thiên lệch"). Mô hình **không viết lời giải**.
- **Lượt khối xác suất thấp:** lượt mà bốn chữ cái nhận tổng xác suất dưới 0,5 bị loại; câu không còn lượt nào tính là sai. Quy tắc này chỉ đụng tới Gemma 4 E2B (56 lượt, 8 câu).
- **Môi trường đo:** Google Colab, GPU Tesla T4; `python 3.13.16`, `torch 2.14.1+cu130`, `transformers 5.24.1`, `bitsandbytes 0.50.2`, `flash-linear-attention 0.6.0` (xem `requirements.txt`).

## 2. Mục đích sử dụng

- **Dùng cho:** nghiên cứu và học tập về đánh giá mô hình ngôn ngữ: đo độ chính xác trên câu trắc nghiệm bốn phương án bằng tiếng Việt ở mức thi tốt nghiệp THPT, kèm khoảng tin cậy, tập dự đoán conformal, và quy tắc từ chối trả lời.
- **Không dùng cho:**
  - chấm điểm, xếp loại hay tư vấn ôn thi cho học sinh: mô hình tốt nhất vẫn sai hơn một phần tư số câu khi buộc phải trả lời;
  - câu cần hình, đồ thị, Atlat, và câu tự luận: các câu đó bị loại khỏi bộ đề nên chưa được đo;
  - kết luận về khả năng lập luận: cách chấm chỉ đọc một chữ cái;
  - áp bảo đảm thống kê sang loại đề khác: bảo đảm của conformal cần câu mới hoán đổi được với câu hiệu chuẩn (đề 2017–2023).

## 3. Yếu tố ảnh hưởng tới kết quả

Kết quả được báo theo các yếu tố sau, vì cả ba đều làm con số đổi rõ:

- **Môn** (8 môn) và **mức độ** ước lượng CB/PH. Nhãn mức độ suy từ vị trí câu trong đề, không phải nhãn chính thức (datasheet, Mục 2).
- **Dạng phương án:** phương án là con số hay là chữ.
- **Vị trí của đáp án đúng:** cả ba mô hình thiên về một số vị trí. Độ chính xác chênh 0,305 / 0,154 / 0,122 giữa vị trí tốt nhất và kém nhất của đáp án đúng, và mô hình chỉ chọn cùng một nội dung ở cả bốn hoán vị trên 0,283 / 0,593 / 0,493 số câu (mục A1). Vì vậy mọi kết quả dưới đây là kết quả đã khử thiên lệch.
- **Chế độ số học** của mô hình đích: FP16, INT8, INT4.

## 4. Thước đo

- **Độ chính xác khử thiên lệch**, kèm khoảng Wilson 95%. Khoảng này đo độ bất định do bộ câu là một mẫu hữu hạn; cách chấm không có bước ngẫu nhiên nên chạy lại cho đúng hoặc sát con số cũ (một lần chấm lại trùng từng bit; một lần khác hai mô hình Qwen đổi lựa chọn ở 3 trên 500 câu, xem phụ lục A3 của báo cáo).
- **So sánh hai mô hình hoặc hai chế độ:** kiểm định McNemar chính xác trên cùng bộ câu, hiệu chỉnh Bonferroni.
- **Hiệu chuẩn:** ECE với 10 khoảng.
- **Tập dự đoán conformal** (hàm điểm LAC, 1 trừ xác suất): độ phủ và kích thước tập, trung bình ± độ lệch chuẩn qua 5 cách chia hiệu chuẩn/kiểm tra.
- **Quy tắc từ chối:** tỉ lệ trả lời, độ chính xác khi trả lời, và tỉ lệ câu vừa được trả lời vừa sai trên tổng số câu (đại lượng được bảo đảm không vượt α).
- **Triển khai:** thời gian một lượt chấm, thời gian mỗi token khi giải mã, bộ nhớ GPU; trung bình ± độ lệch chuẩn qua 5 lượt đo.

## 5. Dữ liệu đánh giá

- **Tập đánh giá chính:** 5 713 câu của đề thi tốt nghiệp THPT 2017–2023, tám môn, chỉ câu bốn phương án đọc được bằng chữ. Mọi kết quả ở Mục 6, trừ dòng D2(c), tính trên tập này.
- **Tập đề 2025–2026:** 1 072 câu, tách riêng, chỉ dùng để so trước/sau mốc dữ liệu.
- Nguồn, cách lọc, sai số của đáp án và giới hạn của bộ dữ liệu: `data/DATASHEET.md`. Đáng nhớ nhất: ba phần tư số câu của tập chính chỉ có ở một nguồn, và ở các câu đó ước khoảng 1,1% đáp án còn sai; đề 2017–2023 là đề công khai, mô hình có thể đã gặp khi huấn luyện.

## 6. Kết quả

### 6.1. Độ chính xác (mục D3)

| Môn | Số câu | Qwen3.5-0.8B | Qwen3.5-4B | Gemma 4 E2B |
|---|---|---|---|---|
| Toán | 1 235 | 0,399 | 0,612 | 0,477 |
| Vật lí | 640 | 0,489 | 0,680 | 0,525 |
| Hóa học | 693 | 0,466 | 0,651 | 0,449 |
| Sinh học | 642 | 0,463 | 0,726 | 0,569 |
| Lịch sử | 789 | 0,487 | 0,745 | 0,653 |
| Địa lí | 419 | 0,518 | 0,761 | 0,630 |
| Giáo dục công dân | 781 | 0,665 | 0,851 | 0,800 |
| Tiếng Anh | 514 | 0,593 | 0,883 | 0,813 |
| **Cả bộ** | 5 713 | **0,499** | **0,724** | **0,599** |

- Khoảng Wilson 95% trên cả bộ: [0,486; 0,512], [0,712; 0,735], [0,586; 0,612]. Mức đoán mò là 0,25.
- Chỉ chấm thứ tự phương án gốc thì được 0,465 / 0,698 / 0,582: khử thiên lệch thêm 1,7 đến 3,4 điểm phần trăm.
- Ba mô hình khác nhau có ý nghĩa ở cả ba cặp (McNemar, sau Bonferroni): Qwen3.5-4B hơn Gemma 4 E2B 0,1245; Gemma 4 E2B hơn Qwen3.5-0.8B 0,1001.

### 6.2. Tập dự đoán conformal, LAC (mục D3)

| Mô hình | α | Độ phủ | Kích thước tập | Tập một phương án |
|---|---|---|---|---|
| Qwen3.5-0.8B | 0,05 | 0,948 ± 0,007 | 3,05 ± 0,05 | 11,6% |
| Qwen3.5-0.8B | 0,10 | 0,900 ± 0,007 | 2,69 ± 0,03 | 16,1% |
| Qwen3.5-4B | 0,05 | 0,951 ± 0,005 | 1,99 ± 0,01 | 47,5% |
| Qwen3.5-4B | 0,10 | 0,903 ± 0,012 | 1,69 ± 0,04 | 54,8% |
| Gemma 4 E2B | 0,05 | 0,951 ± 0,005 | 2,65 ± 0,02 | 30,9% |
| Gemma 4 E2B | 0,10 | 0,900 ± 0,007 | 2,27 ± 0,02 | 37,9% |

- Độ phủ đạt mục tiêu **trên cả bộ**. Theo môn thì không: với α = 0,1, độ phủ ở Lịch sử và Địa lí chỉ từ 0,810 đến 0,872, trong khi Toán, Vật lí, Hóa học được phủ thừa.
- Với α = 0,1, tập đủ bốn phương án (tập không nói lên điều gì) chiếm 27,0% / 4,4% / 25,3% số câu.
- Tập dự đoán của phần tự cài trùng thư viện MAPIE ở cả 17 142 trên 17 142 tập được so (mục A2).

### 6.3. Lượng tử hóa mô hình đích Qwen3.5-4B (mục D4)

| Chế độ | Độ chính xác | ECE | Một lượt chấm (ms) | Giải mã (ms/token) | Bộ nhớ sau khi tải (GiB) |
|---|---|---|---|---|---|
| FP16 | 0,7236 | 0,0269 | 168,6 ± 3,7 | 63,5 ± 1,1 | 8,455 |
| INT4 (NF4) | 0,7119 | 0,0135 | 226,7 ± 2,8 | 82,5 ± 1,3 | 3,293 |
| INT8 (LLM.int8) | 0,7208 | 0,0367 | 354,3 ± 4,0 | 216,6 ± 1,1 | 4,848 |

- **Độ chính xác:** INT8 giữ được (FP16 − INT8 = +0,0028, p = 0,82); INT4 mất khoảng một điểm (FP16 − INT4 = +0,0117, p = 0,0022; p của McNemar đã nhân ba).
- **Tốc độ và bộ nhớ:** hai chế độ của bitsandbytes giảm bộ nhớ nhưng làm chậm: giải mã chậm 1,30 lần (INT4) và 3,41 lần (INT8) so với FP16. Số đo trên một GPU T4, lô một chuỗi.
- **INT8 không tái lập được dãy token của giải mã thường** khi đổi cách gom token vào lượt gọi (14 trên 960 vị trí đổi token; FP16 và INT4 không đổi vị trí nào). Cơ chế cột ngoại lai đã bị loại bằng phép đo; nguyên nhân bên trong phép tính 8 bit **chưa xác định**.

### 6.4. Speculative decoding với mô hình nháp Qwen3.5-0.8B (mục D4)

| Mô hình đích | Tỉ lệ token nháp được nhận | Tăng tốc so với giải mã thường |
|---|---|---|
| FP16 | 0,824 | 0,737 ± 0,008 |
| INT4 | 0,809 | 0,865 ± 0,010 |
| INT8 | 0,820 | 1,484 ± 0,017 |

- Tăng tốc dưới 1 là **chậm đi**. Trên T4, cặp mô hình này chỉ có lợi khi mô hình đích đã chậm sẵn (INT8), và ngay cả khi đó vẫn chậm hơn FP16 giải mã thường (147,1 so với 64,5 ms/token). Nguyên nhân là chi phí: một lượt gọi mô hình nháp tốn bằng 0,83 lần một token của mô hình đích FP16.
- Đo trên 6 câu mức PH của Toán, Vật lí, Hóa học, mỗi câu sinh 160 token ở nhiệt độ 0, 5 lượt; số token nháp mỗi vòng chọn trên 3 câu khác.

### 6.5. Quy tắc từ chối trả lời (mục D5)

Quy tắc: trả lời bằng phương án có xác suất cao nhất nếu tập dự đoán LAC ở α = 0,1 có đúng một phương án; từ chối nếu không. Ngưỡng được hiệu chuẩn riêng cho từng môn.

| | Qwen3.5-0.8B | Qwen3.5-4B | Gemma 4 E2B |
|---|---|---|---|
| Tỉ lệ câu được trả lời | 15,7% | 54,8% | 36,6% |
| Độ chính xác khi trả lời | 0,903 | 0,942 | 0,888 |
| Trả lời sai trên tổng số câu | 0,015 | 0,032 | 0,041 |

- Trả lời mọi câu thì độ chính xác trên cùng phần kiểm tra là 0,500 / 0,722 / 0,597.
- Với ngưỡng riêng từng môn, ở mọi môn tỉ lệ trả lời sai không quá 7,0%. Với một ngưỡng chung, Gemma 4 E2B trả lời sai 12,8% số câu Địa lí.
- Ngưỡng riêng từng môn được chọn **sau** khi xem số liệu, nên các con số trên được đo trên chính dữ liệu đã dẫn tới lựa chọn đó.
- Quy tắc không chọn câu giỏi hơn việc xếp hạng theo độ tự tin; nó thêm một ngưỡng có bảo đảm.
- Nhóm câu bất định nhất: Toán, Hóa học, Vật lí; câu mức PH; câu có phương án là con số.

### 6.6. Kiểm soát nhiễm dữ liệu (mục D2)

| Phép kiểm | Đại lượng | Qwen3.5-0.8B | Qwen3.5-4B | Gemma 4 E2B |
|---|---|---|---|---|
| (a) Hoán vị phương án | lợi thế của thứ tự gốc | −0,0034 | +0,0018 | +0,0056 |
| (b) Viết lại đề bài, 1 892 câu | độ chính xác trên biến thể trừ trên câu gốc | +0,0132 | −0,0058 | +0,0005 |
| (c) Đề công bố sau mốc dữ liệu | độ chính xác sau mốc trừ trước mốc | +0,0044 | −0,0103 | +0,0589 |

- Không hiệu nào có ý nghĩa thống kê sau hiệu chỉnh: **không thấy dấu hiệu ghi nhớ** ở cả ba phép kiểm.
- "Không thấy" có giới hạn: phép (c) chỉ phát hiện được mức tụt từ khoảng 0,152 / 0,099 / 0,096 trở lên; phép (b) chỉ áp cho những câu mô hình viết lại được và từ khoảng 0,0226 / 0,0183 / 0,0217.
- Qwen3.5-4B vừa viết biến thể vừa được chấm trên biến thể: kết quả (b) của nó phải đọc riêng.
- Trên các câu chắc chắn công bố sau mốc của từng mô hình, độ chính xác là 0,606 / 0,881 / 0,776.

## 7. Giới hạn và điều cần cân nhắc

- **Đáp án chưa phải đáp án chính thức.** Ba phần tư số câu của tập chính chỉ có ở một nguồn và chưa được kiểm chéo; ở các câu đó ước khoảng 1,1% đáp án sai, tức khoảng 50 câu, cùng cỡ với nửa độ rộng khoảng tin cậy của độ chính xác.
- **Bảo đảm của conformal là bảo đảm trung bình trên cả bộ đề.** Dùng cho riêng một môn thì phải hiệu chuẩn riêng môn đó; không có nhãn môn thì chỉ được hứa mức α trên cả bộ.
- **Mô hình tự tin mà sai ở Lịch sử và Địa lí:** tập dự đoán nhỏ nhưng phủ thiếu. Đây là hai môn rủi ro nhất nếu dùng một ngưỡng chung.
- **Chưa đo:** ảnh hưởng của INT4, INT8 lên tập dự đoán và quy tắc từ chối; quy tắc từ chối trên đề 2025–2026; độ trễ khi gom nhiều chuỗi vào một lô; mọi GPU khác T4.
- **Cách chấm đọc một chữ cái** nên phụ thuộc định dạng: tiền tố `Đáp án: **` được chọn trên 100 câu thử vì với các tiền tố khác, có mô hình không đặt xác suất lên bốn chữ cái (mục A1). Đổi lời nhắc hay tiền tố thì phải kiểm lại khối xác suất trước khi tin con số.
- **Thiên lệch và công bằng:** bộ đề chỉ gồm đề của Bộ GD&ĐT bằng tiếng Việt chuẩn, không có biến số về người học, vùng miền hay nhóm xã hội; bài tập này không đo thiên lệch xã hội của mô hình. Model card gốc của từng mô hình có phần riêng về rủi ro.

## 8. Khuyến nghị triển khai trên GPU 16 GB

- **Mặc định:** Qwen3.5-4B ở FP16, giải mã thường. Vừa bộ nhớ, nhanh nhất, và không chế độ nào đã đo chính xác hơn.
- **Khi bộ nhớ là ràng buộc:** INT4, chấp nhận mất khoảng một điểm phần trăm độ chính xác và giải mã chậm 1,30 lần.
- **Không dùng** INT8 của bitsandbytes khi cần tốc độ hoặc cần kết quả tái lập từng token; không bật speculative decoding với cặp mô hình này trên T4.
- **Khi cần độ tin cậy:** bật quy tắc từ chối ở Mục 6.5 với ngưỡng riêng từng môn, và hiệu chuẩn lại khi đề đổi định dạng.
