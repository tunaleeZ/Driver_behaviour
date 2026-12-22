# Các điểm cần sửa trong báo cáo `main (2).pdf`

Đối chiếu báo cáo 7 trang với code trên nhánh `improve/eval-and-phone` và kết quả ngày 22/12/2026. Mỗi mục có đoạn thay thế dán thẳng vào bài được. Công thức viết dạng LaTeX.

**Ba việc quan trọng nhất:**

1. **Báo cáo chưa có chương kết quả và chưa có kết luận.** Mục 4 và 5 của file này là bản viết sẵn.
2. **Dữ liệu và cách train đã đổi:** 791 → 927 clip, val loss theo clip, EMA (mục 3).
3. **Có vài chỗ báo cáo ghi khác code** (mục 2). Cần sửa kể cả khi không dùng phương pháp mới.

---

## 1. Danh sách sửa nhanh

| # | Vị trí | Đang ghi | Sửa thành | Loại |
|---|---|---|---|---|
| 1 | IV.C, bước 6 | patience = 10 | **patience = 12** | Sai so với code |
| 2 | II.B.4 | 35 điểm quanh "mắt, lông mày, sống mũi, miệng và viền hàm" | **mắt, miệng, đầu mũi, cằm, trán và hai mép mặt** (không có điểm lông mày) | Sai so với code |
| 3 | IV.B.1, Hình 6, IV.D | valid_ratio tính trên cửa sổ T = 15 | **Tính trên 2 giây gần nhất** | Sai so với code |
| 4 | IV.B.2 | pitch_norm có giá trị nền khoảng 0.40 | **0.40 là giá trị dự phòng**; giá trị nền đo theo từng người (0.267 ở `1213.mp4`) | Sai so với code |
| 5 | IV.D | "Xử lý trực tuyến" | **Xử lý video đã ghi, theo nhiều lượt** | Sai so với code |
| 6 | Bảng I, dòng sleepy | Mắt khép hờ, chớp mắt chậm, ngáp… | **Nhắm mắt kéo dài hoặc gục đầu** | Định nghĩa nhãn |
| 7 | Bảng IV, dòng MAR | sleepy | **Đặc trưng bổ trợ; ngáp không tính là sleepy** | Định nghĩa nhãn |
| 8 | Tóm tắt, III.C, Bảng III | 791 clip, 169 người | **927 clip, 174 người** | Phương pháp mới |
| 9 | III.C.1 | 119 / 25 / 25 người | **124 / 25 / 25 người** | Phương pháp mới |
| 10 | III.C, đoạn sau Bảng III | "DSM chỉ có sleepy" | **Ở dữ liệu gốc**; train mới đã có 101 clip normal của DSM | Phương pháp mới |
| 11 | IV.C | Chưa có | **Thêm val loss theo clip và EMA** | Phương pháp mới |
| 12 | IV.C, bước 6 | Chọn "hoàn toàn trên Validation" theo quy tắc 1 std | **Nói rõ ngoại lệ** (mục 3.5) | Trung thực |
| 13 | Tóm tắt | Không có kết quả | **Thêm câu kết quả** (mục 3.1) | Thiếu |
| 14 | Chương V, VI | Không có | **Thêm kết quả và kết luận** (mục 4, 5) | Thiếu |
| 15 | Tài liệu tham khảo | DriverMVT, DSM, VP không có nguồn | **Thêm trích dẫn** (mục 6) | Thiếu |

---

## 2. Sửa chỗ ghi khác code

### 2.1 Điểm mốc khuôn mặt (II.B.4)

> Từ lưới 478 điểm của MediaPipe, hệ thống chọn K = 35 điểm mốc gồm 12 điểm quanh hai mắt, 18 điểm quanh miệng, đầu mũi, cằm, đỉnh trán và hai mép mặt, lưu trữ dưới dạng tọa độ 2D (x, y).

Ở III.E, câu "đánh mất hình dạng viền má" nên đổi thành "đánh mất hình dạng khuôn mặt", vì viền má chỉ có 2 điểm.

### 2.2 Tỷ lệ mặt hợp lệ trong Hybrid (IV.B.1, IV.D, Hình 6)

> Khi tỷ lệ khung hình phát hiện được mặt trong 2 giây gần nhất xuống dưới 0.50, hệ thống tắt đóng góp của nhánh LSTM và định tuyến quyết định sang nhánh YOLOv8n.

Hình 6 đang đặt "T = 15" và "valid_ratio < 0.50" cạnh nhau; thêm "(2 giây gần nhất)" vào sau valid_ratio.

### 2.3 Chỉ số cúi đầu (IV.B.2)

> …chỉ số độ cúi đầu chuẩn hóa không thứ nguyên $pitch_{norm}$, ước lượng từ tỷ số vị trí dọc mũi–mắt–cằm. Giá trị nền là trung vị trong cửa sổ hiệu chuẩn của từng người; nếu không cửa sổ nào đạt chuẩn thì dùng giá trị dự phòng 0.40.

### 2.4 Trực tuyến hay ngoại tuyến (IV.D)

Script demo nhận **video đã ghi**: chạy LSTM cho cả video, quét MediaPipe và YOLO, hiệu chuẩn, rồi mới hợp nhất và vẽ. Thay câu mở đầu:

> Bản cài đặt hiện tại xử lý video đã ghi theo nhiều lượt. Logic hợp nhất trên từng khung hình được tóm tắt như sau:

Thêm vào bước LSTM: "xác suất giữa các cửa sổ được làm mượt bằng trung bình mũ (span = 5)".

Các câu "tốc độ gần thời gian thực" (III.A.2) nên ghi là **mục tiêu thiết kế**, vì nhóm chưa đo FPS.

### 2.5 Vai trò thật của LSTM trong Hybrid (thêm vào cuối IV.B.4)

> Khi nhánh luật được bật, Landmark-LSTM không thể tự kích hoạt cảnh báo sleepy mà chỉ cộng thêm tối đa 0.14 vào độ tin cậy sau khi luật nhắm mắt đã kích hoạt. Với lớp phone, LSTM chỉ quyết định khi $p_{phone} \geq 0.92$ kết hợp cúi đầu từ 1.5 giây. Do đó nhãn cuối của Hybrid chủ yếu do luật hình học và YOLOv8n quyết định.

### 2.6 Hai video demo (thêm vào IV.B)

> Video `1213.mp4` được dùng để tinh chỉnh ngưỡng của nhánh luật, còn `P1042751_720.mp4` được giữ riêng để đánh giá. Ngưỡng của luật tay sát tai được đặt theo hình học, không tinh chỉnh trên video nào.

Vì vậy kết quả sleepy trên `1213.mp4` chỉ là minh họa, không phải đánh giá độc lập.

### 2.7 Bảng I

Dòng sleepy: "Nhắm mắt kéo dài hoặc gục đầu". Mở đầu phần I.A vẫn có thể nhắc ngáp như một dấu hiệu sinh lý, nhưng cần thêm: "Trong đề tài này, ngáp đơn lẻ không được gán nhãn sleepy."

Cột STT của `drowsy` và `drinking` (3, 4) không phải chỉ số lớp trong `configs/labels.yaml` (1, 3). Nên ghi "–" thay cho số ở hai dòng này.

---

## 3. Cập nhật theo phương pháp mới

### 3.1 Tóm tắt

Thay "(791 đoạn video của 169 tài xế độc lập…)" bằng "(927 đoạn video của 174 tài xế…)", và thêm vào cuối:

> Trên tập kiểm thử 25 tài xế độc lập, mô hình đề xuất đạt Macro-F1 0.830 ± 0.012 qua 5 hạt giống, cao hơn mô hình chỉ dùng đặc trưng hình học (0.739 ± 0.022). Việc rà soát nhãn và bổ sung dữ liệu tài xế tỉnh táo làm giảm tỷ lệ báo nhầm buồn ngủ trên nguồn DSM từ 82% xuống 0% (55 đoạn của 2 tài xế), đổi lại Macro-F1 giảm 0.026 so với cấu hình trước đó.

### 3.2 Dữ liệu (III.C)

Thêm mục con sau Bảng III:

> **Rà soát nhãn và bổ sung dữ liệu.** Kiểm tra độ mở mắt trên các đoạn sleepy của nguồn DSM cho thấy 29/149 đoạn có mắt nhắm dưới 0.4 giây, không phù hợp với định nghĩa sleepy của đề tài. Các đoạn này bị loại khỏi cả ba tập (17 train, 10 validation, 2 test). Tiêu chí chỉ dựa trên EAR so với mức mở mắt bình thường của từng video, không dựa trên dự đoán của mô hình.
>
> Ngoài ra, DSM ban đầu chỉ có nhãn sleepy, khiến mô hình có thể học đặc điểm của nguồn thay vì hành vi. Nhóm bổ sung vào tập train 165 đoạn từ bộ NITYMED, nguồn gốc của DSM: 64 đoạn sleepy (EAR dưới 0.5 lần mức bình thường trong ít nhất 0.8 giây) và 101 đoạn normal (mắt mở rõ, không ngáp, cách mọi đoạn nhắm mắt ít nhất 1 giây). Nhãn được gán tự động theo EAR. Bản đồ phân chia của 169 tài xế ban đầu được giữ nguyên; 5 tài xế mới chỉ nằm trong tập train.

**Bảng III mới** (số đoạn, sau khi làm sạch và bổ sung):

| Nguồn | N | S | P | Đặc điểm nổi bật |
|---|---|---|---|---|
| 3MDAD | 50 | 50 | 180 | Nguồn duy nhất đủ 3 lớp ở val/test |
| DriverMVT | 95 | 23 | 30 | Đủ 3 lớp nhưng chỉ 2 người (ở train) |
| DSM (NITYMED) | 101 | 184 | 0 | Đoạn normal chỉ có ở train |
| YawDD | 180 | 0 | 0 | Đơn lớp normal |
| VP | 0 | 0 | 26 | Đơn lớp phone |
| NTHU_DDD | 8 | 0 | 0 | Đơn lớp normal |
| **Tổng** | **434** | **257** | **236** | **927 đoạn / 174 tài xế** |

**Bảng mới: phân bố theo tập**

| Tập | Tài xế | Đoạn | N | S | P |
|---|---|---|---|---|---|
| Train | 124 | 744 | 364 | 208 | 172 |
| Validation | 25 | 90 | 35 | 25 | 30 |
| Test | 25 | 93 | 35 | 24 | 34 |

Thêm một câu về phép đo báo nhầm:

> Để đo tỷ lệ báo nhầm, nhóm tách riêng 75 đoạn tỉnh táo của các tài xế DSM thuộc validation (20 đoạn, 2 tài xế) và test (55 đoạn, 2 tài xế). Các đoạn này không tham gia tính Macro-F1.

### 3.3 Val loss theo đoạn (IV.C, bước 5)

> Hàm mất mát trên tập validation được tính trung bình trong từng đoạn trước khi lấy trung bình giữa các đoạn:
>
> $$\mathcal{L}_{val} = \frac{\sum_{s} w_{y_s} \frac{1}{n_s}\sum_{i=1}^{n_s} -\log p_{s,i}(y_s)}{\sum_{s} w_{y_s}}$$
>
> trong đó $n_s$ là số cửa sổ của đoạn $s$ và $w_{y_s}$ là trọng số lớp. Nếu tính theo cửa sổ, chỉ ba đoạn phone dài của nguồn VP đã chiếm khoảng một nửa giá trị mất mát.

### 3.4 EMA trọng số (IV.C, bước 5)

> Sau mỗi bước cập nhật, hệ thống duy trì bản trung bình động của trọng số [Polyak–Juditsky]:
>
> $$\bar{\theta}_t = \beta\,\bar{\theta}_{t-1} + (1-\beta)\,\theta_t, \quad \beta = 0.99$$
>
> Bản $\bar{\theta}$ được dùng để đánh giá trên validation và lưu thành best.pt, giúp giảm dao động giữa các epoch.

Bổ sung các chi tiết còn thiếu: cắt gradient ở ngưỡng 1.0; giảm learning rate một nửa khi val loss không giảm sau 5 epoch (ReduceLROnPlateau); trọng số lớp giới hạn tối đa 10.

### 3.5 Lựa chọn mô hình (IV.C, bước 6)

> Trọng số tốt nhất được lưu theo Macro-F1 trên validation, dừng sớm với patience = 12. Các cấu hình được chạy trên 5 hạt giống (42, 1, 2, 3, 4) và so sánh theo quy tắc một độ lệch chuẩn trên validation. Ở bước cuối, mô hình có dữ liệu bổ sung đạt 0.881, thấp hơn ngưỡng 0.890 của quy tắc này. Nhóm vẫn chọn mô hình đó cho hệ thống demo vì tỷ lệ báo nhầm trên validation giảm từ 53% xuống 0%, yếu tố quan trọng hơn đối với một hệ thống cảnh báo. Quyết định được đưa ra trước khi đánh giá mô hình này trên tập test.

---

## 4. Chương mới: V. KẾT QUẢ THỰC NGHIỆM VÀ THẢO LUẬN

### A. Thiết lập đánh giá

> Kết quả được báo cáo dưới dạng trung bình ± độ lệch chuẩn qua 5 hạt giống. Chỉ số chính là Macro-F1 ở cấp độ đoạn trên toàn bộ các đoạn; đoạn không có cửa sổ hợp lệ được tính là normal. Mọi mô hình trong Bảng A được đánh giá trên cùng tập validation và test đã làm sạch nhãn, trên cùng một máy (CPU).

### B. So sánh các mô hình

**Bảng A. Macro-F1 và tỷ lệ báo nhầm**

| Mô hình | Dữ liệu train | Val | Test | Test, 3MDAD | Báo nhầm (test) |
|---|---|---|---|---|---|
| Geo-LSTM (D = 4), 1 s | mới | 0.670 ± 0.060 | 0.696 ± 0.056 | 0.504 ± 0.084 | 0% |
| Geo7-LSTM (D = 7), 1 s | mới | 0.806 ± 0.014 | 0.739 ± 0.022 | 0.595 ± 0.033 | 0% |
| Landmark-LSTM, 2 s | gốc | 0.706 ± 0.027 | 0.793 ± 0.022 | 0.661 ± 0.041 | 51% ± 32% |
| Landmark-LSTM, 1 s | gốc | **0.907 ± 0.017** | **0.856 ± 0.009** | **0.666 ± 0.034** | 82% ± 6% |
| **Landmark-LSTM, 1 s + EMA (đề xuất)** | mới | 0.881 ± 0.019 | 0.830 ± 0.012 | 0.642 ± 0.039 | **0%** |

Hai mô hình Geo dùng cùng cách train với mô hình đề xuất (val loss theo đoạn, EMA).

> Với cùng dữ liệu và cách huấn luyện, bổ sung 35 điểm mốc khuôn mặt giúp Macro-F1 trên test tăng từ 0.739 (Geo7-LSTM) lên 0.830, cho thấy đặc trưng hình học rút gọn làm mất thông tin cần thiết. Rút cửa sổ từ 2 giây xuống 1 giây tăng Macro-F1 từ 0.793 lên 0.856, chủ yếu do các đoạn DSM dài 1 giây không còn bị bỏ qua. Mô hình đề xuất có Macro-F1 thấp hơn cấu hình 1 giây trên dữ liệu gốc 0.026, nhưng loại bỏ được báo nhầm trên các đoạn kiểm tra: 82% xuống 0%.

**Bảng B. F1 từng lớp trên test**

| Mô hình | normal | sleepy | phone |
|---|---|---|---|
| Landmark-LSTM, 2 s | 0.818 ± 0.011 | 0.760 ± 0.053 | 0.802 ± 0.021 |
| Landmark-LSTM, 1 s | 0.900 ± 0.012 | 0.848 ± 0.014 | 0.820 ± 0.008 |
| Đề xuất | 0.881 ± 0.009 | 0.802 ± 0.010 | 0.809 ± 0.018 |

**Bảng C. Ma trận nhầm lẫn trên test, mô hình đề xuất, hạt giống 42** (hàng là nhãn thật; hình: `docs/hinh/ma_tran_test_model_moi_s42.png`)

| | normal | sleepy | phone |
|---|---|---|---|
| **normal** | 31 | 1 | 3 |
| **sleepy** | 2 | 19 | 3 |
| **phone** | 3 | 4 | 27 |

> Mô hình phân loại đúng 77/93 đoạn (Macro-F1 0.824). 13 trong 16 lỗi liên quan đến lớp phone, phù hợp với giới hạn của mô hình chỉ quan sát khuôn mặt.

### C. Quá trình huấn luyện và chống quá khớp

> Với val loss theo đoạn và EMA, mức thay đổi trung bình của val loss giữa hai epoch giảm từ 0.058 xuống 0.013 trong khi Macro-F1 trên validation gần như không đổi (0.882 và 0.881). Hiện tượng quá khớp vẫn còn: ở hạt giống 42, val loss đạt đáy 0.365 tại epoch 20 rồi tăng lên 0.484. Tăng cường dữ liệu, dropout 0.5 kèm weight decay, dừng theo val loss và giảm kích thước ẩn xuống 32 đều không cải thiện rõ Macro-F1.

Hình: `docs/hinh/loss_truoc_sau_ema.png`.

### D. Độ ổn định theo người lái

> Kiểm định chéo 5 phần theo người lái, thực hiện với cấu hình 1 giây trên dữ liệu gốc, đạt Macro-F1 0.803 ± 0.077, so với 0.673 ± 0.054 của cửa sổ 2 giây. Độ lệch lớn giữa các phần cho thấy kết quả phụ thuộc đáng kể vào nhóm tài xế được giữ lại.

**Chưa chạy CV cho mô hình đề xuất**, nên phải ghi rõ "cấu hình 1 giây trên dữ liệu gốc".

### E. Học tắt theo nguồn dữ liệu

> Bộ phân loại tuyến tính dự đoán đúng nguồn video với độ chính xác 96.2% từ chính đặc trưng đầu vào, so với 36.0% khi luôn đoán nguồn đông nhất. Trên 3MDAD, nguồn duy nhất đủ ba lớp trong tập test, mô hình đề xuất chỉ đạt 0.642, thấp hơn nhiều so với 0.830 trên toàn tập. Kết quả tổng thể vì vậy một phần phản ánh sự trùng lặp giữa nguồn và nhãn. Bổ sung đoạn normal cho DSM khắc phục trực tiếp một trường hợp của hiện tượng này; các nguồn đơn lớp còn lại chưa được xử lý.

Phép đo 96.2% thực hiện trên dữ liệu gốc.

### F. Kết quả hệ thống Hybrid trên video thực tế

**Bảng D. Kết quả trên hai video demo**

| Video | Hybrid | Thời gian LSTM chạy riêng báo sleepy: trước → đề xuất |
|---|---|---|
| `1213.mp4` (74 s) | phone khoảng giây 13–40; sleepy ngắn quanh giây 40, 53, 61, 63 | 95% → 37% |
| `P1042751_720.mp4` (129 s) | sleepy ngắn quanh giây 34, 45, 67; còn lại gần như toàn normal | 94% → 12% |

> Trên `1213.mp4`, luật tay sát tai duy trì nhãn phone trong phần lớn đoạn nghe điện thoại, trong khi YOLOv8n chỉ phát hiện điện thoại ở khoảng giây 29–31 và 34–37. Khi thay mô hình trước bằng mô hình đề xuất, nhãn cuối của Hybrid không thay đổi ở khung hình nào, cho thấy quyết định trên hai video này đến từ nhánh luật và YOLOv8n. Sự khác biệt chỉ xuất hiện khi xét riêng LSTM. Do chưa có nhãn từng khung hình, kết quả này mang tính minh họa.

### G. Hạn chế

> (1) Tập validation và test nhỏ, mỗi tập 25 tài xế. (2) Tỷ lệ báo nhầm 0% được đo trên 55 đoạn của 2 tài xế, chọn bằng cùng tiêu chí mắt mở rõ với các đoạn normal bổ sung vào train, nên có thể lạc quan. (3) Nhãn của 165 đoạn bổ sung được gán tự động và chưa kiểm tra thủ công toàn bộ. (4) Tập test đã được dùng để báo cáo các cấu hình trước, nên không còn hoàn toàn mới. (5) F1 sleepy trên 3MDAD chỉ đạt 0.534, thấp hơn cấu hình 2 giây (0.652). (6) Luật tay sát tai có thể báo nhầm khi tài xế chống tay lên má. (7) Tốc độ xử lý chưa được đo.

---

## 5. Chương mới: VI. KẾT LUẬN VÀ HƯỚNG PHÁT TRIỂN

> Đề tài đã xây dựng hệ thống nhận diện ba trạng thái tài xế từ chuỗi đặc trưng khuôn mặt, với quy trình phân chia độc lập theo người lái và đánh giá trên nhiều hạt giống. Mô hình đề xuất đạt Macro-F1 0.830 ± 0.012 trên tập test, cao hơn các mô hình chỉ dùng đặc trưng hình học. Rà soát nhãn và bổ sung dữ liệu tài xế tỉnh táo giúp loại bỏ lỗi báo nhầm trên các đoạn kiểm tra của nguồn DSM, đổi lại một phần nhỏ Macro-F1. Kiến trúc Hybrid bổ sung khả năng nhận diện điện thoại áp tai mà YOLOv8n thường bỏ sót.
>
> Hướng phát triển gồm: thu thập dữ liệu có đủ ba lớp trong cùng một nguồn để giảm học tắt; kiểm tra thủ công nhãn bổ sung; kiểm định chéo cho mô hình đề xuất; gán nhãn từng khung hình cho video thực tế để đo độ chính xác của Hybrid; tăng vai trò của LSTM trong bước hợp nhất; và đo tốc độ xử lý trên thiết bị biên.

---

## 6. Tài liệu tham khảo cần thêm

| Dùng cho | Trích dẫn |
|---|---|
| DriverMVT | W. Othman, A. Kashevnik, A. Ali, and N. Shilov, "DriverMVT: In-cabin dataset for driver monitoring including video and vehicle telemetry information," *Data*, vol. 7, no. 5, p. 62, 2022, doi: 10.3390/data7050062. |
| DSM (NITYMED) | N. Petrellis, N. Voros, C. Antonopoulos, G. Keramidas, P. Christakos, and P. Mousouliotis, "NITYMED," Kaggle, 2022, doi: 10.34740/KAGGLE/DSV/3921886. |
| EMA | B. T. Polyak and A. B. Juditsky, "Acceleration of stochastic approximation by averaging," *SIAM J. Control Optim.*, vol. 30, no. 4, pp. 838–855, 1992, doi: 10.1137/0330046. |
| VP | **Nhóm tự bổ sung.** Repo không ghi bộ này lấy từ đâu. |

Tác giả NITYMED yêu cầu trích dẫn thêm ít nhất một bài báo của họ; danh sách nằm trên [trang dữ liệu](https://ieee-dataport.org/node/9631). Giấy phép CC BY-ND 4.0: không đăng lại video.

---

## 7. Lưu ý trước khi nộp

- **Không đưa 0.878 hoặc 0.918 vào Bảng A.** Hai số này chạy trên Colab với nhãn gốc.
- **Bảng II ghi huấn luyện trên GPU Colab/Kaggle**, còn số trong Bảng A chạy trên CPU local. Giữ câu "trên cùng một máy (CPU)" ở mục V.A, hoặc train lại trên Colab rồi thay **toàn bộ** bảng.
- **Không viết** "mô hình mới chính xác hơn", "đã hết quá khớp", hay "video demo chứng minh LSTM hoạt động tốt".
- **Hình 5** không cần đổi. **Hình 6** chỉ sửa chú thích valid_ratio (mục 2.2).
- Báo cáo sẽ dài hơn 7 trang. Nếu bị giới hạn trang, rút gọn phần 5 lớp mở rộng (I.C), CNN-LSTM và các công thức LSTM trước.
