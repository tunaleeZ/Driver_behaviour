# Handoff đầy đủ: thay đổi về phương pháp, dữ liệu, kết quả và so sánh với phương pháp trước

Cập nhật 22/12/2026. Nhánh `improve/eval-and-phone`, tách từ `fix/all-code-v2`.

File này đọc độc lập được và là bản mới nhất. [HANDOFF_EVAL_PHONE.md](HANDOFF_EVAL_PHONE.md) giữ các bảng chi tiết và công dụng từng file trên Drive.

Đoạn sửa cho báo cáo: [SUA_BAO_CAO.md](SUA_BAO_CAO.md).

Quy ước: `mean ± std` tính trên 5 seed (42, 1, 2, 3, 4), std mẫu (n−1). Nếu không ghi khác, điểm là macro-F1 **chấm mọi clip** (mục 3.1). "Clip" và "segment" là một.

---

## 1. Tóm tắt và so sánh với phương pháp trước

**Bài toán:** nhận diện 3 trạng thái tài xế: `normal`, `sleepy`, `phone`. `sleepy` gồm nhắm mắt và gục đầu; ngáp không tính là sleepy.

Có 3 mốc để so sánh, mỗi mốc train 5 seed:

| Mốc | Là gì |
|---|---|
| **A. Gốc** | Phương pháp ban đầu, window 2 giây |
| **B. Window 1 giây** ("model cũ" trong file này) | Chỉ đổi window. Đang có trên Drive |
| **C. Hiện tại** ("model mới") | B + sửa dữ liệu + val loss theo clip + EMA. Dùng cho demo |

### 1.1 Kết luận

| Test, cùng máy, cùng nhãn sạch | A. Gốc | B. Window 1 giây | C. Hiện tại |
|---|---|---|---|
| Macro-F1 | 0.793 ± 0.022 | **0.856 ± 0.009** | 0.830 ± 0.012 |
| Báo nhầm sleepy khi người lái DSM đang tỉnh | 51% | 82% | **0%** |

- **C so với A:** tốt hơn cả hai mặt.
- **C so với B:** macro-F1 **giảm** 0.026, đổi lại hết báo nhầm và train ổn định hơn. **Model mới không có điểm cao hơn bản ngay trước**; nó được chọn vì báo buồn ngủ liên tục khi người lái đang tỉnh là lỗi nặng hơn với hệ thống cảnh báo.
- **C kém cả A và B** ở F1 sleepy trên nguồn 3MDAD (bảng 4.1).

### 1.2 Phần model và train đã đổi gì

| | A. Gốc | B. Window 1 giây | C. Hiện tại |
|---|---|---|---|
| Window | 2 giây (30 frame), stride 15 | **1 giây (15 frame), stride 8** | 1 giây, stride 8 |
| Dữ liệu train | 596 clip, 119 người | 596 clip, 119 người | **744 clip, 124 người** |
| Clip sai nhãn | Còn | Còn | **Đã bỏ** |
| Người DSM lúc tỉnh trong train | Không có | Không có | **101 clip** |
| Val loss | Trung bình theo window | Trung bình theo window | **Trung bình theo clip** |
| Trọng số được chấm và lưu | Trọng số cuối epoch | Trọng số cuối epoch | **Trung bình trọng số (EMA 0.99)** |

**Không đổi:** kiến trúc Landmark-LSTM (1 lớp, hidden 64, dropout 0.3), feature, learning rate 0.001, batch 64, hàm loss khi train, cách chọn `best.pt` (val macro-F1 cao nhất) và cách chia người train/val/test.

### 1.3 Phần đánh giá đã đổi gì

| | Trước | Bây giờ |
|---|---|---|
| Clip không có window | Bỏ qua, không chấm | **Tính là đoán `normal`** |
| Số lần train | 1 | **5 seed, báo mean ± std** |
| Kiểm tra độ ổn định | Không có | **CV 5-fold theo người** (đã chạy cho A và B, chưa cho C) |
| Đo riêng từng nguồn | Không có | **Có**, chú ý 3MDAD |
| Đo báo nhầm khi tỉnh | Không có | **Có**: 20 clip val, 55 clip test |

### 1.4 Phần Hybrid đã đổi gì

| | Trước | Bây giờ |
|---|---|---|
| Điện thoại áp tai | Bỏ sót nếu YOLO không thấy | **Báo phone khi tay sát tai từ 1 giây** |
| Chọn model cho demo | Đường dẫn cố định trong code | **`--ckpt`**, không ghi đè video cũ |

Thay đổi dữ liệu nằm ở mục 2, chi tiết từng phương pháp ở mục 3.

---

## 2. Thay đổi về dữ liệu

### 2.1 Dữ liệu gốc

| Nguồn | normal | sleepy | phone | Ghi chú |
|---|---|---|---|---|
| 3MDAD | 50 | 50 | 180 | nguồn duy nhất đủ 3 lớp ở val và test |
| DriverMVT | 95 | 23 | 30 | đủ 3 lớp nhưng chỉ 2 người, đều ở train |
| DSM (NITYMED) | 0 | 149 | 0 | phần lớn clip chỉ dài 1 giây |
| YawDD | 180 | 0 | 0 | |
| VP | 0 | 0 | 26 | |
| NTHU_DDD | 8 | 0 | 0 | |
| **Tổng** | **333** | **222** | **236** | **791 clip, 169 người** |

**Vấn đề:** phần lớn nguồn chỉ có 1 lớp. DSM chỉ có `sleepy`, nên model học được "video DSM = buồn ngủ" thay vì nhìn mắt.

### 2.2 Bỏ 29 clip sai nhãn

29/149 clip `sleepy` của DSM có mắt nhắm **dưới 0.4 giây**, trái với định nghĩa sleepy của nhóm. Bỏ 17 clip train, 10 val, 2 test.

- **Cách tìm:** đo độ mở mắt (EAR) so với mức mở bình thường của chính video đó. Mắt tính là nhắm khi EAR dưới 0.6 lần mức này. Không dùng dự đoán của model để loại clip.
- **Danh sách:** `configs/mislabeled_segments.csv`.

### 2.3 Thêm 165 clip DSM vào train

Lấy thêm từ bộ NITYMED, nguồn gốc của DSM (Kaggle `nikospetrellis/nitymed`). Chỉ thêm vào **train**.

| Loại | Số clip | Số người | Quy tắc gán nhãn tự động |
|---|---|---|---|
| `sleepy` | 64 | 5 người mới | EAR dưới 0.5 lần mức bình thường, kéo dài từ 0.8 giây |
| `normal` | 101 | 13 (8 người đã có trong train, 5 người mới) | Clip 2 giây, mắt mở rõ (EAR trung vị trên 0.85), không ngáp, không mất mặt, cách mọi đoạn nhắm mắt ít nhất 1 giây |

Mục đích của 101 clip `normal` là để train có người DSM **đang tỉnh**, không phải để tăng số lượng lớp normal.

**Danh sách:** `configs/nitymed_extra_segments.csv`.

### 2.4 Bộ kiểm tra báo nhầm (để riêng)

75 clip tỉnh táo của các người DSM thuộc val và test: **20 clip val (2 người), 55 clip test (2 người)**. Chỉ dùng để đo tỉ lệ báo nhầm sleepy, **không trộn vào val/test**.

### 2.5 Dữ liệu trước và sau

| Split | Trước: clip (normal / sleepy / phone) | Sau: clip (normal / sleepy / phone) | Người |
|---|---|---|---|
| Train | 596 (263 / 161 / 172) | **744 (364 / 208 / 172)** | 119 → 124 |
| Val | 100 (35 / 35 / 30) | **90 (35 / 25 / 30)** | 25 |
| Test | 95 (35 / 26 / 34) | **93 (35 / 24 / 34)** | 25 |
| Tổng | 791 | **927** | 169 → 174 |

- **Cách chia người không đổi:** `configs/subject_video_split_map.csv` giữ nguyên. Val và test chỉ mất các clip sai nhãn.
- **Người trong video demo** `P1042751_720.mp4` (`DSM_S94`) bị loại khỏi toàn bộ dữ liệu.
- **Giấy phép:** NITYMED dùng CC BY-ND 4.0. Phải trích dẫn khi dùng, không đăng lại video. Repo chỉ chứa danh sách mốc thời gian.

---

## 3. Thay đổi về phương pháp

### 3.1 Chấm mọi clip

Trước đây clip không tạo được window nào bị bỏ khỏi phép chấm. Với window 2 giây, 23/35 clip sleepy của val không hề được chấm. Bây giờ clip đó tính là model đoán `normal`, vì hệ thống không đưa ra cảnh báo.

Hệ quả: điểm test của cấu hình gốc giảm từ 0.858 xuống **0.776**. Số 0.858 là số cũ quá lạc quan.

### 3.2 Năm seed và cross-validation

- **5 seed:** mỗi cấu hình train 5 lần, báo mean ± std.
- **CV 5-fold theo người:** một người không bao giờ nằm ở cả hai phía. Dùng để báo độ ổn định, không dùng để chọn cấu hình.
- **Quy tắc chọn:** chọn theo val. Cấu hình kém cái tốt nhất không quá 1 std thì coi như bằng nhau, lấy cái đơn giản hơn.

### 3.3 Window 1 giây

Clip DSM chỉ dài 1 giây nên window 2 giây không xem được. Đổi sang 1 giây, val tăng từ 0.641 lên **0.909**.

Phần lớn mức tăng đến từ việc chấm được các clip ngắn này, không phải model nhận biết buồn ngủ tốt hơn: trên test, F1 sleepy của riêng 3MDAD giảm từ 0.652 xuống 0.569.

### 3.4 Các cách chống overfit đã thử nhưng không dùng

So trên val, 5 seed, nhãn gốc, cùng window 1 giây:

| Cách | Val macro-F1 | Kết luận |
|---|---|---|
| **Giữ nguyên (`win15`)** | **0.909 ± 0.022** | giữ |
| Data augmentation | 0.910 ± 0.021 | không hơn rõ |
| Dropout 0.5 + weight decay 0.01 | 0.877 ± 0.043 | kém hơn |
| Dừng theo val loss | 0.865 ± 0.039 | kém hơn |
| Hidden size 32 | 0.855 ± 0.022 | kém hơn |

Thử thêm sau đó, trên nhãn sạch:

| Cách | Val macro-F1 | Kết luận |
|---|---|---|
| Model mới, tối đa 15 epoch | 0.864 ± 0.019 | dừng quá sớm (đủ epoch: 0.882) |
| Model mới, learning rate 0.0003 | 0.844 ± 0.024 | đường loss mượt hơn nhưng mất F1 |
| Model mới, learning rate 0.0003 + val loss theo clip | 0.850 ± 0.027 | mất F1 |

Không chia lại dữ liệu để đồ thị đẹp hơn: chọn cách chia vì đồ thị là chọn đề thi dễ hơn.

### 3.5 Val loss trung bình theo clip

3 clip phone dài của nguồn VP chiếm khoảng **một nửa** val loss, vì clip dài có nhiều window. Bây giờ lấy trung bình trong từng clip trước, rồi mới lấy trung bình giữa các clip (vẫn nhân trọng số lớp).

- Không bỏ clip nào, và khớp với cách chấm F1.
- Train loss không đổi. Val loss chỉ quyết định lúc giảm learning rate; `best.pt` vẫn chọn theo val macro-F1.
- Khóa cấu hình: `val_loss_per_segment: true`.

### 3.6 EMA trọng số

Sau mỗi bước train: `trọng số EMA = 0.99 × EMA cũ + 0.01 × trọng số hiện tại`. Bản EMA được dùng để chấm val và lưu vào `best.pt`.

- Val loss thay đổi trung bình giữa hai epoch giảm từ 0.058 xuống **0.013**; F1 val gần như không đổi (0.882 và 0.881).
- **Đây không phải làm mượt đồ thị:** model được lưu chính là model vẽ ra đường đó.
- Khóa cấu hình: `ema_decay: 0.99`.

![Loss trước và sau khi thêm val loss theo clip và EMA](hinh/loss_truoc_sau_ema.png)

Vẫn còn overfit: ở seed 42, val loss thấp nhất ở epoch 20 (0.365) rồi tăng lên 0.484.

### 3.7 Hybrid: luật phone áp tai

Khi điện thoại áp vào tai, YOLO thường không thấy nó. Thêm MediaPipe HandLandmarker: tay ở sát tai hoặc má liên tục từ 1 giây thì báo `phone`, độ tin cậy 0.65.

- "Sát" nghĩa là khoảng cách không quá 0.30 lần cỡ khuôn mặt.
- Luật nhắm mắt có độ tin cậy cao hơn (từ 0.70), nên chống tay lên má mà nhắm mắt vẫn ra `sleepy`.
- Ngưỡng đặt theo hình học, **không chỉnh trên hai video demo**. Nằm ở `configs/hybrid_thresholds.yaml`, mục `hand_near_ear`.

### 3.8 Cấu hình model mới

Landmark-LSTM 1 lớp, hidden 64, dropout 0.3, mean pooling. AdamW, learning rate 0.001, weight decay 0.0001, batch 64, tối đa 50 epoch, dừng sớm sau 12 epoch không cải thiện. Window 15 frame ở 15 FPS, stride 8. Tên cấu hình: `win15_seg_ema`.

---

## 4. Kết quả

### 4.1 So sánh các mốc (dùng bảng này trong báo cáo)

5 seed, cùng máy local, cùng bộ val/test đã bỏ nhãn sai. A và B train trên dữ liệu gốc.

#### Test (93 clip, 25 người)

| | A. Gốc | B. Window 1 giây | C. Hiện tại |
|---|---|---|---|
| **Macro-F1** | 0.793 ± 0.022 | **0.856 ± 0.009** | 0.830 ± 0.012 |
| F1 normal | 0.818 ± 0.011 | **0.900 ± 0.012** | 0.881 ± 0.009 |
| F1 sleepy | 0.760 ± 0.053 | **0.848 ± 0.014** | 0.802 ± 0.010 |
| F1 phone | 0.802 ± 0.021 | **0.820 ± 0.008** | 0.809 ± 0.018 |
| 3MDAD, macro-F1 | 0.661 ± 0.041 | **0.666 ± 0.034** | 0.642 ± 0.039 |
| 3MDAD, F1 sleepy | **0.652 ± 0.094** | 0.569 ± 0.028 | 0.534 ± 0.038 |
| **Báo nhầm sleepy khi tỉnh (DSM)** | 51% ± 32% | 82% ± 6% | **0%** |

#### Val (90 clip, 25 người)

| | A. Gốc | B. Window 1 giây | C. Hiện tại |
|---|---|---|---|
| **Macro-F1** | 0.706 ± 0.027 | **0.907 ± 0.017** | 0.881 ± 0.019 |
| 3MDAD, macro-F1 | 0.711 ± 0.069 | **0.845 ± 0.050** | 0.790 ± 0.033 |
| **Báo nhầm sleepy khi tỉnh (DSM)** | 36% ± 39% | 53% ± 38% | **0%** |

#### Độ ổn định khi train

| | A. Gốc | B. Window 1 giây | C. Hiện tại |
|---|---|---|---|
| Val loss thay đổi trung bình giữa hai epoch | 0.078 | 0.052 | **0.013** |
| Val loss tăng từ đáy đến lúc dừng | 0.186 | 0.121 | **0.056** |

C tính val loss theo clip còn A và B tính theo window, nên một phần chênh lệch ở bảng này là do cách đo. Cả 3 bản đều vẫn overfit.

#### So với mô hình chỉ dùng đặc trưng hình học

Geo-LSTM và Geo7-LSTM train giống hệt C (cùng dữ liệu, val loss theo clip, EMA), chỉ khác đặc trưng đầu vào:

| | Val | Test | 3MDAD (test) |
|---|---|---|---|
| Geo-LSTM (4 đặc trưng) | 0.670 ± 0.060 | 0.696 ± 0.056 | 0.504 ± 0.084 |
| Geo7-LSTM (7 đặc trưng) | 0.806 ± 0.014 | 0.739 ± 0.022 | 0.595 ± 0.033 |
| **C: Landmark-LSTM (74 đặc trưng)** | **0.881 ± 0.019** | **0.830 ± 0.012** | **0.642 ± 0.039** |

#### Model demo

**Model demo mới (seed 42), test:** macro-F1 **0.824**; normal 0.873, sleepy 0.792, phone 0.806; 3MDAD 0.613. Đúng 77/93 clip.

![Ma trận nhầm lẫn trên test, model mới seed 42](hinh/ma_tran_test_model_moi_s42.png)

### 4.2 Model được chọn như thế nào (phải nói thật trong báo cáo)

1. Quy tắc đặt trước: model mới phải có val macro-F1 không kém model cũ quá 1 std (từ 0.890) **và** báo nhầm ít hơn.
2. Model mới đạt 0.881, tức là **trượt nhẹ điều kiện thứ nhất**, đạt điều kiện thứ hai.
3. Nhóm vẫn chọn nó cho demo vì lỗi báo nhầm nghiêm trọng hơn với hệ thống cảnh báo. Đây là quyết định của nhóm, không phải kết quả của quy tắc.
4. Test của model mới chỉ được chấm sau khi đã chọn.

### 4.3 Các số đã có từ trước (nhãn gốc)

| Số | Giá trị | Là gì |
|---|---|---|
| Test, 5 seed, Colab | **0.878 ± 0.023** | model cũ, nhãn gốc |
| Test, seed 42, Colab | 0.918 | model cũ đang ở trên Drive; seed may mắn nhất |
| Test, 5 seed, local | 0.860 ± 0.008 | như trên, chạy trên CPU |
| CV 5-fold, local | 0.803 ± 0.077 | model cũ, nhãn gốc |
| 3MDAD trên test, Colab | 0.702 ± 0.058 | model cũ, nhãn gốc |

**Không đặt 0.830 cạnh 0.878 hay 0.918**: khác máy và khác nhãn. **0.858 cũng không so được** với bảng 4.1, vì số đó bỏ qua các clip model không xem được. **Model mới chưa có CV và chưa có số Colab.**

### 4.4 Dấu hiệu học theo nguồn

- Bộ phân loại tuyến tính đoán đúng nguồn video **96%** từ chính feature của model (đoán nguồn đông nhất chỉ đúng 36%).
- 3MDAD, nguồn phải phân biệt đủ 3 lớp, chỉ đạt khoảng 0.64–0.70 trên test, còn các nguồn 1 lớp gần 1.00.
- Trong CV, F1 sleepy của DriverMVT chỉ 0.04 khi người đó không có trong train.

Thêm clip DSM tỉnh táo chỉ sửa được lỗi "DSM = sleepy", chưa sửa các nguồn khác.

### 4.5 Demo Hybrid

Chạy local với seed 42 của cả hai model, không chỉnh ngưỡng.

| Video | Hybrid báo gì | LSTM chạy riêng báo sleepy: cũ → mới |
|---|---|---|
| `1213.mp4` (74 giây) | phone ở khoảng giây 13–40; sleepy ở vài đoạn ngắn quanh giây 40, 53, 61, 63 | 95% → **37%** thời gian |
| `P1042751_720.mp4` (129 giây) | sleepy ở 3 đoạn ngắn quanh giây 34, 45, 67; còn lại gần như toàn normal | 94% → **12%** thời gian |

- **Luật tay sát tai chạy đúng trên `1213.mp4`:** nó giữ nhãn phone phần lớn đoạn nghe máy; YOLO chỉ thấy điện thoại ở khoảng giây 29–31 và 34–37.
- **Nhãn cuối của Hybrid giống hệt nhau với hai model.** Trên hai video này, luật mắt/đầu/tay và YOLO quyết định nhãn, LSTM gần như không ảnh hưởng.
- **Vì vậy video demo không chứng minh LSTM tốt.** LSTM chạy riêng không nhận ra đoạn nghe điện thoại nào trong `1213.mp4`.

- **`1213.mp4` là video đã dùng để chỉnh ngưỡng luật mắt/đầu** (ghi trong `configs/hybrid_thresholds.yaml`), nên kết quả sleepy ở video này chỉ để minh họa. Luật tay sát tai không chỉnh trên video nào.

### 4.6 Mỗi thay đổi đem lại gì

| Thay đổi | Được | Mất hoặc chưa giải quyết |
|---|---|---|
| Window 2 → 1 giây (A → B) | Test macro-F1 0.793 → 0.856, chủ yếu nhờ xem được clip DSM dài 1 giây | F1 sleepy trên 3MDAD giảm; báo nhầm người tỉnh tăng từ 51% lên 82% |
| Sửa dữ liệu DSM | Báo nhầm trên val từ 53% xuống 0% | Val macro-F1 0.907 → 0.882 |
| Val loss theo clip | Clip dài không còn lấn át; đường val phản ánh đúng hơn | F1 gần như không đổi; đường vẫn răng cưa |
| EMA | Đường val hết răng cưa; kết quả ít phụ thuộc vào epoch dừng | F1 không tăng; vẫn overfit nhẹ |
| Luật tay sát tai | Bắt được đoạn nghe điện thoại trong `1213.mp4` mà YOLO phần lớn bỏ sót | Có thể báo nhầm khi chống tay lên má; mới thử trên 1 video |
| Chấm mọi clip | Số liệu trung thực hơn | Điểm của bản gốc giảm từ 0.858 xuống 0.776 (nhãn gốc) |

---

## 5. Hạn chế

1. **Con số báo nhầm 0% là trên các clip dễ.** Mỗi tập chỉ có 2 người, và clip được chọn bằng cùng quy tắc "mắt mở rõ" với clip `normal` thêm vào train. Chưa đo trên clip nheo mắt hay nhìn xuống.
2. **Nhãn của 165 clip thêm vào là nhãn tự động** theo EAR, mới xem mẫu bằng hình, chưa kiểm tra hết bằng tay.
3. **Chỉ rà lỗi nhãn ở DSM.** Các nguồn khác có thể còn nhãn sai.
4. **Val và test nhỏ:** mỗi tập 25 người, trong đó val chỉ có 7 người 3MDAD.
5. **Vẫn overfit và vẫn học theo nguồn** (mục 3.6, 4.4).
6. **LSTM gần như không ảnh hưởng nhãn cuối của Hybrid** (mục 4.5).
7. **Luật tay sát tai** sẽ báo nhầm phone khi chống tay lên má mà mắt mở. Mới kiểm chứng trên 1 video.
8. Chưa thử cảnh ban đêm của 3MDAD và bộ NTHU-DDD đầy đủ.

---

## 6. Đưa gì vào báo cáo và slide

| Phần | Nội dung nên dùng |
|---|---|
| Dữ liệu | Bảng 2.1 và 2.5; câu chuyện 29 clip sai nhãn |
| Phương pháp | Mục 3.1, 3.3, 3.5, 3.6, 3.7 |
| Kết quả chính | Bảng 4.1, ghi "chạy local, nhãn đã làm sạch" |
| Độ ổn định | CV 0.803 ± 0.077, ghi rõ là của model cũ, nhãn gốc |
| Hình | Hai hình trong file này; 2 video demo |
| Thảo luận | Mục 4.4, 4.5 và 5 |

**Câu so với phương pháp ban đầu:** "Macro-F1 tăng từ 0.793 lên 0.830 và lỗi báo nhầm người tỉnh trên nguồn DSM giảm từ 51% xuống 0%. Bản trung gian đạt F1 cao hơn (0.856) nhưng báo nhầm tới 82%, nên không được chọn cho demo."

**Câu về đánh đổi:** "Bổ sung dữ liệu người tỉnh táo giúp loại bỏ lỗi báo nhầm trên nguồn DSM (82% xuống 0% trên 55 clip của 2 người), đổi lại macro-F1 giảm từ 0.856 xuống 0.830."

**Không nên nói:** "model mới chính xác hơn", "đã hết overfit", "demo cho thấy LSTM hoạt động tốt", hoặc lấy 0.918 làm kết quả chính.

---

## 7. File và code

### 7.1 Code đã đổi

| File | Thay đổi |
|---|---|
| `scripts/run_experiments_3class.py` (mới) | Chế độ `seeds`, `cv`, `reg`, `eval`; chấm mọi clip; F1 theo nguồn; danh sách cấu hình |
| `scripts/add_nitymed_segments.py` (mới) | Bỏ clip sai nhãn, tải và thêm clip NITYMED, tạo bộ kiểm tra báo nhầm |
| `src/dbm/train.py` | `early_stopping_metric`, `eval_test`, `val_loss_per_segment`, `ema_decay`; ma trận nhầm lẫn có tên lớp |
| `src/dbm/data/datasets.py`, `src/dbm/evaluate.py` | Đếm và ghi lại clip không có window theo lớp |
| `src/dbm/data/splits.py` | Chia fold theo người cho CV |
| `src/dbm/hybrid.py`, `configs/hybrid_thresholds.yaml` | Luật tay sát tai |
| `scripts/infer_hybrid_demo.py` | HandLandmarker; `--ckpt` để chọn model, không ghi đè video cũ |
| `scripts/measure_source_shortcut.py` | Sửa lỗi crash khi nguồn train chỉ có 1 lớp |
| `configs/mislabeled_segments.csv`, `configs/nitymed_extra_segments.csv` (mới) | Danh sách clip bỏ và clip thêm |
| `tests/` | Test cho từng phần logic mới; toàn bộ 196 test đều qua |

### 7.2 Commit

| Commit | Nội dung |
|---|---|
| `ec07b39` | Ghi lại clip không có window |
| `10aee0c` | Chạy 5 seed |
| `ebefcc8`, `37642d7` | CV 5-fold theo người, sửa cách chia fold |
| `d25aa7a` | Dừng theo val loss, so các cách regularization |
| `243d687` | F1 theo nguồn |
| `1c10cb0` | Luật phone áp tai |
| `08dd9b9`, `fab180c` | Window 1 giây; chạy tiếp khi bị ngắt |
| `3181720`, `7691da7` | Vòng chống overfit, quy tắc 1 std |
| `2ed5acd` | Chế độ `eval`, ma trận nhầm lẫn |
| `3a06931` | Bỏ nhãn sai, thêm NITYMED, đo báo nhầm |
| `9f5ccdc` | Val loss theo clip |
| `f7abce9` | EMA |
| `612f533` | `--ckpt` cho demo, kết quả test và demo |
| `e633868` trở đi | Các tài liệu handoff và file sửa báo cáo |

### 7.3 Model và kết quả nằm ở đâu

| Mục | Vị trí |
|---|---|
| Model cũ, số Colab | Drive [`Driver_Finetune_runs_v2`](https://drive.google.com/drive/folders/1Q8tQFmImV0b3zhvRIVyfjO-Y2QCe4Nb4) |
| **Model demo mới** `model_demo_ema_s42/` | **Chưa có trên Drive.** Đang ở máy đã chạy thí nghiệm; cần chép cả thư mục vào `MyDrive/Driver_Finetune/` |
| 2 video demo mới | Chưa có trên Drive, cùng máy với model |

Demo cần cả `best.pt` và `stats.json` của **cùng một** thư mục model. Lấy nhầm `stats.json` thì vẫn chạy nhưng kết quả sai.

---

## 8. Lệnh chạy lại trên Colab

**Chuẩn bị:**

```
!git clone -b improve/eval-and-phone https://github.com/tunaleeZ/Driver_behaviour /content/Driver_behaviour
%cd /content/Driver_behaviour
from google.colab import drive; drive.mount("/content/drive")
!pip install -q gdown mediapipe ultralytics
%env PYTHONPATH=src
%env DBM_OUTPUTS_DIR=/content/drive/MyDrive/Driver_Finetune_exp_ema/runs
```

**Dữ liệu gốc:**

```
!gdown --folder "https://drive.google.com/drive/folders/17Uo0YjSizmQT2w-vsF5XorWdTB7dksSX" -O /content/drive_zips
!python scripts/prepare_7sources.py --zip-dir /content/drive_zips/dataset --out /content/data
!python scripts/make_npz_v2.py --input-dir /content/data/legacy_npz --output-dir /content/data/features/landmarks --metadata /content/data/annotations/metadata.csv --target-fps 15 --aspect-ratios-config configs/aspect_ratios_none.yaml
```

**Bỏ nhãn sai và thêm NITYMED** (tự tải video; sửa trực tiếp `/content/data/annotations`):

```
!python scripts/add_nitymed_segments.py --data-root /content/data --video-dir /content/data/nitymed
```

**Train model mới 5 seed, chấm val và test:**

```
!python scripts/run_experiments_3class.py seeds --data-root /content/data --out-dir /content/drive/MyDrive/Driver_Finetune_exp_ema --variant win15_seg_ema
```

**Ma trận nhầm lẫn và tỉ lệ báo nhầm của một model:**

```
!python scripts/run_experiments_3class.py eval --data-root /content/data --ckpt /content/drive/MyDrive/Driver_Finetune/model_demo_ema_s42/best.pt
```

**Demo** (video nằm trong `MyDrive/Driver_Finetune/`):

```
!python scripts/infer_hybrid_demo.py --video-name 1213.mp4 --ckpt /content/drive/MyDrive/Driver_Finetune/model_demo_ema_s42/best.pt
```

Số train lại trên Colab sẽ lệch một chút so với bảng 4.1 vì khác GPU/CPU. Bị ngắt thì chạy lại đúng lệnh đó, run đã xong sẽ được bỏ qua.

---

## 9. Việc còn lại

| Việc | Vì sao |
|---|---|
| Chép `model_demo_ema_s42/` lên Drive | Demo trên Colab cần nó |
| Train model mới 5 seed trên Colab | Để có số cùng nền tảng với model demo cuối |
| CV 5-fold cho model mới | Chưa có số ổn định theo người |
| Kiểm tra tay nhãn của 165 clip mới | Đang là nhãn tự động |
| Thêm dữ liệu đủ 3 lớp trong cùng nguồn | Cách duy nhất giảm học theo nguồn |
| Cho LSTM ảnh hưởng thật tới nhãn Hybrid | Hiện nhãn do luật và YOLO quyết định |
