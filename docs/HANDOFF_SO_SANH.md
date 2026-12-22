# So sánh phương pháp trước và phương pháp hiện tại

Cập nhật 22/12/2026. Chi tiết và lệnh chạy lại: [HANDOFF_DAY_DU.md](HANDOFF_DAY_DU.md).

Có 3 mốc, mỗi mốc train 5 seed:

| Tên trong file này | Là gì |
|---|---|
| **A. Gốc** | Phương pháp ban đầu, window 2 giây |
| **B. Window 1 giây** | Chỉ đổi window. Đây là model đang có trên Drive |
| **C. Hiện tại** | B + sửa dữ liệu + val loss theo clip + EMA. Đây là model demo mới |

---

## 1. Kết luận

- **C so với A (phương pháp ban đầu):** tốt hơn. Test macro-F1 từ 0.793 lên **0.830**, và không còn báo nhầm người DSM đang tỉnh.
- **C so với B (bản ngay trước):** macro-F1 **giảm** từ 0.856 xuống 0.830. Đổi lại, báo nhầm giảm từ 82% xuống **0%** và quá trình train ổn định hơn.
- **Điểm C kém cả A và B:** nhận ra sleepy trên nguồn 3MDAD.
- **Bản điểm cao nhất là B, bản dùng cho demo là C.** Với hệ thống cảnh báo, báo buồn ngủ liên tục khi người lái đang tỉnh là lỗi nặng hơn mức giảm 0.026 F1.

---

## 2. Đã thay đổi những gì

### 2.1 Phần model và train

| | A. Gốc | B. Window 1 giây | C. Hiện tại |
|---|---|---|---|
| Window | 2 giây (30 frame), stride 15 | **1 giây (15 frame), stride 8** | 1 giây, stride 8 |
| Dữ liệu train | 596 clip, 119 người | 596 clip, 119 người | **744 clip, 124 người** |
| Clip sai nhãn | Còn | Còn | **Đã bỏ** |
| Người DSM lúc tỉnh trong train | Không có | Không có | **101 clip** |
| Val loss | Trung bình theo window | Trung bình theo window | **Trung bình theo clip** |
| Trọng số được chấm và lưu | Trọng số cuối epoch | Trọng số cuối epoch | **Trung bình trọng số (EMA 0.99)** |

**Không đổi:** kiến trúc Landmark-LSTM (1 lớp, hidden 64, dropout 0.3), feature, learning rate 0.001, batch 64, hàm loss khi train, cách chọn `best.pt` (val macro-F1 cao nhất) và cách chia người train/val/test.

### 2.2 Phần dữ liệu (chỉ C)

| Thay đổi | Số lượng | Lý do |
|---|---|---|
| Bỏ clip `sleepy` sai nhãn của DSM | 29 (17 train, 10 val, 2 test) | Mắt nhắm dưới 0.4 giây, không đúng định nghĩa sleepy |
| Thêm clip `sleepy` DSM vào train | 64, từ 5 người mới | Thêm mẫu nhắm mắt và gục đầu |
| Thêm clip `normal` DSM vào train | 101, từ 13 người | Trước đó DSM chỉ có `sleepy`, model học "DSM = buồn ngủ" |

### 2.3 Phần đánh giá (áp dụng cho cả 3 mốc)

| | Trước | Bây giờ |
|---|---|---|
| Clip không có window | Bỏ qua, không chấm | **Tính là đoán `normal`** |
| Số lần train | 1 | **5 seed, báo mean ± std** |
| Kiểm tra độ ổn định | Không có | **CV 5-fold theo người** (đã chạy cho A và B, chưa cho C) |
| Đo riêng từng nguồn | Không có | **Có**, chú ý 3MDAD |
| Đo báo nhầm khi tỉnh | Không có | **Có**: 20 clip val, 55 clip test |

### 2.4 Phần Hybrid (demo)

| | Trước | Bây giờ |
|---|---|---|
| Điện thoại áp tai | Bỏ sót nếu YOLO không thấy | **Báo phone khi tay sát tai từ 1 giây** |
| Chọn model cho demo | Đường dẫn cố định trong code | **`--ckpt`**, không ghi đè video cũ |

---

## 3. Kết quả

Cả 3 mốc được chấm trên **cùng máy, cùng bộ val/test đã bỏ nhãn sai**, nên so trực tiếp được.

### Test (93 clip, 25 người)

| | A. Gốc | B. Window 1 giây | C. Hiện tại |
|---|---|---|---|
| **Macro-F1** | 0.793 ± 0.022 | **0.856 ± 0.009** | 0.830 ± 0.012 |
| F1 normal | 0.818 ± 0.011 | **0.900 ± 0.012** | 0.881 ± 0.009 |
| F1 sleepy | 0.760 ± 0.053 | **0.848 ± 0.014** | 0.802 ± 0.010 |
| F1 phone | 0.802 ± 0.021 | **0.820 ± 0.008** | 0.809 ± 0.018 |
| 3MDAD, macro-F1 | 0.661 ± 0.041 | **0.666 ± 0.034** | 0.642 ± 0.039 |
| 3MDAD, F1 sleepy | **0.652 ± 0.094** | 0.569 ± 0.028 | 0.534 ± 0.038 |
| **Báo nhầm sleepy khi tỉnh (DSM)** | 51% ± 32% | 82% ± 6% | **0%** |

### Val (90 clip, 25 người)

| | A. Gốc | B. Window 1 giây | C. Hiện tại |
|---|---|---|---|
| **Macro-F1** | 0.706 ± 0.027 | **0.907 ± 0.017** | 0.881 ± 0.019 |
| 3MDAD, macro-F1 | 0.711 ± 0.069 | **0.845 ± 0.050** | 0.790 ± 0.033 |
| **Báo nhầm sleepy khi tỉnh (DSM)** | 36% ± 39% | 53% ± 38% | **0%** |

### Độ ổn định khi train

| | A. Gốc | B. Window 1 giây | C. Hiện tại |
|---|---|---|---|
| Val loss thay đổi trung bình giữa hai epoch | 0.078 | 0.052 | **0.013** |
| Val loss tăng từ đáy đến lúc dừng | 0.186 | 0.121 | **0.056** |

C tính val loss theo clip còn A và B tính theo window, nên một phần chênh lệch ở bảng này là do cách đo. Cả 3 bản đều vẫn overfit.

![Loss: bên trái là dữ liệu mới khi chưa có val loss theo clip và EMA, ở giữa là bản C](hinh/loss_truoc_sau_ema.png)

### Trên video demo

| Tỉ lệ thời gian LSTM chạy riêng báo sleepy (seed 42) | B. Window 1 giây | C. Hiện tại |
|---|---|---|
| `1213.mp4` | 95% | **37%** |
| `P1042751_720.mp4` | 94% | **12%** |

**Nhãn cuối của Hybrid giống hệt nhau** với B và C, vì ở hai video này luật mắt/đầu/tay và YOLO quyết định nhãn. Khác biệt chỉ thấy khi xét riêng LSTM. A chưa chạy trên video demo.

---

## 4. Mỗi thay đổi đem lại gì

| Thay đổi | Được | Mất hoặc chưa giải quyết |
|---|---|---|
| Window 2 → 1 giây (A → B) | Test macro-F1 0.793 → 0.856, chủ yếu nhờ xem được clip DSM dài 1 giây | F1 sleepy trên 3MDAD giảm; báo nhầm người tỉnh tăng từ 51% lên 82% |
| Sửa dữ liệu DSM | Báo nhầm trên val từ 53% xuống 0% | Val macro-F1 0.907 → 0.882 |
| Val loss theo clip | Clip dài không còn lấn át; đường val phản ánh đúng hơn | F1 gần như không đổi; đường vẫn răng cưa |
| EMA | Đường val hết răng cưa; kết quả ít phụ thuộc vào epoch dừng | F1 không tăng; vẫn overfit nhẹ |
| Luật tay sát tai | Bắt được đoạn nghe điện thoại trong `1213.mp4` mà YOLO phần lớn bỏ sót | Có thể báo nhầm khi chống tay lên má; mới thử trên 1 video |
| Chấm mọi clip | Số liệu trung thực hơn | Điểm của bản gốc giảm từ 0.858 xuống 0.776 (nhãn gốc) |

---

## 5. Lưu ý khi dùng các số này

1. **Không trộn với số Colab.** 0.878 ± 0.023 và 0.918 là của B, chạy trên Colab với nhãn gốc. Các số trong file này chạy local với nhãn sạch.
2. **0.858 không so được với bảng trên:** số đó bỏ qua các clip model không xem được.
3. **0% báo nhầm là trên clip khá dễ:** 55 clip test của 2 người, chọn bằng cùng quy tắc "mắt mở rõ" với clip `normal` thêm vào train.
4. **C trượt nhẹ quy tắc chọn đặt trước** (val 0.881, cần từ 0.890). Nhóm chọn C vì lỗi báo nhầm, không phải vì điểm.
5. **Điểm test của A trên nhãn sạch được chấm sau cùng**, chỉ để so sánh, không dùng để chọn model.

**Câu dùng cho slide:** "So với phương pháp ban đầu, macro-F1 tăng từ 0.793 lên 0.830 và lỗi báo nhầm người tỉnh trên nguồn DSM giảm từ 51% xuống 0%. Bản trung gian đạt F1 cao hơn (0.856) nhưng báo nhầm tới 82%, nên không được chọn cho demo."
