# Driver Behavior Monitoring — 3-Class Landmark-LSTM + Hybrid Inference

Nhánh phát triển **`feat/3-class-hybrid`** (tác giả: `@trandatt05`) cho đề tài **Hệ thống nhận diện hành vi cho tài xế lái xe ô tô** — Nhóm 10, Mã lớp `173865`, Trường ĐH Bách khoa Hà Nội (GVHD: PGS. TS. Nguyễn Thành Chuyên).

---

## 1. Tổng quan nâng cấp so với bản gốc

| Hạng mục | Bản gốc (5 lớp) | Bản cập nhật (`feat/3-class-hybrid`) |
|---|---|---|
| **Bài toán** | 5 lớp (`normal`, `drowsy`, `sleepy`, `drinking`, `phone`) | Chuẩn hóa còn **3 lớp cốt lõi**: `normal`, `sleepy`, `phone` |
| **Dữ liệu** | Quy mô nhỏ (Đợt 2–5) | Gộp **7 nguồn dữ liệu**: **699 segments / 169 tài xế** |
| **Chia tập** | Dễ lệch phân bố người | **Subject-independent stratified 70 / 15 / 15** (`seed=42`, không rò rỉ danh tính) |
| **Data Augmentation** | Không có | Thêm `aug_scale`, `aug_shift`, `aug_noise` (chỉ áp dụng khi train) |
| **Inference thực tế** | Thuần LSTM từ mặt (dễ lỗi khi lệch góc camera / nghe áp tai) | **Hybrid 3 nhánh**: `Landmark-LSTM` + `YOLOv8n` + hiệu chuẩn online 5s (`EAR` / `eyeBlink` 3D / `pitch`) |

---

## 2. Cấu trúc thư mục

```text
Driver_behaviour/
├── configs/                        # Cấu hình 3 lớp (labels.yaml) & đặc trưng/augmentation (features.yaml)
├── models/
│   ├── landmark_3lop_v1_bigdata/   # Checkpoint tốt nhất (Test Macro-F1 = 91.56%)
│   └── geo_3lop_bigdata/           # Checkpoint Geo-LSTM đối chứng (Test Macro-F1 = 70.94%)
├── scripts/
│   ├── train_3class_7sources.py    # Script train & đánh giá đồng thời Geo-LSTM và Landmark-LSTM trên 7 nguồn
│   └── infer_hybrid_demo.py        # Script inference Hybrid 3 nhánh + vẽ HUD + nén H.264
├── src/dbm/data/datasets.py        # Dataset loader hỗ trợ training-only landmark augmentation
├── requirements.txt
└── README.md
```

---

## 3. Dữ liệu huấn luyện (7 nguồn — 699 segments, 169 người)

Dữ liệu `.npz` được trích xuất bằng MediaPipe Face Landmarker từ 7 gói nguồn (`preprocessed_dataset`, `3MDAD`, `DSM`, `VP`, `3MDAD-normal`, `VP-phone-8-15`, `YawDD Mirror + NTHU-DDD extra normal`) và chia theo **độc lập người lái (subject-independent)**:

| Tập | `normal` (segs / người / win) | `sleepy` (segs / người / win) | `phone` (segs / người / win) |
|---|---|---|---|
| **Train** | 198 / 103 / 2,602 | 165 / 40 / 930 | 150 / 44 / 2,027 |
| **Val** | 35 / 21 / 298 | 34 / 8 / 57 | 27 / 9 / 404 |
| **Test** | 35 / 21 / 302 | 25 / 8 / 74 | 30 / 9 / 404 |

---

## 4. Kết quả thực nghiệm & Đối chứng `Geo-LSTM` vs `Landmark-LSTM`

Tất cả các mô hình 7 nguồn dưới đây được huấn luyện và đánh giá trên **cùng một tập chia subject-independent (`seed=42`)**:

| Mô hình | Dữ liệu | Val Win F1 | Val Seg Acc | Val Seg F1 | Test Win F1 | Test Seg Acc | Test Seg F1 | Test F1 (`N` / `S` / `P`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `Geo-LSTM` (baseline 5 lớp) | Nhỏ (Đợt 2–5) | — | — | ~18.0% | — | — | — | — |
| `Landmark-LSTM` (baseline 5 lớp) | Nhỏ (Đợt 2–5) | — | — | ~7.0% | — | — | — | — |
| `landmark_3lop_v1` | 6 nguồn (3 lớp) | 68.48% | 69.67% | 69.69% | 69.20% | 87.88% | 84.76% | 75.00% / 90.00% / 89.29% |
| `geo_3lop_bigdata` *(đối chứng)* | 7 nguồn (3 lớp) | 53.55% | 55.21% | 53.12% | 58.67% | 72.22% | 70.94% | 82.67% / 68.09% / 62.07% |
| `landmark_3lop_v6_aug_bigdata` | 7 nguồn (3 lớp, +Aug) | 83.14% | 90.62% | 90.49% | 85.32% | 91.11% | 90.99% | 92.54% / 89.80% / 90.62% |
| **`landmark_3lop_v1_bigdata` (Best)** | **7 nguồn (3 lớp)** | **83.44%** | **91.67%** | **91.60%** | **86.53%** | **91.11%** | **91.56%** | **90.62% / 95.83% / 88.24%** |

### Nhận xét đối chứng `Geo-LSTM` vs `Landmark-LSTM`
- **Giai đoạn ít dữ liệu (bản gốc 5 lớp):** `Geo-LSTM` đỡ overfit hơn `Landmark-LSTM` (~18% vs ~7% Val Macro-F1) do không gian đặc trưng đầu vào nhỏ.
- **Giai đoạn đủ 7 nguồn (169 người):** Cục diện đảo ngược hoàn toàn — `Landmark-LSTM` vượt `Geo-LSTM` tới **+20.62% Test Macro-F1** (`91.56%` vs `70.94%`).
- **Nguyên nhân:** `Geo-LSTM` nén toàn bộ khuôn mặt xuống các chỉ số hình học rút gọn dẫn đến hiện tượng *information bottleneck* (mất dáng nghiêng đầu, vùng má/tai khi nghe điện thoại và độ chi tiết mí mắt), thể hiện rõ qua `Phone F1 = 62.07%` và `Sleepy F1 = 68.09%`. Trong khi đó, `Landmark-LSTM` học trực tiếp chuỗi tọa độ 3D nên tách tốt cả 3 hành vi (`Sleepy F1 = 95.83%`, `Val Phone Recall = 100.0%`).

---

## 5. Kiến trúc Inference Hybrid 3 nhánh (`scripts/infer_hybrid_demo.py`)

Khi triển khai trên video thực tế ngoài tập train (góc camera thấp trên taplo, lái xe ban đêm, nghe điện thoại áp tai), mô hình thuần face-landmark gặp hiện tượng lệch góc nhìn (*domain shift*) và không thấy được chiếc điện thoại. Pipeline Hybrid kết hợp ưu điểm của cả 3 nhánh:

1. **Nhánh Deep Learning (`Landmark-LSTM` 3 lớp):** Dự đoán xác suất hành vi từ chuỗi landmark 3D khuôn mặt (`models/landmark_3lop_v1_bigdata/best.pt`).
2. **Nhánh hình học & hiệu chuẩn Online 5s (`MediaPipe FaceLandmarker`):** Tận dụng trực tiếp ưu điểm đặc trưng hình học (Geo) bằng cách tự hiệu chuẩn ngưỡng mở mắt (`EAR_open`, `eyeBlink_open`) trong 5 giây đầu của từng tài xế + theo dõi góc cúi đầu `pitch` và cờ `NO FACE DETECTED`.
   - **Luật `SLEEPY`:** Nhắm mắt liên tục `>= 1.5s`, hoặc nhắm mắt `>= 1.0s` kết hợp cúi đầu `>= 0.6s`; reset tức thì khi mở mắt `>= 0.20s`.
3. **Nhánh Object Detection (`YOLOv8n` — COCO class 67 `cell phone`):** Phát hiện điện thoại trực tiếp để khắc phục điểm mù nghe áp tai.
   - **Luật `PHONE`:** `conf >= 0.35` xuất hiện liên tục `>= 0.50s` (lọc nhiễu dây an toàn/cột B, giữ mượt `1.0s`), hoặc `p_lstm_phone >= 0.92` kết hợp cúi đầu `>= 1.5s`.

### Kiểm chứng trên video thực tế (unseen, không có trong tập train)
- **Video cabin thực tế góc camera thấp (`1213.mp4`):** Khắc phục triệt để lỗi báo nhầm `SLEEPY` do góc camera và nhận diện đúng hành vi nghe điện thoại áp tai.
- **Tập NITYMED ban đêm (`P1042751_720.mp4`, Microsleep):** Bắt chính xác cả 4 đợt gật gù (`00:34`, `00:45`, `01:07`, `01:39`), giữ `NORMAL` ổn định ở các đoạn tỉnh táo và loại bỏ báo nhầm từ dây an toàn.

---

## 6. Hướng dẫn chạy nhanh

### Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Huấn luyện lại 7 nguồn (train cả `Geo-LSTM` đối chứng & `Landmark-LSTM`)
Cập nhật đường dẫn thư mục chứa 7 file `.zip` dữ liệu trong `scripts/train_3class_7sources.py`, sau đó chạy:
```bash
python scripts/train_3class_7sources.py
```

### Chạy Demo Inference Hybrid trên video
Cập nhật `VIDEO_IN`, `VIDEO_OUT` và `CKPT_PATH` (`models/landmark_3lop_v1_bigdata/best.pt`) trong `scripts/infer_hybrid_demo.py`, sau đó chạy:
```bash
python scripts/infer_hybrid_demo.py
```
Video đầu ra được vẽ HUD trạng thái 1 dòng (`CLASS | CONF | t=...s`), khung mặt đổi màu theo trạng thái, khung cam cho điện thoại và nén chuẩn **H.264 (`yuv420p`, `+faststart`)**.
