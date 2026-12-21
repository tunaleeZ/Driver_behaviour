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
| **Kiểm chứng độc lập** | Chưa kiểm cross-source | Bổ sung **Per-Source F1**, **LOSO (Leave-One-Source-Out)** và **đo định lượng theo timestamp** |
| **Inference thực tế** | Thuần LSTM từ mặt (sập khi lệch góc camera / nghe áp tai) | **Hybrid 3 nhánh**: `Landmark-LSTM` + `YOLOv8n` + hiệu chuẩn online 5s (`EAR` / `eyeBlink` blendshape / `pitch`) |

---

## 2. Cấu trúc thư mục

```text
Driver_behaviour/
├── configs/                        # Cấu hình 3 lớp (labels.yaml), đặc trưng (features.yaml), model YAML
├── models/
│   ├── landmark_3lop_v1_bigdata/   # Checkpoint tốt nhất (best.pt, stats.json, config.yaml, results, plots)
│   └── geo_3lop_bigdata/           # Checkpoint Geo-LSTM đối chứng (best.pt, stats.json, config.yaml, results, plots)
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
| **Train** *(audit cũ, `pad`)* | 198 / 103 / 2,602 | 165 / 40 / 930 | 150 / 44 / 2,027 |
| **Val** *(theo `val_results.json`, tổng 789 win)* | 35 / 21 / **302** | 34 / 8 / **65** | 27 / 9 / **422** |
| **Test** *(theo `test_results.json`, tổng 813 win)* | 35 / 21 / **305** | 25 / 8 / **86** | 30 / 9 / **422** |

> *Ghi chú thống nhất đếm window:* Bản audit cũ trong `train_3class_7sources.py` bỏ sót window cuối (`len(v) - window_size`) khi `starts[-1] + window_size < len(v)`, khiến bảng Val từng ghi `298 / 57 / 404` lệch với `val_results.json` (`302 / 65 / 422`). Đã thống nhất dùng chung `window_starts()` / `count_valid_windows()` với `make_windows()`.

---

## 4. Kết quả In-Domain & Đối chứng `Geo-LSTM` vs `Landmark-LSTM`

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
- **Ít dữ liệu (bản gốc 5 lớp):** `Geo-LSTM` đỡ overfit hơn `Landmark-LSTM` (~18% vs ~7% Val Macro-F1).
- **Đủ 7 nguồn (169 người):** Cục diện đảo ngược — `Landmark-LSTM` vượt `Geo-LSTM` tới **+20.62% Test Macro-F1** (`91.56%` vs `70.94%`). `Geo-LSTM` bị *information bottleneck* khi nén cả khuôn mặt xuống vài chỉ số hình học rút gọn (`Phone F1 = 62.07%`, `Sleepy F1 = 68.09%`).

---

## 5. Phân tích sâu: Per-Source F1 & Kiểm chứng Cross-Domain (LOSO)

### 5.1. Tách kết quả Test (90 segments) theo từng nguồn
| Nguồn dữ liệu | Số lớp trong nguồn | N (test) | `Landmark-LSTM` Acc / F1 | `Geo-LSTM` Acc / F1 | Lỗi chính của `Landmark-LSTM` |
|---|---|---:|---:|---:|---|
| **`3MDAD`** | Đủ 3 lớp | 37 | **81.1% / 70.6%** | 48.6% / 40.5% | 7/7 lỗi đoán nhầm `-> phone` (5 N, 2 S) |
| `DSM` | Đơn lớp (`sleepy`) | 19 | 100.0% / 100.0% | 78.9% / 88.2% | 0 lỗi |
| `VP` | Đơn lớp (`phone`) | 6 | 100.0% / 100.0% | 83.3% / 90.9% | 0 lỗi |
| `YawDD_NTHU` | Đơn lớp (`normal`) | 28 | 96.4% / 98.2% | 96.4% / 98.2% | 1 `normal -> phone` |

### 5.2. Kiểm chứng Leave-One-Source-Out (LOSO) & Khử lệch FPS
Kiểm tra `timestamps_ms` thật cho thấy FPS giữa 7 nguồn lệch tới 4 lần (`YawDD 14.9 FPS`, `DSM 25.0 FPS` ngắn `0.96s`, `3MDAD/VP 30.3 FPS`, `DriverMVT 58.8 FPS`). Khi thực hiện resample thống nhất về **15.0 FPS**, cắt tối đa 10s, bỏ pad lặp frame cuối (`window=15f = 1.0s`) và giới hạn cân bằng `(nguồn, lớp)`:

| Phép thử | Raw Baseline (FPS 15–60, pad) | Clean 15 FPS (no-pad, balanced) |
|---|---:|---:|
| Same-90-Test Overall | 82.1% | **88.4%** (+6.3%) |
| Riêng `3MDAD` đa lớp (37 segs) | 44.1% | **57.2%** (+13.1%) |
| **LOSO Holdout `DriverMVT`** (145 segs, góc cam mới) | 12.3% | 13.7% |
| **LOSO Holdout `3MDAD`** (250+ segs, góc cam mới) | 13.5% | 9.7% |

- **Kết luận bản chất:** Khử lệch FPS và cân bằng nguồn giúp cải thiện rõ rệt trên nguồn đa lớp in-domain (`+13.1%`), nhưng **mô hình thuần 2D face-landmark vẫn sập xuống 10–14% Macro-F1 khi gặp góc camera hoàn toàn mới (LOSO)** do tọa độ 2D phụ thuộc mạnh vào góc đặt camera và tỷ lệ khung hình khi 3/5 nguồn là đơn lớp. Đây là cơ sở khoa học trực tiếp dẫn đến thiết kế **Hybrid 3 nhánh**.

---

## 6. Kiến trúc Inference Hybrid 3 nhánh (`scripts/infer_hybrid_demo.py`)

Pipeline kết hợp 3 nhánh để triệt tiêu *domain shift* góc camera và điểm mù nghe điện thoại áp tai:

1. **Nhánh Deep Learning (`Landmark-LSTM` 3 lớp):** Dự đoán xác suất chuỗi tọa độ landmark 2D `(x, y)` khuôn mặt (`models/landmark_3lop_v1_bigdata/best.pt` + `stats.json`). Lưu ý: đầu vào chỉ sử dụng tọa độ 2D `(x, y)`, không dùng tọa độ 3D.
2. **Nhánh hình học & hiệu chuẩn Online 5s (`MediaPipe FaceLandmarker`):** Tự hiệu chuẩn ngưỡng mở mắt (`EAR_open`, `eyeBlink_open`, `pitch_open`) trong 5 giây đầu của từng tài xế để khử độ lệch tĩnh theo góc camera + cờ `NO FACE DETECTED`.
   - **Luật `SLEEPY`:** Nhắm mắt liên tục `>= 1.5s`, hoặc nhắm mắt `>= 1.0s` kết hợp cúi đầu `>= 0.6s`; reset tức thì khi mở mắt `>= 0.20s`.
3. **Nhánh Object Detection (`YOLOv8n` — COCO class 67 `cell phone`):** Phát hiện điện thoại trực tiếp ở cả góc nghe áp tai.
   - **Luật `PHONE`:** `conf >= 0.35` xuất hiện liên tục `>= 0.50s` (lọc nhiễu dây an toàn/cột B, giữ mượt `1.0s`), hoặc `p_lstm_phone >= 0.92` kết hợp cúi đầu `>= 1.5s`.

### Đánh giá định lượng trên video thực tế (Ground Truth có timestamp)
Trên video lái xe ban đêm **NITYMED `P1042751_720.mp4`** (129 giây, 4 đợt microsleep — *lưu ý: ở lần chia cũ 7 nguồn, `DSM_S94` tương ứng video này từng lọt vào tập `train`; từ nhánh `fix/all-code`, `P1042751_720.mp4` / `DSM_S94` đã bị loại khỏi `train` và kiểm tra bằng assert chống rò rỉ theo `source_video` + `subject_video_split_map.csv`*):

| Phương pháp | Sec-Acc | Sec Macro-F1 | False Alarm (báo nhầm) | Event Recall | Độ trễ TB |
|---|---:|---:|---:|---:|---:|
| **Pure `Landmark-LSTM`** | 17.8% | 16.4% | **97.2%** | 4/4 *(báo gần như liên tục)* | 0.00s |
| **Hybrid 3 nhánh** | **86.8%** (+69.0%) | **59.4%** (+43.0%) | **0.0%** | **4/4 (100%)** | **2.09s** |

- Ngoài ra, trên video cabin thực tế góc camera thấp (`1213.mp4`, 74s), Hybrid khắc phục hoàn toàn lỗi báo nhầm `SLEEPY` liên tục và tách chính xác đoạn nghe điện thoại áp tai (`34.2–36.8s`) cùng các đợt buồn ngủ (`40.2s`, `54.3s`, `60.8–64.7s`).

---

## 7. Hướng dẫn chạy nhanh

### Cài đặt thư viện
```bash
pip install -r requirements.txt
```

### Huấn luyện lại 7 nguồn (train cả `Geo-LSTM` đối chứng & `Landmark-LSTM`)
```bash
python scripts/train_3class_7sources.py
```

### Chạy Demo Inference Hybrid trên video
```bash
python scripts/infer_hybrid_demo.py
```
Video đầu ra được vẽ HUD trạng thái 1 dòng (`CLASS | CONF | t=...s`), khung mặt đổi màu theo trạng thái, khung cam cho điện thoại và nén chuẩn **H.264 (`yuv420p`, `+faststart`)**.
