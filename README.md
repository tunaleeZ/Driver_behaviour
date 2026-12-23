# Hệ Thống Nhận Diện Hành Vi Người Lái Ô Tô

Nhóm 10

Nhận diện 3 trạng thái của người lái từ video camera trong xe:

| Nhãn | Mô tả |
|------|-------|
| normal | Lái xe bình thường |
| sleepy | Nhắm mắt kéo dài hoặc gục đầu (ngáp không tính) |
| phone | Cầm, nhìn hoặc nghe điện thoại |

Video được đưa về 15 FPS, MediaPipe lấy điểm mốc khuôn mặt, LSTM phân loại theo cửa sổ 1 giây. Khi chạy trên video, hệ thống kết hợp thêm luật mắt/đầu, luật tay sát tai và YOLOv8n để phát hiện điện thoại.

## Chạy Demo

Mở [demo_video.ipynb trên Colab](https://colab.research.google.com/github/tunaleeZ/Driver_behaviour/blob/main/notebooks/demo_video.ipynb) và chạy lần lượt 3 ô. Model và video mẫu có sẵn trong repo, không cần dataset.

Dùng video khác: tải video lên mục Files của Colab, sửa `VIDEO_PATH` ở ô 2, chạy lại ô 2 và 3. Video cần thấy rõ mặt, 5 giây đầu mở mắt nhìn thẳng.

## Train Lại Mô Hình

**Bước 1. Thêm dataset vào Drive của bạn**

1. Mở [link dataset](https://drive.google.com/drive/folders/1uT4QQjdTlgSCfcFuQ0dYnuqFZ6_GbH_v?usp=drive_link).
2. Bấm vào tên thư mục `Driver_Finetune_bao_cao` > Sắp xếp (Organize) > Thêm lối tắt (Add shortcut) > Drive của tôi (My Drive).

Không cần tải dataset về máy.

**Bước 2. Chạy notebook**

Mở [train_colab.ipynb trên Colab](https://colab.research.google.com/github/tunaleeZ/Driver_behaviour/blob/main/notebooks/train_colab.ipynb), chọn GPU T4 và chạy lần lượt các ô: kết nối Drive, kiểm tra dataset, cài đặt, giải nén, xem dữ liệu, train, vẽ đồ thị, đánh giá, lưu model và chạy thử trên video.

Để lối tắt ở chỗ khác thì sửa `DATASET_DIR` ở ô 2. Notebook train mô hình đề xuất với 1 seed; muốn chạy đủ như báo cáo thì đổi `SEEDS = "42 1 2 3 4"`.

**Trong thư mục `dataset`**

| File | Nội dung |
|------|----------|
| `du_lieu_moi_da_sua_nhan.zip` | 927 đoạn, 174 người, đã trích đặc trưng và chia train/val/test. Notebook dùng file này |
| `ft_*.zip`, `preprocessed_dataset.zip` | Dữ liệu gốc trước khi sửa nhãn |
| `mislabeled_segments.csv` | 29 đoạn sai nhãn đã bỏ |
| `nitymed_extra_segments.csv` | Các đoạn NITYMED lấy thêm |
| `subject_video_split_map.csv` | Cách chia tập theo người |

## Kết Quả

Macro-F1 trên 93 đoạn test, trung bình 5 seed, chạy trên CPU. Chạy trên Colab có thể lệch một chút.

| Mô hình | Dữ liệu | Macro-F1 test | Báo nhầm buồn ngủ khi tỉnh |
|---------|---------|---------------|-----------------------------|
| Geo-LSTM, 1 giây | mới | 0.696 ± 0.056 | 0% |
| Geo7-LSTM, 1 giây | mới | 0.739 ± 0.022 | 0% |
| Landmark-LSTM, 2 giây | gốc | 0.793 ± 0.022 | 51% |
| Landmark-LSTM, 1 giây | gốc | 0.856 ± 0.009 | 82% |
| **Landmark-LSTM, 1 giây + EMA (đề xuất)** | mới | **0.830 ± 0.012** | **0%** |

Báo nhầm đo trên 55 đoạn tỉnh táo của 2 người.

---

# Tài Liệu Kỹ Thuật

Phần dưới mô tả khung code ban đầu (5 lớp, chạy local/Kaggle). Mô hình 3 lớp hiện tại xem các mục ở trên và [Pipeline 3 lớp](#pipeline-3-lớp-normal--sleepy--phone--7-nguồn).

## Cài Đặt

### Yêu Cầu

- Python ≥ 3.10
- PyTorch (đã cài sẵn trên Kaggle; tự cài nếu chạy local)
- Các gói bổ sung: xem `requirements.txt`

### Cài Đặt Local

```bash
# Clone repo
git clone https://github.com/tunaleeZ/Driver_behaviour.git
cd Driver_behaviour

# Cài package
pip install -e . --no-deps

# Cài thêm dependency
pip install -r requirements.txt
```

### Trên Kaggle

Mở `notebooks/kaggle_01_preprocess.ipynb` để xử lý video và trích đặc trưng, sau đó dùng `notebooks/kaggle_02_train.ipynb` để huấn luyện. Cả hai notebook là mẫu: thay URL/slug giữ chỗ và gắn dataset private của nhóm theo hướng dẫn tại `docs/KAGGLE_GUIDE.md`. Khi Internet tắt, gắn sẵn wheel dependency và `face_landmarker.task` thành Kaggle Dataset.

---

## Quy Trình End-to-End

### Khi Đã Có Dữ Liệu Thật

1. Đặt video vào `raw/public/` hoặc upload Kaggle Dataset private, giữ cấu trúc `raw/`.
2. Điền annotation thật vào `annotations/metadata.xlsx`.
3. Chạy `validate_metadata.py` và xử lý hết lỗi.
4. Chạy `cut_segments.py`.
5. Chạy `make_splits.py`; rà soát split theo subject trước khi trích xuất.
6. Chạy `extract_frames.py` và `extract_landmarks.py`.
7. Kiểm tra hình bằng `visualize_landmarks.py`.
8. Huấn luyện theo thứ tự E0 → E3; chọn cấu hình bằng validation và chỉ đánh giá test ở cuối.

### Bước 1: Khởi tạo cấu trúc thư mục

```bash
python driver_behavior_dataset_v01/scripts/init_dataset.py
```

### Bước 2: Tạo template metadata

```bash
python driver_behavior_dataset_v01/scripts/make_metadata_template.py
```

Điền thông tin vào `driver_behavior_dataset_v01/annotations/metadata.xlsx`.

### Bước 3: Kiểm kê video

```bash
python driver_behavior_dataset_v01/scripts/inventory.py
```

### Bước 4: Validate metadata

```bash
python driver_behavior_dataset_v01/scripts/validate_metadata.py
# Thêm --assign-ids để tự động gán segment_id mới
python driver_behavior_dataset_v01/scripts/validate_metadata.py --assign-ids
```

### Bước 5: Cắt video thành segment

```bash
python driver_behavior_dataset_v01/scripts/cut_segments.py
# Xem lệnh sẽ chạy mà không thực thi
python driver_behavior_dataset_v01/scripts/cut_segments.py --dry-run
```

### Bước 6: Chia tập train/val/test

```bash
python driver_behavior_dataset_v01/scripts/make_splits.py
```

### Bước 7: Trích frame (cho CNN-LSTM)

```bash
python driver_behavior_dataset_v01/scripts/extract_frames.py
```

### Bước 8: Trích landmark (cho Landmark-LSTM)

```bash
# Cần file models/face_landmarker.task
# Script tự tải nếu có Internet; hoặc đặt sẵn vào models/
python driver_behavior_dataset_v01/scripts/extract_landmarks.py
```

### Bước 9: Huấn luyện

```bash
# Geo-LSTM (Variant A)
python -m dbm.train --config configs/models/geo_lstm.yaml

# Landmark-LSTM (Variant B)
python -m dbm.train --config configs/models/landmark_lstm.yaml

# CNN-LSTM
python -m dbm.train --config configs/models/cnn_lstm.yaml

# CNN thuần: train trên dataset ảnh theo cấu trúc train/val/test/class_name/*.jpg
python -m dbm.train_images --data /path/to/image_dataset --output outputs/cnn_image

# Với override tham số
python -m dbm.train --config configs/models/geo_lstm.yaml --override lr=0.001 batch_size=32
```

### Bước 10: Đánh giá

```bash
python -m dbm.evaluate --checkpoint outputs/<run_name>/best.pt --split test
```

### Bước 11: Suy luận trên video dài

```bash
python -m dbm.infer_video --checkpoint outputs/<run_name>/best.pt --video path/to/video.mp4
```

Checkpoint `cnn_image` cũng nhận video bằng lệnh trên: model lấy mẫu frame (mặc định 5 FPS), dự đoán từng ảnh rồi làm mượt xác suất. Đây là nhận dạng frame-wise; nó không học thời lượng/trình tự hành vi như CNN-LSTM hay Geo/Landmark-LSTM. `notebooks/kaggle_02_train.ipynb` hướng dẫn train CNN từ dataset ảnh và chạy suy luận video trên Kaggle hoặc Colab. Dataset cần thư mục lớp; nếu tự chia ảnh thành train/val/test, nên kiểm tra ảnh trùng người/video và ưu tiên chia theo nhóm nguồn.

### Sweep thí nghiệm

```bash
python -m dbm.run_sweep --sweep configs/sweeps/e1_geo_lstm.yaml
# Chạy nhanh để kiểm tra pipeline
python -m dbm.run_sweep --sweep configs/sweeps/e1_geo_lstm.yaml --quick
```

---

## Cấu Trúc Repo

```
driver-behavior-monitoring/
  README.md
  pyproject.toml          package "dbm"
  requirements.txt
  .gitignore, .gitattributes
  configs/
    labels.yaml           nguồn duy nhất định nghĩa 5 lớp
    paths.yaml, schema.yaml, mediapipe.yaml, features.yaml
    cost_matrix.yaml
    models/               geo_lstm.yaml, landmark_lstm.yaml, cnn_lstm.yaml
    sweeps/               e1_geo_lstm.yaml, e2_landmark_lstm.yaml, e3_cnn_lstm.yaml
  driver_behavior_dataset_v01/
    annotations/          metadata.xlsx, metadata.csv, splits.csv (trong git)
    scripts/              các script xử lý dữ liệu (trong git)
    raw/                  video gốc (KHÔNG trong git)
    segments/             video đã cắt (KHÔNG trong git)
    processed/            frames đã trích (KHÔNG trong git)
    features/             landmark .npz (KHÔNG trong git)
  src/dbm/                package Python
    paths.py, config.py, labels.py, seed.py, logging_utils.py, timecode.py
    data/                 metadata.py, splits.py, windows.py, datasets.py, ...
    features/             mediapipe_extractor.py, geometry.py, head_pose.py, ...
    models/               lstm_classifier.py, cnn_backbone.py, cnn_lstm.py, ...
    baselines/            threshold_rule.py
    losses.py, metrics.py
    train.py, evaluate.py, infer_video.py, benchmark.py, run_sweep.py
  notebooks/              demo_video.ipynb, train_colab.ipynb, kaggle_*.ipynb
  tests/                  pytest test suite
  docs/                   ASSUMPTIONS.md, KAGGLE_GUIDE.md, EXPERIMENTS.md
  models/                 face_landmarker.task (KHÔNG trong git)
  outputs/                kết quả training (KHÔNG trong git)
```

---

## Chạy Tests

```bash
pytest tests/ -v
```

Tests chạy được trên CPU, không cần dữ liệu thật, không cần Internet, dưới 2 phút.

---

## Lưu Ý Về Quyền Riêng Tư

- Video chứa khuôn mặt người **KHÔNG được commit lên GitHub** (trừ `demo_data/video_mau.mp4`, giấy phép CC BY 4.0, xem `demo_data/README.md`).
- Video được lưu trên Kaggle Dataset private.
- Với video nguồn public không biết danh tính người quay, dùng `subject_id = PUB_<mã>`.
- Không đảm bảo subject-independent hoàn toàn nếu cùng một người xuất hiện ở nhiều video public.

---

## Giới Hạn Đã Biết

- **Baseline luật ngưỡng** chỉ phân biệt được normal/sleepy/drowsy từ face landmark;
  không phân biệt được drinking và phone vì cần thông tin về tay/vật thể.
- **Dữ liệu public** có thể không đảm bảo tính độc lập giữa các tập train/val/test
  nếu cùng một người xuất hiện ở nhiều video.
- **Mọi tham số** (K, T, hidden size, lambda, ngưỡng...) là giá trị thử nghiệm,
  chưa được tối ưu hóa. Xem `docs/ASSUMPTIONS.md`.

---

## Tài Liệu Bổ Sung

- [docs/ASSUMPTIONS.md](docs/ASSUMPTIONS.md) — Các giả định và quyết định thiết kế.
- [docs/KAGGLE_GUIDE.md](docs/KAGGLE_GUIDE.md) — Hướng dẫn chạy trên Kaggle.
- [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) — Nhật ký thực nghiệm.
- [docs/HANDOFF_EVAL_PHONE.md](docs/HANDOFF_EVAL_PHONE.md) — kết quả đánh giá lại 3 lớp và luật phone áp tai (cho báo cáo, slide).


---

## Pipeline 3 lớp (normal / sleepy / phone) — 7 nguồn

Nhánh `fix/all-code-v2` = code lõi của `main` + các sửa đổi của `fix/all-code` (hybrid, split guard, sampling, ablation) + sửa lỗi để train được.

```bash
export PYTHONPATH=src            # bắt buộc: gói `dbm` trùng tên module chuẩn `dbm` của Python
python scripts/prepare_7sources.py --zip-dir <thư mục 7 zip> --out <DATA>
python scripts/make_npz_v2.py --input-dir <DATA>/legacy_npz --output-dir <DATA>/features/landmarks \
       --metadata <DATA>/annotations/metadata.csv [--aspect-ratio 3MDAD=W/H ...]
python scripts/train_3class_7sources.py --data-root <DATA>
```

Notebook `notebooks/colab_3class_7sources.ipynb` chạy pipeline này từ 7 zip gốc. Train mô hình đề xuất thì dùng `notebooks/train_colab.ipynb`.

- **Split chuẩn:** `configs/subject_video_split_map.csv` (tạo bằng `scripts/export_split_map.py` từ file audit). `DSM_S94` / `P1042751_720.mp4` có split `demo`, bị loại khỏi train/val/test.
- **Nhãn 3 lớp:** `configs/labels_3class.yaml`, bật bằng biến môi trường `DBM_LABELS_YAML` (script train tự đặt). `configs/labels.yaml` vẫn là 5 lớp gốc.
- **Aspect ratio:** `configs/aspect_ratios.yaml`; nguồn nào còn `null` thì **không** được hiệu chỉnh (W/H thật của 3MDAD, DSM, VP, DriverMVT chưa được xác minh).
- **Trọng số mẫu:** `train.py` dùng `GeoSequenceDataset.sample_weights` (valid_ratio, tuỳ chọn 1/n(source,class)) qua `WeightedRandomSampler`; tắt bằng `use_sample_weights: false` trong config model.
- **Số liệu cũ** (Test Seg F1 91.56% ...) được đo **trước** khi loại `P1042751_720.mp4` khỏi train và trước khi sửa resample/caps; phải train lại để có số liệu mới.

### Thí nghiệm bổ sung (nhiều seed, CV theo người, chống overfit, F1 theo nguồn)

```bash
export PYTHONPATH=src
python scripts/run_experiments_3class.py seeds --data-root <DATA>   # 5 seed, mean±std val/test + F1 theo nguồn
python scripts/run_experiments_3class.py cv    --data-root <DATA>   # 5-fold theo subject
python scripts/run_experiments_3class.py reg   --data-root <DATA>   # early stopping val loss + dropout/weight decay
python scripts/run_experiments_3class.py seeds --data-root <DATA> --variant <tên chọn ở reg>
```

- Báo cáo ghi vào `<DATA>/experiments/*.json` (đổi bằng `--out-dir`); `reg` ghi thêm bảng `reg.md` và **không** chấm test.
- `cv` tách ~1/8 số người trong 4 phần train làm val để chọn epoch, nên phần giữ lại không bị nhìn trước. Chỉ để báo cáo, không để chọn cấu hình.
- `early_stopping_metric: val_macro_f1 | val_loss` trong config model quyết định cả lúc dừng lẫn epoch được lưu vào `best.pt`.
- F1 theo nguồn chỉ tính lớp có mặt; với nguồn chỉ có 1 lớp, F1 thực chất chỉ phản ánh recall.
- `segments_without_window` trong báo cáo: số segment bị loại vì không có window hợp lệ, theo lớp. F1 không tính các segment này.
- Hybrid: luật "tay gần tai/má liên tục" nằm ở `hand_near_ear` trong `configs/hybrid_thresholds.yaml` (giá trị đặt theo hình học, chưa tinh chỉnh trên video nào).
