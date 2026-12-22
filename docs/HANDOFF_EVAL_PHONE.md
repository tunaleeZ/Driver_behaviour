# Handoff: đánh giá lại Landmark-LSTM 3 lớp và luật phone áp tai

> Bản tổng hợp mới nhất về mọi thay đổi: [HANDOFF_DAY_DU.md](HANDOFF_DAY_DU.md). File này giữ bảng chi tiết và công dụng từng file trên Drive.

Nhánh `improve/eval-and-phone` (tách từ `fix/all-code-v2`). Tài liệu này phục vụ viết báo cáo và làm slide: đã sửa gì, kết quả thật là bao nhiêu, nên trình bày thế nào, còn thiếu gì.

Mọi số liệu dưới đây là kết quả train thật trên bộ 7 nguồn, ngày 21–22/12/2026. **Số test của cấu hình chọn (window 1 giây) lấy từ lần chạy Colab** (`seeds_win15.json` trên Drive), vì nó đi cùng model demo. Các bảng so sánh (window 2 giây, chống overfit, CV, dấu vết nguồn) là lần chạy trên máy local (CPU), cùng code và cùng split; mỗi bảng ghi rõ nguồn. Định dạng `mean ± std` là trung bình và độ lệch chuẩn mẫu (n−1) qua 5 lần chạy. Báo cáo JSON gốc: `<DATA>/experiments/*.json` (không nằm trong git).

---

## 1. Tóm tắt một trang (dùng cho slide mở đầu / kết luận)

- **Cấu hình chọn theo val:** Landmark-LSTM, **window 1 giây** (15 frame ở 15 FPS, stride 8). Không chọn theo test.
- **Kết quả chính (test, chấm mọi segment, 5 seed, Colab): macro-F1 = 0.878 ± 0.023.**
- **CV 5-fold theo người (169 người, local): macro-F1 = 0.803 ± 0.077.**
- **Riêng 3MDAD** (nguồn duy nhất đủ 3 lớp trong val/test): **0.702 ± 0.058**. Đây là con số gần năng lực thật nhất.
- **Hạn chế lớn nhất:** model có dấu hiệu học "nguồn dữ liệu" thay vì hành vi. Bộ phân loại tuyến tính đoán đúng nguồn **96%** (đoán nguồn đông nhất chỉ đúng 36%), vì phần lớn các nguồn chỉ có 1 lớp.
- **Các cách chống overfit (dừng theo val loss, dropout 0.5, weight decay) không cải thiện** so với cấu hình gốc.
- **Hybrid:** thêm luật "tay sát tai/má liên tục ≥ 1 giây" → phone, cho trường hợp YOLO không thấy điện thoại. Đã chạy đúng trên 1 video thật (mục 5.5), chưa đo độ chính xác.

> Các số cũ (Test Seg F1 91.56%, 0.858…) **không dùng** trong báo cáo: chúng được đo trước khi sửa pipeline hoặc bỏ qua các segment không chấm được (xem mục 4.1).

**Model demo (seed 42 trên Drive):** test macro-F1 mọi segment = **0.918**, 3MDAD = **0.797**. **Không trình bày 0.918 như năng lực của phương pháp**: seed 42 là seed may mắn nhất, cao hơn các seed khác khoảng 4 điểm, và trên val nó không phải seed tốt nhất. Số đại diện là trung bình 5 seed **0.878 ± 0.023**. Cách ghi trên slide: "Model demo: 0.918; trung bình 5 lần train: 0.878 ± 0.023". Chi tiết ở mục 4.3.

**Model demo mới (22/12, chưa có trên Drive):** điểm thấp hơn khoảng 0.03 nhưng không còn báo nhầm người tỉnh trên DSM. Số riêng và cách dùng ở mục 5.5; **không trộn với các số Colab ở trên**.

---

## Vị trí kết quả trên Google Drive

Thư mục dùng chung: [`Driver_Finetune_runs_v2`](https://drive.google.com/drive/folders/1Q8tQFmImV0b3zhvRIVyfjO-Y2QCe4Nb4)

```
Driver_Finetune_runs_v2/
├── HANDOFF_EVAL_PHONE.md                 tài liệu này
├── seeds_win15.json                      KẾT QUẢ CHÍNH: 5 seed window 1 giây, val + test, F1 theo nguồn
├── results_summary.json                  kết quả CŨ (21/12) của notebook train 4 cấu hình, window 2 giây
├── landmark_3lop_v1_bigdata_win15_s42/   MODEL DÙNG CHO DEMO VÀ SLIDE (seed 42)
├── runs/
│   ├── landmark_3lop_v1_bigdata_win15_s1/   4 seed còn lại, chỉ để tính mean ± std
│   ├── landmark_3lop_v1_bigdata_win15_s2/
│   ├── landmark_3lop_v1_bigdata_win15_s3/
│   └── landmark_3lop_v1_bigdata_win15_s4/
├── geo_3lop_bigdata/                     run CŨ (21/12): Geo-LSTM 4 feature, window 2 giây
└── geo7_3lop_bigdata/                    run CŨ (21/12): Geo-LSTM 7 feature, window 2 giây
```

### Từng file / thư mục dùng để làm gì

| Mục | Công dụng | Dùng trong báo cáo? |
|---|---|---|
| `seeds_win15.json` | Báo cáo của `run_experiments_3class.py seeds --variant win15`: mean ± std macro-F1 và F1 từng lớp trên val và test; khối `all_segments` (chấm mọi segment, **số chính**); `per_source` (F1 theo nguồn, có 3MDAD); `segments_without_window` (số segment bị loại theo lớp); `macro_f1_per_run` (điểm từng seed, thứ tự 42, 1, 2, 3, 4) | **Có**: bảng kết quả chính |
| `landmark_3lop_v1_bigdata_win15_s42/` | Model seed 42. Demo Hybrid dùng thư mục này | **Có**: demo, ma trận nhầm lẫn |
| `runs/…_s1` … `…_s4` | 4 model còn lại, cùng cấu hình, khác seed | Chỉ để chứng minh mean ± std; **không xóa** |
| `results_summary.json` | Nhiều khả năng là đầu ra cũ của `scripts/train_3class_7sources.py` (4 cấu hình, chọn theo val, test 1 lần), trước khi có window 1 giây và trước luật chấm mọi segment | Không: chỉ nhắc như "kết quả trước khi sửa" |
| `geo_3lop_bigdata/`, `geo7_3lop_bigdata/` | 2 trong 4 cấu hình của lần chạy cũ đó (feature hình học, không dùng landmark) | Không: chỉ nếu muốn so Geo-LSTM với Landmark-LSTM |

### Bên trong một thư mục run (vd. `landmark_3lop_v1_bigdata_win15_s42/`)

| File | Nội dung |
|---|---|
| `best.pt` | Checkpoint được giữ lại: epoch có val macro-F1 cao nhất. **File model dùng để demo** |
| `last.pt` | Checkpoint ở epoch cuối cùng. Không dùng |
| `stats.json` | Mean/std để chuẩn hóa feature, tính trên tập train. **Phải đi cùng `best.pt`**: thiếu thì demo báo lỗi, lấy nhầm của run khác thì demo vẫn chạy nhưng kết quả sai |
| `config.yaml` | Cấu hình đầy đủ của run (window 15, stride 8, seed 42…), cũng được lưu trong `best.pt` |
| `landmark_3lop_v1_bigdata_win15_s42.yaml` | Bản cấu hình đầu vào mà script tạo ra để gọi train; `config.yaml` là bản train() lưu lại sau khi đọc nó |
| `epochs.csv` | Train loss, val loss, val macro-F1 theo từng epoch |
| `learning_curves.png` | Biểu đồ của `epochs.csv`. **Dùng được cho slide overfit** |
| `val_results.json` | Kết quả trên val: theo window và theo segment, ma trận nhầm lẫn, danh sách segment |
| `test_results.json` | Kết quả trên test (cùng định dạng). Số "segment có window"; số "mọi segment" nằm trong `seeds_win15.json` |
| `results.json` | Gần như rỗng: run được train với `eval_test: false` nên không tự chấm test |
| `git_commit.txt` | Commit code đã dùng để train |

### Lưu ý về nguồn gốc số liệu

- Các file trên Drive là lần chạy trên **Colab** (GPU). Số test của window 1 giây trong tài liệu này lấy từ đó. Bản chạy local (CPU) cùng code, cùng split cho 0.860 ± 0.008, chênh khoảng 1 std của bản Colab: GPU và CPU cho model khác nhau ở từng seed. **So sánh giữa các cấu hình chỉ làm trong cùng một máy**, vì vậy bảng 4.2 và cột window 2 giây là số local.
- Ma trận nhầm lẫn và điểm seed 42 ở mục 4.3: `landmark_3lop_v1_bigdata_win15_s42/test_all_segments/` (`confusion_matrix.png`, `report.json`), tạo bằng lệnh `eval` ở mục 9.
- Kết quả `reg` (bảng 4.2), `cv` (CV 5-fold) và `source_shortcut` chưa có trên Drive. Chạy lại bằng lệnh ở mục 9 nếu cần file gốc.

---

## 2. Dữ liệu và giao thức đánh giá

### 2.1 Dữ liệu sau khi chuẩn bị

791 segment, 169 người, 15 FPS (`prepare_7sources.py` → `make_npz_v2.py`). Người `DSM_S94` (video demo `P1042751_720.mp4`) bị loại hoàn toàn (11 segment).

| Nguồn | normal | sleepy | phone | Ghi chú |
|---|---|---|---|---|
| 3MDAD | 50 | 50 | 180 | **duy nhất đủ 3 lớp ở val/test** |
| DriverMVT | 95 | 23 | 30 | đủ 3 lớp nhưng chỉ 2 người, toàn bộ ở train |
| DSM | 0 | 149 | 0 | clip rất ngắn: phần lớn chỉ 1 giây (15 frame) |
| YawDD | 180 | 0 | 0 | |
| VP | 0 | 0 | 26 | |
| NTHU_DDD | 8 | 0 | 0 | |

**Lớp và nguồn trùng nhau gần như hoàn toàn** (YawDD = normal, DSM = sleepy, VP = phone). Đây là gốc của vấn đề "học theo nguồn" ở mục 5.2.

### 2.2 Split

- Split chuẩn: `configs/subject_video_split_map.csv`, chia theo người: **119 train / 25 val / 25 test**. Không sửa trong nhánh này.
- **Chọn cấu hình chỉ dựa trên val** (`select_best_by_val`). Test chỉ để báo cáo.
- `train()` có thêm `eval_test: false` để các run dùng cho việc chọn không tự chấm test.

### 2.3 Hai cách chấm (quan trọng khi đọc số)

| Cách chấm | Ý nghĩa | Dùng khi nào |
|---|---|---|
| **Segment có window** | Chỉ chấm segment có ít nhất 1 window hợp lệ | Cách cũ của repo. Bỏ qua clip ngắn hoặc clip mất mặt quá nhiều |
| **Mọi segment** | Chấm tất cả; segment không có window = model báo **normal** (không có window thì hệ thống không cảnh báo) | **Cách chính trong báo cáo**. Bắt buộc khi so hai cỡ window, vì chúng chấm được hai tập segment khác nhau |

---

## 3. Đã làm gì (theo commit)

| # | Commit | Nội dung |
|---|---|---|
| 6 | `ec07b39` | Log số segment train/val/test **không có window hợp lệ, theo lớp** (`segments_without_window`, cũng ghi vào kết quả `dbm.evaluate`) |
| 1 | `10aee0c` | `scripts/run_experiments_3class.py seeds`: train lại `landmark_3lop_v1_bigdata` với 5 seed (42, 1, 2, 3, 4) trên cùng split, báo mean±std val/test, F1 từng lớp |
| 2 | `ebefcc8`, `37642d7` | Chế độ `cv`: 5-fold theo người, stratified theo lớp, loại `DSM_S94`. Mỗi fold tách ~1/8 số người trong 4 phần train làm val để chọn epoch, nên phần giữ lại không bị nhìn trước. `37642d7` sửa cách chia: stratify theo **tập lớp của từng người** thay vì theo segment (cách cũ cho fold 15–44 người vì 2 người DriverMVT chiếm 148/791 segment) |
| 3 | `d25aa7a` | `early_stopping_metric: val_loss` (cả dừng sớm lẫn `best.pt` theo val loss). Chế độ `reg`: so 6 cấu hình × 5 seed, chọn theo mean val, không chấm test, ghi bảng `reg.md` |
| 4 | `243d687` | F1 theo nguồn trong báo cáo `seeds`/`cv`. Sửa `measure_source_shortcut.py` bị crash khi nguồn train chỉ có 1 lớp |
| 5 | `1c10cb0` | Hybrid: MediaPipe HandLandmarker trong `scripts/infer_hybrid_demo.py`, truyền `hand_boxes` vào `is_phone_near_driver()`, luật tay sát tai/má ≥ 1.0 s → phone. Ngưỡng ở `hand_near_ear` trong `configs/hybrid_thresholds.yaml` |
| – | `08dd9b9` | Thêm cấu hình **window 1 giây** (`win15`) vào `reg`; `reg` chọn theo macro-F1 **mọi segment** |
| – | `fab180c` | Run đã train xong với cùng cấu hình thì bỏ qua → chạy lại tiếp từ chỗ bị ngắt |
| – | `20db027` | README: lệnh chạy các thí nghiệm mới |

Toàn bộ pytest qua hết (189 + 2 test MediaPipe).

---

## 4. Kết quả

### 4.1 Cấu hình gốc (window 2 giây): vì sao số cũ đẹp hơn thực tế

5 seed, cấu hình `landmark_3lop_v1_bigdata`:

| | Val | Test |
|---|---|---|
| Macro-F1, segment có window | 0.853 ± 0.034 | 0.858 ± 0.024 |
| **Macro-F1, mọi segment** | **0.643 ± 0.025** | **0.776 ± 0.021** |
| F1 sleepy, mọi segment | 0.422 ± 0.017 | 0.728 ± 0.050 |
| Segment sleepy không có window | **23/35** | 6/26 |

Nguyên nhân: window cần 30 frame (2 giây) nhưng **clip DSM chỉ dài 1 giây** (15 frame) nên bị loại khỏi phép chấm. Ở val, chỉ 12/35 segment sleepy thực sự được chấm.

**Slide gợi ý:** "0.858 → 0.776 khi tính cả các clip model không xem được".

### 4.2 So sánh cấu hình (chọn theo val, chấm mọi segment)

5 seed mỗi cấu hình, chỉ số liệu val (`reg.md`):

| Cấu hình | Val macro-F1 (mọi segment) | F1 sleepy | Val macro-F1 (có window) | Val loss | Epoch tốt nhất |
|---|---|---|---|---|---|
| Gốc (dừng theo val macro-F1) | 0.641 ± 0.017 | 0.411 ± 0.040 | 0.848 ± 0.031 | 0.396 ± 0.055 | 16.6 ± 9.2 |
| Dừng theo val loss | 0.630 ± 0.019 | 0.377 ± 0.021 | 0.831 ± 0.027 | 0.330 ± 0.028 | 11.4 ± 5.2 |
| + dropout 0.5 | 0.621 ± 0.020 | 0.388 ± 0.026 | 0.819 ± 0.034 | 0.333 ± 0.044 | 8.2 ± 3.6 |
| + weight decay 0.01 | 0.627 ± 0.025 | 0.390 ± 0.035 | 0.825 ± 0.036 | 0.322 ± 0.040 | 10.8 ± 5.6 |
| + weight decay 0.1 | 0.602 ± 0.023 | 0.379 ± 0.017 | 0.793 ± 0.029 | 0.370 ± 0.108 | 7.8 ± 4.6 |
| + dropout 0.5 và weight decay 0.1 | 0.629 ± 0.021 | 0.394 ± 0.020 | 0.827 ± 0.034 | 0.335 ± 0.047 | 9.6 ± 6.5 |
| **Window 1 giây (được chọn)** | **0.909 ± 0.022** | **0.927 ± 0.018** | **0.927 ± 0.023** | 0.389 ± 0.083 | 22.2 ± 9.0 |

Đọc bảng:
- Dừng theo val loss giảm được val loss (0.40 → 0.32–0.33), dừng sớm hơn (~11 so với ~17 epoch), nhưng **không tăng F1**. Chênh lệch giữa các cấu hình chống overfit nằm trong khoảng dao động giữa các seed.
- Cấu hình gốc có lợi thế sẵn: `best.pt` của nó được chọn theo chính val macro-F1.
- Window 1 giây hơn rõ rệt, kể cả khi chỉ tính segment có window (0.927 so với 0.848).

#### Vòng chống overfit trên window 1 giây

Learning curve của 5 seed window 1 giây: val loss thấp nhất ở epoch 6–20 rồi tăng, train loss vẫn giảm (ví dụ seed 42: val loss 0.308 ở epoch 8 → 0.432 lúc dừng, train loss 0.23). `best.pt` được lưu ở epoch val F1 cao nhất (16–20) nên các epoch overfit phía sau không vào model, nhưng val F1 nhảy mạnh giữa các epoch (seed 42: 0.857 → 0.746).

Thử 4 cách, mỗi cách 5 seed, chỉ so trên val (mọi segment):

| Cấu hình | Val macro-F1 | F1 normal | F1 sleepy | F1 phone | Val loss thấp nhất | Epoch tốt nhất |
|---|---|---|---|---|---|---|
| **Window 1 giây (giữ)** | **0.909 ± 0.022** | 0.915 | 0.927 | 0.884 | 0.338 | 22.2 ± 9.0 |
| + data augmentation (co giãn, dịch, nhiễu) | 0.910 ± 0.021 | 0.914 | 0.945 | 0.871 | **0.309** | 16.4 ± 6.1 |
| + dropout 0.5, weight decay 0.01 | 0.877 ± 0.043 | 0.876 | 0.887 | 0.869 | 0.344 | 16.8 ± 5.3 |
| + dừng theo val loss | 0.865 ± 0.039 | 0.876 | 0.882 | 0.835 | 0.338 | 11.6 ± 6.8 |
| + hidden size 32 | 0.855 ± 0.022 | 0.883 | 0.887 | 0.794 | 0.353 | 13.4 ± 5.0 |

**Quy tắc chọn:** cấu hình nào kém cái tốt nhất không quá 1 std thì coi như bằng nhau và lấy cái đơn giản hơn (`pick_within_one_std`). Augmentation cao nhất nhưng chỉ hơn 0.0015, nhỏ hơn rất nhiều so với std 0.021, nên **giữ window 1 giây không augmentation**. Augmentation có hạ được val loss (0.309 so với 0.338) nhưng không tăng F1.

**Dừng ở vòng này** vì không cách nào vượt rõ cấu hình hiện tại. Thử thêm nhiều vòng trên val chỉ 25 người (7 người 3MDAD) sẽ dễ chọn trúng cấu hình may mắn. Giới hạn chính là dữ liệu (mục 5.2), không phải overfit. Do cấu hình không đổi, kết quả test và CV ở mục 4.3 vẫn là kết quả cuối.

Cấu hình gốc chạy lại ngày 22/12 lệch ~0.005 so với ngày 21/12 (số luồng CPU khác nhau), nhỏ hơn độ dao động giữa các seed.

### 4.3 Cấu hình được chọn: window 1 giây

**Test, 5 seed.** Hai cột đầu cùng máy local, để so 2 giây với 1 giây; cột cuối là bản Colab đi cùng model demo, **dùng làm số báo cáo**:

| | Window 2 giây (local) | Window 1 giây (local) | **Window 1 giây (Colab)** |
|---|---|---|---|
| **Macro-F1, mọi segment** | 0.776 ± 0.021 | 0.860 ± 0.008 | **0.878 ± 0.023** |
| F1 normal | 0.797 ± 0.011 | 0.900 ± 0.012 | 0.912 ± 0.016 |
| F1 sleepy | 0.728 ± 0.050 | 0.859 ± 0.013 | 0.884 ± 0.034 |
| F1 phone | 0.802 ± 0.021 | 0.820 ± 0.008 | 0.837 ± 0.028 |
| Macro-F1, segment có window | 0.858 ± 0.024 | 0.877 ± 0.008 | 0.895 ± 0.023 |
| Segment không có window (sleepy / phone) | 6/26, 3/34 | 0/26, 2/34 | 0/26, 2/34 |

**Từng seed (Colab).** `seeds_win15.json` chỉ lưu điểm từng seed ở chế độ "segment có window" (`macro_f1_per_run`):

| Seed | Val (segment có window) | Test (segment có window) |
|---|---|---|
| **42** (model demo) | 0.930 | **0.936** |
| 1 | **0.947** | 0.891 |
| 2 | 0.918 | 0.881 |
| 3 | 0.936 | 0.879 |
| 4 | 0.937 | 0.890 |

Seed 42 là seed mặc định, được chọn trước khi xem test. Trên val nó đứng thứ 4/5, nhưng trên test nó cao nhất và cao hơn các seed khác khoảng 4 điểm. Nghĩa là **điểm test cao của seed 42 là may mắn**, không phải nhờ chọn: nếu chọn seed theo val thì đã lấy seed 1. Báo cáo dùng trung bình 5 seed; 0.918 chỉ là điểm của model demo.

**Model demo (seed 42), test, mọi segment** (`test_all_segments/report.json`): macro-F1 **0.918**; F1 normal 0.930, sleepy 0.939, phone 0.886; 3MDAD **0.797**.

**Ma trận nhầm lẫn** (hàng = nhãn thật, cột = dự đoán; ảnh: `test_all_segments/confusion_matrix.png`):

| | normal | sleepy | phone |
|---|---|---|---|
| **normal** | 33 | 0 | 2 |
| **sleepy** | 0 | 23 | 3 |
| **phone** | 3 | 0 | 31 |

87/95 segment đúng. Lỗi chủ yếu dính tới phone: 3 clip sleepy và 2 clip normal bị báo phone, 3 clip phone bị báo normal (2 trong số đó không có window nên tự động tính là normal). Không có nhầm lẫn nào giữa normal và sleepy.

**CV 5-fold theo người, local** (mỗi fold 33–34 người được giữ lại, 17 người val, 118–119 người train):

| | Window 2 giây | **Window 1 giây** |
|---|---|---|
| **Macro-F1, mọi segment** | 0.673 ± 0.054 | **0.803 ± 0.077** |
| F1 normal | 0.747 ± 0.055 | 0.885 ± 0.107 |
| F1 sleepy | 0.544 ± 0.091 | 0.795 ± 0.078 |
| F1 phone | 0.729 ± 0.063 | 0.730 ± 0.097 |
| Macro-F1, segment có window | 0.806 ± 0.047 | 0.815 ± 0.067 |

CV dùng toàn bộ 169 người (có cả người của tập test chuẩn), nên **chỉ dùng để báo độ ổn định, không dùng để chọn cấu hình**.

### 4.4 F1 theo nguồn

Với nguồn chỉ có 1 lớp, F1 thực chất chỉ phản ánh recall (không thể có false positive từ lớp khác trong cùng nguồn), nên nguồn 1 lớp gần như luôn đạt điểm cao.

**Test, 5 seed, window 1 giây, Colab** (số segment: normal/sleepy/phone; chỉ chấm segment có window):

| Nguồn | Segment | Macro-F1 (các lớp có mặt) | normal | sleepy | phone |
|---|---|---|---|---|---|
| **3MDAD** | 7/7/26 | **0.702 ± 0.058** | 0.655 ± 0.091 | **0.619 ± 0.076** | 0.831 ± 0.035 |
| DSM | –/19/– | 1.000 | – | 1.000 | – |
| YawDD | 26/–/– | 1.000 | 1.000 | – | – |
| VP | –/–/6 | 1.000 | – | – | 1.000 |
| NTHU_DDD | 2/–/– | 1.000 | 1.000 | – | – |

Khoảng cách giữa 3MDAD (0.70) và các nguồn 1 lớp (1.00) là bằng chứng rõ nhất cho việc model dựa vào nguồn (mục 5.2). Sleepy trên 3MDAD yếu nhất (0.62).

So với window 2 giây (cùng máy local): 3MDAD trên test gần như không đổi (0.661 ± 0.041 → 0.667 ± 0.034), còn **F1 sleepy của 3MDAD giảm** (0.652 → 0.569). Trên val, 3MDAD tăng mạnh (0.711 → 0.845), nhưng val chỉ có 7 người 3MDAD.

**CV gộp 5 fold** (mỗi segment được chấm đúng 1 lần):

| Nguồn | Segment | Window 2 giây | Window 1 giây | Ghi chú |
|---|---|---|---|---|
| **3MDAD** | 264 / 274 | 0.690 | **0.723** | normal 0.73, sleepy 0.63, phone 0.81 (1 giây) |
| **DriverMVT** | 122 / 145 | 0.477 | **0.388** | **sleepy chỉ 0.04**, phone 0.32 |
| DSM | 61 / 149 | 0.975 | 0.993 | chỉ có sleepy |
| YawDD | 180 | 0.992 | 0.994 | chỉ có normal |
| VP | 21 | 0.950 | 0.976 | chỉ có phone |
| NTHU_DDD | 8 | 1.000 | 1.000 | chỉ có normal |

DriverMVT là nguồn đủ 3 lớp thứ hai; model gần như không nhận ra sleepy ở đó khi người đó không có trong train. Đây là bằng chứng mạnh cho mục 5.2.

---

## 5. Phân tích (dùng cho phần thảo luận)

### 5.1 Vì sao window 1 giây tăng điểm

- Phần lớn mức tăng đến từ việc **chấm được thêm clip DSM 1 giây** (val: 22 segment sleepy, test: 6). DSM chỉ có sleepy, nên đoán đúng chúng không chứng minh model nhận biết buồn ngủ tốt hơn.
- Trên 3MDAD, nơi model phải phân biệt cả 3 lớp, test gần như không đổi và **sleepy giảm**: 1 giây có thể quá ngắn để thấy dấu hiệu buồn ngủ (chớp chậm, nhắm lâu).
- Vẫn chọn window 1 giây vì đó là kết quả trên val. Quay lại chọn 2 giây sau khi thấy test 3MDAD sleepy tốt hơn sẽ là chọn cấu hình bằng test.

### 5.2 Học theo nguồn (source shortcut)

`scripts/measure_source_shortcut.py`, feature `landmark_lstm`, LogisticRegression trên mean+std của mỗi window:

| Đo | Kết quả |
|---|---|
| Đoán nguồn từ feature (train → test) | **accuracy 0.962**, macro-F1 0.776 |
| Mức đoán nguồn đông nhất | 0.360 |
| Train 3MDAD → test DriverMVT (phân loại hành vi) | accuracy **0.025**, macro-F1 0.023 |
| Train DriverMVT → test 3MDAD | accuracy 0.160, macro-F1 0.162 |

Ý nghĩa: feature mang dấu vết nguồn rất rõ (góc quay, độ phân giải, cách cắt clip…). Vì mỗi nguồn gần như chỉ có 1 lớp, model có thể đạt điểm cao bằng cách nhận ra nguồn. Hành vi học được trên nguồn này không chuyển sang nguồn khác.

Lưu ý: phép đo chuyển nguồn dùng bộ phân loại tuyến tính đơn giản, không phải LSTM; nên trình bày là "dấu hiệu", không phải kết luận chắc chắn về LSTM.

**Không sửa được bằng code:** cân bằng hay chuẩn hóa theo nguồn sẽ xóa luôn tín hiệu của lớp vì hai thứ trùng nhau. Cần thêm dữ liệu: clip normal của DSM, sleepy/phone của YawDD, hoặc thêm người quay đủ 3 lớp như 3MDAD.

### 5.3 Overfit

Learning curve cho thấy val loss tăng sau epoch ~15. Dừng theo val loss xử lý được việc này (val loss tốt nhất 0.33 so với 0.40) nhưng không cải thiện F1. Trên window 1 giây cũng vậy: dừng theo val loss, augmentation, model nhỏ hơn, dropout + weight decay đều không hơn rõ cấu hình hiện tại (bảng "Vòng chống overfit" ở mục 4.2). Kết luận: overfit theo loss không phải nút thắt chính, vì `best.pt` đã được lưu trước khi overfit; nút thắt là clip ngắn (5.1) và học theo nguồn (5.2).

---

### 5.4 Thêm dữ liệu DSM và lỗi nhãn (thử nghiệm; model demo mới ở mục 5.5)

Nguồn DSM là bộ NITYMED (Kaggle `nikospetrellis/nitymed`). Bộ hiện tại chỉ cắt đoạn sleepy từ các video này, nên DSM luôn là sleepy.

- **Lỗi nhãn:** 29/149 đoạn sleepy của DSM có mắt nhắm dưới 0.4 s (17 train, 10 val, 2 test). Danh sách: `configs/mislabeled_segments.csv`, xác định bằng độ mở mắt (EAR), không dùng dự đoán của model.
- **Dữ liệu thêm vào train:** 64 đoạn sleepy (nhắm mắt/gục đầu, 5 người mới) và 101 đoạn tỉnh táo cũng của DSM. Nhãn gán tự động theo EAR. Danh sách: `configs/nitymed_extra_segments.csv`.
- **Phép thử mới:** 20 đoạn tỉnh táo của 2 người DSM trong val (phần lớn của một người), đo tỉ lệ bị báo nhầm là sleepy.

Val, 5 seed, local, đã bỏ đoạn sai nhãn:

| | Model hiện tại | Bỏ sai nhãn + thêm DSM |
|---|---|---|
| Macro-F1, mọi segment | **0.907 ± 0.017** | 0.882 ± 0.016 |
| Báo nhầm sleepy khi đang tỉnh (DSM) | 0.53 ± 0.38 | **0.00** |
| Macro-F1 khi tính cả 20 đoạn tỉnh táo (tính thêm sau khi đã xem kết quả) | 0.829 ± 0.053 | **0.896 ± 0.013** |
| Val loss tăng từ đáy đến lúc dừng | 0.121 | 0.160 |

Quy tắc đặt trước (macro-F1 val không kém quá 1 std và báo nhầm thấp hơn) **không đạt**: 0.882 < 0.890. Vì vậy chưa chấm test và chưa thay model; số ở mục 4.3 vẫn là của model hiện tại, trên nhãn gốc. Thêm dữ liệu không làm hết overfit.

Chạy lại: `python scripts/add_nitymed_segments.py --data-root DATA --video-dir DATA/nitymed` (sau `make_npz_v2.py`; sửa trực tiếp `DATA/annotations`), rồi train với `--variant win15`. Trích dẫn NITYMED khi dùng; giấy phép CC BY-ND 4.0.

### 5.5 Model demo mới: val loss theo clip + EMA (`win15_seg_ema`)

Model demo mới train trên dữ liệu ở mục 5.4, thêm hai thay đổi:

- **Val loss tính trung bình theo clip** (`val_loss_per_segment`): trước đó 3 clip phone dài của nguồn VP chiếm khoảng một nửa val loss.
- **EMA trọng số** (`ema_decay: 0.99`): chấm và lưu bản trung bình trọng số qua các bước train.

5 seed, local, nhãn đã làm sạch. Test chỉ chấm sau khi đã chốt model:

| | Model cũ (`win15`) | Model mới (`win15_seg_ema`) |
|---|---|---|
| Val macro-F1 | **0.907 ± 0.017** | 0.881 ± 0.019 |
| **Test macro-F1** | **0.856 ± 0.009** | 0.830 ± 0.012 |
| Test 3MDAD | **0.666 ± 0.034** | 0.642 ± 0.039 |
| Test: báo nhầm sleepy khi đang tỉnh (55 đoạn DSM) | 0.818 ± 0.057 | **0.000** |
| Val loss: thay đổi trung bình giữa hai epoch | 0.052 | **0.013** |
| Val loss: tăng từ đáy đến lúc dừng | 0.121 | **0.056** |

Model mới **thấp hơn khoảng 0.03 macro-F1** trên cả val và test. Lý do chọn nó cho demo là không còn báo nhầm người tỉnh, không phải điểm cao hơn. Vẫn còn overfit. Các dòng val loss của hai cột dùng hai cách tính khác nhau (theo window và theo clip).

Seed 42 (model demo mới): test macro-F1 0.824, 3MDAD 0.613. Không so các số này với 0.878/0.918: khác máy và khác nhãn.

**Chạy demo Hybrid (local, seed 42 của hai model, 2 video demo; không chỉnh ngưỡng):**

| Tỉ lệ thời gian LSTM (chạy riêng) đoán sleepy | Model cũ | Model mới |
|---|---|---|
| `1213.mp4` | 95% | 37% |
| `P1042751_720.mp4` | 94% | 12% |

- **Nhãn cuối của Hybrid giống hệt nhau** ở mọi khung hình với hai model. Trên hai video này, nhãn do luật mắt/đầu/tay và YOLO quyết định: khi luật đang bật, LSTM không thể tự báo sleepy, và chỉ báo phone khi xác suất ≥ 0.92 kèm cúi đầu.
- **Vì vậy video demo không phải bằng chứng LSTM hoạt động tốt.** LSTM chạy riêng không nhận ra đoạn nghe điện thoại nào trong `1213.mp4`.
- **Luật tay sát tai đã chạy với HandLandmarker thật:** ở `1213.mp4`, luật này giữ nhãn phone trong phần lớn đoạn 12.6–40 s; YOLO chỉ thấy điện thoại ở khoảng 29–31 s và 34–37 s. Đây là một video, chưa phải đo độ chính xác.

---

## 6. Hybrid: luật phone áp tai

**Vấn đề:** khi tài xế áp điện thoại vào tai, YOLO thường không thấy điện thoại, LSTM báo normal → Hybrid bỏ sót.

**Giải pháp** (`src/dbm/hybrid.py`, `scripts/infer_hybrid_demo.py`):
1. MediaPipe HandLandmarker (tối đa 2 tay) chạy cùng nhịp với FaceLandmarker (mỗi 2 frame).
2. Tay "sát tai/má" nếu một điểm landmark bất kỳ của tay cách điểm 234 hoặc 454 của mặt (mép mặt, trước tai) không quá `0.30 × max(rộng, cao)` của khung mặt (`is_hand_near_ear`).
3. Đếm thời gian liên tục; mất tay < 0.3 s thì bỏ qua (`update_hold`).
4. Đủ ≥ 1.0 s → phone, độ tin cậy 0.65, lý do `rules:hand_near_ear`.
5. Hộp tay cũng được truyền vào `is_phone_near_driver()` có sẵn.

**Thứ tự ưu tiên:** YOLO thấy điện thoại > LSTM + cúi đầu > tay sát tai. Độ tin cậy 0.65 thấp hơn luật mắt nhắm (≥ 0.70), nên **chống tay lên má mà mắt nhắm vẫn ra sleepy**.

**Ngưỡng** (`configs/hybrid_thresholds.yaml`, mục `hand_near_ear`): đặt theo hình học, **không chỉnh trên video nào**, đặc biệt không trên `1213.mp4` và `P1042751_720.mp4`.

| Khóa | Giá trị | Ý nghĩa |
|---|---|---|
| `min_detection_confidence` | 0.5 | mặc định của MediaPipe |
| `max_distance_ratio` | 0.30 | khoảng cách tay–tai tối đa, theo cỡ mặt |
| `min_hold_sec` | 1.0 | thời gian liên tục tối thiểu |
| `gap_reset_sec` | 0.30 | cho phép mất tay ngắn |
| `phone_conf` | 0.65 | độ tin cậy khi luật bật |

**Hạn chế đã biết:** chống tay lên má với mắt mở cũng bị báo phone. Đã chạy đúng với HandLandmarker thật trên `1213.mp4` (mục 5.5); chưa đo độ chính xác trên nhiều video.

**Slide gợi ý:** sơ đồ 3 nhánh (LSTM / luật mắt–đầu–tay / YOLO), nhánh luật có thêm ô "tay sát tai ≥ 1 s".

---

## 7. Gợi ý cấu trúc slide

1. **Bài toán:** 3 lớp normal / sleepy / phone, 7 nguồn, 169 người.
2. **Pipeline:** MediaPipe Face Landmarker → feature (landmark, EAR, MAR, yaw/pitch) → Landmark-LSTM; Hybrid thêm luật mắt/đầu/tay và YOLOv8n.
3. **Dữ liệu:** bảng 2.1; nhấn mạnh lớp trùng nguồn và clip DSM 1 giây.
4. **Giao thức:** chia theo người, chọn theo val, test chỉ để báo cáo, 5 seed, CV 5-fold.
5. **Phát hiện 1: số cũ quá lạc quan** (0.858 → 0.776 khi chấm mọi segment).
6. **Chống overfit:** bảng 4.2, kết luận không giúp.
7. **Window 1 giây:** test 0.878 ± 0.023 (model demo 0.918), CV 0.803 ± 0.077; ma trận nhầm lẫn của model demo.
8. **Phát hiện 2: học theo nguồn:** 96% đoán đúng nguồn; 3MDAD chỉ 0.702; DriverMVT sleepy 0.04.
9. **Hybrid: phone áp tai:** cơ chế, thứ tự ưu tiên, hạn chế.
10. **Hạn chế và hướng phát triển:** mục 8.

Biểu đồ nên có: cột macro-F1 (mọi segment) cho 2 giây và 1 giây, có thanh lỗi ±std; cột F1 theo nguồn tách nguồn 1 lớp và nguồn 3 lớp; ma trận nhầm lẫn trên 3MDAD.

---

## 8. Hạn chế và việc còn lại

| Việc | Trạng thái |
|---|---|
| Luật phone áp tai với HandLandmarker thật | Đã chạy đúng trên `1213.mp4` (mục 5.5). Chưa đo độ chính xác trên nhiều video |
| Checkpoint cho demo Hybrid | Truyền bằng `--ckpt` (mục 9). Không truyền thì demo vẫn đọc `MyDrive/Driver_Finetune/landmark_3lop_v1_bigdata/best.pt` |
| LSTM gần như không ảnh hưởng nhãn cuối của Hybrid | Chưa sửa (mục 5.5) |
| Giảm học theo nguồn | Cần thêm dữ liệu đủ 3 lớp cho mỗi nguồn |
| Aspect ratio các nguồn | Vẫn để `null` (chưa xác minh W/H thật) |
| Notebook Colab | Chưa có các lệnh thí nghiệm mới; dùng lệnh ở mục 9 |
| `scripts/run_ablation_multiseed.py` | Lỗi có sẵn: không gọi evaluate nên kết quả luôn `null`. Dùng chế độ `reg` thay thế |
| `scripts/train_3class_7sources.py` | Vẫn chấm test cho cả 4 cấu hình trong `results.json`; việc chọn vẫn theo val, nhưng đừng xem các file đó khi chọn |

---

## 9. Lệnh chạy lại (Colab)

```
!git clone -b improve/eval-and-phone https://github.com/tunaleeZ/Driver_behaviour /content/Driver_behaviour
%cd /content/Driver_behaviour
from google.colab import drive; drive.mount("/content/drive")
!pip install -q gdown mediapipe ultralytics
%env PYTHONPATH=src
%env DBM_OUTPUTS_DIR=/content/drive/MyDrive/Driver_Finetune_exp/runs
```

```
!gdown --folder "https://drive.google.com/drive/folders/17Uo0YjSizmQT2w-vsF5XorWdTB7dksSX" -O /content/drive_zips
!python scripts/prepare_7sources.py --zip-dir /content/drive_zips/dataset --out /content/data
!python scripts/make_npz_v2.py --input-dir /content/data/legacy_npz --output-dir /content/data/features/landmarks --metadata /content/data/annotations/metadata.csv --target-fps 15 --aspect-ratios-config configs/aspect_ratios_none.yaml
```

```
OUT = "/content/drive/MyDrive/Driver_Finetune_exp"
!python scripts/run_experiments_3class.py reg   --data-root /content/data --out-dir $OUT
!python scripts/run_experiments_3class.py seeds --data-root /content/data --out-dir $OUT --variant win15
!python scripts/run_experiments_3class.py cv    --data-root /content/data --out-dir $OUT --variant win15
!python scripts/measure_source_shortcut.py --metadata /content/data/annotations/metadata.csv --splits /content/data/annotations/splits.csv --feature-root /content/data/features/landmarks --output-json $OUT/source_shortcut.json
!python -m pytest -q
```

Ma trận nhầm lẫn (mức segment, chấm mọi segment) và điểm test/3MDAD của một model cụ thể, vd. model demo trên Drive:

```
!python scripts/run_experiments_3class.py eval --data-root /content/data --ckpt /content/drive/MyDrive/Driver_Finetune_runs_v2/landmark_3lop_v1_bigdata_win15_s42/best.pt
```

Ghi `confusion_matrix.png` và `report.json` vào `<thư mục run>/test_all_segments/`. Các run thí nghiệm không có ảnh ma trận vì được train với `eval_test: false` (không nhìn test lúc chọn cấu hình).

Demo Hybrid với model chọn (cần cả `best.pt` và `stats.json` trong thư mục đó; video nằm trong `MyDrive/Driver_Finetune/`):

```
!python scripts/infer_hybrid_demo.py --video-name 1213.mp4 --ckpt /content/drive/MyDrive/Driver_Finetune/model_demo_ema_s42/best.pt
```

Train lại model demo mới trên Colab (dữ liệu mục 5.4; thư mục `--out-dir` riêng để không lẫn với run nhãn cũ):

```
!python scripts/add_nitymed_segments.py --data-root /content/data --video-dir /content/data/nitymed
!python scripts/run_experiments_3class.py seeds --data-root /content/data --out-dir /content/drive/MyDrive/Driver_Finetune_exp_ema --variant win15_seg_ema
```

Bị ngắt giữa chừng thì chạy lại đúng lệnh đó; run đã xong sẽ được bỏ qua. Báo cáo: `reg.json`/`reg.md`, `seeds_win15.json`, `cv_win15.json`, `source_shortcut.json` trong `$OUT`.
