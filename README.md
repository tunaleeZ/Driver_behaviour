# Phần đóng góp: Fine-tune 3 lớp (7 nguồn - 91.6% Macro-F1) & Suy luận Hybrid

## Nội dung nhánh này
- `configs/` & `src/dbm/data/datasets.py`: Cấu hình 3 lớp (`normal`, `sleepy`, `phone`) và Training-only Augmentation.
- `models/landmark_3lop_v1_bigdata/`: Checkpoint `best.pt` đạt **91.60% Val Macro-F1 / 91.56% Test Macro-F1** (699 segments, 169 tài xế, chia subject-independent 70/15/15).
- `notebooks/`: Notebook train 7 nguồn và notebook suy luận Hybrid (`Landmark-LSTM + YOLOv8n + MediaPipe Blendshape/EAR Calibration`).
