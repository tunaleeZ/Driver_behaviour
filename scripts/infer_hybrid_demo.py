
import argparse, json, os, sys, csv, pkgutil, importlib, subprocess, urllib.request
from pathlib import Path
import cv2
import numpy as np

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
from dbm.hybrid import (
    BranchConfig,
    calibrate_baseline_with_quality_check,
    decide_hybrid_frame,
    is_hand_near_ear,
    is_phone_near_driver,
    load_hybrid_thresholds,
    summarize_event_contributions,
    update_hold,
)

_parser = argparse.ArgumentParser(description="Hybrid 3-branch driver behavior inference demo.")
_parser.add_argument("--video-name", type=str, default="P1042751_720.mp4")
_parser.add_argument("--video", type=Path, default=None, help="Đường dẫn video bất kỳ: không cần Google Drive, dùng model kèm trong repo, kết quả ghi cạnh video")
_parser.add_argument("--ckpt", type=Path, default=None, help="best.pt của Landmark-LSTM (mặc định: landmark_3lop_v1_bigdata trong Driver_Finetune)")
_parser.add_argument("--thresholds-config", type=Path, default=Path(__file__).resolve().parents[1] / "configs/hybrid_thresholds.yaml")
_parser.add_argument("--disable-lstm", action="store_true", help="Tắt nhánh Landmark-LSTM")
_parser.add_argument("--disable-rules", action="store_true", help="Tắt nhánh luật mắt/đầu (MediaPipe)")
_parser.add_argument("--disable-yolo", action="store_true", help="Tắt nhánh YOLOv8n cell phone")
_args, _ = _parser.parse_known_args()

VIDEO_NAME = _args.video_name
HYBRID_CFG = load_hybrid_thresholds(_args.thresholds_config)
RAW_CFG = HYBRID_CFG["raw"]
CAL_CFG = RAW_CFG["calibration"]
EH_CFG = RAW_CFG["eye_head_rules"]
YOLO_CFG = RAW_CFG["yolo_phone"]
HAND_CFG = RAW_CFG["hand_near_ear"]
ROUTE_CFG = RAW_CFG["lstm_routing"]
BRANCH_CFG = BranchConfig(
    enable_lstm=not _args.disable_lstm,
    enable_rules=not _args.disable_rules,
    enable_yolo=not _args.disable_yolo,
)

# 0. Tự động mount Drive, cài thư viện & clone repo (chạy được kể cả khi Colab vừa reset)
if _args.video is None and not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive")

for pkg in ("mediapipe", "ultralytics"):
    try:
        __import__(pkg)
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=True)

import torch
import torch.nn as nn
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from ultralytics import YOLO

DRIVE_DIR   = _args.video.resolve().parent if _args.video else Path("/content/drive/MyDrive/Driver_Finetune")
REPO_DIR    = Path("/content/Driver_behaviour")
CKPT_PATH   = _args.ckpt or (
    Path(__file__).resolve().parents[1] / "models/landmark_1s_ema_s42/best.pt" if _args.video
    else DRIVE_DIR / "landmark_3lop_v1_bigdata" / "best.pt"
)
VIDEO_RAW   = _args.video.resolve() if _args.video else DRIVE_DIR / VIDEO_NAME
STEM        = VIDEO_RAW.stem
TAG         = f"{STEM}_{CKPT_PATH.parent.name}" if _args.ckpt else STEM  # model khác không dùng lại CSV hay ghi đè video cũ

VIDEO_CLEAN = Path(f"/content/{STEM}_clean.mp4")
CSV_OUT     = Path(f"/content/preds_{TAG}.csv")
RAW_OUT     = Path(f"/content/demo_{TAG}_raw.mp4")
FINAL_OUT   = DRIVE_DIR / f"demo_final_{TAG}.mp4"

assert VIDEO_RAW.exists(), f"Không thấy video '{VIDEO_RAW}'!"
assert CKPT_PATH.exists(), f"Không thấy checkpoint '{CKPT_PATH}'!"

if not REPO_DIR.exists():
    subprocess.run(["git", "clone", "https://github.com/tunaleeZ/Driver_behaviour.git", str(REPO_DIR)], check=True)

if _args.video:  # video khác nhưng trùng tên thì không được dùng lại kết quả cũ
    for cached in (VIDEO_CLEAN, CSV_OUT):
        cached.unlink(missing_ok=True)

# 1. Chuẩn hóa video (xử lý tự xoay điện thoại + giới hạn <= 960px + chuẩn H.264)
if not VIDEO_CLEAN.exists():
    print(f"1/4 Đang chuẩn hóa {VIDEO_RAW.name}...")
    subprocess.run([
        "ffmpeg", "-y", "-i", str(VIDEO_RAW),
        "-vf", "scale='min(960,iw)':'min(960,ih)':force_original_aspect_ratio=decrease,scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        "-pix_fmt", "yuv420p", "-an", str(VIDEO_CLEAN)
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

# 2. Chạy suy luận Landmark-LSTM 3 lớp (tự patch 5->3 lớp an toàn)
if not CSV_OUT.exists():
    print("2/4 Đang chạy Landmark-LSTM 3 lớp...")
    ckpt = torch.load(str(CKPT_PATH), map_location="cpu", weights_only=False)
    n_cls = ckpt["model"]["classifier.weight"].shape[0]

    os.chdir(str(REPO_DIR))
    if str(REPO_DIR / "src") not in sys.path:
        sys.path.insert(0, str(REPO_DIR / "src"))

    import dbm
    import dbm.infer_video as iv
    for m in pkgutil.walk_packages(dbm.__path__, "dbm."):
        try:
            importlib.import_module(m.name)
        except Exception:
            pass

    OLD_5, TARGET_3, patched = {"normal", "drowsy", "sleepy", "drinking", "phone"}, ["normal", "sleepy", "phone"], set()
    for mod_name, mod in list(sys.modules.items()):
        if not mod_name.startswith("dbm") or mod is None:
            continue
        for attr in dir(mod):
            if attr.startswith("__"):
                continue
            try:
                val = getattr(mod, attr)
            except Exception:
                continue
            if isinstance(val, (list, tuple)) and len(val) == 5 and all(isinstance(x, str) for x in val) and set(val) == OLD_5:
                setattr(mod, attr, type(val)(TARGET_3))
            elif isinstance(val, dict) and len(val) == 5:
                if all(isinstance(k, str) for k in val.keys()) and set(val.keys()) == OLD_5:
                    setattr(mod, attr, {k: i for i, k in enumerate(TARGET_3)})
                elif all(isinstance(v, str) for v in val.values()) and set(val.values()) == OLD_5:
                    setattr(mod, attr, {i: k for i, k in enumerate(TARGET_3)})
        if hasattr(mod, "LSTMClassifier"):
            cls = getattr(mod, "LSTMClassifier")
            if cls not in patched and not getattr(cls, "_patched_3cls", False):
                orig_init = cls.__init__
                def make_init(fn):
                    def _init(self, *args, **kwargs):
                        fn(self, *args, **kwargs)
                        if hasattr(self, "classifier") and isinstance(self.classifier, nn.Linear) and self.classifier.out_features != n_cls:
                            self.classifier = nn.Linear(self.classifier.in_features, n_cls)
                    return _init
                cls.__init__ = make_init(orig_init)
                cls._patched_3cls = True
                patched.add(cls)

    iv.infer_video(VIDEO_CLEAN, CKPT_PATH, CSV_OUT, smoothing="ema", span=5)

windows = []
with open(CSV_OUT, "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        windows.append({"t0": float(row["start_seconds"]), "t1": float(row["end_seconds"]), "probs": [float(x) for x in row["probabilities"].strip().split()]})

def get_lstm_probs(t):
    for w in reversed(windows):
        if w["t0"] <= t <= w["t1"]:
            return w["probs"]
    return windows[0]["probs"] if t < windows[0]["t0"] else windows[-1]["probs"]

# 3. Quét MediaPipe (Face bbox + EAR + Blendshape eyeBlink + Pitch + bàn tay) & YOLOv8n (cell phone)
print("3/4 Đang quét MediaPipe + YOLOv8n...")
task_path = Path("/content/face_landmarker.task")
if not task_path.exists():
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
        str(task_path),
    )

face_det = mp_vision.FaceLandmarker.create_from_options(
    mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(task_path)),
        num_faces=1,
        min_face_detection_confidence=0.35,
        output_face_blendshapes=True,
    )
)
hand_task_path = Path("/content/hand_landmarker.task")
if not hand_task_path.exists():
    urllib.request.urlretrieve(
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
        str(hand_task_path),
    )
hand_det = mp_vision.HandLandmarker.create_from_options(
    mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(hand_task_path)),
        num_hands=2,
        min_hand_detection_confidence=float(HAND_CFG["min_detection_confidence"]),
    )
)
EAR_POINTS = (234, 454)  # mép mặt phải/trái, ngay trước tai
yolo = YOLO("yolov8n.pt")
LEFT_EYE, RIGHT_EYE = [33, 160, 158, 133, 153, 144], [362, 385, 387, 263, 373, 380]

def compute_ear(lms, W, H):
    def eye_ear(idxs):
        pts = np.array([[lms[i].x * W, lms[i].y * H] for i in idxs], dtype=np.float32)
        return float((np.linalg.norm(pts[1] - pts[5]) + np.linalg.norm(pts[2] - pts[4])) / (2.0 * np.linalg.norm(pts[0] - pts[3]) + 1e-6))
    return 0.5 * (eye_ear(LEFT_EYE) + eye_ear(RIGHT_EYE))

cap = cv2.VideoCapture(str(VIDEO_CLEAN))
fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

face_boxes, phone_boxes = [None] * max(n_frames, 1), [None] * max(n_frames, 1)
hand_boxes, hand_near_ear = [[]] * max(n_frames, 1), [False] * max(n_frames, 1)
ear_series   = np.full(max(n_frames, 1), np.nan, dtype=np.float32)
blink_series = np.zeros(max(n_frames, 1), dtype=np.float32)
pitch_series = np.full(max(n_frames, 1), np.nan, dtype=np.float32)

idx, last_fbox, last_ear, last_blink, last_pitch, last_pbox = 0, None, np.nan, 0.0, np.nan, None
last_hboxes, last_near_ear = [], False
while True:
    ok, frame = cap.read()
    if not ok:
        break
    if idx % 2 == 0:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        res = face_det.detect(mp_image)
        ear_pts = None
        if res.face_landmarks:
            lms = res.face_landmarks[0]
            last_ear = compute_ear(lms, W, H)
            eye_y = 0.5 * (lms[33].y + lms[263].y)
            last_pitch = float((lms[1].y - eye_y) / (lms[152].y - eye_y + 1e-6))
            ear_pts = [(lms[i].x * W, lms[i].y * H) for i in EAR_POINTS]
            xs, ys = [lm.x * W for lm in lms], [lm.y * H for lm in lms]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            pw, ph = (x2 - x1) * 0.10, (y2 - y1) * 0.12
            last_fbox = (max(0, int(x1 - pw)), max(0, int(y1 - ph * 1.4)), min(W - 1, int(x2 + pw)), min(H - 1, int(y2 + ph * 0.6)))
            if res.face_blendshapes:
                bs = {b.category_name: b.score for b in res.face_blendshapes[0]}
                last_blink = 0.5 * (bs.get("eyeBlinkLeft", 0.0) + bs.get("eyeBlinkRight", 0.0))
            else:
                last_blink = 0.0
        else:
            last_fbox, last_ear, last_blink, last_pitch = None, np.nan, 0.0, np.nan
        hands = [[(p.x * W, p.y * H) for p in hand] for hand in hand_det.detect(mp_image).hand_landmarks]
        last_hboxes = [(min(x for x, _ in h), min(y for _, y in h), max(x for x, _ in h), max(y for _, y in h)) for h in hands]
        last_near_ear = is_hand_near_ear(hands, ear_pts, last_fbox, float(HAND_CFG["max_distance_ratio"]))
    if idx % 3 == 0:
        yres = yolo.predict(frame, classes=[67], conf=float(YOLO_CFG["conf_threshold"]), imgsz=640, verbose=False)[0]
        if len(yres.boxes) > 0:
            bi = int(np.argmax(yres.boxes.conf.cpu().numpy()))
            b = yres.boxes.xyxy[bi].cpu().numpy().astype(int)
            last_pbox = (int(b[0]), int(b[1]), int(b[2]), int(b[3]), float(yres.boxes.conf[bi].cpu().numpy()))
        else:
            last_pbox = None
    if idx < len(face_boxes):
        face_boxes[idx], ear_series[idx], blink_series[idx], pitch_series[idx], phone_boxes[idx] = last_fbox, last_ear, last_blink, last_pitch, last_pbox
        hand_boxes[idx], hand_near_ear[idx] = last_hboxes, last_near_ear
    idx += 1
cap.release()
face_det.close()
hand_det.close()

# 4. Hiệu chuẩn 5s đầu có kiểm tra chất lượng (từ chối & hiệu chuẩn lại nếu EAR quá thấp hoặc mất mặt)
print("4/4 Đang hiệu chuẩn, vẽ HUD & nén H.264...")
cal_res = calibrate_baseline_with_quality_check(
    ear_series[:idx], blink_series[:idx], pitch_series[:idx], fps=fps, cal_cfg=CAL_CFG
)
ear_open   = cal_res["ear_open"]
blink_open = cal_res["blink_open"]
pitch_base = cal_res["pitch_base"]
print(
    f"Hiệu chuẩn: accepted={cal_res['accepted']} | start={cal_res['window_start_sec']}s "
    f"| attempts={cal_res['attempts']} | EAR={ear_open:.3f}, blink={blink_open:.3f}, pitch={pitch_base:.3f}"
)

EAR_CLOSED_THRESH   = ear_open * float(EH_CFG["ear_closed_ratio"])
BLINK_CLOSED_THRESH = max(float(EH_CFG["blink_closed_min"]), blink_open + float(EH_CFG["blink_closed_margin"]))
PITCH_DOWN_THRESH   = pitch_base + float(EH_CFG["pitch_down_margin"])

THRESH = dict(HYBRID_CFG["class_thresholds"])
COLORS = {"normal": (60, 210, 95), "sleepy": (50, 70, 245), "phone": (0, 165, 255), "no_face": (175, 175, 175)}

cap = cv2.VideoCapture(str(VIDEO_CLEAN))
writer = cv2.VideoWriter(str(RAW_OUT), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

dt, hud_h = 1.0 / fps, 56
closed_sec, open_grace, head_down_sec, phone_hold_sec, phone_seen_sec, last_yolo_conf = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
ear_hold_sec, ear_gap_sec = 0.0, 0.0
max_closed_seen = 0.0
f_idx = 0
frame_logs = []

while True:
    ok, frame = cap.read()
    if not ok:
        break
    t = f_idx / fps
    fbox, pbox = (face_boxes[f_idx] if f_idx < idx else None), (phone_boxes[f_idx] if f_idx < idx else None)
    ear_v   = float(ear_series[f_idx]) if f_idx < idx and not np.isnan(ear_series[f_idx]) else ear_open
    blink_v = float(blink_series[f_idx]) if f_idx < idx else 0.0
    pit_v   = float(pitch_series[f_idx]) if f_idx < idx and not np.isnan(pitch_series[f_idx]) else pitch_base

    # Nhắm mắt liên tục (mở mắt > 0.20s reset ngay về 0)
    eye_is_closed = (fbox is not None) and ((blink_v >= BLINK_CLOSED_THRESH) or (ear_v < EAR_CLOSED_THRESH))
    if eye_is_closed:
        closed_sec += dt; open_grace = 0.0
        max_closed_seen = max(max_closed_seen, closed_sec)
    else:
        open_grace += dt
        if open_grace >= float(EH_CFG["open_eye_reset_sec"]):
            closed_sec = 0.0

    # Cúi đầu liên tục
    head_down_sec = head_down_sec + dt if (fbox is not None and pit_v > PITCH_DOWN_THRESH) else max(0.0, head_down_sec - 2.0 * dt)

    # Tay ở sát tai/má liên tục (điện thoại áp tai, YOLO không thấy)
    ear_hold_sec, ear_gap_sec = update_hold(
        ear_hold_sec, ear_gap_sec, f_idx < idx and hand_near_ear[f_idx], dt, float(HAND_CFG["gap_reset_sec"])
    )

    # Tính tỉ lệ valid trong cửa sổ 2s gần nhất; nếu < 0.5 chuyển cho nhánh YOLO thay vì LSTM
    win_len = max(1, int(round(fps * 2.0)))
    w_start = max(0, f_idx - win_len + 1)
    win_slice = face_boxes[w_start : min(f_idx + 1, idx)]
    win_valid_ratio = (sum(1 for b in win_slice if b is not None) / len(win_slice)) if win_slice else 0.0
    low_valid_window = win_valid_ratio < float(ROUTE_CFG["min_window_valid_ratio"])

    # Giữ mượt YOLO phone + lọc điện thoại đặt trên giá (phải gần mặt hoặc tay)
    valid_phone_box = (
        pbox
        if is_phone_near_driver(
            pbox,
            fbox,
            hand_boxes=hand_boxes[f_idx] if f_idx < idx else None,
            max_face_distance_ratio=float(YOLO_CFG["max_face_distance_ratio"]),
            allow_without_face=low_valid_window,
        )
        else None
    )
    if valid_phone_box is not None:
        phone_seen_sec += dt
        last_yolo_conf = valid_phone_box[4]
        if phone_seen_sec >= float(YOLO_CFG["min_seen_sec"]):
            phone_hold_sec = float(YOLO_CFG["hold_sec"])
    else:
        phone_seen_sec = max(0.0, phone_seen_sec - 2.0 * dt)
        phone_hold_sec = max(0.0, phone_hold_sec - dt)

    lstm_probs = get_lstm_probs(t) if (BRANCH_CFG.enable_lstm and not low_valid_window) else [0.0, 0.0, 0.0]
    decision = decide_hybrid_frame(
        has_face=(fbox is not None),
        closed_sec=closed_sec,
        head_down_sec=head_down_sec,
        phone_hold_sec=phone_hold_sec,
        last_yolo_conf=last_yolo_conf,
        lstm_probs=lstm_probs,
        branches=BRANCH_CFG,
        thresholds=HYBRID_CFG,
        window_valid_ratio=win_valid_ratio,
        hand_near_ear_sec=ear_hold_sec,
    )
    pred_cls, pred_conf = decision.pred_cls, decision.pred_conf
    frame_logs.append({"t": round(t, 3), **decision.to_dict()})

    c = COLORS[pred_cls]

    # Khung bao khuôn mặt + nhãn
    if fbox is not None:
        fx1, fy1, fx2, fy2 = fbox
        cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), c, 2)
        face_lbl = f"Face: {pred_cls.upper()} ({pred_conf*100:.0f}%)"
        (tw, th), _ = cv2.getTextSize(face_lbl, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 2)
        lbl_y = max(hud_h + th + 8, fy1 - 6)
        cv2.rectangle(frame, (fx1, lbl_y - th - 6), (fx1 + tw + 10, lbl_y + 4), c, -1)
        cv2.putText(frame, face_lbl, (fx1 + 5, lbl_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (15, 15, 15), 2, cv2.LINE_AA)

    # Khung bao điện thoại (nếu YOLO phát hiện)
    if pbox is not None:
        px1, py1, px2, py2, pconf = pbox
        cv2.rectangle(frame, (px1, py1), (px2, py2), COLORS["phone"], 2)
        cv2.putText(frame, f"phone {pconf*100:.0f}%", (px1, max(hud_h + 18, py1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.50, COLORS["phone"], 2, cv2.LINE_AA)

    # Thanh HUD 1 dòng tối giản trên cùng
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (W, hud_h), (18, 18, 18), -1)
    cv2.addWeighted(overlay, 0.78, frame, 0.22, 0, frame)

    main_txt = "NO FACE DETECTED" if pred_cls == "no_face" else f"CLASS: {pred_cls.upper()}  |  CONF: {pred_conf*100:.1f}%"
    font_sc = 0.58 if W < 540 else (0.72 if W < 680 else 0.85)
    cv2.putText(frame, main_txt, (14, 36), cv2.FONT_HERSHEY_SIMPLEX, font_sc, c, 2, cv2.LINE_AA)
    cv2.putText(frame, f"t={t:4.1f}s", (W - 88, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (215, 215, 215), 1, cv2.LINE_AA)

    if pred_cls in ("sleepy", "phone"):
        cv2.rectangle(frame, (2, 2), (W - 3, H - 3), c, 4)

    writer.write(frame)
    f_idx += 1

cap.release()
writer.release()

# Ghi log đóng góp riêng từng nhánh (theo frame & theo từng sự kiện)
TIMELINE_OUT = DRIVE_DIR / f"hybrid_timeline_{TAG}.csv"
EVENTS_OUT   = DRIVE_DIR / f"hybrid_events_{TAG}.json"
if frame_logs:
    with open(TIMELINE_OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(frame_logs[0].keys()))
        w.writeheader()
        w.writerows(frame_logs)
events_summary = summarize_event_contributions(frame_logs)
EVENTS_OUT.write_text(
    json.dumps({"branches": BRANCH_CFG.__dict__, "events": events_summary}, indent=2),
    encoding="utf-8",
)

subprocess.run([
    "ffmpeg", "-y", "-i", str(RAW_OUT),
    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    str(FINAL_OUT)
], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

print(f"XONG! Baseline EAR={ear_open:.3f}, blink={blink_open:.3f} | Max nhắm mắt: {max_closed_seen:.2f}s")
print(f"Video kết quả: {FINAL_OUT} ({FINAL_OUT.stat().st_size/1e6:.2f} MB)")
