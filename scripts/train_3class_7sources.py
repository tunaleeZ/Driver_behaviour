import copy, json, os, shutil, subprocess, sys, zipfile, yaml
from pathlib import Path
import numpy as np
import pandas as pd

# 1. Mount Drive
if not Path("/content/drive/MyDrive").exists():
    from google.colab import drive
    drive.mount("/content/drive")

DRIVE_DIR = Path("/content/drive/MyDrive/Driver_Finetune")
REPO = Path("/content/Driver_behaviour_3lop")
DATA = Path("/content/ft_data_3lop")
LM_DIR = DATA / "features/landmarks"
ANN_DIR = DATA / "annotations"

# 2. Clone repo & cấu hình 3 lớp + training-only augmentation
if REPO.exists():
    shutil.rmtree(REPO)
subprocess.run(["git", "clone", "-q", "https://github.com/tunaleeZ/Driver_behaviour.git", str(REPO)], check=True)

# 2a. labels.yaml (list of dicts 3 lớp)
labels_path = REPO / "configs/labels.yaml"
labels_cfg = {
    "labels": [
        {"index": 0, "name": "normal"},
        {"index": 1, "name": "sleepy"},
        {"index": 2, "name": "phone"},
    ],
    "num_classes": 3,
}
labels_path.write_text(yaml.safe_dump(labels_cfg, sort_keys=False), encoding="utf-8")

# 2b. cost_matrix.yaml (cắt 5x5 -> 3x3 theo chỉ số [0, 2, 4])
cm_path = REPO / "configs/cost_matrix.yaml"
if cm_path.exists():
    cm_cfg = yaml.safe_load(cm_path.read_text(encoding="utf-8"))
    idx3 = [0, 2, 4]
    def slice_cm(obj):
        if isinstance(obj, list) and len(obj) == 5 and isinstance(obj[0], list):
            return [[obj[i][j] for j in idx3] for i in idx3]
        if isinstance(obj, dict):
            return {k: slice_cm(v) for k, v in obj.items()}
        return obj
    cm_path.write_text(yaml.safe_dump(slice_cm(cm_cfg), sort_keys=False), encoding="utf-8")

# 2c. landmark_lstm.yaml -> feature_config: landmark_lstm
lm_yaml_path = REPO / "configs/models/landmark_lstm.yaml"
lm_base = yaml.safe_load(lm_yaml_path.read_text(encoding="utf-8"))
lm_base["feature_config"] = "landmark_lstm"
lm_yaml_path.write_text(yaml.safe_dump(lm_base, sort_keys=False), encoding="utf-8")

# 2d. features.yaml -> thêm landmark_lstm_aug
feat_path = REPO / "configs/features.yaml"
feat_yaml = yaml.safe_load(feat_path.read_text(encoding="utf-8"))
container = feat_yaml if "landmark_lstm" in feat_yaml else next(v for v in feat_yaml.values() if isinstance(v, dict) and "landmark_lstm" in v)
lm_aug = copy.deepcopy(container["landmark_lstm"])
lm_aug.update({"aug_scale": 0.08, "aug_shift": 0.10, "aug_noise": 0.05})
container["landmark_lstm_aug"] = lm_aug
feat_path.write_text(yaml.safe_dump(feat_yaml, sort_keys=False), encoding="utf-8")

# 2e. Patch datasets.py thêm training-only augmentation
ds_path = REPO / "src/dbm/data/datasets.py"
code = ds_path.read_text(encoding="utf-8")
t1 = '        self.feature_root = Path(feature_root)\n        self.stats = stats'
r1 = (
    '        self.feature_root = Path(feature_root)\n'
    '        self.stats = stats\n'
    '        self.is_train = (split == "train")\n'
    '        self.aug_noise = float(feature_config.get("aug_noise", 0.0))\n'
    '        self.aug_shift = float(feature_config.get("aug_shift", 0.0))\n'
    '        self.aug_scale = float(feature_config.get("aug_scale", 0.0))'
)
t2 = (
    '    def __getitem__(self, index: int):\n'
    '        item = self.windows[index]\n'
    '        return (torch.from_numpy(item.values.copy()), torch.tensor(item.label, dtype=torch.long),\n'
    '                item.segment_id, item.padded)'
)
r2 = (
    '    def __getitem__(self, index: int):\n'
    '        item = self.windows[index]\n'
    '        vals = item.values.copy()\n'
    '        if self.is_train and (self.aug_noise > 0 or self.aug_shift > 0 or self.aug_scale > 0):\n'
    '            if self.aug_scale > 0:\n'
    '                vals = vals * np.random.uniform(1.0 - self.aug_scale, 1.0 + self.aug_scale, size=(1, vals.shape[1])).astype(np.float32)\n'
    '            if self.aug_shift > 0:\n'
    '                vals = vals + np.random.normal(0.0, self.aug_shift, size=(1, vals.shape[1])).astype(np.float32)\n'
    '            if self.aug_noise > 0:\n'
    '                vals = vals + np.random.normal(0.0, self.aug_noise, size=vals.shape).astype(np.float32)\n'
    '        return (torch.from_numpy(vals), torch.tensor(item.label, dtype=torch.long),\n'
    '                item.segment_id, item.padded)'
)
assert t1 in code and t2 in code, "Không khớp đoạn patch datasets.py"
ds_path.write_text(code.replace(t1, r1, 1).replace(t2, r2, 1), encoding="utf-8")

# 3. Giải nén & gộp CẢ 7 FILE ZIP vào /content/ft_data_3lop
if DATA.exists():
    shutil.rmtree(DATA)
LM_DIR.mkdir(parents=True)
ANN_DIR.mkdir(parents=True)

zip_names = [
    "preprocessed_dataset.zip",
    "ft_3mdad_npz.zip",
    "ft_dsm_npz.zip",
    "ft_vp_npz.zip",
    "ft_3mdad_normal_npz.zip",
    "ft_vp_phone_8_15_npz.zip",
    "ft_extra_normal_3src_npz.zip",
]

meta_dfs = []
for zname in zip_names:
    zp = DRIVE_DIR / zname
    assert zp.exists(), f"Thiếu file trên Drive: {zp}"
    tmp = Path(f"/tmp/uz_{zp.stem}")
    if tmp.exists():
        shutil.rmtree(tmp)
    with zipfile.ZipFile(zp, "r") as zf:
        zf.extractall(tmp)
    # Copy toàn bộ .npz
    npz_cnt = 0
    for npz_p in tmp.rglob("*.npz"):
        shutil.copy2(npz_p, LM_DIR / npz_p.name)
        npz_cnt += 1
    # Đọc metadata.csv
    m_files = sorted(tmp.rglob("metadata*.csv"))
    assert m_files, f"Không thấy metadata.csv trong {zname}"
    df_z = pd.read_csv(m_files[0])
    df_z["source_zip"] = zname
    meta_dfs.append(df_z)
    print(f"Đã nạp {zname:32s} | rows={len(df_z):4d} | npz={npz_cnt:4d}")

meta = pd.concat(meta_dfs, ignore_index=True)
meta["segment_id"] = meta["segment_id"].astype(str).str.strip()
meta["subject_id"] = meta["subject_id"].astype(str).str.strip()
meta["label"] = meta["label"].astype(str).str.strip().str.lower()
if "quality" not in meta.columns:
    meta["quality"] = "good"
meta["quality"] = meta["quality"].fillna("good").astype(str)

# Lọc đúng 3 lớp, chất lượng tốt, có file .npz và >= 1 valid window (thống nhất trailing window với make_windows)
def count_win(v, T=30, S=15, r=0.5, short_segment_policy="drop"):
    v = np.asarray(v, dtype=bool)
    n = len(v)
    if n == 0:
        return 0
    if n < T:
        if short_segment_policy == "drop":
            return 0
        return int(float(v.mean()) >= r)
    starts = list(range(0, n - T + 1, S))
    if starts[-1] + T < n:
        starts.append(n - T)
    return sum(1 for st in starts if float(v[st:st + T].mean()) >= r)

meta = meta[meta["label"].isin(["normal", "sleepy", "phone"])].copy()
meta = meta[meta["quality"].str.lower() != "bad"].copy()
meta = meta.drop_duplicates(subset=["segment_id"], keep="last").reset_index(drop=True)

keep_rows = []
for row in meta.to_dict("records"):
    p = LM_DIR / f"{row['segment_id']}.npz"
    if not p.exists():
        continue
    v = np.load(p)["valid"]
    if count_win(v) > 0:
        keep_rows.append(row)
meta = pd.DataFrame(keep_rows)
if "source_video" not in meta.columns:
    meta["source_video"] = meta.get("video_name", meta["segment_id"]).astype(str)

# Loại bỏ video demo/unseen (P1042751_720.mp4 / DSM_S94) khỏi tập dữ liệu train
EXCLUDED_DEMO_VIDEOS = {"p1042751_720.mp4"}
EXCLUDED_DEMO_SUBJECTS = {"DSM_S94"}
_norm_vid = meta["source_video"].astype(str).map(lambda s: Path(s.replace("\\", "/")).name.lower())
_is_demo = _norm_vid.isin(EXCLUDED_DEMO_VIDEOS) | meta["subject_id"].isin(EXCLUDED_DEMO_SUBJECTS)
if _is_demo.any():
    print(f"Loại {_is_demo.sum()} segments thuộc video/subject demo (P1042751_720.mp4 / DSM_S94) khỏi tập huấn luyện.")
    meta = meta[~_is_demo].reset_index(drop=True)

# 4. Cắt giới hạn các đoạn normal quá dài (chủ yếu 2 người cũ) tối đa 600 windows/người, 900 frames/đoạn
MAX_WIN_PER_PERSON = 600
MAX_FRAMES_PER_SEG = 900
used_by_person = {}
drop_ids = set()
for row in meta[meta["label"] == "normal"].to_dict("records"):
    sid, subj = row["segment_id"], row["subject_id"]
    p = LM_DIR / f"{sid}.npz"
    rem = MAX_WIN_PER_PERSON - used_by_person.get(subj, 0)
    if rem <= 0:
        drop_ids.add(sid)
        continue
    max_f = min(MAX_FRAMES_PER_SEG, 30 + (rem - 1) * 15)
    d = np.load(p)
    n = len(d["valid"])
    if n > max_f:
        st = (n - max_f) // 2
        out = {k: (d[k][st:st + max_f] if d[k].ndim > 0 and len(d[k]) == n else d[k]) for k in d.files}
        np.savez_compressed(p, **out)
        w = count_win(out["valid"])
    else:
        w = count_win(d["valid"])
    used_by_person[subj] = used_by_person.get(subj, 0) + w

if drop_ids:
    meta = meta[~meta["segment_id"].isin(drop_ids)].reset_index(drop=True)

# 5. Chia tập subject-independent — dùng subject_video_split_map.csv làm nguồn chân lý nếu có
SPLIT_MAP_PATH = DRIVE_DIR / "subject_video_split_map.csv"
if SPLIT_MAP_PATH.exists():
    sm_df = pd.read_csv(SPLIT_MAP_PATH)
    assert {"subject_id", "source_video", "split"}.issubset(sm_df.columns), (
        "subject_video_split_map.csv phải có cột subject_id, source_video, split"
    )
    subj_split = dict(zip(sm_df["subject_id"].astype(str).str.strip(), sm_df["split"].astype(str).str.strip().str.lower()))
    print(f"Đã nạp split chuẩn từ {SPLIT_MAP_PATH} ({len(subj_split)} subjects).")
else:
    subj_sig = meta.groupby("subject_id")["label"].apply(lambda s: tuple(sorted(s.unique()))).to_dict()
    sig_groups = {}
    for subj, sig in subj_sig.items():
        sig_groups.setdefault(sig, []).append(subj)

    rng = np.random.default_rng(42)
    subj_split = {}
    for sig, subjs in sorted(sig_groups.items()):
        subjs = sorted(subjs)
        rng.shuffle(subjs)
        n = len(subjs)
        if n == 1:
            subj_split[subjs[0]] = "train"
        elif n == 2:
            subj_split[subjs[0]] = "train"
            subj_split[subjs[1]] = "val"
        else:
            n_val = max(1, round(n * 0.15))
            n_test = max(1, round(n * 0.15))
            for i, s in enumerate(subjs):
                if i < n_val: subj_split[s] = "val"
                elif i < n_val + n_test: subj_split[s] = "test"
                else: subj_split[s] = "train"

splits = pd.DataFrame({
    "segment_id": meta["segment_id"],
    "subject_id": meta["subject_id"],
    "source_video": meta["source_video"],
    "split": meta["subject_id"].map(subj_split),
})
assert splits["split"].notna().all(), "Có subject_id chưa có trong subject_video_split_map.csv"

# Assert chống rò rỉ theo source_video và subject_id (bao gồm video demo P1042751_720.mp4)
_v_norm = splits["source_video"].astype(str).map(lambda s: Path(s.replace("\\", "/")).name.lower())
_train_v = set(_v_norm[splits["split"] == "train"])
_val_v   = set(_v_norm[splits["split"] == "val"])
_test_v  = set(_v_norm[splits["split"] == "test"])
assert _train_v.isdisjoint(_test_v), f"Rò rỉ source_video giữa train và test: {_train_v & _test_v}"
assert _train_v.isdisjoint(_val_v), f"Rò rỉ source_video giữa train và val: {_train_v & _val_v}"
assert _train_v.isdisjoint(EXCLUDED_DEMO_VIDEOS), f"Video demo lọt vào train: {_train_v & EXCLUDED_DEMO_VIDEOS}"
for sp_name in ("train", "val", "test"):
    n_subj = splits.loc[splits["split"] == sp_name, "subject_id"].nunique()
    print(f"  [Split subjects] {sp_name:5s}: {n_subj} người")

meta.to_csv(ANN_DIR / "metadata.csv", index=False)
splits.to_csv(ANN_DIR / "splits.csv", index=False)
splits[["subject_id", "source_video", "split"]].drop_duplicates().to_csv(
    ANN_DIR / "subject_video_split_map.csv", index=False
)

# 6. In bảng Audit bộ 7 nguồn
df_m = meta.merge(splits[["segment_id", "split"]], on="segment_id")
print(f"\n=== BẢNG AUDIT BỘ 3 LỚP (7 NGUỒN: {len(meta)} segments, {meta['subject_id'].nunique()} người) ===")
for sp in ("train", "val", "test"):
    for lbl in ("normal", "sleepy", "phone"):
        sub = df_m[(df_m["split"] == sp) & (df_m["label"] == lbl)]
        w = sum(count_win(np.load(LM_DIR / f"{sid}.npz")["valid"]) for sid in sub["segment_id"])
        print(f"  {sp:5s} | {lbl:6s} | segments={len(sub):3d} | people={sub['subject_id'].nunique():3d} | windows={w:4d}")

# 7. Train & Đánh giá 3 mô hình trên bộ dữ liệu lớn
env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
TMP_CFG_DIR = REPO / "configs/models/_opt_tmp"
TMP_CFG_DIR.mkdir(parents=True, exist_ok=True)
eval_help = subprocess.run([sys.executable, "-m", "dbm.evaluate", "--help"], cwd=str(REPO), env=env, capture_output=True, text=True).stdout

def run_live(cmd):
    proc = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise RuntimeError(f"Lệnh lỗi: {' '.join(cmd)}")

def eval_split(run_name, cfg_path, split_name):
    run_dir = REPO / "outputs" / run_name
    cmd = [sys.executable, "-m", "dbm.evaluate"]
    if "--root" in eval_help: cmd += ["--root", str(DATA)]
    if "--config" in eval_help: cmd += ["--config", str(cfg_path)]
    if "--run-dir" in eval_help: cmd += ["--run-dir", str(run_dir)]
    elif "--checkpoint" in eval_help: cmd += ["--checkpoint", str(run_dir / "best.pt")]
    if "--split" in eval_help: cmd += ["--split", split_name]
    out = subprocess.run(cmd, cwd=str(REPO), env=env, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(out.stderr or out.stdout)
    txt = out.stdout
    return json.loads(txt[txt.find("{"):txt.rfind("}")+1])

geo_base = yaml.safe_load((REPO / "configs/models/geo_lstm.yaml").read_text(encoding="utf-8"))
fair_common = {
    "hidden_size": 64, "num_layers": 1, "dropout": 0.3,
    "lr": 0.001, "weight_decay": 0.0001, "max_epochs": 50,
    "early_stopping_patience": 12, "short_segment_policy": "drop",
}
runs = [
    ("geo_3lop_bigdata", geo_base, {**fair_common, "feature_config": "geo"}),
    ("geo7_3lop_bigdata", lm_base, {**fair_common, "feature_config": "geo7"}),
    ("landmark_3lop_v1_bigdata", lm_base, {**fair_common, "feature_config": "landmark_lstm"}),
    ("landmark_3lop_v6_aug_bigdata", lm_base, {
        "feature_config": "landmark_lstm_aug",
        "hidden_size": 64, "num_layers": 2, "dropout": 0.4,
        "lr": 0.0005, "weight_decay": 0.005, "max_epochs": 80, "early_stopping_patience": 15,
        "short_segment_policy": "drop",
    }),
]

rows = []
val_results_by_run = {}
cfg_paths_by_run = {}
for run_name, base, edits in runs:
    cfg = copy.deepcopy(base)
    cfg.update(edits)
    cfg_path = TMP_CFG_DIR / f"{run_name}.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    cfg_paths_by_run[run_name] = cfg_path

    print(f"\n================ TRAIN {run_name} ================", flush=True)
    run_live([sys.executable, "-m", "dbm.train", "--root", str(DATA), "--config", str(cfg_path), "--run-name", run_name])

    # Chỉ đánh giá trên tập val để chọn mô hình tốt nhất (không nhìn test trong vòng chọn)
    val_res = eval_split(run_name, cfg_path, "val")
    val_results_by_run[run_name] = val_res
    rows.append({
        "run": run_name,
        "val_win_f1": round(val_res["window"]["macro_f1"], 4),
        "val_seg_acc": round(val_res["segment"]["accuracy"], 4),
        "val_seg_f1": round(val_res["segment"]["macro_f1"], 4),
        "val_phone_rec": round(val_res["segment"]["per_class"][2]["recall"], 4),
    })

    dst = DRIVE_DIR / run_name
    if dst.exists(): shutil.rmtree(dst)
    shutil.copytree(REPO / "outputs" / run_name, dst)

print("\n================ KẾT QUẢ VALIDATION (CHỌN MÔ HÌNH TỐT NHẤT) ================")
print(pd.DataFrame(rows).to_string(index=False))

# Chọn đúng 1 mô hình tốt nhất theo val_seg_f1 và đánh giá tập test ĐÚNG MỘT LẦN
best_run = max(val_results_by_run, key=lambda k: val_results_by_run[k]["segment"]["macro_f1"])
best_val_f1 = val_results_by_run[best_run]["segment"]["macro_f1"]
print(f"\n>>> Chọn mô hình tốt nhất theo VAL (segment macro-F1={best_val_f1:.4f}): {best_run}")
test_res = eval_split(best_run, cfg_paths_by_run[best_run], "test")
test_row = {
    "selected_run": best_run,
    "test_win_f1": round(test_res["window"]["macro_f1"], 4),
    "test_seg_acc": round(test_res["segment"]["accuracy"], 4),
    "test_seg_f1": round(test_res["segment"]["macro_f1"], 4),
    "test_norm_f1": round(test_res["segment"]["per_class"][0]["f1"], 4),
    "test_sleep_f1": round(test_res["segment"]["per_class"][1]["f1"], 4),
    "test_phone_f1": round(test_res["segment"]["per_class"][2]["f1"], 4),
}
print("\n================ BÁO CÁO TEST (MỘT LẦN DUY NHẤT CHO BẢN TỐT NHẤT THEO VAL) ================")
print(pd.DataFrame([test_row]).to_string(index=False))
