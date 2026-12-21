"""Train 4 cấu hình (Geo, Geo7, Landmark, Landmark+aug) trên bộ 7 nguồn 3 lớp, chọn theo VAL, test đúng 1 lần.

Điều kiện: đã chạy prepare_7sources.py và make_npz_v2.py (đầu ra nằm ở <data-root>/features/landmarks).
Không clone repo, không ghi đè config trong repo: config tạm nằm ở <data-root>/_cfgs.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
os.environ.setdefault("DBM_LABELS_YAML", str(REPO / "configs/labels_3class.yaml"))  # trước khi import dbm
sys.path.insert(0, str(REPO / "src"))

from dbm.data.split_guard import assert_no_video_leakage, load_excluded_demo_config  # noqa: E402
from dbm.data.windows import count_valid_windows  # noqa: E402
from dbm.eval_protocol import SingleTestEvalGuard, select_best_by_val  # noqa: E402

CLASSES = ("normal", "sleepy", "phone")
FAIR = {"hidden_size": 64, "num_layers": 1, "dropout": 0.3, "lr": 0.001, "weight_decay": 0.0001,
        "max_epochs": 50, "early_stopping_patience": 12, "short_segment_policy": "drop"}
RUNS = [  # (run_name, base config, overrides)
    ("geo_3lop_bigdata", "geo_lstm", {**FAIR, "feature_config": "geo"}),
    ("geo7_3lop_bigdata", "geo7_lstm", {**FAIR, "feature_config": "geo7"}),
    ("landmark_3lop_v1_bigdata", "landmark_lstm", {**FAIR, "feature_config": "landmark_lstm"}),
    ("landmark_3lop_v6_aug_bigdata", "landmark_lstm", {
        "feature_config": "landmark_lstm_aug", "hidden_size": 64, "num_layers": 2, "dropout": 0.4,
        "lr": 0.0005, "weight_decay": 0.005, "max_epochs": 80, "early_stopping_patience": 15,
        "short_segment_policy": "drop"}),
]


def check_dataset(data: Path, target_fps: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Kiểm tra npz v2 + split trước khi train; in bảng audit theo (split, lớp)."""
    meta = pd.read_csv(data / "annotations/metadata.csv")
    splits = pd.read_csv(data / "annotations/splits.csv")
    lm_dir = data / "features/landmarks"
    demo_videos, demo_subjects = load_excluded_demo_config(REPO / "configs/excluded_demo_videos.yaml")
    assert_no_video_leakage(splits, demo_videos, demo_subjects)
    sp = dict(zip(splits["segment_id"].astype(str), splits["split"]))
    rows = []
    for r in meta.to_dict("records"):
        p = lm_dir / f"{r['segment_id']}.npz"
        assert p.is_file(), f"Thiếu {p}: hãy chạy scripts/make_npz_v2.py trước"
        with np.load(p) as z:
            assert abs(float(z["fps"]) - target_fps) < 1e-3, f"{p.name}: fps={float(z['fps'])} (cần {target_fps}); chưa qua make_npz_v2?"
            n_win = count_valid_windows(z["valid"], 30, 15, 0.5, "drop")
        rows.append({"split": sp[str(r["segment_id"])], "label": r["label"], "subject_id": r["subject_id"], "windows": n_win})
    audit = pd.DataFrame(rows).groupby(["split", "label"]).agg(
        segments=("windows", "size"), people=("subject_id", "nunique"), windows=("windows", "sum"))
    print(f"\n=== AUDIT 3 LỚP: {len(meta)} segments, {meta['subject_id'].nunique()} người ===")
    print(audit.to_string())
    for sp_name in ("train", "val", "test"):
        for c in CLASSES:
            assert (sp_name, c) in audit.index and audit.loc[(sp_name, c), "windows"] > 0, f"Thiếu window cho {sp_name}/{c}"
    return meta, splits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--target-fps", type=float, default=15.0)
    ap.add_argument("--save-dir", type=Path, default=None, help="Copy outputs/<run> và results_summary.json vào đây (vd. Drive)")
    ap.add_argument("--only", nargs="+", default=None, help="Chỉ chạy các run này (debug)")
    a = ap.parse_args()

    from dbm.evaluate import evaluate
    from dbm.logging_utils import setup_logging
    from dbm.paths import DatasetPaths
    from dbm.train import train

    setup_logging()
    check_dataset(a.data_root, a.target_fps)
    cfg_dir = a.data_root / "_cfgs"
    cfg_dir.mkdir(exist_ok=True)
    outputs = DatasetPaths(dataset_root=a.data_root).outputs

    val_by_run, ckpt = {}, {}
    for name, base, edits in RUNS:
        if a.only and name not in a.only:
            continue
        cfg = yaml.safe_load((REPO / f"configs/models/{base}.yaml").read_text(encoding="utf-8"))
        cfg = {**copy.deepcopy(cfg), **edits}
        cfg_path = cfg_dir / f"{name}.yaml"
        cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        print(f"\n================ TRAIN {name} ================", flush=True)
        out = train(cfg_path, [], root=a.data_root, run_name=name)
        ckpt[name] = out / "best.pt"
        val_by_run[name] = evaluate(ckpt[name], root=a.data_root, split_name="val")
        v = val_by_run[name]
        print(f"[{name}] VAL window-F1={v['window']['macro_f1']:.4f} segment-F1={v['segment']['macro_f1']:.4f}")

    best, best_f1 = select_best_by_val(val_by_run, "segment.macro_f1")
    print(f"\n>>> Chọn theo VAL segment macro-F1={best_f1:.4f}: {best}")
    test = SingleTestEvalGuard().run_once(best, lambda: evaluate(ckpt[best], root=a.data_root, split_name="test"))
    pc = test["segment"]["per_class"]
    summary = {
        "selected_run": best,
        "val": {k: {"window_f1": v["window"]["macro_f1"], "segment_f1": v["segment"]["macro_f1"]} for k, v in val_by_run.items()},
        "test": {"window_f1": test["window"]["macro_f1"], "segment_f1": test["segment"]["macro_f1"],
                 "segment_acc": test["segment"]["accuracy"], "per_class_f1": {c: pc[i]["f1"] for i, c in enumerate(CLASSES)}},
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    (a.data_root / "results_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if a.save_dir:
        a.save_dir.mkdir(parents=True, exist_ok=True)
        for name in ckpt:
            shutil.copytree(outputs / name, a.save_dir / name, dirs_exist_ok=True)
        shutil.copy2(a.data_root / "results_summary.json", a.save_dir / "results_summary.json")


if __name__ == "__main__":
    main()
