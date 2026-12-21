"""Evaluate Hybrid timeline predictions against Ground Truth CSV (start,end,label).

Computes per-second Accuracy, per-class Precision/Recall/F1, event Recall, and
False Alarms per minute, while enforcing separation between threshold-tuning
videos and final evaluation videos.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import yaml

CLASSES = ("normal", "sleepy", "phone")


def assert_disjoint_tuning_and_eval(
    tuning_videos: Iterable[str],
    eval_videos: Iterable[str],
) -> None:
    """Assert that no video used for threshold tuning appears in the evaluation set."""
    t_set = {Path(str(v).strip()).name.lower() for v in tuning_videos if str(v).strip()}
    e_set = {Path(str(v).strip()).name.lower() for v in eval_videos if str(v).strip()}
    overlap = t_set & e_set
    assert not overlap, f"Threshold-tuning video(s) overlap with eval video(s): {sorted(overlap)}"


def load_gt_intervals(csv_path: Path | str) -> list[dict]:
    """Load ground-truth CSV with columns: start, end, label."""
    path = Path(csv_path)
    assert path.is_file(), f"GT CSV not found: {path}"
    intervals = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames is not None
        assert {"start", "end", "label"}.issubset(set(reader.fieldnames)), (
            f"GT CSV must contain start,end,label; got {reader.fieldnames}"
        )
        for row in reader:
            st, en = float(row["start"]), float(row["end"])
            lbl = str(row["label"]).strip().lower()
            assert en >= st, f"Invalid interval: start={st} > end={en}"
            intervals.append({"start": st, "end": en, "label": lbl})
    return intervals


def evaluate_timeline_against_gt(
    gt_intervals: Sequence[dict],
    pred_frames: Sequence[dict],
    duration_sec: float | None = None,
    step_sec: float = 1.0,
) -> dict:
    """Evaluate per-second accuracy, precision/recall, event recall, and false alarms per minute."""
    assert step_sec > 0.0, "step_sec must be positive"
    assert len(pred_frames) > 0, "pred_frames must not be empty"

    max_pred_t = max(float(r["t"]) for r in pred_frames)
    max_gt_t = max((float(g["end"]) for g in gt_intervals), default=0.0)
    total_sec = float(duration_sec) if duration_sec is not None else max(max_pred_t, max_gt_t)
    n_bins = max(1, int(math.ceil(total_sec / step_sec)))

    def gt_at(t: float) -> str:
        for g in gt_intervals:
            if float(g["start"]) <= t < float(g["end"]):
                return str(g["label"]).lower()
        return "normal"

    # Majority predicted class per time bin
    bins: list[list[str]] = [[] for _ in range(n_bins)]
    for row in pred_frames:
        b = min(n_bins - 1, max(0, int(float(row["t"]) // step_sec)))
        bins[b].append(str(row["pred_cls"]).strip().lower())

    y_true: list[str] = []
    y_pred: list[str] = []
    for b in range(n_bins):
        t_mid = (b + 0.5) * step_sec
        y_true.append(gt_at(t_mid))
        if bins[b]:
            y_pred.append(Counter(bins[b]).most_common(1)[0][0])
        else:
            y_pred.append("normal")

    acc = sum(1 for yt, yp in zip(y_true, y_pred) if yt == yp) / len(y_true)
    per_class = {}
    for cls in CLASSES:
        tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp == cls)
        fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls and yp == cls)
        fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls and yp != cls)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cls] = {
            "support_bins": tp + fn,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    # False alarm episodes (contiguous alert bins where GT is normal) per minute
    fa_episodes = 0
    in_fa = False
    fa_bins = 0
    for yt, yp in zip(y_true, y_pred):
        is_fa = (yt == "normal") and (yp in {"sleepy", "phone"})
        if is_fa:
            fa_bins += 1
            if not in_fa:
                fa_episodes += 1
                in_fa = True
        else:
            in_fa = False

    total_minutes = max(total_sec / 60.0, 1e-6)
    fa_per_min = fa_episodes / total_minutes

    # Event-level recall over GT non-normal intervals
    gt_alerts = [g for g in gt_intervals if str(g["label"]).lower() in {"sleepy", "phone"}]
    hit_events = 0
    for g in gt_alerts:
        st, en, lbl = float(g["start"]), float(g["end"]), str(g["label"]).lower()
        if any(
            st <= (b + 0.5) * step_sec <= en and y_pred[b] == lbl
            for b in range(n_bins)
        ):
            hit_events += 1
    event_recall = (hit_events / len(gt_alerts)) if gt_alerts else 1.0

    return {
        "duration_sec": round(total_sec, 2),
        "step_sec": step_sec,
        "accuracy": round(acc, 4),
        "per_class": per_class,
        "event_recall": round(event_recall, 4),
        "events_detected": hit_events,
        "events_total": len(gt_alerts),
        "false_alarm_episodes": fa_episodes,
        "false_alarm_bins": fa_bins,
        "false_alarms_per_minute": round(fa_per_min, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Hybrid timeline against GT CSV (start,end,label).")
    parser.add_argument("--gt-csv", type=Path, required=True)
    parser.add_argument("--pred-csv", type=Path, required=True)
    parser.add_argument("--video-name", type=str, required=True)
    parser.add_argument("--thresholds-config", type=Path, default=Path("configs/hybrid_thresholds.yaml"))
    parser.add_argument("--step-sec", type=float, default=1.0)
    parser.add_argument("--output-json", type=Path)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.thresholds_config.read_text(encoding="utf-8")) or {}
    vp = cfg.get("video_protocol", {})
    tuning_vids = vp.get("tuning_videos", [])
    eval_vids = vp.get("eval_videos", [])
    assert_disjoint_tuning_and_eval(tuning_vids, eval_vids)
    assert Path(args.video_name).name.lower() not in {Path(v).name.lower() for v in tuning_vids}, (
        f"Refusing to report final eval on threshold-tuning video {args.video_name!r}"
    )

    gt = load_gt_intervals(args.gt_csv)
    with args.pred_csv.open("r", encoding="utf-8", newline="") as f:
        preds = list(csv.DictReader(f))
    res = evaluate_timeline_against_gt(gt, preds, step_sec=args.step_sec)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
