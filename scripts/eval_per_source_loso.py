"""Per-source segment F1 + per-class support evaluation and Leave-One-Source-Out (LOSO) splits."""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import random
import subprocess
import sys
from typing import Iterable, Sequence

CLASS_NAMES = ("normal", "sleepy", "phone")


def _f1_for_class(y_true: Sequence[int], y_pred: Sequence[int], cls_idx: int) -> dict[str, float | int]:
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls_idx and yp == cls_idx)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt != cls_idx and yp == cls_idx)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == cls_idx and yp != cls_idx)
    support = tp + fn
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / support if support > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "n": support,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def compute_segment_metrics_by_source(
    records: Iterable[dict],
    class_names: Sequence[str] = CLASS_NAMES,
) -> dict[str, dict]:
    """Compute segment-level accuracy, macro-F1, and per-class n/F1 for each source."""
    grouped: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for r in records:
        src = str(r["source"]).strip()
        yt = int(r["y_true"])
        yp = int(r["y_pred"])
        assert 0 <= yt < len(class_names) and 0 <= yp < len(class_names)
        grouped[src].append((yt, yp))

    out: dict[str, dict] = {}
    for src, pairs in sorted(grouped.items()):
        ys = [p[0] for p in pairs]
        ps = [p[1] for p in pairs]
        acc = sum(1 for yt, yp in pairs if yt == yp) / len(pairs)
        per_class = {
            name: _f1_for_class(ys, ps, idx)
            for idx, name in enumerate(class_names)
        }
        present_f1s = [m["f1"] for m in per_class.values() if int(m["n"]) > 0]
        macro_f1_present = sum(present_f1s) / len(present_f1s) if present_f1s else 0.0
        assert sum(int(m["n"]) for m in per_class.values()) == len(pairs)
        out[src] = {
            "n_segments": len(pairs),
            "accuracy": round(acc, 4),
            "segment_macro_f1_present": round(macro_f1_present, 4),
            "per_class": per_class,
        }
    return out


def build_loso_splits(
    rows: Iterable[dict],
    holdout_source: str,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> list[dict]:
    """Generate subject-independent LOSO split: holdout_source -> test, others -> train/val."""
    records = list(rows)
    assert records, "rows must not be empty"
    assert 0.0 < val_ratio < 0.5, f"Invalid val_ratio: {val_ratio}"

    test_rows = [r for r in records if str(r["source"]).strip() == holdout_source]
    rem_rows = [r for r in records if str(r["source"]).strip() != holdout_source]
    assert test_rows, f"No rows found for holdout_source={holdout_source!r}"
    assert rem_rows, f"No remaining rows outside holdout_source={holdout_source!r}"

    test_subjs = {str(r["subject_id"]).strip() for r in test_rows}
    rem_subjs = sorted({str(r["subject_id"]).strip() for r in rem_rows})
    assert test_subjs.isdisjoint(rem_subjs), (
        f"Subject overlap between holdout {holdout_source!r} and remaining sources: {test_subjs & set(rem_subjs)}"
    )

    rng = random.Random(seed)
    shuffled = list(rem_subjs)
    rng.shuffle(shuffled)
    n_val = max(1, round(len(shuffled) * val_ratio)) if len(shuffled) >= 2 else 0
    val_subjs = set(shuffled[:n_val])

    out: list[dict] = []
    for r in records:
        src = str(r["source"]).strip()
        subj = str(r["subject_id"]).strip()
        if src == holdout_source:
            sp = "test"
        elif subj in val_subjs:
            sp = "val"
        else:
            sp = "train"
        out.append({**r, "split": sp})

    assert all(r["split"] == "test" for r in out if str(r["source"]).strip() == holdout_source)
    assert all(r["split"] in {"train", "val"} for r in out if str(r["source"]).strip() != holdout_source)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Per-source segment F1 and LOSO split/evaluation runner.")
    parser.add_argument("--mode", choices=("per-source", "loso"), required=True)
    parser.add_argument("--predictions-csv", type=Path, help="CSV with columns: segment_id,source,y_true,y_pred")
    parser.add_argument("--metadata-csv", type=Path, help="Metadata CSV with segment_id,subject_id,source,label")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/loso"))
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--execute", action="store_true", help="Run dbm.train & dbm.evaluate for each LOSO fold")
    parser.add_argument("--data-root", type=Path, help="Dataset root when --execute is set")
    parser.add_argument("--config", type=Path, default=Path("configs/models/landmark_lstm.yaml"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "per-source":
        if args.predictions_csv is None:
            parser.error("--predictions-csv is required for --mode per-source")
        with args.predictions_csv.open("r", encoding="utf-8", newline="") as f:
            recs = list(csv.DictReader(f))
        report = compute_segment_metrics_by_source(recs)
        out_path = args.output_dir / "per_source_metrics.json"
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        return

    if args.metadata_csv is None:
        parser.error("--metadata-csv is required for --mode loso")
    with args.metadata_csv.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    sources = sorted({str(r["source"]).strip() for r in rows})
    summary = {}
    for src in sources:
        fold_rows = build_loso_splits(rows, holdout_source=src, val_ratio=args.val_ratio, seed=args.seed)
        fold_csv = args.output_dir / f"splits_loso_{src}.csv"
        with fold_csv.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["segment_id", "subject_id", "source", "split"])
            writer.writeheader()
            for r in fold_rows:
                writer.writerow({k: r[k] for k in ("segment_id", "subject_id", "source", "split")})
        summary[src] = {
            "splits_csv": str(fold_csv),
            "n_test": sum(1 for r in fold_rows if r["split"] == "test"),
            "n_val": sum(1 for r in fold_rows if r["split"] == "val"),
            "n_train": sum(1 for r in fold_rows if r["split"] == "train"),
        }
        if args.execute:
            assert args.data_root is not None, "--data-root required with --execute"
            run_name = f"loso_holdout_{src}"
            subprocess.run(
                [sys.executable, "-m", "dbm.train", "--root", str(args.data_root), "--config", str(args.config), "--run-name", run_name],
                check=True,
            )
    (args.output_dir / "loso_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
