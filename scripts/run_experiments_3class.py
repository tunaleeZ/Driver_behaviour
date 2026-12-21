"""Thí nghiệm nhiều lần chạy cho landmark_3lop_v1_bigdata (dùng lại dbm.train / dbm.evaluate).

  seeds : train lại với nhiều seed trên split chuẩn, báo mean±std val/test.
  cv    : 5-fold theo subject (stratified theo lớp, DSM_S94 ở ngoài), báo mean±std trên phần giữ lại.
          Chỉ để báo cáo, KHÔNG dùng để chọn cấu hình: các fold có chứa cả người của tập test chuẩn.

Điều kiện: đã chạy prepare_7sources.py và make_npz_v2.py. Báo cáo JSON nằm ở <data-root>/experiments (hoặc --out-dir).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO)]

from scripts.run_ablation_multiseed import aggregate_multiseed_metrics  # noqa: E402

RUN = "landmark_3lop_v1_bigdata"
CLASSES = ("normal", "sleepy", "phone")


def summarize_segment_results(results: list[dict]) -> dict:
    """mean±std (std mẫu, n-1) của segment macro-F1 và F1 từng lớp trên các kết quả dbm.evaluate."""
    seg = [r["segment"] for r in results]
    return {
        "macro_f1": aggregate_multiseed_metrics([s["macro_f1"] for s in seg]),
        "per_class_f1": {c: aggregate_multiseed_metrics([s["per_class"][i]["f1"] for s in seg])
                         for i, c in enumerate(CLASSES)},
        "macro_f1_per_run": [round(s["macro_f1"], 4) for s in seg],
        "segments_without_window": results[0]["segments_without_window"],
    }


def train_run(name: str, overrides: dict, seed: int, data_root: Path, out_dir: Path,
              annotation_root: Path | None = None) -> Path:
    """Train một run của RUN + overrides (không đụng tới test) và trả về best.pt.

    annotation_root: nơi chứa annotations/ nếu khác data_root (split riêng của từng fold).
    """
    from dbm.train import train
    from scripts.train_3class_7sources import RUNS

    base, edits = next((b, e) for n, b, e in RUNS if n == RUN)
    cfg = yaml.safe_load((REPO / f"configs/models/{base}.yaml").read_text(encoding="utf-8"))
    cfg = {**cfg, **edits, **overrides, "seed": seed, "eval_test": False}
    cfg_path = out_dir / "_cfgs" / f"{name}.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    print(f"\n================ TRAIN {name} ================", flush=True)
    return train(cfg_path, [], root=annotation_root or data_root, work_root=data_root, run_name=name) / "best.pt"


def run_seeds(a: argparse.Namespace) -> dict:
    from dbm.evaluate import evaluate

    results = {"val": [], "test": []}
    for seed in a.seeds:
        ckpt = train_run(f"{RUN}_s{seed}", {}, seed, a.data_root, a.out_dir)
        for split, res in results.items():
            res.append(evaluate(ckpt, root=a.data_root, split_name=split))
    return {"run": RUN, "seeds": a.seeds, **{split: summarize_segment_results(r) for split, r in results.items()}}


def run_cv(a: argparse.Namespace) -> dict:
    from dbm.data.split_guard import exclude_videos_from_train, load_excluded_demo_config
    from dbm.data.splits import make_subject_folds
    from dbm.evaluate import evaluate

    rows = pd.read_csv(a.data_root / "annotations/metadata.csv")
    kept, _ = exclude_videos_from_train(rows, *load_excluded_demo_config(REPO / "configs/excluded_demo_videos.yaml"))
    meta = pd.DataFrame(kept)
    results, folds = [], []
    for k, splits in enumerate(make_subject_folds(meta, a.folds, a.seeds[0])):
        ann = a.out_dir / f"cv_fold{k}/annotations"
        ann.mkdir(parents=True, exist_ok=True)
        meta.to_csv(ann / "metadata.csv", index=False)
        splits.to_csv(ann / "splits.csv", index=False)
        ckpt = train_run(f"{RUN}_cv{k}", {}, a.seeds[0], a.data_root, a.out_dir, ann.parent)
        results.append(evaluate(ckpt, root=ann.parent, work_root=a.data_root, split_name="test"))
        folds.append({"subjects": splits.groupby("split")["subject_id"].nunique().to_dict(),
                      "segments_without_window": results[-1]["segments_without_window"]})
    summary = summarize_segment_results(results)
    del summary["segments_without_window"]  # khác nhau theo fold, đã ghi trong "folds"
    return {"run": RUN, "seed": a.seeds[0], "n_folds": a.folds, "held_out": summary, "folds": folds}


MODES = {"seeds": run_seeds, "cv": run_cv}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=MODES)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None, help="Nơi ghi báo cáo (mặc định <data-root>/experiments)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4], help="cv chỉ dùng seed đầu tiên")
    ap.add_argument("--folds", type=int, default=5)
    a = ap.parse_args()
    a.out_dir = a.out_dir or a.data_root / "experiments"

    from scripts.train_3class_7sources import check_dataset  # đặt DBM_LABELS_YAML = 3 lớp

    check_dataset(a.data_root, 15.0)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    report = MODES[a.mode](a)
    out = a.out_dir / f"{a.mode}.json"
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Đã ghi {out}")


if __name__ == "__main__":
    main()
