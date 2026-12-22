"""Thí nghiệm nhiều lần chạy cho landmark_3lop_v1_bigdata (dùng lại dbm.train / dbm.evaluate).

  seeds : train lại với nhiều seed trên split chuẩn, báo mean±std val/test, kèm F1 theo nguồn.
  cv    : 5-fold theo subject (stratified theo lớp, DSM_S94 ở ngoài), báo mean±std trên phần giữ lại.
          Chỉ để báo cáo, KHÔNG dùng để chọn cấu hình: các fold có chứa cả người của tập test chuẩn.
  reg   : so sánh early stopping theo val loss + dropout/weight decay, chọn theo mean VAL nhiều seed
          (không chấm test), ghi thêm bảng reg.md. Chọn theo macro-F1
          trên MỌI segment val (segment không có window = báo normal) để so được các window khác nhau;
          cấu hình nào cách cái tốt nhất không quá 1 std thì lấy cái đứng trước trong VARIANTS (đơn giản hơn). Đo cấu hình được chọn: seeds|cv --variant <tên>.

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

from scripts.eval_per_source_loso import compute_segment_metrics_by_source  # noqa: E402
from scripts.run_ablation_multiseed import aggregate_multiseed_metrics  # noqa: E402

RUN = "landmark_3lop_v1_bigdata"
CLASSES = ("normal", "sleepy", "phone")
VARIANTS = {  # ghi đè lên cấu hình RUN (dropout 0.3, weight_decay 1e-4, dừng theo val macro-F1)
    "baseline": {},
    "es_loss": {"early_stopping_metric": "val_loss"},
    "es_loss_drop05": {"early_stopping_metric": "val_loss", "dropout": 0.5},
    "es_loss_wd001": {"early_stopping_metric": "val_loss", "weight_decay": 0.01},
    "es_loss_wd01": {"early_stopping_metric": "val_loss", "weight_decay": 0.1},
    "es_loss_drop05_wd01": {"early_stopping_metric": "val_loss", "dropout": 0.5, "weight_decay": 0.1},
    "win15": {"window_size": 15, "stride": 8},  # 1 s ở 15 FPS: clip DSM 1 s mới có window
    # Chống overfit trên window 1 giây (val loss tăng sau epoch ~6-20 trong khi train loss vẫn giảm)
    "win15_es_loss": {"window_size": 15, "stride": 8, "early_stopping_metric": "val_loss"},
    "win15_aug": {"window_size": 15, "stride": 8, "feature_config": "landmark_lstm_aug"},
    "win15_h32": {"window_size": 15, "stride": 8, "hidden_size": 32},
    "win15_drop05_wd001": {"window_size": 15, "stride": 8, "dropout": 0.5, "weight_decay": 0.01},
    "win15_seg": {"window_size": 15, "stride": 8, "val_loss_per_segment": True},  # 3 clip VP dài chiếm ~50% val loss
    "win15_seg_ema": {"window_size": 15, "stride": 8, "val_loss_per_segment": True, "ema_decay": 0.99},
}


def summarize_segment_results(results: list[dict]) -> dict:
    """mean±std (std mẫu, n-1) của segment macro-F1 và F1 từng lớp trên các kết quả dbm.evaluate."""
    def agg(key: str) -> dict:
        seg = [r[key] for r in results]
        return {"macro_f1": aggregate_multiseed_metrics([s["macro_f1"] for s in seg]),
                "per_class_f1": {c: aggregate_multiseed_metrics([s["per_class"][i]["f1"] for s in seg])
                                 for i, c in enumerate(CLASSES)}}

    seg = [r["segment"] for r in results]
    return {
        **agg("segment"),
        "all_segments": agg("segment_all"),
        "macro_f1_per_run": [round(s["macro_f1"], 4) for s in seg],
        "segments_without_window": results[0]["segments_without_window"],
    }


def evaluate_all(ckpt: Path, split: str, root: Path, work_root: Path | None = None) -> dict:
    """dbm.evaluate + "segment_all": chấm MỌI segment của split, segment không có window = báo normal.

    Dùng để so các cấu hình có window khác nhau trên cùng một tập segment.
    """
    from dbm.evaluate import evaluate
    from dbm.metrics import classification_metrics

    result = evaluate(ckpt, root=root, work_root=work_root, split_name=split)
    meta = pd.read_csv(root / "annotations/metadata.csv")
    splits = pd.read_csv(root / "annotations/splits.csv")
    subject_split = dict(zip(splits["subject_id"].astype(str), splits["split"].astype(str)))
    rows = meta[(meta["quality"].astype(str).str.lower() != "bad") & (meta["subject_id"].astype(str).map(subject_split) == split)]
    pred = dict(zip(result["segment_ids"], result["segment_pred"]))
    assert set(pred) <= set(rows["segment_id"].astype(str)), "evaluate scored a segment outside the split"
    y_true = [CLASSES.index(label) for label in rows["label"]]
    y_pred = [pred.get(str(sid), CLASSES.index("normal")) for sid in rows["segment_id"]]
    result["segment_all"] = classification_metrics(y_true, y_pred, len(CLASSES))
    return result


def source_records(result: dict, source_of: dict[str, str]) -> list[dict]:
    """Dự đoán từng segment của một kết quả dbm.evaluate, kèm nguồn dữ liệu."""
    return [{"source": source_of[sid], "y_true": t, "y_pred": p}
            for sid, t, p in zip(result["segment_ids"], result["segment_true"], result["segment_pred"])]


def summarize_by_source(results: list[dict], source_of: dict[str, str]) -> dict:
    """mean±std F1 theo nguồn; chỉ tính lớp có mặt trong nguồn (nguồn 1 lớp: F1 chỉ phản ánh recall)."""
    runs = [compute_segment_metrics_by_source(source_records(r, source_of)) for r in results]
    out = {}
    for src, first in runs[0].items():
        present = [c for c in CLASSES if first["per_class"][c]["n"] > 0]
        out[src] = {
            "segments_per_class": {c: first["per_class"][c]["n"] for c in present},
            "macro_f1_present": aggregate_multiseed_metrics([r[src]["segment_macro_f1_present"] for r in runs]),
            "per_class_f1": {c: aggregate_multiseed_metrics([r[src]["per_class"][c]["f1"] for r in runs]) for c in present},
        }
    return out


def load_source_map(data_root: Path) -> dict[str, str]:
    from dbm.data.datasets import infer_source_name

    rows = pd.read_csv(data_root / "annotations/metadata.csv").to_dict("records")
    return {str(r["segment_id"]): infer_source_name(r) for r in rows}


def run_name(variant: str, suffix: str) -> str:
    return f"{RUN}_{suffix}" if variant == "baseline" else f"{RUN}_{variant}_{suffix}"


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
    from dbm.paths import DatasetPaths

    done = DatasetPaths(dataset_root=data_root).outputs / name
    if (done / "epochs.csv").is_file() and (done / "best.pt").is_file():  # epochs.csv chỉ ghi khi train xong
        saved = yaml.safe_load((done / "config.yaml").read_text(encoding="utf-8"))
        if all(saved.get(k) == v for k, v in cfg.items()):
            print(f"\n======== SKIP {name}: đã train xong với cùng cấu hình ========", flush=True)
            return done / "best.pt"
    print(f"\n================ TRAIN {name} ================", flush=True)
    return train(cfg_path, [], root=annotation_root or data_root, work_root=data_root, run_name=name) / "best.pt"


def run_seeds(a: argparse.Namespace) -> dict:
    from dbm.evaluate import evaluate

    results = {"val": [], "test": []}
    for seed in a.seeds:
        ckpt = train_run(run_name(a.variant, f"s{seed}"), VARIANTS[a.variant], seed, a.data_root, a.out_dir)
        for split, res in results.items():
            res.append(evaluate_all(ckpt, split, a.data_root))
    source_of = load_source_map(a.data_root)
    return {"run": RUN, "variant": a.variant, "seeds": a.seeds,
            **{split: {**summarize_segment_results(r), "per_source": summarize_by_source(r, source_of)}
               for split, r in results.items()}}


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
        ckpt = train_run(run_name(a.variant, f"cv{k}"), VARIANTS[a.variant], a.seeds[0], a.data_root, a.out_dir, ann.parent)
        results.append(evaluate_all(ckpt, "test", ann.parent, a.data_root))
        folds.append({"subjects": splits.groupby("split")["subject_id"].nunique().to_dict(),
                      "segments_without_window": results[-1]["segments_without_window"]})
    summary = summarize_segment_results(results)
    del summary["segments_without_window"]  # khác nhau theo fold, đã ghi trong "folds"
    source_of = load_source_map(a.data_root)
    pooled = compute_segment_metrics_by_source(rec for r in results for rec in source_records(r, source_of))
    return {"run": RUN, "variant": a.variant, "seed": a.seeds[0], "n_folds": a.folds, "held_out": summary,
            "per_source_pooled": pooled, "folds": folds}


def regularization_table(variants: dict[str, dict], selected: str) -> str:
    """Bảng Markdown so sánh các biến thể (chỉ số liệu val)."""
    lines = ["| variant | val macro-F1 (mọi segment) | " + " | ".join(f"F1 {c} (mọi segment)" for c in CLASSES)
             + " | val macro-F1 (segment có window) | val loss | best epoch |",
             "|" + "---|" * (5 + len(CLASSES))]
    for name, v in variants.items():
        alls = v["segment"]["all_segments"]
        cells = [alls["macro_f1"], *alls["per_class_f1"].values(), v["segment"]["macro_f1"], v["val_loss"], v["best_epoch"]]
        label = f"**{name}** (chọn)" if name == selected else name
        lines.append(f"| {label} | " + " | ".join(c["formatted"] for c in cells) + " |")
    return "\n".join(lines) + "\n"


def pick_within_one_std(variants: dict[str, dict], best: str) -> str:
    """Biến thể đầu tiên (theo thứ tự VARIANTS, đơn giản trước) có mean >= mean(best) - std(best).

    Hơn nhau ít hơn độ dao động giữa các seed thì coi như bằng nhau: tránh chọn trúng cấu hình may mắn trên val nhỏ.
    """
    score = lambda v: variants[v]["segment"]["all_segments"]["macro_f1"]
    floor = score(best)["mean"] - score(best)["std"]
    return next(v for v in variants if score(v)["mean"] >= floor)


def run_reg(a: argparse.Namespace) -> dict:
    import torch

    from dbm.eval_protocol import select_best_by_val
    from dbm.evaluate import evaluate

    variants = {}
    for name, overrides in VARIANTS.items():
        val, best_epochs, val_losses = [], [], []
        for seed in a.seeds:
            ckpt = train_run(run_name(name, f"reg_s{seed}"), overrides, seed, a.data_root, a.out_dir)
            val.append(evaluate_all(ckpt, "val", a.data_root))
            epoch = torch.load(ckpt, map_location="cpu", weights_only=False)["epoch"]
            best_epochs.append(epoch)
            val_losses.append(pd.read_csv(ckpt.parent / "epochs.csv").set_index("epoch").loc[epoch, "val_loss"])
        variants[name] = {"overrides": overrides, "segment": summarize_segment_results(val),
                          "val_loss": aggregate_multiseed_metrics(val_losses),
                          "best_epoch": aggregate_multiseed_metrics(best_epochs)}
    best, _ = select_best_by_val(variants, "segment.all_segments.macro_f1.mean")
    selected = pick_within_one_std(variants, best)
    table = regularization_table(variants, selected)
    (a.out_dir / "reg.md").write_text(table, encoding="utf-8")
    print("\n" + table)
    return {"run": RUN, "seeds": a.seeds, "best_val_mean": best, "selected_by_val_mean": selected, "variants": variants}


def awake_false_alarm(ckpt: Path, split: str, data_root: Path) -> float | None:
    """Tỉ lệ đoạn tỉnh táo của người DSM (DATA/awake_check, từ add_nitymed_segments.py) bị báo sleepy."""
    check = data_root / "awake_check"
    if not check.is_dir():
        return None
    from dbm.evaluate import evaluate

    pred = evaluate(ckpt, root=check, work_root=data_root, split_name=split)["segment_pred"]
    return sum(p == CLASSES.index("sleepy") for p in pred) / len(pred)


def run_eval(a: argparse.Namespace) -> dict:
    """Chấm test 1 checkpoint (mọi segment) + 3MDAD; vẽ ma trận nhầm lẫn cạnh checkpoint."""
    from dbm.train import _save_confusion

    if a.ckpt is None:
        raise SystemExit("eval cần --ckpt <thư mục run>/best.pt")
    r = evaluate_all(a.ckpt, "test", a.data_root)
    by_src = compute_segment_metrics_by_source(source_records(r, load_source_map(a.data_root)))
    seg = r["segment_all"]
    report = {"ckpt": str(a.ckpt), "classes": list(CLASSES), "macro_f1": seg["macro_f1"],
              "per_class_f1": {c: row["f1"] for c, row in zip(CLASSES, seg["per_class"])},
              "confusion_matrix": seg["confusion_matrix"], "segments_without_window": r["segments_without_window"],
              "per_source_macro_f1_present": {s: m["segment_macro_f1_present"] for s, m in by_src.items()},
              "awake_false_alarm": awake_false_alarm(a.ckpt, "test", a.data_root)}
    out = a.ckpt.parent / "test_all_segments"
    out.mkdir(exist_ok=True)
    _save_confusion(out, {"window": seg}, list(CLASSES))
    (out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


MODES = {"seeds": run_seeds, "cv": run_cv, "reg": run_reg, "eval": run_eval}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=MODES)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=None, help="Nơi ghi báo cáo (mặc định <data-root>/experiments)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 1, 2, 3, 4], help="cv chỉ dùng seed đầu tiên")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--variant", choices=VARIANTS, default="baseline", help="Cấu hình cho seeds/cv (reg chạy tất cả)")
    ap.add_argument("--ckpt", type=Path, default=None, help="eval: best.pt cần chấm (ghi ảnh vào <run>/test_all_segments/)")
    a = ap.parse_args()
    a.out_dir = a.out_dir or a.data_root / "experiments"

    from scripts.train_3class_7sources import check_dataset  # đặt DBM_LABELS_YAML = 3 lớp

    check_dataset(a.data_root, 15.0)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    report = MODES[a.mode](a)
    out = a.out_dir / (f"{a.mode}.json" if a.variant == "baseline" else f"{a.mode}_{a.variant}.json")
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Đã ghi {out}")


if __name__ == "__main__":
    main()
