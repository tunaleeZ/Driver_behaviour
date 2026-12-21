"""Measure source-shortcut predictability and 3MDAD <-> DriverMVT cross-source transfer.

1. Trains a lightweight linear classifier (StandardScaler + LogisticRegression)
   on pooled window features (mean + std) to predict dataset *source*. High
   accuracy relative to chance indicates strong source shortcut signal.
2. Runs bidirectional cross-source behavior evaluation:
   - Train on 3MDAD -> Test on DriverMVT
   - Train on DriverMVT -> Test on 3MDAD
   and optionally writes split CSVs for running full dbm.train / dbm.evaluate.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable


def build_cross_source_splits(
    rows: Iterable[dict],
    train_source: str,
    test_source: str,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> list[dict]:
    """Create subject-independent train/val split from train_source and test from test_source."""
    import random

    assert train_source != test_source, "train_source and test_source must differ"
    assert 0.0 < val_ratio < 0.5, f"Invalid val_ratio: {val_ratio}"
    records = list(rows)
    train_subjs = sorted({str(r["subject_id"]) for r in records if str(r.get("source")) == train_source})
    test_subjs = sorted({str(r["subject_id"]) for r in records if str(r.get("source")) == test_source})
    assert set(train_subjs).isdisjoint(set(test_subjs)), "Subject overlap between train_source and test_source"

    rng = random.Random(seed)
    shuffled = list(train_subjs)
    rng.shuffle(shuffled)
    n_val = max(1, round(len(shuffled) * val_ratio)) if len(shuffled) >= 2 else 0
    val_set = set(shuffled[:n_val])

    out: list[dict] = []
    for r in records:
        src = str(r.get("source", ""))
        subj = str(r["subject_id"])
        if src == train_source:
            sp = "val" if subj in val_set else "train"
        elif src == test_source:
            sp = "test"
        else:
            continue
        out.append({**r, "split": sp})
    return out


def pool_window_features(window_values: "np.ndarray") -> "np.ndarray":
    """Pool a (T, D) window into a 2D-feature summary [mean(D), std(D)]."""
    import numpy as np

    arr = np.asarray(window_values, dtype=np.float32)
    assert arr.ndim == 2, f"Expected (T, D) window, got {arr.shape}"
    return np.concatenate([arr.mean(axis=0), arr.std(axis=0)], axis=0)


def train_source_classifier(
    x_train: "np.ndarray",
    y_src_train: list[str],
    x_test: "np.ndarray",
    y_src_test: list[str],
    seed: int = 42,
) -> dict:
    """Train a lightweight linear classifier to predict dataset source from features."""
    from collections import Counter
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    assert len(x_train) == len(y_src_train) and len(x_train) > 0
    assert len(x_test) == len(y_src_test) and len(x_test) > 0
    assert len(set(y_src_train)) >= 2, "Need at least 2 distinct sources in train to measure shortcut"

    clf = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=seed),
    )
    clf.fit(np.asarray(x_train, dtype=np.float32), y_src_train)
    preds = clf.predict(np.asarray(x_test, dtype=np.float32))
    acc = float(accuracy_score(y_src_test, preds))
    macro_f1 = float(f1_score(y_src_test, preds, average="macro", zero_division=0))
    majority_cnt = Counter(y_src_test).most_common(1)[0][1]
    chance_acc = float(majority_cnt / len(y_src_test))
    assert 0.0 <= acc <= 1.0
    return {
        "source_classifier_accuracy": round(acc, 4),
        "source_classifier_macro_f1": round(macro_f1, 4),
        "chance_accuracy": round(chance_acc, 4),
        "shortcut_gap": round(acc - chance_acc, 4),
        "n_train": len(x_train),
        "n_test": len(x_test),
        "sources_test": sorted(set(y_src_test)),
    }


def run_cross_source_transfer(
    x_a: "np.ndarray",
    y_a: list[int],
    x_b: "np.ndarray",
    y_b: list[int],
    name_a: str = "3MDAD",
    name_b: str = "DriverMVT",
    seed: int = 42,
) -> dict:
    """Evaluate bidirectional cross-source transfer: A -> B and B -> A."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def _one_way(x_tr, y_tr, x_te, y_te):
        assert len(x_tr) == len(y_tr) and len(x_tr) > 0
        assert len(x_te) == len(y_te) and len(x_te) > 0
        if len(set(y_tr)) < 2:
            return {"skipped": "train source has a single class", "n_train": len(x_tr), "n_test": len(x_te)}
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
        )
        clf.fit(np.asarray(x_tr, dtype=np.float32), y_tr)
        preds = clf.predict(np.asarray(x_te, dtype=np.float32))
        return {
            "accuracy": round(float(accuracy_score(y_te, preds)), 4),
            "macro_f1": round(float(f1_score(y_te, preds, average="macro", zero_division=0)), 4),
            "n_train": len(x_tr),
            "n_test": len(x_te),
        }

    return {
        f"{name_a}->{name_b}": _one_way(x_a, y_a, x_b, y_b),
        f"{name_b}->{name_a}": _one_way(x_b, y_b, x_a, y_a),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure source shortcut & 3MDAD <-> DriverMVT transfer.")
    parser.add_argument("--metadata", type=Path, required=True, help="Path to metadata.csv")
    parser.add_argument("--splits", type=Path, required=True, help="Path to splits.csv")
    parser.add_argument("--feature-root", type=Path, required=True, help="Directory of .npz feature files")
    parser.add_argument("--features-yaml", type=Path, default=Path("configs/features.yaml"))
    parser.add_argument("--feature-config", type=str, default="landmark_lstm")
    parser.add_argument("--output-json", type=Path, default=Path("outputs/source_shortcut_report.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    import numpy as np
    import pandas as pd
    import yaml
    from dbm.data.datasets import compose_features, infer_source_name
    from dbm.data.windows import make_windows

    meta = pd.read_csv(args.metadata)
    splits = pd.read_csv(args.splits)
    feat_yaml = yaml.safe_load(args.features_yaml.read_text(encoding="utf-8"))
    fcfg = {
        **feat_yaml["feature_configs"][args.feature_config],
        "selected_landmarks": feat_yaml.get("selected_landmarks", []),
        "normalization_origin": feat_yaml.get("normalization_origin", "nose"),
        "normalization_scale": feat_yaml.get("normalization_scale", "inter_ocular"),
        "normalize_roll": bool(feat_yaml.get("normalize_roll", False)),
    }
    label_map = {"normal": 0, "sleepy": 1, "phone": 2}
    subj_split = dict(zip(splits["subject_id"].astype(str), splits["split"].astype(str)))

    x_tr, s_tr, x_te, s_te = [], [], [], []
    by_source: dict[str, tuple[list, list]] = {}

    for row in meta.to_dict("records"):
        sp = subj_split.get(str(row["subject_id"]))
        if sp not in {"train", "test"}:
            continue
        p = args.feature_root / f"{row['segment_id']}.npz"
        if not p.is_file():
            continue
        with np.load(p) as arc:
            data = {k: arc[k] for k in arc.files}
        vals = compose_features(data, fcfg)
        wins = make_windows(vals, str(row["segment_id"]), label_map[str(row["label"]).lower()], 30, 15, "drop")
        src = infer_source_name(row)
        for w in wins:
            pooled = pool_window_features(w.values)
            if sp == "train":
                x_tr.append(pooled)
                s_tr.append(src)
            else:
                x_te.append(pooled)
                s_te.append(src)
            xs, ys = by_source.setdefault(src, ([], []))
            xs.append(pooled)
            ys.append(w.label)

    report: dict = {
        "feature_config": args.feature_config,
        "source_shortcut": train_source_classifier(np.stack(x_tr), s_tr, np.stack(x_te), s_te, seed=args.seed),
    }
    if "3MDAD" in by_source and "DriverMVT" in by_source:
        report["cross_source_3MDAD_DriverMVT"] = run_cross_source_transfer(
            np.stack(by_source["3MDAD"][0]),
            by_source["3MDAD"][1],
            np.stack(by_source["DriverMVT"][0]),
            by_source["DriverMVT"][1],
            name_a="3MDAD",
            name_b="DriverMVT",
            seed=args.seed,
        )
    else:
        report["cross_source_3MDAD_DriverMVT"] = {
            "skipped": True,
            "available_sources": sorted(by_source.keys()),
        }

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
