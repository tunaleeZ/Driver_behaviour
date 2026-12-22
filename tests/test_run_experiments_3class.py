"""run_experiments_3class.py: tổng hợp mean±std và chạy thật từng chế độ trên dữ liệu giả (CPU)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from dbm.data.splits import make_subject_folds
from scripts.run_experiments_3class import VARIANTS, pick_within_one_std, summarize_by_source, summarize_segment_results

REPO = Path(__file__).resolve().parents[1]
CLASSES = ("normal", "sleepy", "phone")


def _result(f1s: tuple[float, float, float]) -> dict:
    seg = {"macro_f1": sum(f1s) / 3, "per_class": [{"f1": f} for f in f1s]}
    return {"segment": seg, "segment_all": seg, "segments_without_window": {}}


def test_summarize_reports_mean_and_sample_std_per_class() -> None:
    s = summarize_segment_results([_result((0.8, 0.6, 0.4)), _result((0.9, 0.6, 0.6))])
    assert s["macro_f1"]["mean"] == 0.65 and s["macro_f1"]["std"] == pytest.approx(0.0707, abs=1e-4)
    assert s["per_class_f1"]["sleepy"] == {"n": 2, "mean": 0.6, "std": 0.0, "formatted": "0.6000 ± 0.0000"}
    assert s["per_class_f1"]["phone"]["mean"] == 0.5


def test_summarize_by_source_only_scores_classes_present_in_source() -> None:
    ids, source_of = ["A", "B", "C", "D"], {"A": "3MDAD", "B": "3MDAD", "C": "3MDAD", "D": "YawDD"}
    runs = [{"segment_ids": ids, "segment_true": [0, 1, 2, 1], "segment_pred": pred}
            for pred in ([0, 1, 2, 1], [0, 1, 0, 1])]
    rep = summarize_by_source(runs, source_of)
    assert rep["3MDAD"]["segments_per_class"] == {"normal": 1, "sleepy": 1, "phone": 1}
    assert rep["3MDAD"]["per_class_f1"]["phone"]["mean"] == 0.5
    assert set(rep["YawDD"]["per_class_f1"]) == {"sleepy"} and rep["YawDD"]["macro_f1_present"]["mean"] == 1.0


@pytest.fixture(scope="module")
def data_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Hai nguồn, 20 người, mỗi người đủ 3 lớp; npz đã ở định dạng v2 (15 FPS)."""
    root, rng, rows = tmp_path_factory.mktemp("exp"), np.random.default_rng(0), []
    (root / "annotations").mkdir()
    (root / "features/landmarks").mkdir(parents=True)
    for i in range(20):
        split = "train" if i < 12 else "val" if i < 16 else "test"
        for k, label in enumerate(CLASSES):
            sid = f"SEG{i:03d}{k}"
            geo = rng.normal(0, 1, (45, 7)).astype(np.float32)
            geo[:, 2] += (0.0, -2.0, 2.0)[k]
            np.savez(root / f"features/landmarks/{sid}.npz", geo=geo, fps=np.float32(15), valid=np.ones(45, bool),
                     lm_sel=rng.uniform(0.3, 0.7, (45, 35, 2)).astype(np.float32))
            rows.append({"segment_id": sid, "subject_id": f"P{i:02d}", "label": label, "quality": "good",
                         "source": ("3MDAD", "VP")[i % 2], "source_video": f"p{i:02d}_{k}.mp4", "split": split})
    demo = {**rows[0], "segment_id": "SEGDEMO", "subject_id": "DSM_S94", "split": "demo"}
    shutil.copy(root / "features/landmarks/SEG0000.npz", root / "features/landmarks/SEGDEMO.npz")
    df = pd.DataFrame([*rows, demo])
    df.drop(columns="split").to_csv(root / "annotations/metadata.csv", index=False)
    df[["segment_id", "subject_id", "source_video", "split"]].to_csv(root / "annotations/splits.csv", index=False)
    return root


def _run(mode: str, data_root: Path, *args: str) -> dict:
    env = {**os.environ, "DBM_OUTPUTS_DIR": str(data_root / "outputs"), "PYTHONUTF8": "1", "PYTHONPATH": "src"}
    r = subprocess.run([sys.executable, "scripts/run_experiments_3class.py", mode, "--data-root", str(data_root), *args],
                       cwd=REPO, env=env, capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    return json.loads((data_root / f"experiments/{mode}.json").read_text(encoding="utf-8"))


def test_seeds_mode(data_root: Path) -> None:
    rep = _run("seeds", data_root, "--seeds", "1", "2")
    for split in ("val", "test"):
        assert rep[split]["macro_f1"]["n"] == 2 and set(rep[split]["per_class_f1"]) == set(CLASSES)
        assert set(rep[split]["per_source"]) == {"3MDAD", "VP"}
        assert rep[split]["all_segments"]["macro_f1"]["n"] == 2
    results = json.loads((data_root / "outputs/landmark_3lop_v1_bigdata_s1/results.json").read_text())
    assert "segment" not in results  # train() không tự chấm test khi eval_test: false
    best = data_root / "outputs/landmark_3lop_v1_bigdata_s1/best.pt"
    before = best.stat().st_mtime_ns
    assert _run("seeds", data_root, "--seeds", "1") and best.stat().st_mtime_ns == before  # chạy lại: không train lại

    rep = _run("eval", data_root, "--ckpt", str(best))
    cm = rep["confusion_matrix"]
    assert sum(map(sum, cm)) == 12 and set(rep["per_source_macro_f1_present"]) == {"3MDAD", "VP"}  # mọi segment test
    assert (best.parent / "test_all_segments/confusion_matrix.png").exists()


def test_cv_mode_holds_out_every_subject_once(data_root: Path) -> None:
    meta = pd.read_csv(data_root / "annotations/metadata.csv")
    meta = meta[meta["subject_id"] != "DSM_S94"]
    folds = make_subject_folds(meta)
    held_out = [set(f.loc[f["split"] == "test", "subject_id"]) for f in folds]
    assert len(folds) == 5 and sum(map(len, held_out)) == 20 and set.union(*held_out) == set(meta["subject_id"])
    for f in folds:
        assert (f.groupby("subject_id")["split"].nunique() == 1).all()

    rep = _run("cv", data_root, "--folds", "2")
    assert rep["held_out"]["macro_f1"]["n"] == 2 and len(rep["folds"]) == 2
    assert sum(v["n_segments"] for v in rep["per_source_pooled"].values()) == 60  # mỗi segment được chấm đúng 1 lần
    fold_meta = pd.read_csv(data_root / "experiments/cv_fold0/annotations/metadata.csv")
    assert set(fold_meta["subject_id"]) == set(meta["subject_id"])  # DSM_S94 trong fixture bị loại


def test_reg_mode_selects_by_val_mean_without_touching_test(data_root: Path) -> None:
    rep = _run("reg", data_root, "--seeds", "1")
    means = {n: v["segment"]["all_segments"]["macro_f1"]["mean"] for n, v in rep["variants"].items()}
    assert set(means) == set(VARIANTS) and means[rep["best_val_mean"]] == max(means.values())
    assert "test" not in json.dumps(rep)
    assert (data_root / "experiments/reg.md").read_text(encoding="utf-8").count("\n") == 2 + len(VARIANTS)
    run = data_root / "outputs/landmark_3lop_v1_bigdata_es_loss_reg_s1"
    hist = pd.read_csv(run / "epochs.csv")
    best = torch.load(run / "best.pt", map_location="cpu", weights_only=False)["epoch"]
    assert best == hist.loc[hist["val_loss"].idxmin(), "epoch"]  # best.pt = epoch có val loss thấp nhất
    assert not list(run.glob("test_results.json"))


def test_folds_stay_balanced_when_few_subjects_own_most_segments() -> None:
    rows = [(f"N{i}", "normal") for i in range(60)] + [(f"A{i}", c) for i in range(40) for c in CLASSES]
    rows += [("BIG", c) for c in CLASSES for _ in range(50)]
    meta = pd.DataFrame(rows, columns=["subject_id", "label"]).assign(segment_id=lambda d: d.index.astype(str))
    for fold in make_subject_folds(meta):  # hàm tự assert mỗi phần có đủ 3 lớp
        assert 19 <= fold.loc[fold["split"] == "test", "subject_id"].nunique() <= 22


def test_evaluate_all_counts_segments_without_window_as_normal(data_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import scripts.run_experiments_3class as rx

    # val có 4 người x 3 lớp; giả sử chỉ 2 segment được chấm (đều đúng): sleepy/phone còn lại thành "normal".
    fake = {"segment_ids": ["SEG0120", "SEG0121"], "segment_pred": [0, 1]}
    monkeypatch.setattr("dbm.evaluate.evaluate", lambda *a, **k: dict(fake))
    m = rx.evaluate_all(Path("x"), "val", data_root)["segment_all"]
    assert m["n_samples"] == 12
    assert m["confusion_matrix"] == [[4, 0, 0], [3, 1, 0], [4, 0, 0]]


def test_pick_within_one_std_prefers_earlier_simpler_variant() -> None:
    v = lambda m, sd: {"segment": {"all_segments": {"macro_f1": {"mean": m, "std": sd}}}}
    variants = {"baseline": v(0.64, 0.02), "win15": v(0.908, 0.02), "win15_aug": v(0.910, 0.02), "big": v(0.95, 0.01)}
    assert pick_within_one_std(variants, "win15_aug") == "win15"
    assert pick_within_one_std(variants, "big") == "big"
