"""run_experiments_3class.py: tổng hợp mean±std và chạy thật từng chế độ trên dữ liệu giả (CPU)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.run_experiments_3class import summarize_segment_results

REPO = Path(__file__).resolve().parents[1]
CLASSES = ("normal", "sleepy", "phone")


def _result(f1s: tuple[float, float, float]) -> dict:
    return {"segment": {"macro_f1": sum(f1s) / 3, "per_class": [{"f1": f} for f in f1s]},
            "segments_without_window": {}}


def test_summarize_reports_mean_and_sample_std_per_class() -> None:
    s = summarize_segment_results([_result((0.8, 0.6, 0.4)), _result((0.9, 0.6, 0.6))])
    assert s["macro_f1"]["mean"] == 0.65 and s["macro_f1"]["std"] == pytest.approx(0.0707, abs=1e-4)
    assert s["per_class_f1"]["sleepy"] == {"n": 2, "mean": 0.6, "std": 0.0, "formatted": "0.6000 ± 0.0000"}
    assert s["per_class_f1"]["phone"]["mean"] == 0.5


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
    df = pd.DataFrame(rows)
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
    results = json.loads((data_root / "outputs/landmark_3lop_v1_bigdata_s1/results.json").read_text())
    assert "segment" not in results  # train() không tự chấm test khi eval_test: false
