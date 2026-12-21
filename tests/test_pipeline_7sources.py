"""Smoke test cả pipeline: prepare_7sources -> make_npz_v2 -> train_3class_7sources (dữ liệu giả, CPU)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]


def _write_npz(path: Path, label: str, rng: np.random.Generator, n: int = 90, fps: int = 30) -> None:
    geo = rng.normal(0, 1, (n, 7)).astype(np.float32)
    geo[:, 2] += {"normal": 0.0, "sleepy": -2.0, "phone": 2.0}[label]
    lm = rng.uniform(0.3, 0.7, (n, 35, 2)).astype(np.float32)
    valid = np.ones(n, dtype=bool)
    valid[5:8] = False
    geo[~valid] = 0.0
    lm[~valid] = 0.0
    np.savez_compressed(path, timestamps_ms=(np.arange(n) * 1000 // fps).astype(np.int64), valid=valid,
                        fps=np.float32(30.0), geo=geo, lm_sel=lm)


def _make_fixture(tmp: Path) -> tuple[Path, Path]:
    rng = np.random.default_rng(0)
    zips, split_rows, seg = tmp / "zips", [], 0
    zips.mkdir()
    layout = {"ft_3mdad_npz.zip": ("3MDAD", "3MDAD"), "ft_vp_npz.zip": ("VP", "VP")}
    for zname, (prefix, source) in layout.items():
        stage, rows = tmp / f"stage_{prefix}", []
        stage.mkdir()
        for split in ("train", "val", "test"):
            for i in range(3 if split == "train" else 2):
                subj = f"{prefix}_{split}{i}"
                split_rows.append({"subject_id": subj, "source_video": f"{subj.lower()}.mp4", "split": split, "source": source})
                for label in ("normal", "sleepy", "phone"):
                    seg += 1
                    sid = f"SEG{seg:06d}"
                    _write_npz(stage / f"{sid}.npz", label, rng)
                    rows.append({"segment_id": sid, "subject_id": subj, "label": label, "quality": "good",
                                 "source_video": f"{subj.lower()}.mp4"})
        if prefix == "3MDAD":  # video demo phải bị loại khỏi mọi split
            _write_npz(stage / "SEG999999.npz", "sleepy", rng)
            rows.append({"segment_id": "SEG999999", "subject_id": "DSM_S94", "label": "sleepy", "quality": "good",
                         "source_video": "P1042751_720.mp4"})
            split_rows.append({"subject_id": "DSM_S94", "source_video": "p1042751_720.mp4", "split": "demo", "source": "DSM"})
        pd.DataFrame(rows).to_csv(stage / "metadata.csv", index=False)
        with zipfile.ZipFile(zips / zname, "w") as zf:
            for f in stage.iterdir():
                zf.write(f, f.name)
    split_map = tmp / "split_map.csv"
    pd.DataFrame(split_rows).to_csv(split_map, index=False)
    return zips, split_map


def test_prepare_v2_train_end_to_end(tmp_path: Path) -> None:
    zips, split_map = _make_fixture(tmp_path)
    data = tmp_path / "data"
    env = {**os.environ, "DBM_OUTPUTS_DIR": str(tmp_path / "outputs")}
    py = sys.executable

    def run(*args: str) -> str:
        r = subprocess.run([py, *args], cwd=REPO, env=env, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
        return r.stdout

    run("scripts/prepare_7sources.py", "--zip-dir", str(zips), "--out", str(data), "--split-map", str(split_map),
        "--zips", "ft_3mdad_npz.zip", "ft_vp_npz.zip")
    meta = pd.read_csv(data / "annotations/metadata.csv")
    assert "DSM_S94" not in set(meta["subject_id"]) and set(meta["source"]) == {"3MDAD", "VP"}

    out = run("scripts/make_npz_v2.py", "--input-dir", str(data / "legacy_npz"), "--output-dir",
              str(data / "features/landmarks"), "--metadata", str(data / "annotations/metadata.csv"),
              "--aspect-ratio", "3MDAD=1.3333", "--aspect-ratio", "VP=1.7778")
    assert "CẢNH BÁO" not in out
    with np.load(data / "features/landmarks/SEG000001.npz") as z:
        assert float(z["fps"]) == 15.0 and np.isclose(float(z["aspect_ratio_applied"]), 1.3333)

    run("scripts/train_3class_7sources.py", "--data-root", str(data), "--only", "geo_3lop_bigdata", "landmark_3lop_v1_bigdata")
    summary = json.loads((data / "results_summary.json").read_text(encoding="utf-8"))
    assert summary["selected_run"] in {"geo_3lop_bigdata", "landmark_3lop_v1_bigdata"}
    assert 0.0 <= summary["test"]["segment_f1"] <= 1.0
