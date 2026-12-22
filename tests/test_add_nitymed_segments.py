from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts.add_nitymed_segments import REPO, apply_segments


def _data(root: Path) -> Path:
    (root / "annotations").mkdir(parents=True)
    df = pd.DataFrame({"segment_id": ["A", "BAD", "V"], "subject_id": ["P1", "P1", "P2"], "label": "sleepy",
                       "source_video": "x.mp4", "split": ["train", "train", "val"]})
    df.drop(columns="split").to_csv(root / "annotations/metadata.csv", index=False)
    df[["segment_id", "subject_id", "source_video", "split"]].to_csv(root / "annotations/splits.csv", index=False)
    return root


def _extra(train_subject: str) -> pd.DataFrame:
    return pd.DataFrame({"segment_id": ["N1", "N2"], "video": "v.mp4", "subject_id": [train_subject, "P2"], "start_frame": [0, 50],
                         "end_frame": [50, 100], "label": ["sleepy", "normal"], "split": ["train", "awake_val"]})


LM = {"v.mp4": {"timestamps_ms": np.arange(100) * 40, "valid": np.ones(100, bool), "geo": np.ones((100, 7), np.float32),
                "lm_sel": np.random.default_rng(0).random((100, 35, 2), np.float32)}}


def test_drops_bad_adds_train_keeps_val_and_is_idempotent(tmp_path: Path) -> None:
    root = _data(tmp_path)
    for _ in range(2):
        apply_segments(root, _extra("P9"), {"BAD"}, LM)
    splits = pd.read_csv(root / "annotations/splits.csv").set_index("segment_id")["split"].to_dict()
    assert splits == {"A": "train", "V": "val", "N1": "train"}
    assert pd.read_csv(root / "awake_check/annotations/splits.csv")[["segment_id", "split"]].values.tolist() == [["N2", "val"]]
    with np.load(root / "features/landmarks/N1.npz") as z:
        assert float(z["fps"]) == 15 and len(z["valid"]) == 30


def test_rejects_held_out_person_in_train(tmp_path: Path) -> None:
    with pytest.raises(AssertionError, match="val/test/demo"):
        apply_segments(_data(tmp_path), _extra("P2"), set(), LM)


def test_shipped_lists_respect_the_split_map() -> None:
    split_of = pd.read_csv(REPO / "configs/subject_video_split_map.csv").drop_duplicates("subject_id").set_index("subject_id")["split"]
    extra = pd.read_csv(REPO / "configs/nitymed_extra_segments.csv")
    known = extra[extra["subject_id"].isin(split_of.index)]
    assert (known["subject_id"].map(split_of) == known["split"].str.removeprefix("awake_")).all()
    assert not extra["video"].str.contains("1042751").any() and extra["segment_id"].is_unique
