"""Split map chuẩn: loại video demo khỏi train, mọi nguồn đều có khoá aspect ratio."""
from __future__ import annotations
from pathlib import Path
import pandas as pd
import yaml
from dbm.data.split_guard import assert_no_video_leakage, load_subject_video_split_map
ROOT = Path(__file__).resolve().parents[1]

def test_every_source_in_split_map_has_an_aspect_ratio_key() -> None:
    keys = set(yaml.safe_load((ROOT / "configs/aspect_ratios.yaml").read_text(encoding="utf-8"))["aspect_ratios"])
    sources = set(pd.read_csv(ROOT / "configs/subject_video_split_map.csv")["source"])
    assert sources <= keys, sources - keys

def test_committed_split_map_is_leak_free_and_excludes_demo() -> None:
    path = ROOT / "configs/subject_video_split_map.csv"
    mapping = load_subject_video_split_map(path)
    assert mapping["DSM_S94"] == "demo"
    rows = pd.read_csv(path)
    assert_no_video_leakage(rows)
    # VP_S13 them vao train: co window hop le khi ha nguong valid tu 0.8 xuong 0.5
    assert rows.drop_duplicates("subject_id")["split"].value_counts().to_dict() == {"train": 119, "val": 25, "test": 25, "demo": 1}
