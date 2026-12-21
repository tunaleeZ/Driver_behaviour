"""Unit tests for split_guard.py (video/subject leakage prevention)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from dbm.data.split_guard import (
    assert_no_video_leakage,
    exclude_videos_from_train,
    load_excluded_demo_config,
    load_subject_video_split_map,
    print_split_subject_counts,
    write_subject_video_split_map,
)


class TestSplitGuard(unittest.TestCase):
    def test_exclude_demo_video_and_subject(self) -> None:
        rows = [
            {"subject_id": "DSM_S94", "source_video": "P1042751_720.mp4", "split": "train"},
            {"subject_id": "S01", "source_video": "clip_a.mp4", "split": "train"},
        ]
        kept, removed = exclude_videos_from_train(rows)
        self.assertEqual(len(kept), 1)
        self.assertEqual(len(removed), 1)
        self.assertEqual(kept[0]["subject_id"], "S01")

    def test_assert_no_video_leakage_catches_demo_and_test_overlap(self) -> None:
        bad_demo = [
            {"subject_id": "S99", "source_video": "/path/to/P1042751_720.mp4", "split": "train"},
        ]
        with self.assertRaises(AssertionError):
            assert_no_video_leakage(bad_demo)

        bad_test = [
            {"subject_id": "S01", "source_video": "vid1.mp4", "split": "train"},
            {"subject_id": "S02", "source_video": "vid1.mp4", "split": "test"},
        ]
        with self.assertRaises(AssertionError):
            assert_no_video_leakage(bad_test)

        good = [
            {"subject_id": "S01", "source_video": "vid1.mp4", "split": "train"},
            {"subject_id": "S02", "source_video": "vid2.mp4", "split": "val"},
            {"subject_id": "S03", "source_video": "vid3.mp4", "split": "test"},
        ]
        assert_no_video_leakage(good)
        counts = print_split_subject_counts(good)
        self.assertEqual(counts, {"test": 1, "train": 1, "val": 1})

    def test_subject_video_split_map_roundtrip(self) -> None:
        rows = [
            {"subject_id": "S01", "source_video": "v1.mp4", "split": "train"},
            {"subject_id": "S02", "source_video": "v2.mp4", "split": "test"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "subject_video_split_map.csv"
            write_subject_video_split_map(rows, p)
            loaded = load_subject_video_split_map(p)
            self.assertEqual(loaded, {"S01": "train", "S02": "test"})

    def test_load_excluded_demo_config(self) -> None:
        vids, subjs = load_excluded_demo_config(Path("configs/excluded_demo_videos.yaml"))
        self.assertIn("p1042751_720.mp4", vids)
        self.assertIn("DSM_S94", subjs)


if __name__ == "__main__":
    unittest.main()
