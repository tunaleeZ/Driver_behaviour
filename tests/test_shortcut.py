"""Unit tests for scripts/measure_source_shortcut.py."""

from __future__ import annotations

import unittest

from scripts.measure_source_shortcut import build_cross_source_splits


class TestShortcutSplits(unittest.TestCase):
    def test_build_cross_source_splits_3mdad_drivermvt(self) -> None:
        rows = [
            {"segment_id": f"M{i}", "subject_id": f"M_S{i}", "source": "3MDAD", "label": "normal"}
            for i in range(6)
        ] + [
            {"segment_id": f"D{i}", "subject_id": f"D_S{i}", "source": "DriverMVT", "label": "sleepy"}
            for i in range(4)
        ]
        fwd = build_cross_source_splits(rows, train_source="3MDAD", test_source="DriverMVT", seed=42)
        self.assertEqual(len(fwd), 10)
        self.assertTrue(all(r["split"] == "test" for r in fwd if r["source"] == "DriverMVT"))
        self.assertTrue(any(r["split"] == "train" for r in fwd if r["source"] == "3MDAD"))
        self.assertTrue(any(r["split"] == "val" for r in fwd if r["source"] == "3MDAD"))

        rev = build_cross_source_splits(rows, train_source="DriverMVT", test_source="3MDAD", seed=42)
        self.assertTrue(all(r["split"] == "test" for r in rev if r["source"] == "3MDAD"))
        self.assertTrue(any(r["split"] == "train" for r in rev if r["source"] == "DriverMVT"))


if __name__ == "__main__":
    unittest.main()
