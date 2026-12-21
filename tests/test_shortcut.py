"""Unit tests for scripts/measure_source_shortcut.py."""

from __future__ import annotations

import unittest

import numpy as np

from scripts.measure_source_shortcut import build_cross_source_splits, run_cross_source_transfer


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

    def test_transfer_from_single_class_source_is_skipped(self) -> None:
        rng = np.random.default_rng(0)
        x_a, x_b = rng.normal(size=(12, 3)), rng.normal(size=(5, 3))
        rep = run_cross_source_transfer(x_a, [0, 1, 2] * 4, x_b, [0] * 5)
        self.assertIn("macro_f1", rep["3MDAD->DriverMVT"])
        self.assertIn("skipped", rep["DriverMVT->3MDAD"])


if __name__ == "__main__":
    unittest.main()
