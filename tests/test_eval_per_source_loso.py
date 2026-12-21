"""Unit tests for scripts/eval_per_source_loso.py."""

from __future__ import annotations

import unittest

from scripts.eval_per_source_loso import build_loso_splits, compute_segment_metrics_by_source


class TestPerSourceLoso(unittest.TestCase):
    def test_per_source_segment_f1_and_counts(self) -> None:
        recs = [
            {"segment_id": "S1", "source": "3MDAD", "y_true": 0, "y_pred": 0},
            {"segment_id": "S2", "source": "3MDAD", "y_true": 1, "y_pred": 2},
            {"segment_id": "S3", "source": "3MDAD", "y_true": 2, "y_pred": 2},
            {"segment_id": "S4", "source": "DSM", "y_true": 1, "y_pred": 1},
            {"segment_id": "S5", "source": "DSM", "y_true": 1, "y_pred": 1},
        ]
        res = compute_segment_metrics_by_source(recs)
        self.assertEqual(res["3MDAD"]["n_segments"], 3)
        self.assertEqual(res["3MDAD"]["per_class"]["normal"]["n"], 1)
        self.assertEqual(res["3MDAD"]["per_class"]["sleepy"]["n"], 1)
        self.assertEqual(res["3MDAD"]["per_class"]["phone"]["n"], 1)
        self.assertAlmostEqual(res["DSM"]["accuracy"], 1.0)
        self.assertEqual(res["DSM"]["per_class"]["sleepy"]["n"], 2)

    def test_build_loso_splits_subject_independent(self) -> None:
        rows = [
            {"segment_id": f"A{i}", "subject_id": f"SA{i}", "source": "3MDAD", "label": "normal"}
            for i in range(4)
        ] + [
            {"segment_id": f"B{i}", "subject_id": f"SB{i}", "source": "DSM", "label": "sleepy"}
            for i in range(3)
        ]
        out = build_loso_splits(rows, holdout_source="DSM", val_ratio=0.25, seed=42)
        self.assertEqual(sum(1 for r in out if r["split"] == "test"), 3)
        self.assertTrue(all(r["source"] == "DSM" for r in out if r["split"] == "test"))
        self.assertTrue(all(r["source"] == "3MDAD" for r in out if r["split"] != "test"))


if __name__ == "__main__":
    unittest.main()
