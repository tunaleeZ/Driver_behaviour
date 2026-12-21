"""Unit tests for hybrid_thresholds.yaml and scripts/eval_hybrid_gt.py."""

from __future__ import annotations

from pathlib import Path
import unittest

from dbm.hybrid import load_hybrid_thresholds
from scripts.eval_hybrid_gt import (
    assert_disjoint_tuning_and_eval,
    evaluate_timeline_against_gt,
)


class TestEvalHybridGT(unittest.TestCase):
    def test_load_hybrid_thresholds_config(self) -> None:
        cfg = load_hybrid_thresholds(Path("configs/hybrid_thresholds.yaml"))
        self.assertAlmostEqual(cfg["sleepy_closed_sec"], 1.5)
        self.assertAlmostEqual(cfg["class_thresholds"]["phone"], 0.60)
        vp = cfg["raw"]["video_protocol"]
        assert_disjoint_tuning_and_eval(vp["tuning_videos"], vp["eval_videos"])

    def test_disjoint_tuning_and_eval_catches_overlap(self) -> None:
        with self.assertRaises(AssertionError):
            assert_disjoint_tuning_and_eval(["1213.mp4"], ["1213.mp4", "P1042751_720.mp4"])

    def test_evaluate_timeline_metrics_and_false_alarms_per_minute(self) -> None:
        gt = [{"start": 10.0, "end": 15.0, "label": "sleepy"}]
        preds = []
        for t in range(60):
            if 11 <= t < 15:
                lbl = "sleepy"
            elif 30 <= t < 32:
                lbl = "phone"  # 1 false alarm episode in 1 minute
            else:
                lbl = "normal"
            preds.append({"t": float(t), "pred_cls": lbl})
        res = evaluate_timeline_against_gt(gt, preds, duration_sec=60.0, step_sec=1.0)
        self.assertEqual(res["events_total"], 1)
        self.assertEqual(res["events_detected"], 1)
        self.assertAlmostEqual(res["event_recall"], 1.0)
        self.assertEqual(res["false_alarm_episodes"], 1)
        self.assertAlmostEqual(res["false_alarms_per_minute"], 1.0)
        self.assertGreater(res["per_class"]["sleepy"]["recall"], 0.7)


if __name__ == "__main__":
    unittest.main()
