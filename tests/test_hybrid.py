"""Unit tests for src/dbm/hybrid.py (branch toggles and event contribution logging)."""

from __future__ import annotations

import unittest

from dbm.hybrid import BranchConfig, decide_hybrid_frame, summarize_event_contributions


class TestHybridBranches(unittest.TestCase):
    def test_disable_yolo_prevents_yolo_phone_trigger(self) -> None:
        d_on = decide_hybrid_frame(
            has_face=True, closed_sec=0.0, head_down_sec=0.0,
            phone_hold_sec=1.0, last_yolo_conf=0.8, lstm_probs=[0.9, 0.05, 0.05],
            branches=BranchConfig(enable_lstm=True, enable_rules=True, enable_yolo=True),
        )
        self.assertEqual(d_on.pred_cls, "phone")
        self.assertGreater(d_on.yolo_contrib, 0.0)

        d_off = decide_hybrid_frame(
            has_face=True, closed_sec=0.0, head_down_sec=0.0,
            phone_hold_sec=1.0, last_yolo_conf=0.8, lstm_probs=[0.9, 0.05, 0.05],
            branches=BranchConfig(enable_lstm=True, enable_rules=True, enable_yolo=False),
        )
        self.assertEqual(d_off.pred_cls, "normal")
        self.assertEqual(d_off.yolo_contrib, 0.0)

    def test_disable_rules_falls_back_to_lstm(self) -> None:
        d = decide_hybrid_frame(
            has_face=True, closed_sec=2.0, head_down_sec=1.0,
            phone_hold_sec=0.0, last_yolo_conf=0.0, lstm_probs=[0.1, 0.85, 0.05],
            branches=BranchConfig(enable_lstm=True, enable_rules=False, enable_yolo=True),
        )
        self.assertEqual(d.pred_cls, "sleepy")
        self.assertEqual(d.rules_contrib, 0.0)
        self.assertAlmostEqual(d.lstm_contrib, 0.85)

    def test_summarize_event_contributions(self) -> None:
        logs = [
            {"t": 0.0, "pred_cls": "normal", "lstm_contrib": 0.9, "rules_contrib": 1.0, "yolo_contrib": 0.0, "trigger_reason": "normal"},
            {"t": 1.0, "pred_cls": "sleepy", "lstm_contrib": 0.1, "rules_contrib": 0.8, "yolo_contrib": 0.0, "trigger_reason": "rules:eyes_closed"},
            {"t": 2.0, "pred_cls": "sleepy", "lstm_contrib": 0.14, "rules_contrib": 0.86, "yolo_contrib": 0.0, "trigger_reason": "rules:eyes_closed"},
            {"t": 3.0, "pred_cls": "phone", "lstm_contrib": 0.0, "rules_contrib": 0.0, "yolo_contrib": 0.9, "trigger_reason": "yolo:cell_phone"},
        ]
        ev = summarize_event_contributions(logs)
        self.assertEqual(len(ev), 2)
        self.assertEqual(ev[0]["label"], "sleepy")
        self.assertEqual(ev[0]["n_frames"], 2)
        self.assertAlmostEqual(ev[0]["mean_rules_contrib"], 0.83)
        self.assertEqual(ev[1]["label"], "phone")
        self.assertAlmostEqual(ev[1]["mean_yolo_contrib"], 0.9)


if __name__ == "__main__":
    unittest.main()
