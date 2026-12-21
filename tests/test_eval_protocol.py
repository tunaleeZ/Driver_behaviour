"""Unit tests for val-only model selection and single test evaluation guard."""

from __future__ import annotations

import unittest

from dbm.eval_protocol import SingleTestEvalGuard, select_best_by_val


class TestEvalProtocol(unittest.TestCase):
    def test_select_best_by_val_only(self) -> None:
        vals = {
            "geo": {"segment": {"macro_f1": 0.53}},
            "lm_v1": {"segment": {"macro_f1": 0.91}},
            "lm_v6": {"segment": {"macro_f1": 0.90}},
        }
        best, score = select_best_by_val(vals)
        self.assertEqual(best, "lm_v1")
        self.assertAlmostEqual(score, 0.91)

    def test_rejects_test_key_in_val_selection(self) -> None:
        with self.assertRaises(AssertionError):
            select_best_by_val({"bad": {"segment": {"macro_f1": 0.8}, "test": {}}})

    def test_single_test_eval_guard(self) -> None:
        guard = SingleTestEvalGuard()
        out = guard.run_once("lm_v1", lambda: {"macro_f1": 0.91})
        self.assertEqual(out["macro_f1"], 0.91)
        self.assertEqual(guard.evaluated_run, "lm_v1")
        with self.assertRaises(AssertionError):
            guard.run_once("lm_v6", lambda: {"macro_f1": 0.92})


if __name__ == "__main__":
    unittest.main()
