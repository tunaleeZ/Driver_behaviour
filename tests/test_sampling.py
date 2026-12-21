"""Unit tests for train-only window capping and 1/n(source, class) sample weights."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import unittest

from dbm.data.sampling import cap_train_windows, compute_source_class_weights


@dataclass
class _DummyWindow:
    source: str
    label: int
    subject_id: str


class TestSampling(unittest.TestCase):
    def test_cap_applies_only_to_train(self) -> None:
        wins = [_DummyWindow("3MDAD", 0, f"S{i % 5}") for i in range(500)]
        val_out = cap_train_windows(wins, split="val", max_per_source_class=300, max_per_subject=100)
        test_out = cap_train_windows(wins, split="test", max_per_source_class=300, max_per_subject=100)
        self.assertEqual(len(val_out), 500)
        self.assertEqual(len(test_out), 500)

        train_out = cap_train_windows(wins, split="train", max_per_source_class=300, max_per_subject=100)
        self.assertEqual(len(train_out), 300)
        subj_counts = Counter(w.subject_id for w in train_out)
        self.assertTrue(all(c <= 100 for c in subj_counts.values()))

    def test_subject_cap_enforced(self) -> None:
        wins = [_DummyWindow("DSM", 1, "S1") for _ in range(150)]
        out = cap_train_windows(wins, split="train", max_per_source_class=300, max_per_subject=100)
        self.assertEqual(len(out), 100)

    def test_inverse_source_class_weights(self) -> None:
        wins = (
            [_DummyWindow("3MDAD", 0, "S1") for _ in range(4)]
            + [_DummyWindow("DSM", 1, "S2") for _ in range(2)]
        )
        w = compute_source_class_weights(wins, normalize_mean_one=False)
        self.assertAlmostEqual(w[0], 0.25)
        self.assertAlmostEqual(w[-1], 0.5)
        w_norm = compute_source_class_weights(wins, normalize_mean_one=True)
        self.assertAlmostEqual(sum(w_norm) / len(w_norm), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
