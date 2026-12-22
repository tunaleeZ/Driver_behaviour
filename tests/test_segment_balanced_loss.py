import numpy as np
import pytest

from dbm.train import segment_balanced_loss


def test_long_segment_counts_once_and_class_weights_apply() -> None:
    ids = ["long"] * 9 + ["short"]
    probs = [[0.1, 0.9]] * 9 + [[0.5, 0.5]]
    labels = [0] * 9 + [1]
    a, b = -np.log(0.1), -np.log(0.5)
    assert segment_balanced_loss(ids, probs, labels) == pytest.approx((a + b) / 2)
    assert segment_balanced_loss(ids, probs, labels, [1.0, 3.0]) == pytest.approx((a + 3 * b) / 4)
