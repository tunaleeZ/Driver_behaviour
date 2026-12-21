"""Unit tests for windowing policies (drop, mask-pad, pad) and dataset helpers."""

from __future__ import annotations

import numpy as np

from dbm.data.windows import count_valid_windows, make_windows, window_starts


def test_make_windows_drop_default_discards_short_clip() -> None:
    vals = np.ones((25, 4), dtype=np.float32)
    wins = make_windows(vals, "SEG800001", label=1, window_size=30, stride=15)
    assert wins == []


def test_make_windows_mask_pad_zero_pads_and_masks() -> None:
    vals = np.full((25, 4), 2.5, dtype=np.float32)
    wins = make_windows(vals, "SEG800001", label=1, window_size=30, stride=15, short_segment_policy="mask-pad")
    assert len(wins) == 1
    w = wins[0]
    assert w.padded is True
    assert w.values.shape == (30, 4)
    assert np.allclose(w.values[:25], 2.5)
    assert np.allclose(w.values[25:], 0.0)
    assert w.mask is not None
    assert w.mask.shape == (30,)
    assert int(w.mask.sum()) == 25
    assert bool(np.all(w.mask[:25])) and not bool(np.any(w.mask[25:]))


def test_make_windows_trailing_window_included() -> None:
    vals = np.arange(40 * 2, dtype=np.float32).reshape(40, 2)
    wins = make_windows(vals, "SEG1", label=0, window_size=30, stride=15, short_segment_policy="drop")
    assert [w.start for w in wins] == [0, 10]
    assert window_starts(40, 30, 15, "drop") == [0, 10]
    valid = np.ones(40, dtype=bool)
    assert count_valid_windows(valid, 30, 15, min_valid_ratio=0.5, short_segment_policy="drop") == len(wins)
