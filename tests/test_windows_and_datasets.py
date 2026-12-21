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


def test_filter_windows_by_valid_ratio_threshold_and_channel() -> None:
    from dbm.data.datasets import filter_windows_by_valid_ratio

    vals = np.ones((45, 4), dtype=np.float32)
    wins = make_windows(vals, "SEG2", label=2, window_size=30, stride=15, short_segment_policy="drop")
    assert len(wins) == 2  # starts 0 and 15
    valid = np.zeros(45, dtype=bool)
    valid[:18] = True  # window 0: 18/30 = 0.60 (>=0.5); window 1 (15..45): 3/30 = 0.10 (<0.5)
    kept, dropped = filter_windows_by_valid_ratio(
        wins, valid, window_size=30, min_valid_ratio=0.5, valid_ratio_mode="channel", source="3MDAD"
    )
    assert len(kept) == 1 and dropped == 1
    assert abs(kept[0].valid_ratio - 0.6) < 1e-5
    assert kept[0].values.shape == (30, 5)
    assert np.allclose(kept[0].values[:, -1], 0.6)


def test_dataset_reports_segments_without_any_valid_window(tmp_path) -> None:
    import pandas as pd

    from dbm.data.datasets import GeoSequenceDataset

    # (segment, label, frames, valid): short clip and mostly-faceless clip never reach evaluation.
    segments = [("A", "normal", 60, True), ("B", "phone", 60, False), ("C", "phone", 10, True), ("D", "phone", 60, True)]
    for sid, _, n, ok in segments:
        np.savez(tmp_path / f"{sid}.npz", geo=np.ones((n, 7), np.float32), lm_sel=np.ones((n, 35, 2), np.float32),
                 valid=np.full(n, ok))
    meta = pd.DataFrame([{"segment_id": s, "subject_id": f"P{s}", "label": lbl, "quality": "good"} for s, lbl, _, _ in segments])
    splits = meta[["subject_id"]].assign(split="val")
    ds = GeoSequenceDataset(meta, splits, tmp_path, "val", {"groups": ["ear"]})
    assert ds.segments_without_window == {"normal": {"dropped": 0, "total": 1}, "phone": {"dropped": 2, "total": 3}}
    assert {w.segment_id for w in ds.windows} == {"A", "D"}
