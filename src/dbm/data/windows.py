"""Create temporal windows without crossing segment boundaries."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Window:
    """A temporal window and its source segment metadata."""

    values: np.ndarray
    segment_id: str
    label: int
    start: int
    padded: bool = False
    mask: np.ndarray | None = None
    valid_ratio: float = 1.0
    source: str = "unknown"
    subject_id: str = ""


def make_windows(
    values: np.ndarray,
    segment_id: str,
    label: int,
    window_size: int,
    stride: int,
    short_segment_policy: str = "drop",
) -> list[Window]:
    """Split one segment into windows without crossing segment boundaries.

    Supported ``short_segment_policy`` values:
    - ``"drop"`` (default): discard clips shorter than ``window_size`` to avoid
      artificial frozen tails (e.g., 25-frame DSM clips padded to 30 frames).
    - ``"mask-pad"``: zero-pad short clips and attach a boolean ``mask``
      (True for real frames, False for padded tail).
    - ``"pad"``: legacy repeat-last-frame padding (retained only for reference).
    """
    data = np.asarray(values)
    if data.ndim < 2:
        raise ValueError("values must have a time axis and at least one feature axis")
    if window_size <= 0 or stride <= 0:
        raise ValueError("window_size and stride must be positive")
    if short_segment_policy not in {"drop", "mask-pad", "pad"}:
        raise ValueError("short_segment_policy must be 'drop', 'mask-pad', or 'pad'")
    if len(data) == 0:
        return []
    if len(data) < window_size:
        if short_segment_policy == "drop":
            return []
        pad_len = window_size - len(data)
        if short_segment_policy == "mask-pad":
            pad = np.zeros((pad_len,) + data.shape[1:], dtype=data.dtype)
            mask = np.zeros((window_size,), dtype=bool)
            mask[: len(data)] = True
            padded_vals = np.concatenate([data, pad], axis=0)
            assert padded_vals.shape[0] == window_size
            assert int(mask.sum()) == len(data)
            return [Window(padded_vals, segment_id, label, 0, padded=True, mask=mask)]
        pad = np.repeat(data[-1:], pad_len, axis=0)
        mask = np.ones((window_size,), dtype=bool)
        mask[len(data) :] = False
        return [Window(np.concatenate([data, pad], axis=0), segment_id, label, 0, padded=True, mask=mask)]

    starts = list(range(0, len(data) - window_size + 1, stride))
    if starts[-1] + window_size < len(data):
        starts.append(len(data) - window_size)
    full_mask = np.ones((window_size,), dtype=bool)
    return [
        Window(data[start : start + window_size], segment_id, label, start, padded=False, mask=full_mask)
        for start in starts
    ]
