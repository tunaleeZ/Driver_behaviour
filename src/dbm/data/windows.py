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


def window_starts(
    n_frames: int,
    window_size: int,
    stride: int,
    short_segment_policy: str = "drop",
) -> list[int]:
    """Return canonical window start indices (including trailing tail window)."""
    assert n_frames >= 0, f"n_frames must be >= 0, got {n_frames}"
    assert window_size > 0 and stride > 0, "window_size and stride must be positive"
    assert short_segment_policy in {"drop", "mask-pad", "pad"}
    if n_frames == 0:
        return []
    if n_frames < window_size:
        return [] if short_segment_policy == "drop" else [0]
    starts = list(range(0, n_frames - window_size + 1, stride))
    if starts[-1] + window_size < n_frames:
        starts.append(n_frames - window_size)
    return starts


def count_valid_windows(
    valid: np.ndarray,
    window_size: int = 30,
    stride: int = 15,
    min_valid_ratio: float = 0.5,
    short_segment_policy: str = "drop",
) -> int:
    """Count windows matching make_windows (including trailing window) and valid ratio."""
    v = np.asarray(valid, dtype=bool)
    assert v.ndim == 1, "valid must be 1D"
    assert 0.0 <= min_valid_ratio <= 1.0
    starts = window_starts(len(v), window_size, stride, short_segment_policy=short_segment_policy)
    count = 0
    for st in starts:
        sl = v[st : min(st + window_size, len(v))]
        if len(sl) > 0 and float(sl.mean()) >= min_valid_ratio:
            count += 1
    return count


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

    starts = window_starts(len(data), window_size, stride, short_segment_policy=short_segment_policy)
    full_mask = np.ones((window_size,), dtype=bool)
    return [
        Window(data[start : start + window_size], segment_id, label, start, padded=False, mask=full_mask)
        for start in starts
    ]
