"""Đưa chuỗi đặc trưng về FPS cố định; dùng chung cho chuẩn bị dữ liệu và suy luận trên video."""

from __future__ import annotations

from typing import Any

import numpy as np


def compute_delta(values: np.ndarray) -> np.ndarray:
    """Compute first-order temporal difference with zero at t=0."""
    arr = np.asarray(values, dtype=np.float32)
    assert arr.ndim >= 1, "values must have at least 1 dimension"
    out = np.zeros_like(arr, dtype=np.float32)
    if len(arr) > 1:
        out[1:] = arr[1:] - arr[:-1]
    return out


def infer_effective_fps(timestamps_ms: np.ndarray) -> float:
    """Estimate actual FPS from monotonic timestamps in milliseconds."""
    ts = np.asarray(timestamps_ms, dtype=np.float64)
    assert ts.ndim == 1, "timestamps_ms must be 1D"
    if len(ts) < 2:
        return 0.0
    diffs = np.diff(ts)
    pos = diffs[diffs > 0]
    if len(pos) == 0:
        return 0.0
    median_dt_ms = float(np.median(pos))
    assert median_dt_ms > 0.0
    return 1000.0 / median_dt_ms


def resample_sequence_to_fps(
    timestamps_ms: np.ndarray,
    geo: np.ndarray,
    lm_sel: np.ndarray,
    valid: np.ndarray,
    target_fps: float = 15.0,
) -> dict[str, Any]:
    """Interpolate geo (N,7) and lm_sel (N,K,2) onto a uniform target_fps grid.

    Args:
        timestamps_ms: 1D array of frame timestamps in milliseconds (N,).
        geo: 2D array (N, 7) [ear_l, ear_r, ear, mar, yaw, pitch, roll].
        lm_sel: 3D array (N, 35, 2) normalized landmark (x, y) coordinates.
        valid: 1D bool array (N,) indicating valid face detection.
        target_fps: Target uniform sampling rate (default 15.0).

    Returns:
        Dictionary with resampled timestamps_ms, valid, fps, geo, lm_sel,
        d_yaw, d_pitch, and source_fps.
    """
    ts = np.asarray(timestamps_ms, dtype=np.float64)
    geo_arr = np.asarray(geo, dtype=np.float32)
    lm_arr = np.asarray(lm_sel, dtype=np.float32)
    valid_arr = np.asarray(valid, dtype=bool)

    n = len(ts)
    assert target_fps > 0.0, f"target_fps must be positive, got {target_fps}"
    assert geo_arr.ndim == 2 and geo_arr.shape == (n, 7), f"Expected geo ({n}, 7), got {geo_arr.shape}"
    assert lm_arr.ndim == 3 and lm_arr.shape[0] == n and lm_arr.shape[2] >= 2, (
        f"Expected lm_sel ({n}, K, >=2), got {lm_arr.shape}"
    )
    assert valid_arr.ndim == 1 and len(valid_arr) == n, f"Expected valid ({n},), got {valid_arr.shape}"

    source_fps = infer_effective_fps(ts)
    if n == 0:
        return {
            "timestamps_ms": np.zeros((0,), dtype=np.int64),
            "valid": np.zeros((0,), dtype=bool),
            "fps": np.float32(target_fps),
            "source_fps": np.float32(source_fps),
            "geo": np.zeros((0, 7), dtype=np.float32),
            "lm_sel": np.zeros((0, lm_arr.shape[1], lm_arr.shape[2]), dtype=np.float32),
            "d_yaw": np.zeros((0,), dtype=np.float32),
            "d_pitch": np.zeros((0,), dtype=np.float32),
        }

    # Ensure strictly increasing timestamps for np.interp
    order = np.argsort(ts, kind="mergesort")
    ts = ts[order]
    geo_arr = geo_arr[order]
    lm_arr = lm_arr[order]
    valid_arr = valid_arr[order]
    _, unique_idx = np.unique(ts, return_index=True)
    ts = ts[unique_idx]
    geo_arr = geo_arr[unique_idx]
    lm_arr = lm_arr[unique_idx]
    valid_arr = valid_arr[unique_idx]

    t_start = float(ts[0])
    t_end = float(ts[-1])
    step_ms = 1000.0 / float(target_fps)

    if len(ts) == 1 or t_end <= t_start:
        new_ts = np.array([t_start], dtype=np.float64)
    else:
        # 1e-6: tránh floor() mất 1 bước do sai số float (vd. 1000ms / 66.667ms = 14.99999)
        n_steps = int(np.floor((t_end - t_start) / step_ms + 1e-6)) + 1
        new_ts = t_start + np.arange(n_steps, dtype=np.float64) * step_ms
        new_ts = np.clip(new_ts, t_start, t_end)

    m = len(new_ts)
    k_pts = lm_arr.shape[1]
    # Hai frame nguồn bao quanh mỗi mốc mới. Chỉ nội suy khi CẢ HAI valid; frame valid=False
    # (landmark/geo = 0) không bao giờ được trộn vào frame valid, nếu không sẽ sinh landmark "ma".
    left = np.clip(np.searchsorted(ts, new_ts, side="right") - 1, 0, len(ts) - 1)
    right = np.clip(left + 1, 0, len(ts) - 1)
    span = ts[right] - ts[left]
    frac = np.where(span > 0, (new_ts - ts[left]) / np.where(span > 0, span, 1.0), 0.0)
    nearest = np.where(frac <= 0.5, left, right)
    both_valid = valid_arr[left] & valid_arr[right]
    new_valid = np.where(both_valid, True, valid_arr[nearest]).astype(bool)

    def blend(arr: np.ndarray) -> np.ndarray:
        shape = (m,) + (1,) * (arr.ndim - 1)
        w = frac.reshape(shape)
        lerp = arr[left] * (1.0 - w) + arr[right] * w
        return np.where(both_valid.reshape(shape), lerp, arr[nearest]).astype(np.float32)

    new_geo = blend(geo_arr)
    new_lm = blend(lm_arr)

    # Delta chỉ có nghĩa giữa hai frame liên tiếp đều valid; còn lại = 0 (tránh spike khi mất mặt).
    pair_ok = np.zeros(m, dtype=bool)
    pair_ok[1:] = new_valid[1:] & new_valid[:-1]
    d_yaw = compute_delta(new_geo[:, 4]) * pair_ok
    d_pitch = compute_delta(new_geo[:, 5]) * pair_ok

    assert new_geo.shape == (m, 7)
    assert new_lm.shape == (m, k_pts, lm_arr.shape[2])
    assert len(new_valid) == m and len(d_yaw) == m and len(d_pitch) == m

    return {
        "timestamps_ms": np.round(new_ts).astype(np.int64),
        "valid": new_valid,
        "fps": np.float32(target_fps),
        "source_fps": np.float32(source_fps),
        "geo": new_geo,
        "lm_sel": new_lm,
        "d_yaw": d_yaw,
        "d_pitch": d_pitch,
    }
