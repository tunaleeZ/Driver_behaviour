"""Unit tests for scripts/make_npz_v2.py."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from dbm.features.resample import compute_delta, infer_effective_fps
from scripts.make_npz_v2 import (
    convert_npz_file,
    correct_aspect_ratio_and_renormalize,
    load_aspect_ratios,
    resample_sequence_to_fps,
)


def test_resample_60fps_to_15fps_and_deltas() -> None:
    # 60 FPS for 1.0 second -> 61 frames -> resampled to 15 FPS -> 16 frames
    ts = np.round(np.arange(61) * (1000.0 / 60.0)).astype(np.int64)
    geo = np.zeros((61, 7), dtype=np.float32)
    geo[:, 4] = np.linspace(0.0, 15.0, 61, dtype=np.float32)
    geo[:, 5] = np.linspace(0.0, -30.0, 61, dtype=np.float32)
    lm = np.ones((61, 35, 2), dtype=np.float32) * 0.5
    valid = np.ones(61, dtype=bool)
    valid[0:4] = False

    assert abs(infer_effective_fps(ts) - 60.0) < 2.0
    out = resample_sequence_to_fps(ts, geo, lm, valid, target_fps=15.0)
    assert float(out["fps"]) == 15.0
    assert out["geo"].shape == (16, 7)
    assert out["lm_sel"].shape == (16, 35, 2)
    assert out["valid"][0] is np.False_ or not bool(out["valid"][0])
    assert bool(out["valid"][-1])
    # frame 0 invalid -> delta đầu tiên (giữa frame 0 và 1) bị đặt 0 có chủ đích
    assert out["d_yaw"][1] == 0.0
    assert np.allclose(out["d_yaw"][2:], 1.0, atol=0.05)
    assert np.allclose(out["d_pitch"][2:], -2.0, atol=0.1)


def test_convert_npz_file_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "seg.npz"
        dst = Path(tmp) / "out" / "seg.npz"
        ts = np.arange(0, 25, dtype=np.int64) * 40  # 25 FPS
        np.savez_compressed(
            src,
            timestamps_ms=ts,
            valid=np.ones(25, dtype=bool),
            fps=np.float32(30.0),  # buggy legacy value
            geo=np.zeros((25, 7), dtype=np.float32),
            lm_sel=np.zeros((25, 35, 2), dtype=np.float32),
        )
        convert_npz_file(src, dst, target_fps=15.0)
        assert dst.is_file()
        with np.load(dst) as loaded:
            assert float(loaded["fps"]) == 15.0
            assert "d_yaw" in loaded and "d_pitch" in loaded
            assert loaded["geo"].shape[1] == 7
            assert loaded["lm_sel"].shape[1:] == (35, 2)


def test_compute_delta() -> None:
    d = compute_delta(np.array([1.0, 3.0, 6.0], dtype=np.float32))
    assert np.allclose(d, [0.0, 2.0, 3.0])


def test_aspect_ratio_correction_and_inter_ocular_renorm() -> None:
    lm = np.zeros((5, 35, 2), dtype=np.float32)
    lm[:, 0, :] = [0.4, 0.5]  # landmark 33 (right eye)
    lm[:, 9, :] = [0.6, 0.5]  # landmark 263 (left eye)
    lm[:, 30, :] = [0.5, 0.7]  # landmark 1 (nose)
    # 16:9 aspect ratio -> y *= 9/16
    fixed = correct_aspect_ratio_and_renormalize(lm, aspect_ratio=16.0 / 9.0, source_name="NITYMED")
    iod = np.linalg.norm(fixed[:, 9, :] - fixed[:, 0, :], axis=1)
    assert np.allclose(iod, 1.0, atol=1e-4)
    # Unknown aspect ratio leaves lm unchanged
    unchanged = correct_aspect_ratio_and_renormalize(lm, aspect_ratio=None, source_name="DSM")
    assert np.allclose(unchanged, lm)
    ratios = load_aspect_ratios(Path("configs/aspect_ratios.yaml"))
    assert ratios["DSM"] is None and abs(ratios["NITYMED"] - 16.0 / 9.0) < 1e-4


def test_resample_does_not_blend_invalid_frames_into_valid_ones() -> None:
    ts = np.arange(0, 61, dtype=np.int64) * 33  # ~30 FPS
    geo = np.full((61, 7), 5.0, dtype=np.float32)
    lm = np.full((61, 35, 2), 0.5, dtype=np.float32)
    valid = np.ones(61, dtype=bool)
    valid[20:30] = False
    geo[20:30] = 0.0  # frame mất mặt được lưu bằng 0
    lm[20:30] = 0.0
    out = resample_sequence_to_fps(ts, geo, lm, valid, target_fps=15.0)
    ok = out["valid"]
    assert ok.any() and (~ok).any()
    assert np.allclose(out["geo"][ok], 5.0) and np.allclose(out["lm_sel"][ok], 0.5)  # không có giá trị "lai"
    assert np.allclose(out["lm_sel"][~ok], 0.0)
    pair = ok[1:] & ok[:-1]
    assert np.all(out["d_yaw"][1:][~pair] == 0.0)  # không spike delta quanh đoạn mất mặt


def test_legacy_d_yaw_is_not_copied_over_resampled() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / "a.npz", Path(tmp) / "o" / "a.npz"
        np.savez_compressed(src, timestamps_ms=np.arange(60) * 33, valid=np.ones(60, bool),
                            geo=np.zeros((60, 7), np.float32), lm_sel=np.zeros((60, 35, 2), np.float32),
                            d_yaw=np.zeros(60, np.float32))
        convert_npz_file(src, dst, target_fps=15.0)
        with np.load(dst) as z:
            assert len(z["d_yaw"]) == len(z["geo"])
