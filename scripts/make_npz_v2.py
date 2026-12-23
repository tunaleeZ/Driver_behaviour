"""Resample legacy landmark .npz files to a unified target FPS using timestamps_ms.

Fixes the legacy mediapipe_extractor.py bug where fps was hardcoded to 30.0
even when source videos were 15/25/30/60 FPS, without re-extracting from video.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dbm.features.resample import resample_sequence_to_fps  # noqa: E402


logger = logging.getLogger(__name__)

DEFAULT_SELECTED_LANDMARKS = [
    33, 160, 158, 133, 153, 144,
    362, 385, 387, 263, 373, 380,
    61, 185, 40, 39, 37, 0, 267, 269, 270, 291,
    78, 82, 87, 14, 317, 312, 308, 324,
    1, 152, 10, 234, 454,
]


def load_aspect_ratios(config_path: Path | None) -> dict[str, float | None]:
    """Load source -> aspect_ratio (W/H) mapping from YAML."""
    if config_path is None:
        return {}
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    ratios = cfg.get("aspect_ratios", {})
    assert isinstance(ratios, dict), "aspect_ratios must be a mapping"
    return {str(k): (None if v is None else float(v)) for k, v in ratios.items()}


def correct_aspect_ratio_and_renormalize(
    lm_sel: np.ndarray,
    aspect_ratio: float | None,
    source_name: str = "unknown",
    selected_landmarks: list[int] | None = None,
    right_eye_id: int = 33,
    left_eye_id: int = 263,
) -> np.ndarray:
    """Undo x/W vs y/H aspect distortion (y *= H/W) and re-normalize by inter-ocular distance.

    If ``aspect_ratio`` (W/H) is None, logs a clear warning and returns a copy unchanged.
    """
    pts = np.asarray(lm_sel, dtype=np.float32).copy()
    assert pts.ndim == 3 and pts.shape[2] >= 2, f"Expected lm_sel (N, K, >=2), got {pts.shape}"
    if aspect_ratio is None:
        logger.warning(
            "Unknown aspect_ratio (W/H) for source=%r; skipping aspect correction.",
            source_name,
        )
        return pts
    assert aspect_ratio > 0.0, f"aspect_ratio must be positive, got {aspect_ratio}"

    indices = list(selected_landmarks or DEFAULT_SELECTED_LANDMARKS)
    assert right_eye_id in indices and left_eye_id in indices, (
        f"Landmarks {right_eye_id} and {left_eye_id} must exist in selected_landmarks"
    )
    idx_r = indices.index(right_eye_id)
    idx_l = indices.index(left_eye_id)
    assert idx_r < pts.shape[1] and idx_l < pts.shape[1]

    # y_isotropic = y_norm * (H / W) = y_norm / aspect_ratio
    pts[:, :, 1] *= np.float32(1.0 / aspect_ratio)

    # Re-normalize by the new inter-ocular distance (landmarks 33 and 263)
    iod = np.linalg.norm(pts[:, idx_l, :2] - pts[:, idx_r, :2], axis=1)
    scale = np.maximum(iod, 1e-4).astype(np.float32)
    pts /= scale[:, None, None]

    # Sanity check: inter-ocular distance after normalization is ~1.0 when eyes are distinct
    valid_iod = iod > 1e-3
    if np.any(valid_iod):
        new_iod = np.linalg.norm(pts[valid_iod, idx_l, :2] - pts[valid_iod, idx_r, :2], axis=1)
        assert np.allclose(new_iod, 1.0, atol=1e-3), "Inter-ocular re-normalization failed"
    return pts


def convert_npz_file(
    src_path: Path,
    dst_path: Path,
    target_fps: float = 15.0,
    aspect_ratio: float | None = None,
    source_name: str = "unknown",
    selected_landmarks: list[int] | None = None,
) -> dict[str, Any]:
    """Read one legacy .npz file, resample to target_fps, correct aspect ratio, and save v2 .npz."""
    src_path = Path(src_path)
    dst_path = Path(dst_path)
    assert src_path.is_file(), f"Source .npz not found: {src_path}"

    with np.load(src_path) as archive:
        required = {"timestamps_ms", "valid", "geo", "lm_sel"}
        missing = required - set(archive.files)
        assert not missing, f"Missing keys in {src_path}: {sorted(missing)}"
        resampled = {"timestamps_ms", "valid", "fps", "source_fps", "geo", "lm_sel", "d_yaw", "d_pitch"}
        extra = {k: archive[k] for k in archive.files if k not in resampled}  # legacy d_yaw/d_pitch bị tính lại
        out = resample_sequence_to_fps(
            timestamps_ms=archive["timestamps_ms"],
            geo=archive["geo"],
            lm_sel=archive["lm_sel"],
            valid=archive["valid"],
            target_fps=target_fps,
        )

    out["lm_sel"] = correct_aspect_ratio_and_renormalize(
        out["lm_sel"],
        aspect_ratio=aspect_ratio,
        source_name=source_name,
        selected_landmarks=selected_landmarks,
    )
    out["aspect_ratio_applied"] = np.float32(aspect_ratio) if aspect_ratio is not None else np.float32(np.nan)
    out.update(extra)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst_path, **out)
    return out


def convert_directory(
    input_dir: Path,
    output_dir: Path,
    target_fps: float = 15.0,
    aspect_ratios: dict[str, float | None] | None = None,
    segment_to_source: dict[str, str] | None = None,
) -> int:
    """Convert all .npz files under input_dir into output_dir."""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    ratios = aspect_ratios or {}
    seg_map = segment_to_source or {}
    files = sorted(input_dir.glob("*.npz"))
    if seg_map:  # có metadata: chỉ chuyển segment còn trong metadata (demo/bị loại không lọt vào features)
        files = [f for f in files if f.stem in seg_map]
    for src in files:
        source_name = seg_map.get(src.stem, "unknown")
        ar = ratios.get(source_name, None)
        convert_npz_file(
            src,
            output_dir / src.name,
            target_fps=target_fps,
            aspect_ratio=ar,
            source_name=source_name,
        )
    return len(files)


def _self_test() -> None:
    """Lightweight sanity test for 30 FPS -> 15 FPS resampling."""
    ts = np.arange(0, 31, dtype=np.int64) * 33  # ~30.3 FPS, ~1.0s
    geo = np.zeros((len(ts), 7), dtype=np.float32)
    geo[:, 4] = np.linspace(0.0, 10.0, len(ts), dtype=np.float32)  # yaw
    geo[:, 5] = np.linspace(-5.0, 5.0, len(ts), dtype=np.float32)  # pitch
    lm = np.zeros((len(ts), 35, 2), dtype=np.float32)
    lm[:, :, 0] = np.linspace(0.2, 0.8, len(ts), dtype=np.float32)[:, None]
    valid = np.ones(len(ts), dtype=bool)
    valid[10] = False

    res = resample_sequence_to_fps(ts, geo, lm, valid, target_fps=15.0)
    assert float(res["fps"]) == 15.0
    assert res["geo"].shape[1] == 7
    assert res["lm_sel"].shape[1:] == (35, 2)
    assert len(res["timestamps_ms"]) == len(res["valid"]) == len(res["d_yaw"])
    assert res["d_yaw"][0] == 0.0 and np.all(res["d_yaw"][1:] > 0.0)
    assert res["d_pitch"][0] == 0.0 and np.all(res["d_pitch"][1:] > 0.0)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = argparse.ArgumentParser(description="Resample legacy landmark .npz files to target FPS.")
    parser.add_argument("--input-dir", type=Path, help="Directory of legacy .npz files")
    parser.add_argument("--output-dir", type=Path, help="Output directory for v2 .npz files")
    parser.add_argument("--target-fps", type=float, default=15.0, help="Target uniform FPS (default: 15.0)")
    parser.add_argument(
        "--aspect-ratios-config",
        type=Path,
        default=Path("configs/aspect_ratios.yaml"),
        help="YAML mapping source -> W/H aspect ratio",
    )
    parser.add_argument("--metadata", type=Path, default=None,
                        help="metadata.csv (segment_id + source/source_zip) để biết mỗi segment thuộc nguồn nào")
    parser.add_argument("--aspect-ratio", action="append", default=[], metavar="SOURCE=W/H",
                        help="Ghi đè tỉ lệ khung hình, vd. --aspect-ratio 3MDAD=1.3333 (lặp được)")
    parser.add_argument("--self-test", action="store_true", help="Run built-in unit test and exit")
    args = parser.parse_args()

    if args.self_test:
        _self_test()
        print("make_npz_v2 self-test passed.")
        return

    if args.input_dir is None or args.output_dir is None:
        parser.error("--input-dir and --output-dir are required unless --self-test is set")

    ratios = load_aspect_ratios(args.aspect_ratios_config) if args.aspect_ratios_config.is_file() else {}
    for item in args.aspect_ratio:
        name, _, val = item.partition("=")
        assert name and val, f"--aspect-ratio cần dạng SOURCE=W/H, nhận {item!r}"
        ratios[name.strip()] = float(val)
    seg_map: dict[str, str] = {}
    if args.metadata is not None:
        import pandas as pd

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from dbm.data.datasets import infer_source_name

        meta = pd.read_csv(args.metadata)
        seg_map = {str(r["segment_id"]): infer_source_name(r) for r in meta.to_dict("records")}
    count = convert_directory(args.input_dir, args.output_dir, target_fps=args.target_fps,
                              aspect_ratios=ratios, segment_to_source=seg_map)
    names = [p.stem for p in args.input_dir.glob("*.npz") if not seg_map or p.stem in seg_map]
    missing = sorted({src for src in (seg_map.get(n, "unknown") for n in names) if ratios.get(src) is None})
    if missing:
        print(f"CẢNH BÁO: nguồn chưa có aspect ratio, KHÔNG hiệu chỉnh: {missing}. "
              "Hiệu chỉnh một phần làm các nguồn lệch phân bố nhau; hãy điền W/H thật hoặc để null cả nhóm.")
    print(f"Converted {count} .npz files to {args.target_fps:.1f} FPS in {args.output_dir}")


if __name__ == "__main__":
    main()
