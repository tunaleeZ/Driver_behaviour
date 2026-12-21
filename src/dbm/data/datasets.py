"""Torch datasets for per-segment landmark feature sequences."""

from __future__ import annotations

from collections import Counter
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import cv2
from torch.utils.data import Dataset

from dbm.data.sources import canonical_source
from dbm.data.sampling import cap_train_windows, compute_source_class_weights
from dbm.data.stats import normalize_features
from dbm.data.transforms import resize_frame
from dbm.data.windows import Window, make_windows
from dbm.labels import label_to_index

logger = logging.getLogger(__name__)


def infer_source_name(row: dict) -> str:
    """Canonical source of a metadata row (same keys as configs/aspect_ratios.yaml)."""
    for key in ("source", "source_dataset", "dataset", "source_zip"):
        name = canonical_source(row.get(key))
        if name != "unknown":
            return name
    sid = str(row.get("segment_id", ""))
    for prefix, name in (("SEG90", "3MDAD"), ("SEG80", "DSM"), ("SEG70", "VP"),
                         ("SEG92", "YawDD"), ("SEG93", "NTHU_DDD")):
        if sid.startswith(prefix):
            return name
    return "unknown"


def log_dropped_short_clips(dropped_counts: Counter, split: str, policy: str) -> None:
    """Log dropped short clips grouped by (source, label)."""
    assert isinstance(dropped_counts, Counter)
    if not dropped_counts:
        return
    total = sum(dropped_counts.values())
    parts = [f"({src}, {lbl})={cnt}" for (src, lbl), cnt in sorted(dropped_counts.items())]
    logger.info(
        "[%s] Dropped %d short clips (policy=%s): %s",
        split,
        total,
        policy,
        ", ".join(parts),
    )


def filter_windows_by_valid_ratio(
    windows: list[Window],
    valid: np.ndarray,
    window_size: int,
    min_valid_ratio: float = 0.5,
    valid_ratio_mode: str = "weight",
    source: str = "unknown",
    subject_id: str = "",
) -> tuple[list[Window], int]:
    """Keep windows with valid_ratio >= min_valid_ratio; optionally append valid_ratio channel."""
    assert 0.0 <= min_valid_ratio <= 1.0, f"Invalid min_valid_ratio: {min_valid_ratio}"
    assert valid_ratio_mode in {"weight", "channel", "none"}, f"Unknown valid_ratio_mode: {valid_ratio_mode}"
    valid_arr = np.asarray(valid, dtype=bool)
    kept: list[Window] = []
    dropped = 0
    for w in windows:
        sl = valid_arr[w.start : min(w.start + window_size, len(valid_arr))]
        ratio = float(sl.mean()) if len(sl) > 0 else 0.0
        if ratio < min_valid_ratio:
            dropped += 1
            continue
        vals = w.values
        if valid_ratio_mode == "channel":
            ratio_col = np.full((vals.shape[0], 1), ratio, dtype=vals.dtype)
            vals = np.concatenate([vals, ratio_col], axis=1)
        kept.append(
            Window(
                values=vals,
                segment_id=w.segment_id,
                label=w.label,
                start=w.start,
                padded=w.padded,
                mask=w.mask,
                valid_ratio=ratio,
                source=source,
                subject_id=subject_id,
            )
        )
    assert len(kept) + dropped == len(windows)
    return kept, dropped


def log_window_drop_rates(
    total_by_group: Counter,
    dropped_by_group: Counter,
    split: str,
    min_valid_ratio: float,
) -> dict[tuple[str, str], float]:
    """Print and log per-(source, label) window drop rate."""
    rates: dict[tuple[str, str], float] = {}
    lines = []
    for key in sorted(total_by_group.keys()):
        tot = total_by_group[key]
        drp = dropped_by_group.get(key, 0)
        rate = (drp / tot) if tot > 0 else 0.0
        rates[key] = rate
        lines.append(f"({key[0]}, {key[1]}): {drp}/{tot} ({rate * 100:.1f}%)")
    if lines:
        msg = f"[{split}] Window drop rate (min_valid_ratio={min_valid_ratio:.2f}): " + "; ".join(lines)
        logger.info(msg)
        print(msg)
    return rates


def log_segments_without_window(total: Counter, dropped: Counter, split: str) -> dict[str, dict[str, int]]:
    """Print, log and return per-label counts of segments that yield no valid window (never scored)."""
    counts = {label: {"dropped": dropped[label], "total": total[label]} for label in sorted(total)}
    if counts:
        msg = f"[{split}] Segments without any valid window: " + "; ".join(
            f"{label}: {c['dropped']}/{c['total']}" for label, c in counts.items())
        logger.info(msg)
        print(msg)
    return counts


FEATURE_COLUMNS = {"ear": (0,), "mar": (1,), "yaw": (4,), "pitch": (5,), "roll": (6,), "d_yaw": (7,), "d_pitch": (8,)}


def compose_features(data: dict, config: dict) -> np.ndarray:
    """Compose configured feature groups in temporal order."""
    geo = np.asarray(data["geo"], dtype=np.float32)
    # Stored geometry: ear_left, ear_right, ear, mar, yaw, pitch, roll.
    groups = {
        "ear": geo[:, 2:3], "mar": geo[:, 3:4], "yaw": geo[:, 4:5],
        "pitch": geo[:, 5:6], "roll": geo[:, 6:7],
        "d_yaw": _delta(geo[:, 4:5]), "d_pitch": _delta(geo[:, 5:6]),
    }
    lm = np.asarray(data["lm_sel"], dtype=np.float32)
    if "landmarks_xy" in config.get("groups", []):
        lm = _normalize_landmarks(lm, geo, config)
        groups["landmarks_xy"] = lm.reshape(len(lm), -1)
    selected = []
    for name in config.get("groups", []):
        if name not in groups:
            raise ValueError(f"Unknown or unavailable feature group: {name}")
        selected.append(groups[name])
    if not selected:
        raise ValueError("At least one feature group is required")
    return np.concatenate(selected, axis=1).astype(np.float32)


def _delta(values: np.ndarray) -> np.ndarray:
    result = np.zeros_like(values)
    result[1:] = values[1:] - values[:-1]
    return result


def _normalize_landmarks(lm: np.ndarray, geo: np.ndarray, config: dict) -> np.ndarray:
    """Translate, scale, and optionally roll-align selected landmark coordinates."""
    points = lm.copy()
    if points.shape[-1] < 2:
        raise ValueError("lm_sel must contain x/y coordinates")
    indices = list(config.get("selected_landmarks", []))
    def selected_index(landmark_id: int) -> int | None:
        try:
            return indices.index(landmark_id)
        except ValueError:
            return None
    origin_mode = config.get("normalization_origin", "nose")
    if origin_mode == "midpoint_eyes":
        left = selected_index(263); right = selected_index(33)
        if left is not None and right is not None:
            origin = (points[:, left, :2] + points[:, right, :2]) / 2.0
        else:
            origin = np.zeros((len(points), 2), dtype=points.dtype)
    else:
        nose = selected_index(1)
        origin = points[:, nose, :2] if nose is not None else np.zeros((len(points), 2), dtype=points.dtype)
    xy = points[:, :, :2] - origin[:, None, :]
    scale_mode = config.get("normalization_scale", "inter_ocular")
    if scale_mode == "inter_ocular":
        left = selected_index(263); right = selected_index(33)
        if left is not None and right is not None:
            scale = np.linalg.norm(points[:, left, :2] - points[:, right, :2], axis=1)
        else:
            scale = np.ones(len(points), dtype=points.dtype)
        xy /= np.maximum(scale, 1e-4)[:, None, None]
    elif scale_mode != "none":
        raise ValueError(f"Unknown landmark normalization scale: {scale_mode}")
    if config.get("normalize_roll", False):
        angle = np.deg2rad(geo[:, 6])
        cosine = np.cos(angle); sine = np.sin(angle)
        x = xy[:, :, 0].copy(); y = xy[:, :, 1].copy()
        xy[:, :, 0] = cosine[:, None] * x + sine[:, None] * y
        xy[:, :, 1] = -sine[:, None] * x + cosine[:, None] * y
    return xy


class GeoSequenceDataset(Dataset):
    """Build split-filtered windows from feature NPZ files."""

    def __init__(self, metadata: pd.DataFrame, splits: pd.DataFrame, feature_root: str | Path,
                 split: str, feature_config: dict, window_size: int = 30, stride: int = 15,
                 short_segment_policy: str = "drop", stats: dict | None = None):
        self.feature_root = Path(feature_root)
        self.stats = stats
        self.is_train = (split == "train")
        self.aug_noise = float(feature_config.get("aug_noise", 0.0))
        self.aug_shift = float(feature_config.get("aug_shift", 0.0))
        self.aug_scale = float(feature_config.get("aug_scale", 0.0))
        subject_splits = dict(zip(splits["subject_id"].astype(str), splits["split"].astype(str)))
        rows = metadata.copy()
        rows = rows[rows["quality"].astype(str).str.lower() != "bad"]
        rows = rows[rows["subject_id"].astype(str).map(subject_splits) == split]
        self.windows: list[Window] = []
        self.dropped_short_by_source_label: Counter = Counter()
        self.total_windows_by_source_label: Counter = Counter()
        self.dropped_invalid_by_source_label: Counter = Counter()
        segments_by_label: Counter = Counter()
        segments_without_window: Counter = Counter()
        min_valid_ratio = float(feature_config.get("min_valid_ratio", 0.5))
        valid_ratio_mode = str(feature_config.get("valid_ratio_mode", "weight"))
        for row in rows.to_dict("records"):
            path = self.feature_root / f"{row['segment_id']}.npz"
            if not path.is_file():
                raise FileNotFoundError(f"Missing landmark feature file: {path}")
            with np.load(path) as archive:
                data = {key: archive[key] for key in archive.files}
            values = compose_features(data, feature_config)
            if stats is not None:
                values = normalize_features(values, stats)
            src_name = infer_source_name(row)
            lbl_name = str(row["label"])
            subj_id = str(row["subject_id"])
            windows = make_windows(values, str(row["segment_id"]), label_to_index(lbl_name),
                                   window_size, stride, short_segment_policy)
            if not windows and len(values) < window_size:
                self.dropped_short_by_source_label[(src_name, lbl_name)] += 1
            self.total_windows_by_source_label[(src_name, lbl_name)] += len(windows)
            if "valid" in data:
                windows, n_dropped = filter_windows_by_valid_ratio(
                    windows,
                    data["valid"],
                    window_size=window_size,
                    min_valid_ratio=min_valid_ratio,
                    valid_ratio_mode=valid_ratio_mode,
                    source=src_name,
                    subject_id=subj_id,
                )
                self.dropped_invalid_by_source_label[(src_name, lbl_name)] += n_dropped
            else:
                windows = [
                    Window(w.values, w.segment_id, w.label, w.start, w.padded, w.mask, 1.0, src_name, subj_id)
                    for w in windows
                ]
            segments_by_label[lbl_name] += 1
            if not windows:
                segments_without_window[lbl_name] += 1
            self.windows.extend(windows)
        cap_sc = feature_config.get("train_cap_per_source_class", 300)
        cap_subj = feature_config.get("train_cap_per_subject", 100)
        self.windows = cap_train_windows(
            self.windows,
            split=split,
            max_per_source_class=int(cap_sc) if cap_sc is not None else None,
            max_per_subject=int(cap_subj) if cap_subj is not None else None,
            seed=int(feature_config.get("seed", 42)),
        )
        base_weights = [
            (w.valid_ratio if valid_ratio_mode == "weight" else 1.0) for w in self.windows
        ]
        if bool(feature_config.get("use_source_class_weights", False)) and self.is_train:
            sc_weights = compute_source_class_weights(self.windows, normalize_mean_one=True)
            self.sample_weights = [b * s for b, s in zip(base_weights, sc_weights)]
        else:
            self.sample_weights = base_weights
        log_dropped_short_clips(self.dropped_short_by_source_label, split, short_segment_policy)
        self.window_drop_rates = log_window_drop_rates(
            self.total_windows_by_source_label,
            self.dropped_invalid_by_source_label,
            split,
            min_valid_ratio,
        )
        self.segments_without_window = log_segments_without_window(segments_by_label, segments_without_window, split)

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, index: int):
        item = self.windows[index]
        vals = item.values.copy()
        if self.is_train and (self.aug_noise > 0 or self.aug_shift > 0 or self.aug_scale > 0):
            if self.aug_scale > 0:
                vals = vals * np.random.uniform(1.0 - self.aug_scale, 1.0 + self.aug_scale, size=(1, vals.shape[1])).astype(np.float32)
            if self.aug_shift > 0:
                vals = vals + np.random.normal(0.0, self.aug_shift, size=(1, vals.shape[1])).astype(np.float32)
            if self.aug_noise > 0:
                vals = vals + np.random.normal(0.0, self.aug_noise, size=vals.shape).astype(np.float32)
        return (torch.from_numpy(vals), torch.tensor(item.label, dtype=torch.long),
                item.segment_id, item.padded)


class FrameClipDataset(Dataset):
    """Build temporally consistent RGB clips from extracted segment frames."""

    def __init__(self, metadata: pd.DataFrame, splits: pd.DataFrame, frame_root: str | Path,
                 split: str, window_size: int = 16, stride: int = 8,
                 short_segment_policy: str = "pad", input_size: int = 112,
                 training: bool = False, augment: bool = True,
                 image_mean: tuple[float, float, float] | None = None,
                 image_std: tuple[float, float, float] | None = None):
        self.frame_root = Path(frame_root)
        self.input_size = int(input_size)
        self.window_size = int(window_size)
        self.training = bool(training)
        self.augment = bool(augment and training)
        self.image_mean = np.asarray(image_mean if image_mean is not None else (0.0, 0.0, 0.0), dtype=np.float32)
        self.image_std = np.asarray(image_std if image_std is not None else (1.0, 1.0, 1.0), dtype=np.float32)
        if self.input_size <= 0 or window_size <= 0 or stride <= 0:
            raise ValueError("input_size, window_size, and stride must be positive")
        subject_splits = dict(zip(splits.subject_id.astype(str), splits.split.astype(str)))
        rows = metadata[(metadata.quality.astype(str).str.lower() != "bad") &
                        (metadata.subject_id.astype(str).map(subject_splits) == split)]
        self.samples: list[tuple[str, int, list[Path], bool]] = []
        for row in rows.to_dict("records"):
            sid = str(row["segment_id"])
            directory = self.frame_root / sid
            frames = sorted(directory.glob("*.jpg"))
            if not frames:
                raise FileNotFoundError(f"No extracted JPG frames found for {sid}: {directory}")
            n = len(frames)
            if n < window_size:
                if short_segment_policy == "drop":
                    continue
                if short_segment_policy != "pad":
                    raise ValueError("short_segment_policy must be 'pad' or 'drop'")
                self.samples.append((sid, label_to_index(str(row["label"])), frames, True))
            else:
                for start in range(0, n - window_size + 1, stride):
                    self.samples.append((sid, label_to_index(str(row["label"])),
                                         frames[start:start + window_size], False))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sid, label, paths, padded = self.samples[index]
        images = []
        for path in paths:
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"Could not decode frame: {path}")
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            image = resize_frame(image, (128, 128), "letterbox")
            images.append(image)
        clip = np.stack(images)
        if padded:
            clip = np.concatenate((clip, np.repeat(clip[-1:],
                                   max(0, self.window_size - len(paths)), axis=0)), axis=0)
        if self.augment:
            clip = self._augment_clip(clip)
        else:
            size = self.input_size
            top = (clip.shape[1] - size) // 2
            left = (clip.shape[2] - size) // 2
            clip = clip[:, top:top + size, left:left + size]
        tensor = torch.from_numpy(clip.copy()).permute(0, 3, 1, 2).float().div_(255.0)
        mean = torch.as_tensor(self.image_mean)[None, :, None, None]
        std = torch.as_tensor(self.image_std)[None, :, None, None]
        tensor = (tensor - mean) / std.clamp_min(1e-6)
        return tensor, torch.tensor(label, dtype=torch.long), sid, padded

    def _augment_clip(self, clip: np.ndarray) -> np.ndarray:
        """Apply one crop, rotation, brightness, and contrast choice to all frames."""
        h, w = clip.shape[1:3]
        size = min(h, w)
        crop = int(np.random.randint(self.input_size, size + 1))
        top = int(np.random.randint(0, h - crop + 1))
        left = int(np.random.randint(0, w - crop + 1))
        angle = float(np.random.uniform(-5.0, 5.0))
        brightness = float(np.random.uniform(0.9, 1.1))
        contrast = float(np.random.uniform(0.9, 1.1))
        result = []
        for frame in clip:
            frame = frame[top:top + crop, left:left + crop]
            frame = cv2.resize(frame, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR)
            center = self.input_size / 2
            matrix = cv2.getRotationMatrix2D((center, center), angle, 1.0)
            frame = cv2.warpAffine(frame, matrix, (self.input_size, self.input_size), borderMode=cv2.BORDER_REFLECT_101)
            frame = np.clip((frame.astype(np.float32) - 127.5) * contrast + 127.5, 0, 255)
            frame = np.clip(frame * brightness, 0, 255).astype(np.uint8)
            result.append(frame)
        return np.stack(result)

