"""Leakage guards and single-source-of-truth split map (subject_video_split_map.csv)."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import yaml


def canonical_video_name(value: str | None) -> str:
    """Normalize a source_video field to a lowercase filename."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return ""
    return Path(text.replace("\\", "/")).name.lower()


def load_excluded_demo_config(config_path: Path | str) -> tuple[set[str], set[str]]:
    """Load reserved demo videos and subjects from YAML."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    vids = {canonical_video_name(v) for v in cfg.get("demo_videos", []) if canonical_video_name(v)}
    subjs = {str(s).strip() for s in cfg.get("demo_subjects", []) if str(s).strip()}
    return vids, subjs


def _to_records(rows: object) -> list[dict]:
    if hasattr(rows, "to_dict"):
        return rows.to_dict("records")  # pandas DataFrame
    return list(rows)  # type: ignore[arg-type]


def exclude_videos_from_train(
    rows: Iterable[dict],
    excluded_videos: Iterable[str] = ("P1042751_720.mp4",),
    excluded_subjects: Iterable[str] = ("DSM_S94",),
) -> tuple[list[dict], list[dict]]:
    """Filter out reserved demo/holdout videos and subjects from a list of metadata rows."""
    bad_vids = {canonical_video_name(v) for v in excluded_videos if canonical_video_name(v)}
    bad_subjs = {str(s).strip() for s in excluded_subjects if str(s).strip()}
    kept, removed = [], []
    for row in _to_records(rows):
        vid = canonical_video_name(row.get("source_video"))
        subj = str(row.get("subject_id", "")).strip()
        if (vid and vid in bad_vids) or (subj and subj in bad_subjs):
            removed.append(row)
        else:
            kept.append(row)
    assert len(kept) + len(removed) == len(_to_records(rows))
    return kept, removed


def load_subject_video_split_map(csv_path: Path | str) -> dict[str, str]:
    """Load subject_video_split_map.csv as single source of truth (subject_id -> split)."""
    path = Path(csv_path)
    assert path.is_file(), f"Split map not found: {path}"
    subject_to_split: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames is not None
        required = {"subject_id", "source_video", "split"}
        missing = required - set(reader.fieldnames)
        assert not missing, f"subject_video_split_map.csv missing columns: {sorted(missing)}"
        for row in reader:
            subj = str(row["subject_id"]).strip()
            split = str(row["split"]).strip().lower()
            assert split in {"train", "val", "test", "demo", "excluded"}, f"Invalid split {split!r}"
            if subj in subject_to_split:
                assert subject_to_split[subj] == split, (
                    f"Conflicting split for subject_id={subj!r}: {subject_to_split[subj]} vs {split}"
                )
            subject_to_split[subj] = split
    return subject_to_split


def write_subject_video_split_map(rows: Iterable[dict], csv_path: Path | str) -> Path:
    """Write canonical subject_video_split_map.csv."""
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = _to_records(rows)
    seen: set[tuple[str, str, str]] = set()
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["subject_id", "source_video", "split"])
        writer.writeheader()
        for row in records:
            key = (
                str(row.get("subject_id", "")).strip(),
                canonical_video_name(row.get("source_video")),
                str(row.get("split", "")).strip().lower(),
            )
            if key not in seen:
                seen.add(key)
                writer.writerow({"subject_id": key[0], "source_video": key[1], "split": key[2]})
    return path


def assert_no_video_leakage(
    rows: Iterable[dict],
    demo_videos: Iterable[str] = ("P1042751_720.mp4",),
    demo_subjects: Iterable[str] = ("DSM_S94",),
) -> None:
    """Assert that no test/val/demo source_video or subject_id leaks into train."""
    records = _to_records(rows)
    split_videos: dict[str, set[str]] = defaultdict(set)
    split_subjects: dict[str, set[str]] = defaultdict(set)
    split_keys: dict[str, set[str]] = defaultdict(set)

    for row in records:
        sp = str(row.get("split", "")).strip().lower()
        vid = canonical_video_name(row.get("source_video"))
        subj = str(row.get("subject_id", "")).strip()
        if vid:
            split_videos[sp].add(vid)
            # ten file trung giua nguoi (3MDAD AC1): so khop theo subject + duong dan day du
            full = str(row.get("source_video")).replace("\\", "/").lower()
            split_keys[sp].add(full)
        if subj:
            split_subjects[sp].add(subj)

    reserved_vids = {canonical_video_name(v) for v in demo_videos if canonical_video_name(v)}
    reserved_subjs = {str(s).strip() for s in demo_subjects if str(s).strip()}

    train_vids = split_videos["train"]
    test_vids = split_videos["test"]
    val_vids = split_videos["val"]

    leak_test = split_keys["train"] & split_keys["test"]
    assert not leak_test, f"Video leakage between train and test: {sorted(leak_test)}"
    leak_val = split_keys["train"] & split_keys["val"]
    assert not leak_val, f"Video leakage between train and val: {sorted(leak_val)}"
    leak_demo = train_vids & reserved_vids
    assert not leak_demo, f"Demo video leaked into train: {sorted(leak_demo)}"

    leak_subj_test = split_subjects["train"] & split_subjects["test"]
    assert not leak_subj_test, f"Subject leakage between train and test: {sorted(leak_subj_test)}"
    leak_subj_val = split_subjects["train"] & split_subjects["val"]
    assert not leak_subj_val, f"Subject leakage between train and val: {sorted(leak_subj_val)}"
    leak_subj_demo = split_subjects["train"] & reserved_subjs
    assert not leak_subj_demo, f"Demo subject leaked into train: {sorted(leak_subj_demo)}"


def print_split_subject_counts(rows: Iterable[dict]) -> dict[str, int]:
    """Print and return unique subject count per split."""
    by_split: dict[str, set[str]] = defaultdict(set)
    for row in _to_records(rows):
        sp = str(row.get("split", "")).strip().lower()
        subj = str(row.get("subject_id", "")).strip()
        if subj:
            by_split[sp].add(subj)
    counts = {sp: len(subjs) for sp, subjs in sorted(by_split.items())}
    summary = ", ".join(f"{sp}={cnt}" for sp, cnt in counts.items())
    print(f"[Split Subjects] {summary}")
    return counts
