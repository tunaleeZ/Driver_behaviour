"""Train-only window capping by (source, class) and subject, plus 1/n(source, class) weights."""

from __future__ import annotations

from collections import Counter
import random
from typing import Sequence, TypeVar

T = TypeVar("T")


def cap_train_windows(
    windows: Sequence[T],
    split: str,
    max_per_source_class: int | None = 300,
    max_per_subject: int | None = 100,
    seed: int = 42,
) -> list[T]:
    """Cap window counts ONLY on the train split by (source, label) and subject_id.

    Val and test splits are returned unmodified.
    """
    items = list(windows)
    if split != "train":
        return items
    if max_per_source_class is not None:
        assert max_per_source_class > 0, f"max_per_source_class must be > 0, got {max_per_source_class}"
    if max_per_subject is not None:
        assert max_per_subject > 0, f"max_per_subject must be > 0, got {max_per_subject}"
    if max_per_source_class is None and max_per_subject is None:
        return items

    indices = list(range(len(items)))
    rng = random.Random(seed)
    rng.shuffle(indices)

    sc_counts: Counter = Counter()
    subj_counts: Counter = Counter()
    kept_indices: list[int] = []

    for idx in indices:
        w = items[idx]
        sc_key = (getattr(w, "source", "unknown"), getattr(w, "label", -1))
        subj_id = getattr(w, "subject_id", "")
        subj_key = (subj_id, getattr(w, "label", -1)) if subj_id else ""  # cap theo (nguoi, lop)
        if max_per_source_class is not None and sc_counts[sc_key] >= max_per_source_class:
            continue
        if max_per_subject is not None and subj_key and subj_counts[subj_key] >= max_per_subject:
            continue
        sc_counts[sc_key] += 1
        if subj_key:
            subj_counts[subj_key] += 1
        kept_indices.append(idx)

    kept_indices.sort()
    kept = [items[i] for i in kept_indices]

    if max_per_source_class is not None:
        assert all(c <= max_per_source_class for c in sc_counts.values())
    if max_per_subject is not None:
        assert all(c <= max_per_subject for c in subj_counts.values())
    return kept


def compute_source_class_weights(
    windows: Sequence[object],
    normalize_mean_one: bool = False,
) -> list[float]:
    """Compute inverse-frequency sample weights 1 / n(source, class)."""
    if not windows:
        return []
    counts = Counter((getattr(w, "source", "unknown"), getattr(w, "label", -1)) for w in windows)
    weights = [1.0 / counts[(getattr(w, "source", "unknown"), getattr(w, "label", -1))] for w in windows]
    if normalize_mean_one:
        mean_w = sum(weights) / len(weights)
        assert mean_w > 0.0
        weights = [w / mean_w for w in weights]
    assert len(weights) == len(windows)
    assert all(w > 0.0 for w in weights)
    return weights
