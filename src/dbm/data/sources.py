"""Canonical dataset-source names, shared by sampling caps and configs/aspect_ratios.yaml."""

from __future__ import annotations

import re

# Thứ tự quan trọng: chuỗi cụ thể trước chuỗi chung.
_SUBSTRING_RULES = (
    ("drivermvt", "DriverMVT"), ("nitymed", "NITYMED"), ("3mdad", "3MDAD"),
    ("yawdd", "YawDD"), ("nthu", "NTHU_DDD"), ("dsm", "DSM"), ("preprocessed", "preprocessed_dataset"),
)


def canonical_source(value: object) -> str:
    """Map a zip name / audit label / SEG prefix to the key used in configs/aspect_ratios.yaml.

    Examples: ``ft_3mdad_normal_npz.zip`` -> ``3MDAD``; ``DSM(HDTV720)`` -> ``DSM``;
    ``ft_vp_phone_8_15_npz.zip`` -> ``VP``. Unrecognised names return ``"unknown"``.
    """
    text = str(value or "").strip().lower()
    if not text or text == "nan":
        return "unknown"
    squashed = re.sub(r"[^a-z0-9]", "", text)
    for needle, name in _SUBSTRING_RULES:
        if needle in squashed:
            return name
    if "vp" in re.split(r"[^a-z0-9]+", text):
        return "VP"
    return "unknown"
