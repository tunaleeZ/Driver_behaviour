"""Chuyển audit CSV (cột split_seed42, videos) thành configs/subject_video_split_map.csv.

Đầu ra: subject_id, source_video, split, source  (mỗi video một dòng; split ``demo`` cho video demo).
Dùng: python scripts/export_split_map.py --audit data-audit/subject_video_split_map.csv
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dbm.data.sources import canonical_source  # noqa: E402
from dbm.data.split_guard import canonical_video_name, load_excluded_demo_config  # noqa: E402


def export(audit_csv: Path, out_csv: Path, demo_cfg: Path) -> pd.DataFrame:
    demo_videos, demo_subjects = load_excluded_demo_config(demo_cfg)
    audit = pd.read_csv(audit_csv)
    rows = []
    for rec in audit.to_dict("records"):
        subj = str(rec["subject_id"]).strip()
        split = str(rec["split_seed42"]).strip().lower()
        assert split in {"train", "val", "test"}, f"{subj}: split lạ {split!r}"
        entries = [re.sub(r"\(.*?\)", "", e).strip() for e in str(rec["videos"]).split(";")]
        # Tên không có đuôi file (AC1, S01_A12...) không duy nhất giữa các subject -> gắn tiền tố subject.
        vids = [canonical_video_name(e) if "." in Path(e).name else f"{subj.lower()}__{canonical_video_name(e)}"
                for e in entries if e and not e.startswith("(no video")]
        vids = vids or [f"{subj.lower()}_novideo"]  # NTHU/YawDD không có tên video: dùng subject làm khoá
        if subj in demo_subjects or any(v in demo_videos for v in vids):
            split = "demo"
        for v in vids:
            rows.append({"subject_id": subj, "source_video": v, "split": split,
                         "source": canonical_source(rec["source"])})
    out = pd.DataFrame(rows).drop_duplicates()
    assert (out.groupby("subject_id")["split"].nunique() == 1).all(), "một subject có nhiều split"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("configs/subject_video_split_map.csv"))
    ap.add_argument("--demo-config", type=Path, default=Path("configs/excluded_demo_videos.yaml"))
    a = ap.parse_args()
    out = export(a.audit, a.out, a.demo_config)
    per_subj = out.drop_duplicates("subject_id")
    print(per_subj["split"].value_counts().to_dict(), "| unknown source:", int((per_subj["source"] == "unknown").sum()))


if __name__ == "__main__":
    main()
