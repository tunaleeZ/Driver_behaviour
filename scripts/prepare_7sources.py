"""Gộp 7 gói zip npz (legacy) -> OUT/legacy_npz + OUT/annotations/{metadata,splits}.csv.

Split lấy từ configs/subject_video_split_map.csv (nguồn chân lý, tạo bởi export_split_map.py);
subject/video demo bị loại hoàn toàn. Sau bước này chạy make_npz_v2.py rồi train_3class_7sources.py.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dbm.data.sources import canonical_source  # noqa: E402
from dbm.data.split_guard import (  # noqa: E402
    assert_no_video_leakage, canonical_video_name, load_excluded_demo_config, print_split_subject_counts,
)

ZIP_NAMES = [
    "preprocessed_dataset.zip", "ft_3mdad_npz.zip", "ft_dsm_npz.zip", "ft_vp_npz.zip",
    "ft_3mdad_normal_npz.zip", "ft_vp_phone_8_15_npz.zip", "ft_extra_normal_3src_npz.zip",
]
CLASSES = ("normal", "sleepy", "phone")


def build_metadata(meta: pd.DataFrame, split_map: pd.DataFrame, demo_videos: set[str],
                   demo_subjects: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Làm sạch metadata và gán split/source theo split map. Trả (metadata, splits)."""
    meta = meta.copy()
    for col in ("segment_id", "subject_id"):
        meta[col] = meta[col].astype(str).str.strip()
    meta["label"] = meta["label"].astype(str).str.strip().str.lower()
    if "quality" not in meta.columns:
        meta["quality"] = "good"
    meta["quality"] = meta["quality"].fillna("good").astype(str)
    if "source_video" not in meta.columns:
        meta["source_video"] = meta["video_name"] if "video_name" in meta.columns else meta["segment_id"]
    meta["source_video"] = meta["source_video"].astype(str)
    meta = meta[meta["label"].isin(CLASSES) & (meta["quality"].str.lower() != "bad")]
    meta = meta.drop_duplicates(subset=["segment_id"], keep="last").reset_index(drop=True)

    by_subject = split_map.drop_duplicates("subject_id").set_index("subject_id")
    unknown = sorted(set(meta["subject_id"]) - set(by_subject.index))
    assert not unknown, f"{len(unknown)} subject chưa có trong split map: {unknown[:10]}"
    meta["split"] = meta["subject_id"].map(by_subject["split"]).str.lower()
    meta["source"] = meta["subject_id"].map(by_subject["source"])
    if "source_zip" in meta.columns:  # nguồn dự phòng nếu split map ghi unknown
        fallback = meta["source_zip"].map(canonical_source)
        meta["source"] = meta["source"].where(meta["source"] != "unknown", fallback)

    norm_vid = meta["source_video"].map(canonical_video_name)
    is_demo = (meta["split"] == "demo") | meta["subject_id"].isin(demo_subjects) | norm_vid.isin(demo_videos)
    if is_demo.any():
        print(f"Loại {int(is_demo.sum())} segment demo/unseen: {sorted(meta.loc[is_demo, 'subject_id'].unique())}")
    meta = meta[~is_demo].reset_index(drop=True)
    assert set(meta["split"]) <= {"train", "val", "test"}, f"split lạ: {set(meta['split'])}"

    splits = meta[["segment_id", "subject_id", "source_video", "split"]].copy()
    # ten video 3MDAD (AC1...) trung giua cac nguoi: kiem tra theo subject/video
    chk = splits.assign(source_video=splits['subject_id'] + '__' + splits['source_video'].str.replace('/', '__').str.replace(chr(92), '__'))
    assert_no_video_leakage(chk, demo_videos, demo_subjects)
    print_split_subject_counts(splits)
    return meta.drop(columns=["split"]), splits


def unzip_and_merge(zip_dir: Path, out: Path, zip_names: list[str]) -> pd.DataFrame:
    npz_dir = out / "legacy_npz"
    npz_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for name in zip_names:
        zp = zip_dir / name
        assert zp.is_file(), f"Thiếu file zip: {zp}"
        tmp = out / "_unzip" / zp.stem
        shutil.rmtree(tmp, ignore_errors=True)
        with zipfile.ZipFile(zp) as zf:
            zf.extractall(tmp)
        n = 0
        for p in tmp.rglob("*.npz"):
            shutil.copy2(p, npz_dir / p.name)
            n += 1
        csvs = sorted(tmp.rglob("metadata*.csv"))
        assert csvs, f"Không thấy metadata*.csv trong {name}"
        df = pd.read_csv(csvs[0])
        df["source_zip"] = name
        frames.append(df)
        print(f"{name:32s} rows={len(df):4d} npz={n:4d}")
        shutil.rmtree(tmp, ignore_errors=True)
    shutil.rmtree(out / "_unzip", ignore_errors=True)
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--zip-dir", type=Path, required=True, help="Thư mục chứa 7 file .zip")
    ap.add_argument("--out", type=Path, required=True, help="Dataset root đầu ra (vd. /content/ft_data_3lop)")
    ap.add_argument("--split-map", type=Path, default=root / "configs/subject_video_split_map.csv")
    ap.add_argument("--demo-config", type=Path, default=root / "configs/excluded_demo_videos.yaml")
    ap.add_argument("--zips", nargs="+", default=ZIP_NAMES)
    a = ap.parse_args()

    meta = unzip_and_merge(a.zip_dir, a.out, a.zips)
    split_map = pd.read_csv(a.split_map)
    demo_videos, demo_subjects = load_excluded_demo_config(a.demo_config)
    meta, splits = build_metadata(meta, split_map, demo_videos, demo_subjects)
    have = {p.stem for p in (a.out / "legacy_npz").glob("*.npz")}
    missing = sorted(set(meta["segment_id"]) - have)
    assert not missing, f"{len(missing)} segment thiếu .npz: {missing[:10]}"

    ann = a.out / "annotations"
    ann.mkdir(parents=True, exist_ok=True)
    meta.to_csv(ann / "metadata.csv", index=False)
    splits.to_csv(ann / "splits.csv", index=False)
    shutil.copy2(a.split_map, ann / "subject_video_split_map.csv")
    print(f"OK: {len(meta)} segments, {meta['subject_id'].nunique()} subjects -> {ann}")
    print(meta.groupby(["source", "label"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
