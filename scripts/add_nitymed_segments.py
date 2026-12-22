"""Bỏ các đoạn sleepy gán sai nhãn (mắt mở) và thêm đoạn NITYMED (nguồn DSM) vào một DATA đã chuẩn bị.

- configs/mislabeled_segments.csv: đoạn "sleepy" gốc có mắt nhắm < 0.4 s -> bỏ khỏi mọi split.
- configs/nitymed_extra_segments.csv: đoạn mới. split=train -> thêm vào train; split=awake_val/awake_test
  (người val/test lúc tỉnh táo) -> DATA/awake_check, chỉ để đo tỉ lệ báo nhầm, KHÔNG trộn vào val/test.

Chạy sau make_npz_v2.py. Video tải từ Kaggle nikospetrellis/nitymed (CC BY-ND 4.0: trích dẫn, không đăng lại dữ liệu).
  python scripts/add_nitymed_segments.py --data-root DATA --video-dir DATA/nitymed
"""
from __future__ import annotations

import argparse
import io
import sys
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO / "src"), str(REPO)]
from scripts.make_npz_v2 import convert_npz_file  # noqa: E402

KAGGLE = "https://www.kaggle.com/api/v1/datasets"
REF = "nikospetrellis/nitymed"


def download(videos: set[str], video_dir: Path) -> None:
    missing = {v for v in videos if not (video_dir / v).is_file()}
    if not missing:
        return
    video_dir.mkdir(parents=True, exist_ok=True)
    listing = pd.read_json(io.BytesIO(urllib.request.urlopen(f"{KAGGLE}/list/{REF}?pageSize=200", timeout=60).read()),
                           typ="series")["datasetFiles"]
    paths = {f["name"].rsplit("/", 1)[-1]: f["name"] for f in listing}
    for v in sorted(missing):
        data = urllib.request.urlopen(f"{KAGGLE}/download/{REF}/{urllib.parse.quote(paths[v], safe='')}", timeout=300).read()
        if data[:2] == b"PK":  # Kaggle nén từng file
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                data = z.read(z.namelist()[0])
        assert data[4:8] == b"ftyp", f"{v}: không phải mp4"
        (video_dir / v).write_bytes(data)
        print("Đã tải", v, flush=True)


def apply_segments(data_root: Path, extra: pd.DataFrame, bad_ids: set[str], landmarks: dict[str, dict]) -> None:
    """landmarks: tên video -> kết quả extract_from_video của cả video."""
    ann = data_root / "annotations"
    meta, splits = pd.read_csv(ann / "metadata.csv"), pd.read_csv(ann / "splits.csv")
    drop = bad_ids | set(extra["segment_id"])  # chạy lại không nhân đôi
    meta, splits = (x[~x["segment_id"].isin(drop)] for x in (meta, splits))
    held_out = set(splits.loc[splits["split"] != "train", "subject_id"])
    train = extra[extra["split"] == "train"]
    assert not held_out & set(train["subject_id"]), "người val/test/demo không được vào train"

    raw = data_root / "nitymed_npz"
    raw.mkdir(exist_ok=True)
    for r in extra.itertuples():
        full = landmarks[r.video]
        cut = {k: full[k][r.start_frame:r.end_frame] for k in ("timestamps_ms", "valid", "geo", "lm_sel")}
        cut["timestamps_ms"] = cut["timestamps_ms"] - cut["timestamps_ms"][0]
        np.savez(raw / f"{r.segment_id}.npz", **cut)
        convert_npz_file(raw / f"{r.segment_id}.npz", data_root / f"features/landmarks/{r.segment_id}.npz")

    rows = extra.assign(source="DSM", source_video="dsm/" + extra["video"], quality="good", source_zip="nitymed_extra")
    cols = ["segment_id", "subject_id", "source_video", "split"]
    is_train = rows["split"] == "train"
    pd.concat([meta, rows.loc[is_train].drop(columns=["split", "video"])]).to_csv(ann / "metadata.csv", index=False)
    pd.concat([splits, rows.loc[is_train, cols]]).to_csv(ann / "splits.csv", index=False)
    awake = rows.loc[~is_train].assign(split=lambda x: x["split"].str.removeprefix("awake_"))
    check = data_root / "awake_check/annotations"
    check.mkdir(parents=True, exist_ok=True)
    awake.drop(columns=["split", "video"]).to_csv(check / "metadata.csv", index=False)
    awake[cols].to_csv(check / "splits.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--video-dir", type=Path, required=True, help="Nơi chứa/tải video; landmark cả video được lưu cạnh đó")
    a = ap.parse_args()
    extra = pd.read_csv(REPO / "configs/nitymed_extra_segments.csv")
    bad_ids = set(pd.read_csv(REPO / "configs/mislabeled_segments.csv")["segment_id"])
    videos = sorted(extra["video"].unique())
    landmarks = {}
    for v in videos:
        cache = a.video_dir / f"{Path(v).stem}.npz"
        if not cache.is_file():
            from dbm.features.mediapipe_extractor import MediaPipeFaceExtractor

            download({v}, a.video_dir)
            result = MediaPipeFaceExtractor().extract_from_video(a.video_dir / v)
            np.savez(cache, **result)
            print("Đã trích", v, flush=True)
        with np.load(cache) as z:
            landmarks[v] = {k: z[k] for k in z.files}
    apply_segments(a.data_root, extra, bad_ids, landmarks)
    print(f"Bỏ {len(bad_ids)} đoạn sai nhãn; thêm {extra.groupby(['split', 'label']).size().to_dict()}")


if __name__ == "__main__":
    main()
