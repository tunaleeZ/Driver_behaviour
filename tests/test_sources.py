"""canonical_source khớp tên nguồn dùng trong sampling/aspect_ratios."""

from __future__ import annotations

from dbm.data.datasets import infer_source_name
from dbm.data.sources import canonical_source


def test_canonical_source_names() -> None:
    cases = {"ft_3mdad_normal_npz.zip": "3MDAD", "ft_vp_phone_8_15_npz.zip": "VP", "ft_dsm_npz.zip": "DSM",
             "DSM(HDTV720)": "DSM", "YawDD Mirror": "YawDD", "NTHU-DDD (notdrowsy)": "NTHU_DDD",
             "DriverMVT": "DriverMVT", "ft_extra_normal_3src_npz.zip": "unknown", None: "unknown"}
    for raw, want in cases.items():
        assert canonical_source(raw) == want, raw
    assert infer_source_name({"source": "unknown", "source_zip": "ft_3mdad_npz.zip"}) == "3MDAD"
    assert infer_source_name({"segment_id": "SEG800012"}) == "DSM"
