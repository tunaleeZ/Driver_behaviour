"""Notebook Colab hợp lệ và chỉ gọi script có thật."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_colab_notebook_is_valid_and_references_existing_scripts() -> None:
    import json
    import re

    nb = json.loads((ROOT / "notebooks/colab_3class_7sources.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    code = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert all(c["outputs"] == [] for c in nb["cells"] if c["cell_type"] == "code")
    scripts = re.findall(r"scripts/(\w+\.py)", code)
    assert {"prepare_7sources.py", "make_npz_v2.py", "train_3class_7sources.py"} <= set(scripts)
    assert all((ROOT / "scripts" / s).is_file() for s in scripts)


def test_demo_notebook_and_bundled_model() -> None:
    import json

    import torch

    nb = json.loads((ROOT / "notebooks/demo_video.ipynb").read_text(encoding="utf-8"))
    code = "\n".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code")
    assert "scripts/infer_hybrid_demo.py --video" in code and "drive.mount" not in code

    model_dir = ROOT / "models/landmark_1s_ema_s42"
    ckpt = torch.load(model_dir / "best.pt", map_location="cpu", weights_only=False)
    stats = json.loads((model_dir / "stats.json").read_text(encoding="utf-8"))
    assert ckpt["config"]["window_size"] == 15 and ckpt["model"]["classifier.weight"].shape[0] == 3
    assert len(stats["mean"]) == ckpt["input_dim"]


def test_demo_default_video_is_in_repo_and_missing_path_is_reported() -> None:
    import json
    import re

    import pytest

    nb = json.loads((ROOT / "notebooks/demo_video.ipynb").read_text(encoding="utf-8"))
    step2 = next(c["source"] for c in nb["cells"] if c["source"].startswith("# 2."))
    path = re.search(r'VIDEO_PATH = "/content/Driver_behaviour/(.+?)"', step2).group(1)
    assert (ROOT / path).is_file()

    check = step2[step2.index("if not os.path"):step2.index("print(")]
    with pytest.raises(FileNotFoundError):
        exec(check, {"os": __import__("os"), "VIDEO_PATH": "/khong/co.mp4"})


def test_train_notebook_uses_existing_scripts_and_variant() -> None:
    import json
    import re

    from scripts.run_experiments_3class import VARIANTS

    nb = json.loads((ROOT / "notebooks/train_colab.ipynb").read_text(encoding="utf-8"))
    code = "\n".join(c["source"] for c in nb["cells"] if c["cell_type"] == "code")
    assert all((ROOT / "scripts" / s).is_file() for s in re.findall(r"scripts/(\w+\.py)", code))
    variant = re.search(r"--variant (\w+)", code).group(1)
    assert variant in VARIANTS and f"landmark_3lop_v1_bigdata_{variant}_s" in code
    assert "drive.mount" not in code
    dataset = re.search(r"/content/Driver_behaviour/(dataset/\S+\.zip)", code).group(1)
    assert (ROOT / dataset).is_file()
