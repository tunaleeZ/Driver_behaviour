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


def test_demo_step2_finds_or_asks_for_video(tmp_path, monkeypatch) -> None:
    import json
    import os
    import sys
    import types

    nb = json.loads((ROOT / "notebooks/demo_video.ipynb").read_text(encoding="utf-8"))
    step2 = next(c["source"] for c in nb["cells"] if c["source"].startswith("#@title Bước 2"))
    asked = []
    files = types.SimpleNamespace(upload=lambda: asked.append(1) or {"moi.mp4": b""})
    monkeypatch.setitem(sys.modules, "google.colab", types.SimpleNamespace(files=files))
    monkeypatch.setitem(sys.modules, "IPython.display", types.SimpleNamespace(Video=lambda *a, **k: None, display=print))
    monkeypatch.setattr("subprocess.run", lambda *a, **k: None)
    monkeypatch.chdir(tmp_path)

    def run(code: str) -> str:
        scope: dict = {}
        exec(code.replace('"/content"', repr(str(tmp_path))), scope)
        return scope["video"].name

    for name in ("demo_final_a.mp4", "a_clean.mp4", "ghi_chu.txt"):
        (tmp_path / name).touch()
    assert run(step2) == "moi.mp4" and len(asked) == 1  # chỉ có file kết quả: phải hỏi video

    for i, name in enumerate(("cu.mp4", "a.MOV")):
        (tmp_path / name).touch()
        os.utime(tmp_path / name, (i + 1, i + 1))
    assert run(step2) == "a.MOV" and len(asked) == 1  # có sẵn: lấy video mới nhất
    assert run(step2.replace("tai_video_khac = False", "tai_video_khac = True")) == "moi.mp4" and len(asked) == 2
