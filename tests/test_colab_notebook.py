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
