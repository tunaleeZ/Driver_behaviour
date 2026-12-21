"""Multi-seed single-factor ablation runner reporting mean ± std on validation."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Sequence

import yaml


def diff_configs(base_cfg: dict, variant_cfg: dict) -> dict[str, tuple[object, object]]:
    """Return keys where variant_cfg differs from base_cfg."""
    all_keys = set(base_cfg.keys()) | set(variant_cfg.keys())
    return {
        k: (base_cfg.get(k), variant_cfg.get(k))
        for k in sorted(all_keys)
        if base_cfg.get(k) != variant_cfg.get(k)
    }


def assert_single_factor_ablation(base_cfg: dict, variant_cfg: dict) -> str:
    """Assert variant_cfg changes strictly one hyperparameter vs base_cfg."""
    diffs = diff_configs(base_cfg, variant_cfg)
    assert len(diffs) == 1, f"Expected strictly 1 changed factor, got {len(diffs)}: {diffs}"
    return next(iter(diffs.keys()))


def aggregate_multiseed_metrics(values: Sequence[float]) -> dict[str, float | str]:
    """Compute mean, sample std (0.0 if n==1), and formatted 'mean ± std' string."""
    vals = [float(v) for v in values]
    assert len(vals) > 0, "values must not be empty"
    mean = sum(vals) / len(vals)
    if len(vals) > 1:
        var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
        std = math.sqrt(var)
    else:
        std = 0.0
    return {
        "n": len(vals),
        "mean": round(mean, 4),
        "std": round(std, 4),
        "formatted": f"{mean:.4f} ± {std:.4f}",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run single-factor ablations over multiple seeds.")
    parser.add_argument("--configs-dir", type=Path, default=Path("configs/ablations"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 2024])
    parser.add_argument("--data-root", type=Path, help="Dataset root for dbm.train/dbm.evaluate")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/ablations"))
    parser.add_argument("--dry-run", action="store_true", help="Validate configs & print plan without training")
    args = parser.parse_args()

    base_path = args.configs_dir / "base.yaml"
    assert base_path.is_file(), f"Missing base ablation config: {base_path}"
    base_cfg = yaml.safe_load(base_path.read_text(encoding="utf-8"))

    variant_paths = sorted(p for p in args.configs_dir.glob("*.yaml") if p.name != "base.yaml")
    plan = [("base", base_path, "baseline")]
    for vp in variant_paths:
        vcfg = yaml.safe_load(vp.read_text(encoding="utf-8"))
        changed_key = assert_single_factor_ablation(base_cfg, vcfg)
        plan.append((vp.stem, vp, f"{changed_key}={vcfg[changed_key]}"))

    if args.dry_run:
        for name, vp, desc in plan:
            print(f"[DRY-RUN] {name:20s} | {desc:35s} | seeds={args.seeds} | {vp}")
        return

    assert args.data_root is not None, "--data-root is required unless --dry-run is set"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, vp, desc in plan:
        cfg_template = yaml.safe_load(vp.read_text(encoding="utf-8"))
        val_f1s = []
        for seed in args.seeds:
            cfg = copy.deepcopy(cfg_template)
            cfg["seed"] = int(seed)
            run_name = f"ablation_{name}_s{seed}"
            tmp_cfg = args.output_dir / f"{run_name}.yaml"
            tmp_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            subprocess.run(
                [sys.executable, "-m", "dbm.train", "--root", str(args.data_root), "--config", str(tmp_cfg), "--run-name", run_name],
                check=True,
            )
            val_json = Path("outputs") / run_name / "val_results.json"
            if val_json.is_file():
                res = json.loads(val_json.read_text(encoding="utf-8"))
                val_f1s.append(float(res["segment"]["macro_f1"]))
        summary[name] = {
            "change": desc,
            "seeds": list(args.seeds),
            "val_segment_macro_f1": aggregate_multiseed_metrics(val_f1s) if val_f1s else None,
        }
    out_file = args.output_dir / "ablation_multiseed_summary.json"
    out_file.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
