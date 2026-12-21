"""Unit tests for single-factor ablation configs and multi-seed mean±std aggregation."""

from __future__ import annotations

from pathlib import Path
import unittest

import yaml

from scripts.run_ablation_multiseed import (
    aggregate_multiseed_metrics,
    assert_single_factor_ablation,
)


class TestAblations(unittest.TestCase):
    def test_all_ablation_configs_change_strictly_one_factor(self) -> None:
        ab_dir = Path("configs/ablations")
        base_cfg = yaml.safe_load((ab_dir / "base.yaml").read_text(encoding="utf-8"))
        expected = {
            "aug_on.yaml": "feature_config",
            "num_layers_2.yaml": "num_layers",
            "dropout_04.yaml": "dropout",
            "weight_decay_0005.yaml": "weight_decay",
            "lr_0005.yaml": "lr",
        }
        for fname, expected_key in expected.items():
            vcfg = yaml.safe_load((ab_dir / fname).read_text(encoding="utf-8"))
            changed = assert_single_factor_ablation(base_cfg, vcfg)
            self.assertEqual(changed, expected_key)

    def test_aggregate_multiseed_metrics(self) -> None:
        agg = aggregate_multiseed_metrics([0.80, 0.82, 0.84])
        self.assertEqual(agg["n"], 3)
        self.assertAlmostEqual(agg["mean"], 0.82, places=4)
        self.assertAlmostEqual(agg["std"], 0.02, places=4)
        self.assertEqual(agg["formatted"], "0.8200 ± 0.0200")

    def test_geo7_config_matches_landmark_for_fair_comparison(self) -> None:
        lm_cfg = yaml.safe_load(Path("configs/models/landmark_lstm.yaml").read_text(encoding="utf-8"))
        geo7_cfg = yaml.safe_load(Path("configs/models/geo7_lstm.yaml").read_text(encoding="utf-8"))
        changed = assert_single_factor_ablation(lm_cfg, geo7_cfg)
        self.assertEqual(changed, "feature_config")
        self.assertEqual(geo7_cfg["feature_config"], "geo7")

        feat_cfg = yaml.safe_load(Path("configs/features.yaml").read_text(encoding="utf-8"))
        geo7_groups = feat_cfg["feature_configs"]["geo7"]["groups"]
        self.assertIn("yaw", geo7_groups)
        self.assertIn("pitch", geo7_groups)


if __name__ == "__main__":
    unittest.main()
