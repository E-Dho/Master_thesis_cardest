"""Diagnostic POL configs (2026-12-02): each differs from the seed-0 gated main only in the
recipe switches under test, and the old-recipe config equals the earlier evaluated model's
config apart from prefetch, the learned-gpu runtime and the output directory."""

from __future__ import annotations

import copy
import unittest
from pathlib import Path

from model.src.config import load_simple_yaml, validate_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
MAIN = CONFIGS / "pol_main_log_width_gate_seed0.yaml"
OLD = CONFIGS / "pol_50m_traj_dedup_single_anchor_mbr_segments_first_20k.yaml"


def _load(path: Path) -> dict:
    config = load_simple_yaml(str(path))
    validate_config(config)
    return config


def _expected(gate: bool, rare: bool, name: str) -> dict:
    config = copy.deepcopy(_load(MAIN))
    if not gate:
        config["predicate_generation"].pop("log_width_gate")
    config["rare_support"]["enabled"] = rare
    config["rare_auxiliary"]["enabled"] = rare
    config["logging"]["output_directory"] = f"model/runs/{name}"
    return config


class PolDiagnosticConfigTest(unittest.TestCase):
    def test_each_config_changes_only_its_switches(self) -> None:
        for name, gate, rare in (("pol_diag_old_recipe_seed0", False, True),
                                 ("pol_diag_gate_off_rare_off_seed0", False, False),
                                 ("pol_diag_gate_on_rare_on_seed0", True, True)):
            self.assertEqual(_load(CONFIGS / f"{name}.yaml"), _expected(gate, rare, name), name)

    def test_old_recipe_equals_the_evaluated_model_config(self) -> None:
        diag = _load(CONFIGS / "pol_diag_old_recipe_seed0.yaml")
        old = _load(OLD)
        for config in (diag, old):
            config["logging"].pop("output_directory")
            config["training"].pop("prefetch_workers", None)
            config.pop("runtime", None)
        self.assertEqual(diag, old)


if __name__ == "__main__":
    unittest.main()
