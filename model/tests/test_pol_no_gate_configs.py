"""Gate-free POL mains and ablations (decided 2026-12-03): each is its gated config with only
predicate_generation.log_width_gate removed and the output directory renamed."""

from __future__ import annotations

import unittest
from pathlib import Path

from model.src.config import load_simple_yaml, validate_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PAIRS = [(f"pol_main_log_width_gate_seed{s}", f"pol_main_no_gate_seed{s}") for s in (0, 1, 2)] + [
    (f"pol_ablation_{name}", f"pol_ablation_{name}_no_gate")
    for name in ("direct_io_off", "no_mbr", "no_window_predicates", "root_first_order")]


class PolNoGateConfigTest(unittest.TestCase):
    def test_only_the_gate_and_the_output_directory_differ(self) -> None:
        for gated_name, free_name in PAIRS:
            gated = load_simple_yaml(str(CONFIGS / f"{gated_name}.yaml"))
            free = load_simple_yaml(str(CONFIGS / f"{free_name}.yaml"))
            validate_config(free)
            self.assertIn("log_width_gate", gated["predicate_generation"], gated_name)
            self.assertNotIn("log_width_gate", free["predicate_generation"], free_name)
            self.assertFalse(free["rare_support"]["enabled"] or free["rare_auxiliary"]["enabled"], free_name)
            self.assertEqual(free["logging"]["output_directory"], f"model/runs/{free_name}")
            gated["predicate_generation"].pop("log_width_gate")
            gated["logging"]["output_directory"] = free["logging"]["output_directory"]
            self.assertEqual(free, gated, free_name)

    def test_seed0_main_equals_the_gate_off_diagnostic(self) -> None:
        main = load_simple_yaml(str(CONFIGS / "pol_main_no_gate_seed0.yaml"))
        diag = load_simple_yaml(str(CONFIGS / "pol_diag_gate_off_rare_off_seed0.yaml"))
        main["logging"].pop("output_directory"), diag["logging"].pop("output_directory")
        self.assertEqual(main, diag)

    def test_kiel_timing_config_differs_only_in_the_output_directory(self) -> None:
        main = load_simple_yaml(str(CONFIGS / "pol_main_no_gate_seed0.yaml"))
        timing = load_simple_yaml(str(CONFIGS / "pol_main_no_gate_seed0_kiel_timing.yaml"))
        self.assertEqual(timing["logging"].pop("output_directory"), "model/runs/pol_main_no_gate_seed0_kiel_timing")
        main["logging"].pop("output_directory")
        self.assertEqual(timing, main)


if __name__ == "__main__":
    unittest.main()
