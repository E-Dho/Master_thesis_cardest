"""Gate-free Porto mains (decided 2026-12-03): the gated configs with only
predicate_generation.log_width_gate removed and the output directory renamed."""

from __future__ import annotations

import unittest
from pathlib import Path

from model.src.config import load_simple_yaml, validate_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
PAIRS = [("porto_main_log_width_gate", "porto_main_no_gate")] + [
    (f"porto_main_log_width_gate_seed{s}", f"porto_main_no_gate_seed{s}") for s in (1, 2)]


class PortoNoGateConfigTest(unittest.TestCase):
    def test_only_the_gate_and_the_output_directory_differ(self) -> None:
        for gated_name, free_name in PAIRS:
            gated = load_simple_yaml(str(CONFIGS / f"{gated_name}.yaml"))
            free = load_simple_yaml(str(CONFIGS / f"{free_name}.yaml"))
            validate_config(free)
            self.assertNotIn("log_width_gate", free["predicate_generation"], free_name)
            self.assertFalse(free["rare_support"]["enabled"] or free["rare_auxiliary"]["enabled"], free_name)
            self.assertEqual(free["logging"]["output_directory"], f"model/runs/{free_name}")
            gated["predicate_generation"].pop("log_width_gate")
            gated["logging"]["output_directory"] = free["logging"]["output_directory"]
            self.assertEqual(free, gated, free_name)

    def test_kiel_timing_config_differs_only_in_the_output_directory(self) -> None:
        main = load_simple_yaml(str(CONFIGS / "porto_main_no_gate.yaml"))
        timing = load_simple_yaml(str(CONFIGS / "porto_main_no_gate_kiel_timing.yaml"))
        self.assertEqual(timing["logging"].pop("output_directory"), "model/runs/porto_main_no_gate_kiel_timing")
        main["logging"].pop("output_directory")
        self.assertEqual(timing, main)


if __name__ == "__main__":
    unittest.main()
