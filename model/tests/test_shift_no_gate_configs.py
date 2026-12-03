"""Gate-free POL/Porto data-shift configs (decided 2026-12-03): the gated configs with only
predicate_generation.log_width_gate removed, the output directories renamed and the
fine-tunes starting from the gate-free stale models."""

from __future__ import annotations

import unittest
from pathlib import Path

from model.src.config import load_simple_yaml, validate_config

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
NAMES = [f"{d}_shift_{s}_{k}" for d in ("pol", "porto") for s in ("random80", "temporal80")
         for k in ("stale", "finetune")]


class ShiftNoGateConfigTest(unittest.TestCase):
    def test_only_the_gate_and_the_paths_differ(self) -> None:
        for name in NAMES:
            gated = load_simple_yaml(str(CONFIGS / f"{name}.yaml"))
            free = load_simple_yaml(str(CONFIGS / f"{name}_no_gate.yaml"))
            validate_config(free)
            self.assertNotIn("log_width_gate", free["predicate_generation"], name)
            self.assertFalse(free["rare_support"]["enabled"] or free["rare_auxiliary"]["enabled"], name)
            self.assertEqual(free["logging"]["output_directory"], f"model/runs/{name}_no_gate")
            gated["predicate_generation"].pop("log_width_gate")
            gated["logging"]["output_directory"] = free["logging"]["output_directory"]
            if name.endswith("_finetune"):
                stale = name.replace("_finetune", "_stale")
                self.assertTrue(free["training"]["init_checkpoint"].endswith(
                    f"/model/runs/{stale}_no_gate/checkpoint_best.pt"), name)
                gated["training"]["init_checkpoint"] = free["training"]["init_checkpoint"]
            self.assertEqual(free, gated, name)


if __name__ == "__main__":
    unittest.main()
