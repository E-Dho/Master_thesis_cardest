"""IMDB ablations with rare support on: the rare-off ablation configs with only the two flags flipped."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

from model.src.config import load_simple_yaml, validate_config

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "model" / "configs"
SBATCH = ROOT / "model" / "slurm" / "job_light_ranges_ablation_20k.sbatch"
ABLATIONS = ("no_native_ranges", "embed_input", "direct_io_off")


def _flatten(value, prefix=""):
    if isinstance(value, dict):
        out = {}
        for key, item in value.items():
            out.update(_flatten(item, f"{prefix}{key}."))
        return out
    return {prefix.rstrip("."): value}


class RareOnAblationConfigTest(unittest.TestCase):
    def test_only_the_rare_flags_differ_from_the_rare_off_ablation(self) -> None:
        for name in ABLATIONS:
            with self.subTest(ablation=name):
                off = load_simple_yaml(CONFIGS / f"imdb_ablation_{name}.yaml")
                on = load_simple_yaml(CONFIGS / f"imdb_ablation_{name}_rare_on.yaml")
                validate_config(on)
                a, b = _flatten(off), _flatten(on)
                changed = {key for key in set(a) | set(b) if a.get(key) != b.get(key)}
                self.assertEqual(changed, {"rare_support.enabled", "rare_auxiliary.enabled"})
                self.assertIs(b["rare_support.enabled"], True)
                self.assertIs(b["rare_auxiliary.enabled"], True)

    def test_rare_sections_equal_the_rare_on_main(self) -> None:
        main = load_simple_yaml(CONFIGS / "imdb_main_job_light_ranges_rare_on.yaml")
        for name in ABLATIONS:
            with self.subTest(ablation=name):
                on = load_simple_yaml(CONFIGS / f"imdb_ablation_{name}_rare_on.yaml")
                self.assertEqual(on["rare_support"], main["rare_support"])
                self.assertEqual(on["rare_auxiliary"], main["rare_auxiliary"])

    def test_the_training_script_accepts_and_checks_the_variants(self) -> None:
        text = SBATCH.read_text(encoding="utf-8")
        for name in ABLATIONS:
            self.assertIn(f"imdb_ablation_{name}_rare_on", text)
        self.assertIn('assert config["rare_support"]["enabled"] is rare_on', text)
        self.assertRegex(text, re.escape('RUN_DIR=$ROOT/joblight_evaluation/own_model_ablations/$ABLATION/seed_${SEED}'))


if __name__ == "__main__":
    unittest.main()
