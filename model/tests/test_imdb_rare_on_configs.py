"""IMDB mains with rare support on (decided 2026-12-02: IMDB reports both variants).

The rare-on templates and training script differ from the rare-off ones only in the
rare-support switches, the run directories and the job name.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from model.src.config import load_simple_yaml, validate_config

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "model/configs"
SCRIPTS = ROOT / "model/slurm"


class ImdbRareOnTest(unittest.TestCase):
    def test_templates_differ_only_in_the_rare_switches(self) -> None:
        for workload in ("job_light_ranges", "job_light"):
            on = load_simple_yaml(str(CONFIGS / f"imdb_main_{workload}_rare_on.yaml"))
            off = load_simple_yaml(str(CONFIGS / f"imdb_main_{workload}_rare_off.yaml"))
            validate_config(on)
            self.assertTrue(on["rare_support"]["enabled"] and on["rare_auxiliary"]["enabled"], workload)
            self.assertFalse(off["rare_support"]["enabled"] or off["rare_auxiliary"]["enabled"], workload)
            on["rare_support"]["enabled"] = on["rare_auxiliary"]["enabled"] = False
            self.assertEqual(on, off, workload)

    def test_rare_settings_are_those_of_the_earlier_rare_auxiliary_template(self) -> None:
        on = load_simple_yaml(str(CONFIGS / "imdb_main_job_light_ranges_rare_on.yaml"))
        earlier = load_simple_yaml(str(CONFIGS / "job_light_ranges_duet_binary_native_anpm_40k_rare_auxiliary.yaml"))
        self.assertEqual(on["rare_support"], earlier["rare_support"])
        self.assertEqual(on["rare_auxiliary"], earlier["rare_auxiliary"])

    def test_script_differs_only_in_name_configs_run_dirs_and_asserts(self) -> None:
        off = (SCRIPTS / "job_light_main_rare_off.sbatch").read_text().splitlines()
        on = (SCRIPTS / "job_light_main_rare_on.sbatch").read_text().splitlines()
        on = [line for line in on if not line.startswith("# ") or "rare support off (decided 2026-11-25)" in line
              or line in off]
        self.assertEqual(len(on), len(off))
        changed = [(a, b) for a, b in zip(off, on) if a != b]
        self.assertEqual(len(changed), 7)
        for a, b in changed:
            self.assertEqual(b, a.replace("rare_off", "rare_on").replace("is False", "is True"), b)
        self.assertIn('assert config["rare_auxiliary"]["enabled"] is True', on)
        self.assertIn("STEPS=20000; PATIENCE=0; PLANNING=20000", on)


    def test_optional_kiel_timing_suffix(self) -> None:
        import subprocess
        for name in ("job_light_main_rare_off.sbatch", "job_light_main_rare_on.sbatch"):
            text = (SCRIPTS / name).read_text()
            start = text.index('case "${RUN_DIR_SUFFIX:-}" in')
            block = text[start:text.index("esac", start) + 4]
            for suffix, expected in (("", "/r/own_model_x_20k/seed_2"), ("_kiel_timing", "/r/own_model_x_20k_kiel_timing/seed_2"),
                                     ("_other", None)):
                script = f"set -euo pipefail\nSEED=2\nRUN_DIR=/r/own_model_x_20k/seed_2\nRUN_DIR_SUFFIX={suffix}\n{block}\necho $RUN_DIR\n"
                result = subprocess.run(["bash", "-c", script], capture_output=True, text=True)
                if expected is None:
                    self.assertEqual(result.returncode, 2, name)
                else:
                    self.assertEqual(result.stdout.strip(), expected, (name, suffix))


if __name__ == "__main__":
    unittest.main()
