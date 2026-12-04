"""The provenance audit accepts the best-validation own-model rows (pinned corrected code)."""

from __future__ import annotations

import runpy
import unittest
from pathlib import Path

from evaluation.job_light_imdb_non_trajectory.scripts.check_comparison_provenance import (
    own_model_uses_corrected_code,
)

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
# The table script's YAML reader resolves `extends` without the cluster's query files.
READ_YAML = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "scripts" / "make_latex_tables.py"))["_load_table_yaml"]


class CorrectedOwnModelRuleTest(unittest.TestCase):
    def test_best_validation_rows_pass_through_their_pinned_revision(self) -> None:
        for name in ("own_model_job_light_rare_off_best_val.yaml",
                     "own_model_job_light_ranges_rare_off_best_val.yaml",
                     "own_model_job_light_rare_on_best_val.yaml",
                     "own_model_job_light_ranges_rare_on_best_val.yaml"):
            with self.subTest(config=name):
                config = READ_YAML(CONFIGS / name)
                self.assertTrue(own_model_uses_corrected_code(
                    config["experiment"]["variant_id"], config["source"]))

    def test_suffix_rows_still_pass_and_unpinned_rows_fail(self) -> None:
        self.assertTrue(own_model_uses_corrected_code("x_corrected_model_code", {"revision": "abc"}))
        self.assertFalse(own_model_uses_corrected_code("rare_off_best_val", {"revision": "abc"}))
        self.assertFalse(own_model_uses_corrected_code("rare_off_best_val", {}))


if __name__ == "__main__":
    unittest.main()
