"""Rare-support-on own-model rows (decided 2026-12-02): same configs as the rare-off rule
rows except the variant, the display name and the trained runs."""

from __future__ import annotations

import runpy
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]


def _merged(path: Path) -> dict:
    from evaluation.job_light_imdb_non_trajectory.joblight_eval.config import _deep_merge, load_simple_yaml

    raw = load_simple_yaml(path)
    extends = raw.pop("extends", None)
    return raw if extends is None else _deep_merge(load_simple_yaml(path.parent / extends), raw)


def _swap(value, old: str, new: str):
    if isinstance(value, dict):
        return {k: _swap(v, old, new) for k, v in value.items()}
    if isinstance(value, list):
        return [_swap(v, old, new) for v in value]
    return value.replace(old, new) if isinstance(value, str) else value


class RareOnConfigTest(unittest.TestCase):
    def test_rare_on_rows_differ_only_in_variant_name_and_runs(self) -> None:
        for workload, off, on in (("job_light", "rare_off_best_val", "rare_on_best_val"),
                                  ("job_light_ranges", "rare_off_content_best_val", "rare_on_content_best_val")):
            rare_off = _merged(HERE / "configs" / f"own_model_{workload}_rare_off_best_val.yaml")
            rare_on = _merged(HERE / "configs" / f"own_model_{workload}_rare_on_best_val.yaml")
            self.assertEqual(rare_on["experiment"].pop("variant_id"), on)
            self.assertEqual(rare_off["experiment"].pop("variant_id"), off)
            self.assertIn("rare support on", rare_on["experiment"].pop("display_name"))
            rare_off["experiment"].pop("display_name")
            self.assertEqual(rare_on, _swap(rare_off, "_rare_off_20k/", "_rare_on_20k/"), workload)

    def test_table_variants_point_at_the_rare_on_runs(self) -> None:
        variants = runpy.run_path(str(HERE / "scripts" / "make_latex_tables.py"))["OWN_MODEL_VARIANTS"]
        for variant, run in (("rare_on_best_val", "own_model_job_light_rare_on_20k"),
                             ("rare_on_content_best_val", "own_model_job_light_ranges_rare_on_20k")):
            paths = variants[variant]["checkpoint_paths"]
            self.assertEqual([Path(p).parent.parent.name for p in paths], [run] * 3)
            self.assertEqual([Path(p).name for p in paths], ["checkpoint_best.pt"] * 3)


if __name__ == "__main__":
    unittest.main()
