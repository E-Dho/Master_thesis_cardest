"""t49: overlap of the own model's sub-1 estimates with FOJ sampling's zeros (synthetic runs)."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from evaluation.job_light_imdb_non_trajectory.scripts import tail_overlap_analysis as t49


def _aggregate(root: Path, name: str, per_seed: dict[int, list[tuple[str, float, float, float | None]]]) -> Path:
    runs = []
    for seed, rows in per_seed.items():
        run = root / name / f"seed_{seed}" / "run"
        run.mkdir(parents=True)
        (run / "run_manifest.json").write_text(json.dumps({"seed": seed}))
        with (run / "predictions.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["workload", "query_id", "status", "true_cardinality", "estimated_cardinality",
                             "unrounded_estimated_cardinality"])
            for query, true, estimate, unrounded in rows:
                writer.writerow(["job_light_ranges", query, "ok", true, estimate, "" if unrounded is None else unrounded])
            writer.writerow(["job_light", "x", "ok", 1, 0.1, ""])  # other workload: ignored
        runs.append(str(run))
    path = root / name / "aggregate.json"
    path.write_text(json.dumps({"runs": runs, "seeds": sorted(per_seed)}))
    return path


class TailOverlapTest(unittest.TestCase):
    def test_overlap_control_and_other_method(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            own = _aggregate(root, "own", {0: [("a", 5, 0.2, None), ("b", 3, 0.5, None),
                                                ("c", 900, 1000, None), ("d", 40, 50, None)]})
            foj = _aggregate(root, "foj", {0: [("a", 5, 0, None), ("b", 3, 2, None),
                                                ("c", 900, 0, None), ("d", 40, 40, None)]})
            neuro = _aggregate(root, "neuro", {0: [("a", 5, 1, 0.3), ("b", 3, 1, 2.0),
                                                    ("c", 900, 1000, 990.0), ("d", 40, 40, 40.0)]})
            report = t49.analyse({"off": t49.seed_predictions(own, None)}, t49.seed_predictions(foj, None),
                                 {"NeuroCard": t49.seed_predictions(neuro, None, unrounded=True)})
        entry = report["own"]["off"][0]
        self.assertEqual(entry["sub1"], 2)
        same = entry["vs_foj_zero_same_seed"]
        self.assertEqual(same["overlap"], 1)
        self.assertEqual(same["share_of_subset_in_reference"], 0.5)
        self.assertEqual(same["control_share_of_rest_in_reference"], 0.5)
        self.assertEqual(entry["vs_NeuroCard_sub1_same_seed"]["overlap"], 1)
        self.assertEqual(entry["share_sub1_true_le_10"], 1.0)
        self.assertIn("own-model sub-1", t49.markdown(report))

    def test_missing_unrounded_estimate_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            neuro = _aggregate(Path(folder), "neuro", {0: [("a", 5, 1, None)]})
            with self.assertRaises(ValueError):
                t49.seed_predictions(neuro, None, unrounded=True)


if __name__ == "__main__":
    unittest.main()
