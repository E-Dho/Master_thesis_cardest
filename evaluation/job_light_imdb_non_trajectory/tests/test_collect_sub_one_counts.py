"""t50: Est. < 1 counts of NeuroCard/DistJoin from unrounded runs or ceil-rounded outputs."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from evaluation.job_light_imdb_non_trajectory.scripts import collect_sub_one_counts as c

KEY = "neurocard/v/job_light_ranges"


def _write(path: Path, rows: list[tuple[str, str, str]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["workload", "query_id", "status", "estimated_cardinality", "unrounded_estimated_cardinality"])
        for query, estimate, raw in rows:
            writer.writerow(["job_light_ranges", query, "ok", estimate, raw])
        writer.writerow(["job_light", "x", "ok", "0", "0.1"])  # other workload: ignored
    return path


class SubOneCountsTest(unittest.TestCase):
    def test_unrounded_counts_raw_estimates_below_one(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            p = _write(Path(folder) / "p.csv", [("1", "1", "0.4"), ("2", "1", "1.0"), ("3", "0", "0.0"), ("4", "5", "4.2")])
            entry = c.unrounded_counts(KEY, [p])
        self.assertEqual(entry["counts"], [2])
        self.assertEqual(entry["kind"], "unrounded_run")

    def test_missing_unrounded_estimate_is_refused(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            p = _write(Path(folder) / "p.csv", [("1", "1", "")])
            with self.assertRaises(ValueError):
                c.unrounded_counts(KEY, [p])

    def test_rounded_up_counts_outputs_of_at_most_one(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            runs = []
            for seed, rows in ((0, [("1", "1", ""), ("2", "0", ""), ("3", "7", "")]), (1, [("1", "2", "")])):
                run = root / f"seed_{seed}" / "run"
                _write(run / "predictions.csv", rows)
                runs.append(str(run))
            aggregate = root / "aggregate.json"
            aggregate.write_text(json.dumps({"runs": runs, "seeds": [0, 1]}))
            entry = c.rounded_up_counts(KEY, aggregate)
        self.assertEqual(entry["counts"], [2, 0])
        self.assertEqual(entry["kind"], "rounded_up_at_most_one")


if __name__ == "__main__":
    unittest.main()
