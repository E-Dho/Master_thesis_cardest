#!/usr/bin/env python3
"""Est. < 1 counts of the rounding estimators (NeuroCard, DistJoin) for the tables (t50).

NeuroCard and DistJoin round their estimates up to whole rows before output, so the
aggregates cannot count estimates below one. Two sources, per seed:

- ``--unrounded KEY PREDICTIONS...``: a separate run that recorded the estimate before
  rounding (column ``unrounded_estimated_cardinality``), e.g. the NeuroCard
  JOB-light-ranges CPU run 22306446 on the evaluated checkpoints. Counts raw estimates < 1.
- ``--rounded-up KEY AGGREGATE``: the evaluated runs of an aggregate whose estimator rounds
  *up* (ceil). An output of at most one row means a raw estimate of at most one
  (0 stays 0, (0, 1] becomes 1); a raw estimate of exactly 1.0 would be counted too.
  Only valid for ceil rounding: check the estimator before using it.

KEY is ``<method>/<variant>/<workload>`` as in the comparison. Writes the JSON that
make_latex_tables.py reads from ``final_comparison/sub_one_counts.json``.

    python evaluation/job_light_imdb_non_trajectory/scripts/collect_sub_one_counts.py \\
        --unrounded neurocard/native_resmade_job_light_ranges_8000psamples/job_light_ranges p0.csv p1.csv p2.csv \\
        --rounded-up neurocard/native_resmade_job_light_8000psamples/job_light .../aggregate/comparison.json \\
        --output results/joblight_phase1/final_comparison/sub_one_counts.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rows(path: Path, workload: str) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return [row for row in csv.DictReader(handle)
                if row.get("workload", workload) == workload and row.get("status", "ok") == "ok"]


def unrounded_counts(key: str, paths: list[Path]) -> dict[str, Any]:
    workload = key.rsplit("/", 1)[1]
    counts = []
    for path in paths:
        rows = _rows(path, workload)
        values = [row.get("unrounded_estimated_cardinality", "") for row in rows]
        if not rows or any(value == "" for value in values):
            raise ValueError(f"{path}: not every {workload} query has an unrounded estimate")
        counts.append(sum(float(value) < 1 for value in values))
    return {"counts": counts, "kind": "unrounded_run", "queries": len(rows),
            "sources": [{"path": str(p), "sha256": _sha256(p)} for p in paths]}


def rounded_up_counts(key: str, aggregate: Path, results_root: Path | None = None) -> dict[str, Any]:
    workload = key.rsplit("/", 1)[1]
    document = json.loads(aggregate.read_text(encoding="utf-8"))
    counts, sources = [], []
    for run_text in document["runs"]:
        run = Path(run_text)
        if results_root is not None and f"/results/{results_root.name}/" in run_text:
            run = results_root / run_text.split(f"/results/{results_root.name}/", 1)[1]
        predictions = run / "predictions.csv"
        rows = _rows(predictions, workload)
        if not rows:
            raise ValueError(f"{predictions}: no {workload} predictions")
        counts.append(sum(float(row["estimated_cardinality"]) <= 1 for row in rows))
        sources.append({"path": str(predictions), "sha256": _sha256(predictions)})
    return {"counts": counts, "kind": "rounded_up_at_most_one", "queries": len(rows),
            "seeds": document.get("seeds"), "sources": sources}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--unrounded", nargs="+", action="append", default=[], metavar=("KEY", "PREDICTIONS"))
    parser.add_argument("--rounded-up", nargs=2, action="append", default=[], metavar=("KEY", "AGGREGATE"))
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    result: dict[str, Any] = {}
    for key, *paths in args.unrounded:
        result[key] = unrounded_counts(key, [Path(p) for p in paths])
    for key, aggregate in args.rounded_up:
        result[key] = rounded_up_counts(key, Path(aggregate), args.results_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for key, entry in result.items():
        print(f"{key}: {entry['counts']} ({entry['kind']}, {entry['queries']} queries)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
