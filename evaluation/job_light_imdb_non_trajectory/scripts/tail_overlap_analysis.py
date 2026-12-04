#!/usr/bin/env python3
"""Do the own model's sub-1 estimates fall on the queries FOJ sampling cannot see? (todo t49)

Discussion claim (project doc claude/imdb-tail-training-support-evidence.md): the own model's
estimates below one row come from highly selective regions that training hardly covers. FOJ
sampling with 1M rows returns 0 for about 290 of the 1,000 JOB-light-ranges queries: the
regions too rare to appear in a 1M-row sample of the full outer join. Per seed this script
compares the two query sets:

- overlap: share of the own model's sub-1 queries on which FOJ sampling (1M) returns 0;
- control: share of FOJ zeros among the remaining queries (the base rate);
- true cardinalities of the sub-1 queries vs the rest;
- optionally the same overlap with another method's sub-1 estimates (NeuroCard's unrounded
  estimates, todo t50), and between two own-model variants (rare support off / on).

Each method is given by its aggregate comparison.json (the selected run per seed); the seed
runs' predictions.csv hold true and estimated cardinalities (NeuroCard: the column
``unrounded_estimated_cardinality``, else its estimate is rounded up to whole rows).

    python evaluation/job_light_imdb_non_trajectory/scripts/tail_overlap_analysis.py \\
        --own .../own_model/rare_off_content_best_val/aggregate/comparison.json \\
        --own-label "rare support off" \\
        --own .../own_model/rare_on_content_best_val/aggregate/comparison.json --own-label "rare support on" \\
        --foj .../foj_sampling/n1000000/aggregate/comparison.json \\
        --other NeuroCard=.../neurocard/native_resmade_job_light_ranges_8000psamples/aggregate/comparison.json \\
        --results-root evaluation/job_light_imdb_non_trajectory/results/joblight_phase1 --output t49_tail_overlap
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

WORKLOAD = "job_light_ranges"


def _remap(path: str, results_root: Path | None) -> Path:
    if results_root is not None:
        marker = f"/results/{results_root.name}/"
        if marker in path:
            return results_root / path.split(marker, 1)[1]
    return Path(path)


def seed_predictions(aggregate: Path, results_root: Path | None, workload: str = WORKLOAD,
                     *, unrounded: bool = False) -> dict[int, dict[str, dict[str, float]]]:
    """{seed: {query_id: {"true": t, "estimate": e}}} of an aggregate's selected runs."""
    document = json.loads(aggregate.read_text(encoding="utf-8"))
    runs = document["runs"]
    seeds = document["seeds"]
    out: dict[int, dict[str, dict[str, float]]] = {}
    for run_text in runs:
        run = _remap(run_text, results_root)
        manifest = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
        seed = int(manifest["seed"])
        rows: dict[str, dict[str, float]] = {}
        with (run / "predictions.csv").open(encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                if row["workload"] != workload or row["status"] != "ok":
                    continue
                estimate = row["estimated_cardinality"]
                if unrounded:
                    text = row.get("unrounded_estimated_cardinality", "")
                    if text == "":
                        raise ValueError(f"{run}: no unrounded estimate for query {row['query_id']}")
                    estimate = text
                rows[row["query_id"]] = {"true": float(row["true_cardinality"]), "estimate": float(estimate)}
        out[seed] = rows
    if sorted(out) != sorted(int(seed) for seed in seeds):
        raise ValueError(f"{aggregate}: run seeds {sorted(out)} differ from {seeds}")
    return out


def _median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def overlap(subset: set[str], reference: set[str], universe: set[str]) -> dict[str, Any]:
    rest = universe - subset
    return {
        "subset": len(subset), "reference": len(reference),
        "overlap": len(subset & reference),
        "share_of_subset_in_reference": len(subset & reference) / len(subset) if subset else None,
        "control_share_of_rest_in_reference": len(rest & reference) / len(rest) if rest else None,
        "share_of_reference_in_subset": len(subset & reference) / len(reference) if reference else None,
    }


def analyse(own: dict[str, dict], foj: dict[int, dict], others: dict[str, dict]) -> dict[str, Any]:
    report: dict[str, Any] = {"workload": WORKLOAD, "own": {}, "foj_zero_per_seed": {}}
    foj_zero = {seed: {q for q, r in rows.items() if r["estimate"] == 0} for seed, rows in foj.items()}
    report["foj_zero_per_seed"] = {seed: len(zeros) for seed, zeros in foj_zero.items()}
    foj_union = set().union(*foj_zero.values()) if foj_zero else set()
    foj_all = set.intersection(*foj_zero.values()) if foj_zero else set()
    report["foj_zero_any_seed"], report["foj_zero_all_seeds"] = len(foj_union), len(foj_all)
    other_sub1 = {name: {seed: {q for q, r in rows.items() if r["estimate"] < 1} for seed, rows in per_seed.items()}
                  for name, per_seed in others.items()}
    own_sub1_by_label = {}
    for label, per_seed in own.items():
        seeds = {}
        for seed, rows in sorted(per_seed.items()):
            universe = set(rows)
            sub1 = {q for q, r in rows.items() if r["estimate"] < 1}
            own_sub1_by_label.setdefault(label, {})[seed] = sub1
            entry = {
                "queries": len(universe), "sub1": len(sub1),
                "vs_foj_zero_same_seed": overlap(sub1, foj_zero.get(seed, set()) & universe, universe),
                "vs_foj_zero_all_seeds": overlap(sub1, foj_all & universe, universe),
                "true_cardinality_median_sub1": _median([rows[q]["true"] for q in sub1]),
                "true_cardinality_median_rest": _median([rows[q]["true"] for q in universe - sub1]),
                "share_sub1_true_le_10": (sum(rows[q]["true"] <= 10 for q in sub1) / len(sub1)) if sub1 else None,
            }
            for name, sets in other_sub1.items():
                if seed in sets:
                    entry[f"vs_{name}_sub1_same_seed"] = overlap(sub1, sets[seed] & universe, universe)
            seeds[seed] = entry
        report["own"][label] = seeds
    if len(own_sub1_by_label) == 2:
        (first, a), (second, b) = own_sub1_by_label.items()
        report["own_variants"] = {f"{first} vs {second}": {
            seed: overlap(a[seed], b[seed], set(own[first][seed])) for seed in a if seed in b}}
    report["others_sub1_per_seed"] = {name: {seed: len(s) for seed, s in sets.items()}
                                      for name, sets in other_sub1.items()}
    return report


def markdown(report: dict[str, Any]) -> str:
    pct = lambda v: "" if v is None else f"{100 * v:.1f} %"  # noqa: E731
    lines = ["# JOB-light-ranges: own-model sub-1 estimates vs FOJ sampling (1M) zeros", "",
             f"FOJ sampling zeros per seed: {report['foj_zero_per_seed']} (any seed {report['foj_zero_any_seed']}, "
             f"all seeds {report['foj_zero_all_seeds']}).", "",
             "| own model | seed | sub-1 | of them FOJ zero (same seed) | control: rest FOJ zero | "
             "FOJ zeros covered | median true (sub-1 / rest) | sub-1 with true <= 10 |",
             "|---|---:|---:|---:|---:|---:|---|---:|"]
    for label, seeds in report["own"].items():
        for seed, e in seeds.items():
            o = e["vs_foj_zero_same_seed"]
            lines.append(f"| {label} | {seed} | {e['sub1']} | {o['overlap']} ({pct(o['share_of_subset_in_reference'])}) | "
                         f"{pct(o['control_share_of_rest_in_reference'])} | {pct(o['share_of_reference_in_subset'])} | "
                         f"{e['true_cardinality_median_sub1']} / {e['true_cardinality_median_rest']} | "
                         f"{pct(e['share_sub1_true_le_10'])} |")
    for name, counts in report["others_sub1_per_seed"].items():
        lines += ["", f"## Overlap with {name}'s sub-1 estimates (per seed: {counts})"]
        for label, seeds in report["own"].items():
            for seed, e in seeds.items():
                o = e.get(f"vs_{name}_sub1_same_seed")
                if o:
                    lines.append(f"- {label}, seed {seed}: {o['overlap']} of {o['subset']} "
                                 f"({pct(o['share_of_subset_in_reference'])}; control {pct(o['control_share_of_rest_in_reference'])})")
    for pair, seeds in report.get("own_variants", {}).items():
        lines += ["", f"## {pair}"]
        for seed, o in seeds.items():
            lines.append(f"- seed {seed}: {o['overlap']} shared of {o['subset']} / {o['reference']}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--own", action="append", required=True, type=Path, help="own-model aggregate comparison.json")
    parser.add_argument("--own-label", action="append", default=[], help="label per --own, in order")
    parser.add_argument("--foj", required=True, type=Path, help="FOJ sampling n=1,000,000 aggregate comparison.json")
    parser.add_argument("--other", action="append", default=[], help="NAME=aggregate comparison.json (unrounded estimates)")
    parser.add_argument("--other-raw", action="append", default=[],
                        help="NAME=aggregate comparison.json of a run whose estimated_cardinality is already "
                             "unrounded (e.g. NeuroCard CPU run 22306446)")
    parser.add_argument("--results-root", type=Path)
    parser.add_argument("--output", required=True, type=Path, help="prefix of .json and .md")
    args = parser.parse_args(argv)
    labels = args.own_label or [path.parent.parent.name for path in args.own]
    if len(labels) != len(args.own):
        raise SystemExit("give one --own-label per --own")
    own = {label: seed_predictions(path, args.results_root) for label, path in zip(labels, args.own)}
    foj = seed_predictions(args.foj, args.results_root)
    others = {}
    for item in args.other:
        name, _, path = item.partition("=")
        others[name] = seed_predictions(Path(path), args.results_root, unrounded=True)
    for item in args.other_raw:
        name, _, path = item.partition("=")
        others[name] = seed_predictions(Path(path), args.results_root)
    report = analyse(own, foj, others)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Path(f"{args.output}.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    text = markdown(report)
    Path(f"{args.output}.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
