"""Validate a RULER run and compute paired scores and timing ratios."""
import argparse
import json
import math
import random
from pathlib import Path
from statistics import fmean

METHODS = ("dense", "final65", "readout512")
TASKS = ("niah_single_1", "niah_single_2", "niah_single_3",
         "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
         "niah_multivalue", "niah_multiquery", "vt", "fwe", "qa_1", "qa_2", "cwe")


SCREEN = ("readout512", "wide", "uniform", "local")
DIAGNOSTIC = ("niah_multikey_2", "niah_multivalue", "qa_1", "cwe")


def protocol(data):
    methods = tuple(data["env"].get("methods", METHODS))
    if methods == SCREEN:
        return methods, DIAGNOSTIC
    if methods == METHODS or methods in [("dense", "readout512", m) for m in SCREEN[1:]]:
        return methods, TASKS
    raise ValueError("Unknown protocol")


def validate(data):
    n = data["env"]["samples"]
    if n <= 0:
        raise ValueError("Empty report")
    methods, tasks = protocol(data)
    groups = {method: {} for method in methods}
    for row in data["rows"]:
        method = row["method"]
        task = row["task"]
        if method not in methods or task not in tasks or task in groups[method]:
            raise ValueError("Unexpected or duplicate method/task pair")
        if any(len(row[field]) != n for field in ("per_sample", "prefill_s", "total_s", "lengths", "generated")):
            raise ValueError("Incorrect number of examples")
        if not all(0 < a <= b and math.isfinite(b) for a, b in zip(row["prefill_s"], row["total_s"])):
            raise ValueError("Invalid model timing")
        if (not all(0 <= x <= row["limit"] for x in row["generated"])
                or not all(x > 0 for x in row["lengths"]) or not row["digest"]):
            raise ValueError("Invalid generation count or missing inputs")
        if not all(0 <= x <= 100 for x in row["per_sample"]):
            raise ValueError("Invalid per-sample score")
        if not abs(fmean(row["per_sample"]) - row["score"]) <= .011:
            raise ValueError("Task and per-example scores disagree")
        groups[method][task] = row
    for task in tasks:
        if not all(task in group for group in groups.values()):
            raise ValueError(f"Incomplete method coverage on {task}")
        for field in ("digest", "base_digest", "lengths", "limit"):
            if not all(groups[m][task].get(field) == groups[methods[0]][task].get(field) for m in methods):
                raise ValueError(f"Mismatched {field} for {task}")
    return groups


def summarize(data, replicates=10000, *, baseline=None):
    groups = validate(data)
    methods, tasks = protocol(data)
    if baseline is None:
        baseline = methods[0]
    if baseline not in methods:
        raise ValueError("Baseline missing from this run")
    out = {}
    for method, rows in groups.items():
        out[method] = dict(
            score=fmean(row["score"] for row in rows.values()),
            prefill_s=sum(sum(row["prefill_s"]) for row in rows.values()),
            total_s=sum(sum(row["total_s"]) for row in rows.values()),
            output_tokens=sum(sum(row["generated"]) for row in rows.values()),
            task_scores={task: rows[task]["score"] for task in tasks},
        )
    for method in methods:
        if method == baseline:
            continue
        # Resample paired examples within each task, preserving task weights.
        # The intervals condition on the tasks in this experiment.
        rng = random.Random(314159)
        diffs = [[a-b for a, b in zip(groups[method][task]["per_sample"], groups[baseline][task]["per_sample"])]
                 for task in tasks]
        samples = sorted(fmean(fmean(rng.choices(row, k=len(row))) for row in diffs)
                         for _ in range(replicates))
        out[method]["score_diff_pp"] = out[method]["score"] - out[baseline]["score"]
        out[method]["score_diff_ci95_pp"] = [samples[int(f*replicates)] for f in (.025, .975)]
        out[method][f"vs_{baseline}"] = {key: sum(test(x) for row in diffs for x in row)
                                    for key, test in (("wins", lambda x: x > 0),
                                                      ("ties", lambda x: x == 0),
                                                      ("losses", lambda x: x < 0))}
        out[method]["prefill_ratio"] = out[baseline]["prefill_s"] / out[method]["prefill_s"]
        out[method]["total_ratio"] = out[baseline]["total_s"] / out[method]["total_s"]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("--baseline", help="Reference method within the same run (default first method)")
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.results.read_text()), baseline=args.baseline), indent=2))
