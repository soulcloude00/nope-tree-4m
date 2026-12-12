"""Validate paired LongBench-v2 answers and summarize only the requested complete cohort."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

METHODS = ("dense", "readout512")
LETTERS = frozenset("ABCD")


def validate(report):
    env, rows = report["env"], report["rows"]
    start, count, cap = env["start"], env["count"], env["cap"]
    if not 0 <= start < start + count <= env["dataset_size"]:
        raise ValueError("Invalid evaluation interval")
    if [r["index"] for r in rows] != list(range(start, start+count)):
        raise ValueError("Missing, duplicate or reordered rows")
    if len({r["id"] for r in rows}) != count:
        raise ValueError("Duplicate dataset ID")
    for row in rows:
        if not 0 < row["used"] == min(row["full"], cap) or row["expected"] not in LETTERS:
            raise ValueError("Invalid token cap or expected label")
        for method in METHODS:
            item = row[method]
            p, t = item["prefill_s"], item["total_s"]
            if not 0 < p <= t or not math.isfinite(t) or not 0 <= item["generated"] <= 128:
                raise ValueError("Invalid generation length or time")
            pred = item["answer"]
            if (pred is not None and pred not in LETTERS) or item["correct"] is not (pred == row["expected"]):
                raise ValueError("Label and correctness flag disagree")
    return rows


def summarize_rows(rows, replicates):
    n = len(rows)
    out = dict(n=n, tokens=sum(row["used"] for row in rows))
    for method in METHODS:
        items = [row[method] for row in rows]
        correct = sum(i["correct"] for i in items)
        out[method] = dict(correct=correct, accuracy=100*correct/n,
                           invalid=sum(i["answer"] is None for i in items),
                           output_tokens=sum(i["generated"] for i in items),
                           prefill_s=sum(i["prefill_s"] for i in items), total_s=sum(i["total_s"] for i in items))
    diffs = np.array([row["readout512"]["correct"] - row["dense"]["correct"] for row in rows])
    wins, losses = int(sum(diffs > 0)), int(sum(diffs < 0))
    out.update(wins=wins, losses=losses, ties=n-wins-losses, diff_pp=100*(wins-losses)/n)
    # Resampling paired differences has a three-category multinomial law.
    rng = np.random.default_rng(314159)
    samples = rng.multinomial(n, [wins/n, losses/n, (n-wins-losses)/n], size=replicates)
    out["diff_ci95_pp"] = np.percentile(100*(samples[:, 0]-samples[:, 1])/n, [2.5, 97.5]).tolist()
    discordant = wins+losses
    tail = sum(math.comb(discordant, k) for k in range(min(wins, losses)+1))
    out["mcnemar_exact_p"] = min(1., 2*tail / 2**discordant)
    out["prefill_ratio"] = out["dense"]["prefill_s"]/out["readout512"]["prefill_s"]
    out["total_ratio"] = out["dense"]["total_s"]/out["readout512"]["total_s"]
    return out


def summarize(report, replicates=20000):
    rows = validate(report)
    stats = {"all": summarize_rows(rows, replicates)}
    for field in ("length", "difficulty", "domain", "truncation"):
        groups = {}
        for row in rows:
            key = ("capped" if row["used"] < row["full"] else "whole") if field == "truncation" else row[field]
            groups.setdefault(key, []).append(row)
        stats[field] = {k: summarize_rows(group, replicates) for k, group in groups.items()}
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.report.read_text())), indent=2, allow_nan=False))
