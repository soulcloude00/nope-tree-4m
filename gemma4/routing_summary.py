"""Check and aggregate leaf calibration results. Run as python -m gemma4.routing_summary."""
import argparse
import json
import math
from pathlib import Path


def summarize(report):
    env, examples, train = report["env"], report["rows"], report["train"]
    if len({r["digest"] for r in train+examples}) != len(train)+len(examples):
        raise ValueError("Expected disjoint train and evaluation inputs")
    if env["train"] == env["test"] or not env["frozen"] or not examples:
        raise ValueError("Expected a frozen model and separate corpus splits")
    layers = set(report["weights"])
    if not layers:
        raise ValueError("Missing coefficients")
    totals = {}
    overall = remote = 0
    for row in examples:
        n = (row["length"]-env["skip"])//env["stride"]
        if n <= 0 or set(row["scores"]) != layers:
            raise ValueError("Missing layer scores")
        for key,s in row["scores"].items():
            w = report["weights"][key]
            if any(len(t)!=6 or not all(map(math.isfinite,t)) for t in w) or s["rows"] != n*len(w):
                raise ValueError("Invalid weights or sample count")
            overall += s["rows"]
            remote += s["remote_mass"]
            mass = s["kept"]
            if not 0 < s["remote_mass"] <= s["rows"] or len(mass) != 4*len(env["budgets"]):
                raise ValueError("Invalid attention mass or budget count")
            for budget in env["budgets"]:
                oracle = mass[f"oracle{budget}"]
                for name in ("original", "recent", "trained", "oracle"):
                    method = name + str(budget)
                    if not 0 <= mass[method] <= oracle+1e-5 <= s["remote_mass"]+.001:
                        raise ValueError("Invalid retained attention")
                    totals[method] = totals.get(method,0.)+mass[method]
    return dict(head_tiles=overall, remote_fraction=remote/overall,
                coverage={k: dict(remote=x/remote, total=1-(remote-x)/overall) for k,x in totals.items()},
                vocabulary=vocabulary(report))


def vocabulary(report):
    """Pool vocabulary statistics by prediction count, never by window."""
    env, examples = report["env"], report["rows"]
    if not examples or len({row["digest"] for row in examples}) != len(examples):
        raise ValueError("Missing or repeated vocabulary inputs")
    if "budgets" in env:
        names = [f"{x}{k}" for k in env["budgets"] for x in ("original", "trained")]
    else:
        names = ["original64", "trained64", "mix_unweighted", "mix_weighted",
                 "original_weighted", "half_weighted", "small_weighted"]
    blocks = {}
    for row in examples:
        methods = row.get("methods", row)
        if "methods" in row and set(methods) != set(names):
            raise ValueError("Unpaired methods")
        n, rest = divmod(row["length"]-env["skip"], env["stride"])
        if n <= 0 or rest:
            raise ValueError("Invalid sample lengths")
        for method in ["dense", *names]:
            b = row["dense"] if method == "dense" else methods[method]
            agreed, kl = (n, 0.) if method == "dense" else (b["agreed"], b["kl"])
            if (b["predictions"] != n or not 0 <= agreed <= n or b["seconds"] <= 0
                    or kl < -1e-5 or b["nll"] < 0 or not all(map(math.isfinite, [kl, b["nll"], b["seconds"]]))):
                raise ValueError("Unpaired vocabulary comparisons")
            record = blocks.setdefault(method, dict(seconds=0., nll=0., kl=0., agreed=0, predictions=0))
            record["predictions"] += n
            record["agreed"] += agreed
            record["seconds"] += b["seconds"]
            record["kl"] += n*kl
            record["nll"] += n*b["nll"]
    for row in blocks.values():
        for name in ("nll", "kl"):
            row[name] /= row["predictions"]
    return blocks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    report = json.loads(parser.parse_args().file.read_text())
    result = summarize(report) if "train" in report else vocabulary(report)
    print(json.dumps(result, indent=2, allow_nan=False))
