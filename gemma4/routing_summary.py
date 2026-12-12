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
    totals, blocks = {}, {}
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
        for method in ["dense"]+[f"{x}{k}" for k in env["budgets"] for x in ("original","trained")]:
            b = row[method]
            if b["predictions"] != n or not 0 <= b.get("agreed", n) <= n or b["seconds"] <= 0:
                raise ValueError("Unpaired vocabulary comparisons")
            record = blocks.setdefault(method, dict(seconds=0., nll=0., kl=0., agreed=0, predictions=0))
            record["predictions"] += n
            record["agreed"] += b.get("agreed",n)
            record["seconds"] += b["seconds"]
            record["kl"] += n*b.get("kl",0.)
            record["nll"] += n*b["nll"]
    for row in blocks.values():
        for name in ("nll","kl"):
            row[name] /= row["predictions"]
    return dict(head_tiles=overall, remote_fraction=remote/overall,
                coverage={k: dict(remote=x/remote, total=1-(remote-x)/overall) for k,x in totals.items()},
                vocabulary=blocks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    print(json.dumps(summarize(json.loads(parser.parse_args().file.read_text())), indent=2, allow_nan=False))
