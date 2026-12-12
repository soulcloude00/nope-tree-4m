"""Re-score the saved Qwen probes without changing the original evidence."""
import json
import re
from pathlib import Path
from statistics import mean


def bindings(answer, expected):
    """Require unambiguous assignments, accepting keys in any order."""
    hits = []
    for key, value in expected.items():
        pattern = r"""(?<!\w)["']?""" + re.escape(key) + r"""["']?\s*[:=]\s*["']?([-\w.]+)"""
        found = [s.removesuffix(".") for s in re.findall(pattern, answer)]
        hits.append(bool(found) and set(found) == {value})
    return hits


def assignment_score(answer, expected, order):
    """Separate content, ordering and exact format on the three-key permutation panel."""
    keys = list(expected)
    wanted = [keys[i] for i in order]
    canonical = ", ".join(f"{k}={expected[k]}" for k in wanted)
    observed = re.findall(r"(?<!\w)(?:"+"|".join(map(re.escape, keys))+r")(?!\w)", answer)
    hits = sum(bindings(answer, expected))
    return dict(hits=hits, complete=hits == len(keys), ordered=hits == len(keys) and observed == wanted,
                exact=answer.strip() == canonical)


def score(task, answer, expected):
    if task == "MK-NIAH-3":
        return bindings(answer, dict(zip(("KEY_ALPHA", "KEY_BETA", "KEY_GAMMA"), expected, strict=True)))
    if task == "Code-Trace":
        numbers = re.findall(r"(?<!\w)[+-]?\d+(?:\.\d+)?(?!\w)", answer)
        return [numbers[-1:] == expected]
    if task == "RULER-VT-3hop":
        values = re.findall(r"\b[A-Z]+-\d+\b", answer)
        return [bool(values) and set(values) == set(expected)]
    raise ValueError(task)


def audit(root):
    def read(name):
        return json.loads((root / (name+".json")).read_text())

    obs = read("eval_results")["benchmarks"]
    truth = {"MK-NIAH-3": ["ORBIT-4821", "QUARTZ-9104", "COBALT-3379"],
             "RULER-VT-3hop": ["PRISM-6529"], "Code-Trace": ["167"]}
    rows = []
    for item in obs:
        task = item["task"]
        if task in truth:
            new = score(task, item["ans"], truth[task])
            rows.append(dict(task=task, length=item["ctx"], original_hits=sum(item["hits"]),
                             revised_hits=sum(new), targets=len(new)))
    controlled = read("controlled_ruler_128k")
    means = {key: round(mean(x["tasks"].values()), 2) for key, x in controlled.items()}
    for key, result in controlled.items():
        if len(result["tasks"]) != 12 or means[key] != result["avg"]:
            raise ValueError(f"RULER mismatch for {key}")
    return dict(probes=rows, recomputed_ruler=means)


if __name__ == "__main__":
    print(json.dumps(audit(Path(__file__).resolve().parent / "results"), indent=2))
