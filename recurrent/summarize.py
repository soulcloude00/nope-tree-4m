"""Check matched training budgets and reproduce the reported comparisons."""
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median
import sys


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def summarize(data):
    """Return per-method scores, keeping different tasks and lengths separate."""
    env, rows = data["env"], data["rows"]
    seeds = set(env["seeds"])
    if env.get("task") == "transfer":
        return summarize_transfer(env, rows)
    if env.get("task") == "roles":
        return summarize_roles(env, rows)
    if env.get("task") == "stream":
        return summarize_stream(env, rows, data["probes"])
    if env.get("task") == "age":
        return summarize_age(env, rows, seeds)
    models = ("recurrent", "recurrent_tree", "transformer", "transformer_tree")
    if rows and "auxiliary" in rows[0]:
        return summarize_pairs(env, rows, seeds, models)
    if rows and "native" in rows[0]:
        return summarize_extrapolation(env, rows, seeds)
    tasks = {"text", "recall"} if env["task"] == "both" else {env["task"]}
    expected = {(t, s, m) for t in tasks for s in seeds for m in models}
    seen = {(r["task"], r["seed"], r["model"]) for r in rows}
    _check(seen == expected and len(rows) == len(seen), "Missing or duplicate runs")
    params = [r["parameters"] for r in rows]
    _check(max(params) <= min(params)*1.01, "Unequal parameter budgets")
    inputs, recall, speed, text = {}, defaultdict(list), defaultdict(list), defaultdict(list)

    def paired(key, value):
        _check(inputs.setdefault(key, value) == value, "Unmatched inputs")

    for r in rows:
        kind, task, seed = r["model"], r["task"], r["seed"]
        paired((task, seed), r["train"]["first_batch"])
        _check(r["train"]["trace"][-1]["step"] == env["steps"], "Incomplete training")
        rows_per_trial = set()
        for row in r["metrics"]:
            length = row["length"]
            if task == "text":
                split = row["split"]
                paired((task, split, length), row["bytes"])
                _check(row["bytes"] > 0 and all(0 < row[k] < math.inf for k in
                       ("bpb", "without_memory_bpb", "second_half_bpb")), "Invalid test score")
                rows_per_trial.add((length, split))
                text[(kind, length, split)].append(row)
            else:
                mode = row["mode"]
                paired((task, seed, length, mode), (row["echo"], row["mapped"], row["sequences"]))
                n = row["echo"] + row["mapped"]
                _check(n == row["full_depth"] and row["copy_correct"] == row["echo"] and
                       n == row["sequences"]*min(8, 2*(length//64)) and
                       all(0 <= row[k+"_correct"] <= row[k] for k in ("echo", "mapped")) and
                       0 <= row["memory_disabled"] <= n, "Invalid recall counts")
                rows_per_trial.add((length, mode))
                recall[(kind, length)].append(row)
        paired((task, "metrics"), rows_per_trial)
        _check(len(rows_per_trial) == len(r["metrics"]) == (3 if task == "text" else 8),
               "Incomplete metric panel")
        if task == "recall":
            lengths = set()
            for probe in r["speed"]:
                n = probe["tokens"]
                paired(("probe", seed, n), (probe["op"], probe["label"]))
                _check(n not in lengths and probe["seconds"] and
                       all(0 < t < math.inf for t in probe["seconds"]), "Invalid timing")
                lengths.add(n)
                speed[(kind, n)].append(probe)
            paired(("sizes", kind.startswith("recurrent")), lengths)

    result = {}
    for task in sorted(tasks):
        for kind in models:
            panel = [r for r in rows if r["task"] == task and r["model"] == kind]
            seconds = [r["train"]["trace"][-1]["seconds"] for r in panel]
            _check(len({r["parameters"] for r in panel}) == 1 and all(0 < t < math.inf for t in seconds),
                   "Inconsistent model or timing")
            result[f"training/{task}/{kind}"] = dict(parameters=panel[0]["parameters"], seconds=mean(seconds))
    for (kind, length), values in sorted(recall.items()):
        total = {k: sum(r[k] for r in values) for k in ("echo", "mapped", "echo_correct", "mapped_correct",
                                                        "memory_disabled", "copy_correct", "all_correct_seqs")}
        total["correct"] = total["echo_correct"]+total["mapped_correct"]
        total["n"] = total["echo"]+total["mapped"]
        result[f"recall/{length}/{kind}"] = total
    for (kind, length, split), values in sorted(text.items()):
        scores = [r["bpb"] for r in values]
        result[f"text/{split}/{length}/{kind}"] = dict(bpb=mean(scores), low=min(scores), high=max(scores),
            disabled_bpb=mean(r["without_memory_bpb"] for r in values),
            accuracy=mean(r["correct"]/r["bytes"] for r in values))
    for (kind, length), probes in sorted(speed.items()):
        _check(len(probes) == len(seeds), "Missing timing")
        times = [median(p["seconds"]) for p in probes]
        result[f"speed/{length}/{kind}"] = dict(seconds=median(times), low=min(times), high=max(times),
            peak_bytes=max(p["peak_bytes"] or 0 for p in probes) or None,
            correct=sum(p["prediction"] == p["label"] for p in probes), n=len(probes))
    return result


def summarize_extrapolation(env, rows, seeds, original=None):
    kind = env["model"]
    _check(len(rows) == len(seeds) and {r["seed"] for r in rows} == seeds, "Missing repeat")
    if original is not None:
        _check(original["env"]["corpus"] == env["corpus"], "Corpus changed")
        train = {r["seed"]: r["train"]["first_batch"] for r in original["rows"]
                 if r["model"] == kind}
        _check(all(train[r["seed"]] == r["train"]["first_batch"] for r in rows), "Training inputs changed")
    _check(all(r["train"]["trace"][-1]["step"] == env["steps"] for r in rows), "Incomplete training")
    result = {}
    policies = ("native",) if kind == "recurrent_tree" else ("native", "unscaled", "window", "uniform", "graded")
    for policy in policies:
        n = env["length"] if policy == "native" else env["test_length"]
        count = ((env["corpus"]["test"]["bytes"]-1)//n)*n
        scores = [r[policy] for r in rows]
        _check(all(r["split"] == "test" and r["length"] == n and r["bytes"] == count and
                   0 < r["bpb"] < math.inf for r in scores), "Different evaluation windows")
        result[f"positions/{kind}/{policy}"] = dict(bpb=mean(r["bpb"] for r in scores),
            accuracy=mean(r["correct"]/count for r in scores))
    count = env["corpus"]["test"]["bytes"]-1
    continuous = [r["continuous"] for r in rows]
    _check(all(r["bytes"] == count and r["chunk"] == 2048 for r in continuous), "Missing stream targets")
    for variant in ("reset", "state", "tree", "both"):
        scores = [r[variant] for r in continuous]
        _check(all(0 <= r["correct"] <= count and 0 < r["bpb"] < math.inf for r in scores),
               "Invalid stream metrics")
        result[f"continuous/{kind}/{variant}"] = dict(bpb=mean(r["bpb"] for r in scores),
            accuracy=mean(r["correct"]/count for r in scores))
    for trie in ("trie_all", "trie_local"):
        ref = continuous[0][trie]
        _check(all(r[trie] == ref for r in continuous), "Changed trie reads")
        result[f"continuous/{kind}/{trie}"] = ref
    return result


def summarize_age(env, rows, seeds):
    result, inputs, reads = {}, {}, {}
    policies, selected = env["policies"], env["selected"]
    expected = {(m, s) for m in selected for s in seeds}
    _check("recurrent_tree" in selected and len(rows) == len(expected) and
           {(r["model"], r["seed"]) for r in rows} == expected, "Missing or duplicate age runs")
    for row in rows:
        first = row["train"]["first_batch"]
        _check(inputs.setdefault(row["seed"], first) == first, "Unmatched training inputs")
        _check(row["train"]["trace"][-1]["step"] == env["steps"], "Incomplete training")
    for kind, choice in selected.items():
        group = [r for r in rows if r["model"] == kind]
        for split in ("validation", "test"):
            options = ("persistent", "rolling", *(policies if split == "validation" else [choice]))
            n = env["corpus"][split]["bytes"]-1
            _check(all(set(r[split]) == set(options) for r in group), "Unexpected age policies")
            for option in options:
                scores = [r[split][option] for r in group]
                for s in scores:
                    _check(s["bytes"] == n and 0 <= s["correct"] <= n and 0 < s["bpb"] < math.inf
                           and 0 < s["seconds"] < math.inf and s["peak_bytes"] > 0, "Invalid age scores")
                    remote = s.get("remote", {})
                    _check(set(remote) == set(policies.get(option, {})) and
                           reads.setdefault((split, option), remote) == remote and
                           all(0 <= a["correct"] <= a["reads"] for a in remote.values()) and
                           sum(a["reads"] for a in remote.values()) <= n, "Inconsistent remote reads")
                result[f"age/{kind}/{split}/{option}"] = dict(
                    bpb=mean(r["bpb"] for r in scores), accuracy=mean(r["correct"]/n for r in scores),
                    seconds=median(r["seconds"] for r in scores), peak_bytes=max(r["peak_bytes"] for r in scores),
                    remote=scores[0].get("remote", {}))
            if split == "validation":
                best = min(policies, key=lambda p: result[f"age/{kind}/validation/{p}"]["bpb"])
                _check(best == choice, "Policy differs from validation selection")
    return result


def summarize_roles(env, rows):
    """Compare paired query sets without pooling training seeds as new questions."""
    seeds = env["seeds"]
    modes = ("base", "aliases", "random", "random_aliases", "transformer", "transformer_aliases")
    if "pretraining" in env:
        comparison = env["pretraining"]
        left, right = comparison["recurrent"], comparison["transformer"]
        _check(left["sha256"] == env["checkpoint"] and left["model"] == "recurrent_tree" and
               right["model"] == "transformer_tree" and
               left["fit"]["first_batch"] == right["fit"]["first_batch"] and
               all(left[k] == right[k] for k in ("seed", "steps", "batch", "length", "torch", "corpus")),
               "Unmatched pretraining")
        modes += ("transformer_pretrained", "transformer_pretrained_aliases")
    expected = {f"{name}_{s}" for s in seeds for name in modes}
    readers = env["readers"]
    _check(set(readers) == expected, "Incomplete training panel")
    for s in seeds:
        runs = [readers[f"{name}_{s}"] for name in modes]
        _check(len({r["draws"] for r in runs}) == 1, "Unmatched minibatches")
        for name, r in zip(modes, runs):
            parameters = 303648 if name.startswith("transformer") else 303936
            _check(r["training"] == r["unique"] == 180 and r["validation"] == 36 and
                   0 < r["selected"] <= r["steps"] == 160 and r["batch"] == 24 and
                   r["parameters"] == parameters and r["seed"] == s and 0 <= r["correct"] <= 36, "Invalid reader budget")
    panels = {"previous", "new", "both_renamed", "fresh", "query_renamed"}
    _check(len(rows) == 15 and {r["task"] for r in rows} == panels, "Missing role comparison")
    _check(len({r["digest"] for r in rows}) == 15, "Duplicate history and questions")
    result = {}
    for panel in sorted(panels):
        group = [r for r in rows if r["task"] == panel]
        _check(len(group) == len({r["seed"] for r in group}) == 3, "Duplicate seed")
        methods = {"pretrained", "random", "lexical", "first_key"}
        if panel in ("fresh", "query_renamed"):
            methods |= expected | {"lexical_aliases"}
        total = 24 if panel == "previous" else 72
        counts = {m:0 for m in sorted(methods)}
        for r in group:
            _check(set(r["scores"]) == methods, "Missing control")
            for m,entry in r["scores"].items():
                _check(0 <= entry["correct"] <= entry["count"] == total and
                       0 <= entry["missing"] <= total-entry["correct"], "Invalid role accuracy")
                counts[m] += entry["correct"]
        result["roles/"+panel] = dict(questions=total*3, correct=counts)
    return result



def summarize_transfer(env, rows):
    """Paired answer changes. Different seeds reuse the same questions."""
    families, seeds = set(env["training"]), env["seeds"]
    _check(families in ({"recurrent"}, {"recurrent","transformer"}) and seeds == [37,101,149],
           "Incomplete transfer controls")
    expected = {(f,s) for f in families for s in seeds}
    _check({(r["family"], r["seed"]) for r in rows} == expected and len(rows) == len(expected),
           "Missing or duplicate transfer run")
    _check(len({(v["width"], v["layers"], v["first_batch"]) for v in env["training"].values()}) == 1,
           "Unmatched transfer checkpoints")
    totals = {"known": (216, 12), "renamed": (216, 12), "new_phrasing": (864, 12),
              "different_initials": (2592, 36)}
    _check(set(env["panels"]) == set(totals) and len({v["sha256"] for v in env["panels"].values()}) == 4,
           "Incomplete transfer panels")
    result, batches = {}, {}
    for r in rows:
        _check(set(r["scores"]) == set(totals), "Missing transfer panel")
        for training in (r["reader"], r["taught"]):
            _check(training["seed"] == r["seed"] and training["training"] == training["unique"] == 180 and
                   training["validation"] == 36 and 0 < training["selected"] <= training["steps"] == 160 and
                   training["batch"] == 24 and batches.setdefault(r["seed"],training["draws"]) == training["draws"],
                   "Unmatched transfer training")
        for task, scores in r["scores"].items():
            n, forms = totals[task]
            info = env["panels"][task]
            _check((info["questions"], info["forms"]) == (n, forms), "Changed transfer inputs")
            keys = {"base","first","mean","both","letters","random"}
            if env["glove"]:
                keys.add("glove")
            if task in ("known", "renamed"):
                keys.update(("taught", "taught_transfer"))
            _check(set(scores) == keys, "Missing transfer ablation")
            label = f'transfer/{r["family"]}/{task}'
            out = result.setdefault(label, dict(questions=n, forms=forms, correct={}, gained={}, lost={}))
            for key, row in scores.items():
                orig = scores["taught" if key.startswith("taught") else "base"]
                _check(0 <= row["gained"] <= n-orig["correct"] and 0 <= row["lost"] <= orig["correct"]
                       and row["correct"] == orig["correct"]+row["gained"]-row["lost"]
                       and 0 <= row["missing"] <= n-row["correct"], "Invalid transfer pairs")
                if task == "known" or key in ("base", "taught", "taught_transfer"):
                    _check(row["gained"] == row["lost"] == 0 and row["digest"] == orig["digest"],
                           "Transfer changed a protected answer")
                for metric in ("correct","gained","lost"):
                    out[metric].setdefault(key, []).append(row[metric])
    for out in result.values():
        out["mean_percent"] = {k: round(100*mean(v)/out["questions"], 3) for k,v in out["correct"].items()}
    return result


def summarize_stream(env, rows, probes):
    """Check that a validation-only decision produces the recorded test improvements."""
    selected = env["selected"]
    _check(len(rows) == 4 and set(selected) == {"8", "16"}, "Missing reader controls")
    result = {}
    for split in ("validation", "test"):
        pair = {r["max_phrases"]:r for r in rows if r["split"] == split}
        _check(set(pair) == {None, 65536}, "Missing a matched memory cap")
        full, limited = pair[None], pair[65536]
        size = env["train"]["corpus"][split]["bytes"] - 1
        _check(full["checked"] == full["targets"] == limited["targets"] == size,
               "Incomplete stream verification")
        deltas, reads = [], 0
        for width, alpha in selected.items():
            group = full["calibration"][width]
            reads += group["count"]
            scores = group["scores"]
            if split == "validation":
                _check(len(scores) == 8 and min(scores, key=lambda x:x["delta_bits"])["alpha"] == alpha,
                       "Selection differs from validation minimum")
            else:
                _check([r["alpha"] for r in scores] == [alpha], "Unexpected test selection")
            deltas.append(next(item for item in scores if item["alpha"] == alpha))
        _check(reads == full["remote"], "Inconsistent read counts")
        expected = full["bpb"] + sum(r["delta_bits"] for r in deltas)/size
        _check(abs(expected - full["mixed_bpb"]) < 1e-7 and
               full["mixed_correct"] == full["correct"] + sum(r["delta_correct"] for r in deltas),
               "Inconsistent calibrated metrics")
        result["stream/"+split] = dict(limited=limited["bpb"], full=full["bpb"],
                                        mixed=full["mixed_bpb"], correct=full["mixed_correct"])
    _check(len(probes) == 3 and len({p["sha256"] for p in probes}) == 3, "Missing histories")
    for panel in probes:
        _check(panel["length"] == env["horizon"] and panel["seconds"] > 0, "Invalid prefill")
        names = {row["station"] for row in panel["rows"]}
        expected = {(x, task) for x in names for task in ("literal", "paraphrase")}
        _check(len(names) == 24 and len(panel["rows"]) == 48 and
               {(r["station"], r["task"]) for r in panel["rows"]} == expected, "Unpaired questions")
        for r in panel["rows"]:
            _check(r["expected"] == str(r["records"][-1][1]).encode().hex(), "Incorrect latest code")
            for method in ("model", "mixed", "suffix_copy"):
                key = f"stream/{r['task']}/{method}"
                counts = result.setdefault(key, dict(n=0, correct=0, updated_correct=0))
                counts["n"] += 1
                if r[method] == r["expected"]:
                    counts["correct"] += 1
                    counts["updated_correct"] += int(len(r["records"]) > 1)
    return result


def summarize_pairs(env, rows, seeds, models):
    expected = {(s, m, a) for s in seeds for m in models for a in (False, True)}
    seen = {(r["seed"], r["model"], r["auxiliary"]) for r in rows}
    _check(seen == expected and len(rows) == len(seen), "Missing or duplicate two-read runs")
    scores = defaultdict(lambda: defaultdict(int))
    labels, inputs = {}, {}
    for r in rows:
        seed, model, aux = r["seed"], r["model"], r["auxiliary"]
        first = r["train"]["first_batch"]
        _check(inputs.setdefault(seed, first) == first, "Unmatched training inputs")
        _check(r["train"]["trace"][-1]["step"] == env["steps"], "Incomplete training")
        method = model+("/auxiliary" if aux else "/direct")
        panel = {(n, m) for n in (256, 2048) for m in ("random", "near", "early", "update")}
        _check(len(r["metrics"]) == 8 and {(t["length"], t["mode"]) for t in r["metrics"]} == panel,
               "Incomplete two-read tests")
        for t in r["metrics"]:
            target = scores[f"pairs/{t['length']}/{method}"]
            _check(t["questions"] == 512 and 0 <= t["correct"] <= 512 and
                   0 <= t["memory_disabled"] <= 512, "Invalid two-read counts")
            for key in ("questions", "correct", "memory_disabled"):
                target[key] += t[key]
            if aux:
                _check(0 <= t["operands_correct"] <= 1024, "Invalid auxiliary counts")
                target["operands_correct"] += t["operands_correct"]
        if model.startswith("recurrent"):
            probe = r["long"]
            _check(labels.setdefault(seed, probe["label"]) == probe["label"] and
                   probe["tokens"] == 4000000 and probe["op"] == "xor", "Unmatched long probes")
            target = scores[f"pairs/4000000/{method}"]
            target["questions"] += 1
            target["correct"] += int(probe["prediction"] == probe["label"])
    return scores


if __name__ == "__main__":
    for file in sys.argv[1:]:
        print(json.dumps(summarize(json.loads(Path(file).read_text())), indent=2, allow_nan=False))
