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
    if env.get("task") == "projection":
        return summarize_projection(env,rows)
    if env.get("task") == "replication":
        return summarize_replication(env,rows)
    if env.get("task") == "retuning":
        return summarize_retuning(env,rows)
    if env.get("task") == "latency":
        return summarize_latency(env,rows)
    if env.get("task") == "scaling":
        return summarize_scaling(env, rows)
    if env.get("task") in ("rate_ablation","readout_ablation"):
        return summarize_rate(env, rows)
    if env.get("task") == "opening":
        return summarize_opening(env,rows)
    if env.get("task") == "reopen":
        return summarize_reopen(env,rows)
    if env.get("task") == "quotes":
        return summarize_quotes(env,rows)
    if env.get("task") == "frames":
        return summarize_frames(env,rows)
    if env.get("task") == "transfer_scale":
        return summarize_transfer_scale(env, rows)
    if env.get("task") == "transfer":
        return summarize_transfer(env, rows)
    if env.get("task") == "roles":
        return summarize_roles(env, rows)
    if env.get("task") == "prefix_trials":
        return summarize_trials(env, rows)
    if env.get("task") == "boilerplate":
        return summarize_boilerplate(env,rows)
    if env.get("task") == "terms":
        return summarize_terms(env,rows)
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




def summarize_rate(env, rows):
    """Reject mismatched training and incomplete comparisons, including timeouts."""
    common = {"recurrent_tree":11150848, "transformer_tree":11148800}
    grouped = {k:11165952 for k in ("adaptive_innovation","adaptive_raw","fixed_innovation","fixed_raw")}
    readout = env["task"] == "readout_ablation"
    expected = ({"signed":11150848,"boundary":11150848,"cached_transformer":11148800} if readout
                else {**common,**grouped})
    _check(len(rows) == len(expected) and {r["model"] for r in rows} == set(expected)
           and "partial" not in env, "Incomplete architecture ablation")
    _check(env["seeds"] == [37] and env["width"] == 512 and env["layers"] == 4 and
           env["steps"] == 3200 and env["batch"] == 32 and env["length"] == env["attention_window"] == 256
           and env["lr"] == .001 and env["policy"] == "phrase8_16" and env["chunk"] == 2048
           and (env["auxiliary"] == 0 if readout else env["auxiliary"] == .15 and env["fast"] == 128),
           "Changed architecture budget")
    _check(len({(r["fit"]["first_batch"],r["generator"]) for r in rows}) == 1,
           "Unmatched training windows")
    result = {}
    for r in rows:
        name, trace = r["model"], r["fit"]["trace"]
        _check(r["parameters"] == expected[name] and trace[-1]["step"] == 3200
               and all(math.isfinite(t["mean_nats"]) and t["seconds"]>0 for t in trace),
               "Wrong size or training budget")
        for task in ("validation","test","reset") + (("overlap",) if "overlap" in r else ()):
            d = r[task]
            count = env["corpus"]["validation" if task=="validation" else "test"]["bytes"]-1
            if task == "reset":
                count = count//256*256
            _check(d["bytes"] == count and math.isfinite(d["bpb"]) and d["bpb"]>0
                   and 0<=d["correct"]<=count and (task=="reset" or d["seconds"]>0), "Invalid stream score")
        out = dict(parameters=r["parameters"], train_seconds=trace[-1]["seconds"],
                   reset=r["reset"]["bpb"], validation=r["validation"]["bpb"], test=r["test"]["bpb"],
                   test_seconds=r["test"]["seconds"], accuracy=r["test"]["correct"]/r["test"]["bytes"])
        if readout:
            timing = r["timing"]
            _check(timing["prefix"] == 65536 and timing["tail"] == 64
                   and len(timing["prefix_seconds"]) == len(timing["tail_seconds"]) == 3
                   and min(timing["prefix_seconds"]+timing["tail_seconds"])>0, "Incomplete timings")
            out["prefill_bytes_s"] = round(timing["prefix"]/median(timing["prefix_seconds"]))
            out["step_bytes_s"] = round(timing["tail"]/median(timing["tail_seconds"]),2)
            if name == "cached_transformer":
                _check(abs(r["overlap"]["bpb"]-r["test"]["bpb"]) < .01,
                       "Cached attention differs materially from overlap")
                out["overlap_bpb"] = r["overlap"]["bpb"]
        result[name] = out
    return result


def summarize_scaling(env, rows):
    """Verify complete CPU scores and the online likelihood bounds, with rounding tolerance."""
    _check(len(rows)>0 and len({r["training"]["sha256"] for r in rows}) == len(rows),
           "Duplicate or missing scaling result")
    _check(env["bins"] == 30 and env["experts"] == 20 and env["chunk"] == 2048
           and env["horizon"] == 4_000_000, "Changed calibration budget")
    splits = env.get("external", {k: env["corpus"][k] for k in ("validation","test")})
    _check(splits and len({x["sha256"] for x in splits.values()}) == len(splits), "Missing or duplicate text")
    modes = set()
    if "continuation_bins" in env:
        _check(env["continuation_bins"] == 48, "Wrong continuation budget")
        methods = ["length","information","mixture"]
        if "cursor_bins" in env:
            _check(env["cursor_bins"] == 24, "Wrong tracking budget")
            methods.append("cursor")
        modes = {p+k for p in ("","adaptive_") for k in methods}
    result = {}
    first = set()
    for r in rows:
        train = r["training"]
        first.add(train["fit"]["first_batch"])
        _check(train["length"]==256 and train["steps"]==train["fit"]["trace"][-1]["step"]==3200
               and train["batch"]==32 and [train["seed"]]==env["seeds"] and train.get("scheduled",3200)==3200,
               "Incomplete scaling run")
        d, layers = train.get("width",96), train.get("layers",3)
        _check(train["model"] in ("two_rate","transformer_tree","recurrent_tree"), "Unknown architecture")
        two = train["model"]=="two_rate"
        if two:
            fast = train["groups"]["fast"]
            count = 21*fast**2 + 1038*fast + 3*fast*d + layers*(10*d*d+3*d) + d
        elif train["model"] == "transformer_tree":
            _check(r.get("attention") == dict(window=256,cached=True,chunk=256), "Unmatched attention window")
            count = d*(d+775)+layers*(10*d*d+2*d)
        else:
            count = d*(d+775)+layers*(10*d*d+3*d)
        _check(r["parameters"]==count,"Wrong parameter count")
        key = f'{train["model"]}/{count}/{train.get("readout","silu")}'
        _check(key not in result, "Duplicate scaling configuration")
        out = result[key] = {}
        for split, source in splits.items():
            row = r[split]
            n = source["bytes"]-1
            _check(row["targets"] == n and row["network_seconds"]>0, "Incomplete split")
            groups = row["completed"]
            _check((n//16 <= groups <= (n*13)//16) if two else groups==0, "Invalid group count")
            scores = row["scores"]
            _check(set(scores) == {"base","fixed","adaptive"} | modes and all(
                0<d["bpb"]<100 and 0<=d["correct"]<=n and (k in modes or d["extra_seconds"]>=0)
                for k,d in scores.items()),
                "Invalid copy comparison")
            _check((scores["adaptive"]["bpb"]-scores["base"]["bpb"])*n <= env["bins"]+1 and
                   (scores["adaptive"]["bpb"]-scores["fixed"]["bpb"])*n <=
                   env["bins"]*math.log2(2*(env["experts"]-1))+1, "Copy regret bound failed")
            for method in modes:
                entry = scores[method]
                prefix = "adaptive_" if method.startswith("adaptive_") else ""
                ref = scores["adaptive" if prefix else "base"]
                shared = row[prefix+"continuations"]
                bound = env["cursor_bins"] if method == prefix+"cursor" else env["continuation_bins"]
                if method == prefix+"mixture":
                    best = min(scores[prefix+k]["bpb"] for k in ("information","length"))
                    _check((entry["bpb"]-ref["bpb"])*n <= 1+1 and (entry["bpb"]-best)*n <= 3+1,
                           "Mixture regret bound failed")
                _check(shared["storage"] > 0 and shared["seconds"]>0 and 0 <= entry["lost"] <= ref["correct"] and
                       0 <= entry["gained"] <= n-ref["correct"] and
                       entry["correct"] == ref["correct"]+entry["gained"]-entry["lost"] and
                       (entry["bpb"]-ref["bpb"])*n <= bound+1,
                       "Inconsistent continuation comparison")
            out[split] = {k:v["bpb"] for k,v in scores.items()}
            out[split]["delta_correct"] = scores["adaptive"]["correct"]-scores["fixed"]["correct"]
            if two and groups:
                out[split]["bytes_per_group"] = round(n/groups,3)
    _check(len(first)==1, "Scaling runs used different first batches")
    return result


TRANSFER_PANELS = {"known": (216, 12), "renamed": (216, 12), "new_phrasing": (864, 12),
                   "different_initials": (2592, 36)}


def strict_score(row, forms):
    audit = row.get("attribution")
    _check(isinstance(audit, dict), "Missing word attribution")
    _check(audit["forms"] == forms and
           max(0, audit["field"] + audit["word"] - forms) <= audit["both"] <= min(audit["field"], audit["word"])
           and max(audit["field"], audit["word"]) <= forms
           and 0 <= audit["strict_correct"] <= row["correct"]
           and (audit["both"] or audit["strict_correct"] == 0), "Invalid word attribution")
    return audit["strict_correct"]


def summarize_transfer_scale(env, rows):
    seeds = env["seeds"]
    expected = {(k, s) for k in env["encoders"] for s in seeds}
    _check(seeds == [37,101,149] and len(set(env["encoders"].values())) == len(env["encoders"]) >= 2
           and len(rows) == len(expected) and {(r["encoder"],r["seed"]) for r in rows} == expected,
           "Incomplete frozen encoder comparison")
    _check(set(env["references"]) == set(env["panels"]) == set(TRANSFER_PANELS) and
           all(env["readers"][str(s)]["seed"] == s and env["readers"][str(s)]["parameters"] == 303936
               for s in seeds), "Changed transfer reader")
    result = {}
    for row in rows:
        scores = row["scores"]
        _check(set(scores) == set(TRANSFER_PANELS), "Incomplete frozen score")
        outputs = result.setdefault(row["encoder"], {})
        for key, (n, forms) in TRANSFER_PANELS.items():
            ref = env["references"][key][seeds.index(row["seed"])]
            info, entry = env["panels"][key], scores[key]
            _check((info["questions"],info["forms"]) == (n,forms)
                   and 0 <= entry["lost"] <= ref["correct"] and 0 <= entry["gained"] <= n-ref["correct"]
                   and entry["correct"] == ref["correct"] - entry["lost"] + entry["gained"]
                   and 0 <= entry["missing"] <= n-entry["correct"], "Invalid encoder pairing")
            out = outputs.setdefault(key, dict(questions=0,correct=0))
            out["questions"] += n
            out["correct"] += entry["correct"]
            if key == "known":
                _check(entry == ref, "Changed protected predictions")
            else:
                out["strict"] = out.get("strict",0) + strict_score(entry, forms)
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
    totals = TRANSFER_PANELS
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
                else:
                    out.setdefault("strict", {}).setdefault(key, []).append(strict_score(row, forms))
                for metric in ("correct","gained","lost"):
                    out[metric].setdefault(key, []).append(row[metric])
    for out in result.values():
        for old, new in (("correct", "mean_percent"), ("strict", "strict_percent")):
            if old in out:
                out[new] = {k: round(100*mean(v)/out["questions"], 3) for k,v in out[old].items()}
    return result


def summarize_terms(env,rows):
    expected = {"historical":[3877,4523,6301],"dense":[25537,25609,25703],"noisy":[30557,30703,30851],
                "insert":[39209,39301,39409],"transfer":[45307,45413,45737]}
    _check(env["seeds"] == expected and env["bytes"] == 4000000 and env["probes"] == 32 and
           len(rows)==len({r["sha256"] for r in rows})==15 and
           {(r["task"],r["seed"]) for r in rows} == {(t,s) for t,ss in expected.items() for s in ss},
           "Incomplete lexical histories")
    result = {}
    for row in rows:
        panels = row["scores"]
        task = row["task"]
        _check(row["bytes"]==4000000 and 0<row["lines"]<=row["bytes"] and row["seconds"]>0 and
               0<=row["slots"]<=row["terms"]<=row["postings"]<=row["terms"]*env["probes"],
               "Invalid lexical index")
        wanted = ({"literal","paraphrase","absent_subject"} if task=="historical" else
                  {"unchanged","revised","absent_subject","absent_field"})
        if task in ("noisy","insert","transfer"):
            wanted.add("distractor")
        _check(set(panels)==wanted,"Incomplete lexical panels")
        count = 0
        for name, panel in panels.items():
            _check(set(panel)=={"inputs","plain","guard","slots","aligned","shared"} and len(panel["inputs"])==64,
                   "Missing lexical comparison")
            n = panel["plain"]["queries"]
            negative = name.startswith("absent")
            if task=="historical":
                _check(n==24,"Unmatched repeated log")
            elif negative:
                _check(n==192,"Incomplete negative questions")
            else:
                _check(0<n<=192 and (task in ("noisy","insert","transfer") or n==96),"Invalid record queries")
                count += n
            for method in ("plain","guard","slots","aligned","shared"):
                v = panel[method]
                a,c,b = v["abstained"],v["correct"],v["wrong_source"]
                _check(v["queries"]==n and len(v["sha256"])==64 and 0<v["median_ms"]<math.inf
                       and 0<=a<=n and 0<=c<=n and 0<=b<=n-c and
                       ((c==a and b==0) if negative else a+b+c<=n),"Invalid lexical outcome")
                entry = result.setdefault(f"{task}/{name}/{method}",dict(queries=0,correct=0,abstained=0))
                for key in entry:
                    entry[key] += v[key]
        _check(task=="historical" or count==192,"Missing positive questions")
    return result


def summarize_boilerplate(env,rows):
    expected = [42409,42533,42611]
    _check(env["seeds"]==expected and [p["seed"] for p in rows]==expected and
           len({p["sha256"] for p in rows})==3 and env["horizon"]==4_000_000 and
           env["chunk"]==2048 and env["threads"]==1,"Unmatched boilerplate histories")
    out = {}
    for panel in rows:
        trials = panel["trials"]
        _check(len(trials)==len({r["label"] for r in trials})==24 and panel["seconds"]>0 and
               all(sum(r["tail"]==n for r in trials)==8 for n in (9,42,120)) and
               sum(len(r["updates"])==2 for r in trials)==8, "Incomplete tail coverage")
        for r in trials:
            writes = r["updates"]
            _check(len(writes) in (1,2) and (len(writes)==1 or writes[0][0]<writes[1][0]) and
                   all(0<pos<env["horizon"] and len(bytes.fromhex(v))==4 for pos,v in writes) and
                   writes[-1][1].encode().hex()==r["expected"]==r["literal"], "Invalid address control")
            modes = ("model","mixed","mixture","cursor","prompt","extended","last16","literal")
            for m in modes + (("local",) if env.get("local") else ()):
                _check(len(bytes.fromhex(r[m]))==8, "Partial eight-byte answer")
                d = out.setdefault(m,dict(correct=0,updated=0,questions=0,by_tail={9:0,42:0,120:0}))
                d["questions"] += 1
                if r[m]==r["expected"]:
                    d["correct"] += 1
                    d["updated"] += int(len(writes)==2)
                    d["by_tail"][r["tail"]] += 1
    return out


def summarize_trials(env, rows):
    _check(env["horizon"] == 4000000 and env["seeds"] == [3877,4523,6301] and
           [r["seed"] for r in rows] == env["seeds"] and len({r["sha256"] for r in rows})==3,
           "Incomplete prefix trials")
    result = {}
    for stream in rows:
        trials = stream["trials"]
        _check(0<stream["journal"]<stream["storage"] and stream["seconds"]>0 and
               len(trials)==48 and len({r["station"] for r in trials})==24 and
               sum(r["updated"] for r in trials)==16 and
               len({(r["station"],r["task"]) for r in trials})==48, "Unmatched prefix questions")
        for r in trials:
            _check(r["copy"]["prediction"] == r["trial"]["prediction"] and
                   r["task"] in ("literal","paraphrase") and
                   all(0 < r[k]["first_ms"] <= r[k]["total_ms"] < math.inf for k in ("copy","trial")),
                   "Divergent prefix trials")
            methods = ("model","mixed","length","information","mixture")
            for method in methods + tuple(k for k in ("cursor","prompt","local") if env.get(k)):
                pred = r["trial"]["prediction"] if method=="mixture" else r[method]
                _check(len(bytes.fromhex(pred)) == len(bytes.fromhex(r["expected"])) == 4,"Incomplete answer")
                out = result.setdefault(r["task"]+"/"+method,dict(correct=0,updated=0,questions=0))
                out["questions"] += 1
                if pred==r["expected"]:
                    out["correct"] += 1
                    out["updated"] += int(r["updated"])
    for k in ("copy","trial"):
        result[k] = {m:median(r[k][m] for stream in rows for r in stream["trials"])
                     for m in ("first_ms","total_ms")}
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


def summarize_opening(env,rows):
    budget = {"full","saved","recent",0,2048,16384,65536}
    _check(env["seeds"]==[88471] and env["threads"]["torch"]==1 and env["bytes"]==4_000_000
           and all(len(env[k])==64 for k in ("history","fresh","library","checkpoint","news"))
           and env["news_offset"]==188469 and len(rows)==len(budget)
           and {r["method"] for r in rows}==budget and rows[0]["method"]=="full",
           "Incomplete first-open experiment")
    result = {}
    ref = rows[0]
    for r in rows:
        name,quotes = r["method"],r["quotes"]
        _check(len(r["time"])==(1 if name=="full" else 5) and
               all(0<x[k]<math.inf for x in r["time"] for k in ("wall_ns","cpu_ns"))
               and len(quotes["answers"])==72 and all(len(x)==64 for x in quotes["answers"]),
               "Invalid initialization times or answer hashes")
        changed = sum(x!=y for x,y in zip(quotes["answers"],ref["quotes"]["answers"],strict=True))
        c,g,l = (quotes[k] for k in ("correct","gained","lost"))
        _check(0<=g<=c<=72 and 0<=l<=72-c and g+l<=changed
               and c==ref["quotes"]["correct"]+g-l,"Invalid paired quotes")
        row = result[str(name)] = dict(correct=c,changed=changed)
        for key in ("wall","cpu"):
            row[key+"_ms"] = median(x[key+"_ns"] for x in r["time"])/1e6
        for group,n in (("first",256),("all",65536)):
            x = r["text"][group]
            c,g,l,d = (x[k] for k in ("correct","gained","lost","changed"))
            _check(x["targets"]==n and 0<x["bpb"]<100 and -1e-6<=x["kl_bits"]<math.inf
                   and 0<=g<=c<=n and 0<=l<=n-c and g+l<=d<=n-c+g
                   and c==ref["text"][group]["correct"]+g-l
                   and (name not in ("full","saved") or d==x["kl_bits"]==0),
                   "Invalid fresh-text controls")
            row[group] = dict(bpb=x["bpb"],correct=c,changed=d)
        _check(name!="saved" or (quotes==ref["quotes"] and r["text"]==ref["text"]),
               "Saved prefix is not identical")
    return result


def summarize_reopen(env,rows):
    def timing(x):
        return all(0<x[k]<math.inf for k in ("wall_ns","cpu_ns"))
    _check(env["seeds"]==[88471] and env["threads"]["torch"]==1 and env["bytes"]==4_000_000
           and all(len(env[k])==64 for k in ("library","checkpoint","history","saved_sha256"))
           and 0<env["state_bytes"]<env["saved_bytes"]<env["index_bytes"]
           and env["bank_bytes"]==1920
           and 32<env["saved_bytes"]-env["state_bytes"]-env["bank_bytes"]<=4096
           and timing(env["initial"]) and timing(env["write"])
           and [row["repeat"] for row in rows]==list(range(6))
           and all(timing(r["load"]) and len(r["cases"])==12 for r in rows),
           "Incomplete saved history or timings")
    cases = [c for row in rows for c in row["cases"]]
    _check(len({c["start"] for c in cases})==72 and all(
        sum((c["width"],c["count"])==(w,n) for c in cases)==8
        for w in (16,64,256) for n in (8,64,256)),"Mismatched question schedules")
    for c in cases:
        _check(0<=c["start"]<=env["bytes"]-c["width"]-c["count"] and
               c["ordinary"]==c["restored"] and c["ordinary"]["sha256"]==c["shortcut"] and
               len(c["shortcut"])==len(c["ordinary"]["scores"])==64,
               "Changed output or logits after reopening")
    report = dict(answers=len(cases),positions=sum(c["width"]+c["count"]-1 for c in cases),
                  saved_bytes=env["saved_bytes"],index_bytes=env["index_bytes"])
    for name in ("wall","cpu"):
        k = name+"_ns"
        total = env["initial"][k]
        load = median(r["load"][k] for r in rows)
        report[name] = dict(initial_seconds=total/1e9,write_ms=env["write"][k]/1e6,
                            reload_ms=load/1e6,ratio=total/load)
    return report


def summarize_quotes(env,rows):
    _check(env["bytes"]==4_000_000 and env["threads"]["torch"]==1 and env["prefix_seconds"]>0 and
           env["seeds"]==[88471] and len(env["history"])==len(env["checkpoint"])==64 and
           len(rows)==len({row["start"] for row in rows})==72 and
           [p["name"] for p in env["parts"]]==["validation","test","book1","book2","news"],
           "Incomplete quote histories")
    report = {}
    for width in (16,64,256):
        for count in (8,64,256):
            subset = [r for r in rows if (r["width"],r["count"])==(width,count)]
            _check(len(subset)==8 and [x["certify_first"] for x in subset]==[True,False]*4,
                   "Unpaired quote prompts")
            for r in subset:
                a,b = r["ordinary"],r["shortcut"]
                _check(0<=r["start"]<=r["source"]<=env["bytes"]-width and
                       r["start"]+width+count<=env["bytes"] and
                       a["skipped"]==0 and 0<=b["skipped"]<count and
                       len(r["literal"])==len(r["expected"])==len(a["sha256"])==64 and
                       (r["source"]!=r["start"] or r["expected"]==r["literal"]) and
                       a["sha256"]==b["sha256"] and all(0<x[k]<math.inf for k in ("cpu_ns","wall_ns")
                                                       for x in (a,b)), "Invalid greedy comparison")
            entry = report[f"{width}/{count}"] = dict(
                correct=sum(r["expected"]==r["ordinary"]["sha256"] for r in subset),
                literal=sum(r["expected"]==r["literal"] for r in subset),
                skipped=sum(r["shortcut"]["skipped"] for r in subset), calls=8*(count-1))
            for k in ("cpu_ns","wall_ns"):
                values = [(r["ordinary"][k],r["shortcut"][k]) for r in subset]
                entry[k.removesuffix("_ns")] = dict(ordinary_ms=median(a for a,_ in values)/1e6,
                    shortcut_ms=median(b for _,b in values)/1e6,paired_speedup=median(a/b for a,b in values))
    return report


def summarize_frames(env,rows):
    seeds = [37,101,149]
    orders = [None,731,997,1597]
    sizes = dict(known=216,renamed=216,new_phrasing=864,different_initials=2592,
                 unseen=864,duplicate=864,varied=864)
    _check(env["seeds"]==seeds and env["orders"]==orders and env["capacity"]==256 and
           [r["seed"] for r in env["readers"]]==seeds and
           {k:v["questions"] for k,v in env["panels"].items()}==sizes and
           len(rows)==len(sizes)*len(orders) and
           {(r["panel"],r["order"]) for r in rows}=={(k,i) for k in sizes for i in orders},
           "Incomplete online reading panels")
    results = {}
    for name,n in sizes.items():
        cases = [r for r in rows if r["panel"]==name]
        _check(len({r["sha256"] for r in cases})==len(orders),"No change to question order")
        previous = {}
        for trial in cases:
            order = trial["order"]
            scores = trial["scores"]
            _check(scores.keys()==set(map(str,seeds)),"Missing frame reader seed")
            for seed,panel in scores.items():
                base = panel["base"]
                _check(panel.keys()=={"base","assignment","slot","letters","consensus","verified","linked","linked_letters","linked_byte"} and
                       previous.setdefault(seed,base["correct"])==base["correct"] and
                       base["gained"]==base["lost"]==0,"Changed baseline reader")
                for k,x in panel.items():
                    hit,g,l = x["correct"],x["gained"],x["lost"]
                    _check(hit==base["correct"]+g-l and 0<=g<=hit<=n and 0<=l<=n-hit and
                           0<=x["missing"]<=n-hit and len(x["digest"])==64,"Incorrect paired answers")
                    if k!="base":
                        _check(0<=x["strict"]<=x["identified"]<=x["active"]<=n and
                               x["strict"]<=hit and g+l<=x["active"],
                               "Inconsistent online word attribution")
                        if name=="known":
                            _check(x["active"]==0 and x["digest"]==base["digest"],"Changed a protected answer")
                    tag = "given" if order is None else "shuffled"
                    group = results.setdefault(f"{name}/{tag}/{k}",defaultdict(int))
                    group["questions"]+=n
                    for col in ("correct","gained","lost","missing","active","identified","strict"):
                        group[col]+=x.get(col,0)
    return results


def summarize_projection(env,rows):
    layers,ends = env["layers"],(1,8,32,128,256)
    _check(env["seeds"]==[61441] and len(env["offsets"])==256 and env["length"]==256
           and len(env["history"])==len(env["checkpoint"])==64
           and env["offsets"][0]>=0 and env["offsets"][-1]+256<=env["validation"]["bytes"]
           and all(y-x>=256 for x,y in zip(env["offsets"],env["offsets"][1:]))
           and len(rows)==layers*len(ends) and {(r["layer"],r["end"]) for r in rows}==
           {(j,n) for j in range(layers) for n in ends},"Invalid projection schedule")
    for r in rows:
        n = r["channels"]
        _check(n==env["width"]*256 and r["reference_sq"]>0 and
               0<=r["improved"]<=n-r["worse"]<=n,"Invalid replay counts")
        a,b = r["two"],r["last"]
        for entry in (a,b):
            _check(0<=entry["operator_sq"]<=entry["bound_sq"]+1e-8 and
                   0<=entry["bound_sq"]<=n*.127017**2 and 0<=entry["error_sq"]<math.inf and
                   0<=entry["fp32"]<.01, "Projection disagrees with the bound or explicit replay")
        _check(b["bound_sq"]<=a["bound_sq"] and
               (r["end"]!=1 or b["error_sq"]==b["operator_sq"]==0),"Invalid last-step estimate")
    result = {}
    for end in ends:
        group = [r for r in rows if r["end"]==end]
        size = sum(r["channels"] for r in group)
        entry = result[str(end)] = dict(channels=size,improved=sum(r["improved"] for r in group),
                                        worse=sum(r["worse"] for r in group))
        for method in ("two","last"):
            entry[method] = {name:math.sqrt(sum(x[method][name+"_sq"] for x in group)/size)
                             for name in ("error","operator","bound")}
    return result


def summarize_replication(env,rows):
    seeds,methods = env["seeds"],env["methods"]
    base = ["silu","normalized","retuned"]
    docs = {"alice29.txt","asyoulik.txt","lcet10.txt","plrabn12.txt"}
    _check(seeds==[37,101,149] and [r["seed"] for r in rows]==seeds and
           methods in (base,base+["mean","convex","instant","last_step"]) and env["threads"]==1 and
           set(env["external"])==docs and len(env["library"])==64,
           "Incomplete replication design")
    splits = {**env["external"],"test":env["corpus"]["test"],"no_tree":env["corpus"]["test"],
              "validation":env["corpus"]["validation"]}
    checkpoints,starts = set(),set()
    for row in rows:
        _check(set(row["training"])==set(methods)==set(row["parameters"]) and
               set(row["streams"])==set(splits),"Missing architecture or replication split")
        batches = set()
        for name,recipe in row["training"].items():
            batches.add(recipe["fit"]["first_batch"])
            expected = "recurrent_tree" if name in base else "read_control"
            _check(recipe["model"]==expected and recipe.get("readout","silu")==name and
                   recipe["seed"]==row["seed"] and recipe.get("width",96)==96 and
                   recipe.get("layers",3)==3 and recipe.get("lr",.003)==.003 and
                   recipe["steps"]==recipe["fit"]["trace"][-1]["step"]==3200 and
                   recipe["batch"]==32 and recipe["length"]==256 and row["parameters"][name]==360960
                   and recipe["torch"]==env["torch"] and len(recipe["sha256"])==64,
                   "Unmatched replication checkpoint")
            checkpoints.add(recipe["sha256"])
        _check(len(batches)==1,"Different training windows")
        starts.update(batches)
        for split,stream in row["streams"].items():
            n,scores = stream["targets"],stream["scores"]
            _check(n==splits[split]["bytes"]-1 and set(scores)==set(methods),"Incomplete test stream")
            for name,item in scores.items():
                c,g,l,d = (item[k] for k in ("correct","gained","lost","changed"))
                size = 1152 if name in ("silu","normalized","instant") else 2304
                _check(item["state_bytes"]==size and 0<item["bpb"]<100 and
                       0<=g<=c<=n and 0<=l<=n-c and g+l<=d<=n-c+g and
                       c==scores["silu"]["correct"]+g-l and (name!="silu" or d==0),
                       "Invalid paired architecture scores")
    _check(len(checkpoints)==len(seeds)*len(methods) and len(starts)==len(seeds),
           "Duplicate checkpoint or shared seed")
    result = {}
    for split in splits:
        entries = [r["streams"][split]["scores"] for r in rows]
        result[split] = {}
        for name in methods:
            stats = dict(bpb=mean(s[name]["bpb"] for s in entries),
                         better=sum(s[name]["bpb"]<s["silu"]["bpb"] for s in entries))
            for k in ("correct","gained","lost","changed"):
                stats[k] = sum(s[name][k] for s in entries)
            result[split][name] = stats
    return result


def summarize_retuning(env,rows):
    recipe = env["training"]
    _check(env["seeds"]==[37] and env["radius"]==.5 and env["chunk"]==2048 and
           env["horizon"]==4_000_000 and recipe["model"]=="recurrent_tree" and
           recipe["readout"]=="retuned" and recipe["fit"]["trace"][-1]["step"]==recipe["steps"]==3200
           and len(recipe["sha256"])==64 and [r["split"] for r in rows]==["validation","test"],
           "Unexpected retuning experiment")
    sizes = dict(trained=2,zero=2,reverse=2,one=1,tangent=2,four=4,eight=8)
    unit = 4*recipe["width"]*recipe["layers"]
    out = {}
    for row in rows:
        part, scores, count = row["split"],row["scores"],row["targets"]
        _check(count==env["corpus"][part]["bytes"]-1 and scores.keys()==sizes.keys(),
               "Incomplete retuning ablation")
        base = scores["trained"]
        for method,item in scores.items():
            c,g,l,d = (item[k] for k in ("correct","gained","lost","changed"))
            _check(0<item["bpb"]<100 and item["state_bytes"]==unit*sizes[method] and
                   0<=g<=c<=count and 0<=l<=count-c and g+l<=d<=count-c+g and
                   c==base["correct"]+g-l and (method!="trained" or d==0),
                   "Unpaired retuning results")
        out[part] = {k:dict(bpb=v["bpb"],delta_correct=v["correct"]-base["correct"],
                            changed=v["changed"],bytes=v["state_bytes"]) for k,v in scores.items()}
    return out


def summarize_latency(env,rows):
    pairs = env["repeats"]
    stride = env["prefix"]+env["steps"]+1
    _check(rows and pairs>=2 and pairs%2==0 and env["threads"]["torch"]==1 and
           env["corpus"]["bytes"] >= stride*(pairs+1), "Invalid paired schedule")
    digests, output = {}, {}
    for row in rows:
        key = str(row["parameters"])+"/"+row["readout"]
        trials = row["trials"]
        _check(key not in output and len(trials)==pairs and len(row["checkpoint"])==64,
               "Missing or duplicate latency trials")
        for i,t in enumerate(trials,1):
            _check(t["native_first"] is bool(i%2) and t["start"]==i*env["corpus"]["bytes"]//(pairs+1)
                   and len(t["sha256"])==64 and digests.setdefault(i,t["sha256"])==t["sha256"],
                   "Unmatched test window or order")
        output[key] = {}
        for group,n in (("prefix",env["prefix"]),("tail",env["steps"])):
            for t in trials:
                score = t[group]
                _check(0<=score["disagree"]<=n and 0<=score["max_logit_error"]<math.inf
                       and len(score["bpb"])==2 and all(0<=s<math.inf for s in score["bpb"]),
                       "Invalid latency accuracy comparison")
            result = dict(total=n*pairs, disagree=sum(t[group]["disagree"] for t in trials),
                          max_logit_error=max(t[group]["max_logit_error"] for t in trials),
                          max_bpb_delta=max(abs(a-b) for a,b in (t[group]["bpb"] for t in trials)))
            for timer,suffix in (("wall","_ns"),("thread","_cpu_ns")):
                values = [tuple(t[engine][group+suffix] for engine in ("reference","native"))
                          for t in trials]
                _check(all(0<v<math.inf for times in values for v in times),"Invalid latency")
                result[timer] = dict(reference_us=median(t[0] for t in values)/n/1000,
                                     native_us=median(t[1] for t in values)/n/1000,
                                     paired_speedup=median(a/b for a,b in values),
                                     faster=sum(b<a for a,b in values))
            output[key][group] = result
    return output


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
