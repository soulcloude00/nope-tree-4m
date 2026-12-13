"""The published comparisons use matched inputs, complete training and causal scores."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from .summarize import summarize


def archive(name):
    return json.loads((Path(__file__).parent/"results"/(name+".json")).read_text())


def test_gpu_architectures_share_the_same_text_and_causal_attention_control():
    first, second = archive("rate_ablation"), archive("readout_ablation")
    runs, reads = summarize(first), summarize(second)
    for key in ("device", "torch", "seeds", "corpus", "batch", "length", "steps", "width",
                "layers", "lr", "policy", "chunk", "attention_window", "autocast"):
        assert first["env"][key] == second["env"][key]
    assert len({(r["fit"]["first_batch"],r["generator"]) for r in first["rows"]+second["rows"]}) == 1
    for variant in ("raw", "innovation"):
        for split in ("validation", "test"):
            assert runs["adaptive_"+variant][split] < runs["fixed_"+variant][split]
    assert runs["adaptive_innovation"]["test"] < runs["adaptive_raw"]["test"]
    assert reads["boundary"]["test"] < runs["recurrent_tree"]["test"] < reads["signed"]["test"]
    assert reads["boundary"]["accuracy"] < runs["recurrent_tree"]["accuracy"]
    assert reads["cached_transformer"]["overlap_bpb"] == runs["transformer_tree"]["test"]
    assert reads["cached_transformer"]["test_seconds"] < runs["recurrent_tree"]["test_seconds"]
    assert reads["cached_transformer"]["step_bytes_s"] < reads["boundary"]["step_bytes_s"]
    assert runs["recurrent_tree"]["test"] < reads["cached_transformer"]["test"] < runs["adaptive_innovation"]["test"]


@pytest.mark.parametrize("name",["rate_ablation","readout_ablation"])
def test_partial_or_unmatched_training_cannot_be_compared(name):
    result = archive(name)
    partial = deepcopy(result)
    partial["rows"].pop()
    with pytest.raises(ValueError, match="Incomplete architecture"):
        summarize(partial)
    unmatched = deepcopy(result)
    unmatched["rows"][0]["generator"] = "mismatched"
    with pytest.raises(ValueError,match="windows"):
        summarize(unmatched)
    result["rows"][0]["fit"]["trace"][-1]["step"] -= 1
    with pytest.raises(ValueError,match="budget"):
        summarize(result)


def test_calibrated_models_match_architecture_and_large_checkpoint_budgets():
    result = archive("scaling")
    scores = summarize(result)
    big = next(r for r in result["rows"] if r["parameters"]==100039040)
    assert big["training"]["groups"] == dict(fast=192,adaptive=True,innovation=True)
    assert big["training"]["device"]=="NVIDIA L4" and big["training"]["lr"]==.0005
    assert big["training"]["fit"]["trace"][-1]["step"]==3200
    assert big["test"]["completed"]==393916
    assert scores["two_rate/100039040/silu"]["test"]["delta_correct"] == 979
    assert scores["recurrent_tree/11150848/signed"]["test"]["delta_correct"] == -257
    for src in archive("readout_ablation")["rows"]:
        if "sha256" in src:
            v = next(r for r in result["rows"] if r["training"]["sha256"]==src["sha256"])
            assert v["training"]["readout"] == src["model"] and v["training"]["fit"] == src["fit"]
    bad = deepcopy(result)
    bad["rows"][0]["parameters"] += 1
    with pytest.raises(ValueError,match="parameter"):
        summarize(bad)
    panel = result["rows"][0]["test"]["scores"]
    panel["adaptive"]["bpb"] = panel["base"]["bpb"]+.01
    with pytest.raises(ValueError,match="regret"):
        summarize(result)


def test_shared_continuation_comparison_and_loss_bounds():
    data = archive("continuations")
    ref = archive("transfer")["env"]["training"]
    summarized = summarize(data)
    for name, n in (("recurrent",360960),("transformer",360672)):
        row = next(x for x in data["rows"] if x["parameters"]==n)
        assert row["training"]["sha256"]==ref[name]["sha256"]
        test = summarized[f"{name}_tree/{n}/silu"]["test"]
        assert test["mixture"] < test["information"] < test["length"] < test["adaptive"] < test["base"]
    first = data["rows"][0]["test"]["scores"]
    assert first["mixture"]["gained"]==47007 and first["mixture"]["lost"]==21643
    second = data["rows"][1]["test"]["scores"]
    assert first["mixture"]["correct"]-second["mixture"]["correct"]==10644
    tampered = deepcopy(data)
    tampered["rows"][0]["test"]["scores"]["length"]["lost"] += 1
    with pytest.raises(ValueError,match="continuation"):
        summarize(tampered)
    second["mixture"]["bpb"] = second["information"]["bpb"] + .001
    with pytest.raises(ValueError,match="Mixture regret"):
        summarize(data)


def test_live_prefix_branches_match_repeated_question_histories_and_old_outputs():
    data = archive("prefix_trials")
    reference = archive("stream")
    assert data["env"]["checkpoint"] == reference["env"]["train"]["sha256"]
    counts = summarize(data)
    for old, new in zip(reference["probes"],data["rows"],strict=True):
        assert old["seed"] == new["seed"] and old["sha256"] == new["sha256"]
        for ref, row in zip(old["rows"],new["trials"],strict=True):
            for key in ("station","expected","task","model","mixed"):
                assert row[key] == ref[key]
            assert row["updated"] == (len(ref["records"]) == 2)
    assert counts["literal/mixed"]["correct"] == 46
    assert counts["literal/mixture"]["correct"] == 33
    assert counts["literal/mixture"]["updated"] == 21
    assert counts["literal/cursor"]["correct"] == 57
    assert counts["literal/cursor"]["updated"] == 9
    assert counts["paraphrase/cursor"]["correct"] == 0
    assert counts["literal/prompt"] == dict(correct=72,updated=24,questions=72)
    assert counts["paraphrase/prompt"]["correct"] == 0
    for task in ("literal","paraphrase"):
        assert counts[task+"/local"]==counts[task+"/prompt"]
    assert data["env"]["reader"] == archive("boilerplate")["env"]["reader"]
    data["rows"][0]["trials"][0]["copy"]["prediction"] = "00000000"
    with pytest.raises(ValueError,match="Divergent"):
        summarize(data)


def test_transfer_to_independent_files_without_state_or_duplicate_inputs():
    pretrained = archive("transfer")["env"]["training"]
    seen = set()
    for name, count, targets, wins in (("canterbury",11,2810773,8),("calgary",13,2628393,12)):
        report = archive(name)
        summarize(report)
        sources = report["env"]["external"]
        assert len(sources) == count
        assert sum(v["bytes"]-1 for v in sources.values()) == targets
        digests = {v["sha256"] for v in sources.values()}
        assert all(len(bytes.fromhex(s)) == 32 for s in digests)
        assert not seen.intersection(digests)
        seen.update(digests)
        a,b = report["rows"]
        for row, back in ((a,"recurrent"),(b,"transformer")):
            assert row["training"]["sha256"] == pretrained[back]["sha256"]
            for k in sources:
                scores = row[k]["scores"]
                assert scores["mixture"]["correct"] > scores["base"]["correct"]
                assert scores["mixture"]["bpb"] < scores["base"]["bpb"]
                assert scores["length"]["bpb"] < scores["information"]["bpb"]
        assert sum(a[k]["scores"]["mixture"]["bpb"] < b[k]["scores"]["mixture"]["bpb"]
                   for k in sources) == wins
        total = [sum(row[k]["scores"]["mixture"]["bpb"]*row[k]["targets"] for k in sources)
                 for row in (a,b)]
        assert (total[0]<total[1]) == (name=="calgary")
        sources[next(iter(sources))]["bytes"] += 1
        with pytest.raises(ValueError,match="split"):
            summarize(report)


def test_tiled_attention_control_matches_full_causal_window():
    import torch
    from .model import ByteLM
    from .scale import cached_control
    from .memory import rolling

    torch.manual_seed(11)
    net = ByteLM("transformer_tree",32,2)
    for b in net.blocks:
        b.mix.window = 256
        b.mix.cached = True
    x = torch.randint(0,256,(793,))
    reads = rolling(x[None],policy="phrase8_16")
    with torch.inference_mode():
        ref,_ = net.segment(x[None],reads)
        prefix,state = cached_control(net,x[:549],tuple(r[:,:549] for r in reads),None)
        tail,_ = cached_control(net,x[549:],tuple(r[:,549:] for r in reads),state)
        torch.testing.assert_close(ref,torch.cat((prefix,tail),dim=1),rtol=1e-5,atol=1e-5)


def test_exact_long_questions_reproduce_source_offsets_and_all_controls():
    from hashlib import sha256
    from .stream_eval import boilerplate

    data = archive("boilerplate")
    assert data["env"]["checkpoint"] == archive("stream")["env"]["train"]["sha256"]
    totals = summarize(data)
    for panel in data["rows"]:
        log,questions = boilerplate(panel["seed"])
        assert len(log)==4_000_000 and sha256(log).hexdigest()==panel["sha256"]
        for (label,updates,question,tail),row in zip(questions,panel["trials"],strict=True):
            assert (label,tail)==(row["label"],row["tail"])
            assert row["updates"]==[list(x) for x in updates]
            for start,value in updates:
                assert log.startswith(question+value.encode(),start)
            for method,context in (("literal",question),("last16",question[-16:])):
                pos = log.rindex(context)+len(context)
                assert log[pos:pos+8].hex()==row[method]
    assert totals["local"]==totals["literal"]==dict(correct=72,updated=24,questions=72,
                                                    by_tail={9:24,42:24,120:24})
    assert totals["last16"]["correct"]==30
    assert totals["mixed"]["correct"]==totals["mixture"]["correct"]==1
    assert all(totals[k]["correct"]==0 for k in ("model","prompt","extended","cursor"))


def test_large_continuations_reuse_original_checkpoints_and_every_input():
    old,new = archive("scaling"),archive("continuations_large")
    assert old["env"]["corpus"]==new["env"]["corpus"]
    assert len(summarize(new))==3
    gains = {"boundary":14991,"signed":14777,"two_rate":19728}
    for row in new["rows"]:
        prev, = [r for r in old["rows"] if r["training"]==row["training"]]
        name = row["training"].get("readout",row["training"]["model"])
        for split in ("validation","test"):
            assert prev[split]["targets"]==row[split]["targets"]
            scores = row[split]["scores"]
            for m in ("base","fixed","adaptive"):
                for k in ("bpb","correct"):
                    assert scores[m][k]==prev[split]["scores"][m][k]
            assert scores["mixture"]["bpb"]<scores["information"]["bpb"]<scores["length"]["bpb"]
        assert scores["mixture"]["correct"]-scores["base"]["correct"]==gains.pop(name)
    assert not gains


def test_certified_quotes_reproduce_the_same_history_schedule_and_answer_hashes():
    from .quotes import windows
    data = archive("quotes")
    env = data["env"]
    scores = summarize(data)
    inputs = {p["name"]:dict(bytes=p["bytes"],sha256=p["sha256"]) for p in env["parts"]}
    prior = archive("calgary")
    corpus = {**prior["env"]["corpus"],**prior["env"]["external"]}
    assert all(corpus[name]==item for name,item in inputs.items())
    assert env["checkpoint"] in {r["training"]["sha256"] for r in prior["rows"]}
    assert list(windows(env["bytes"],env["seeds"][0]))==[
        (r["start"],r["width"],r["count"]) for r in data["rows"]]
    assert sum(x["correct"] for x in scores.values())==60
    assert sum(x["literal"] for x in scores.values())==71
    assert sum(x["skipped"] for x in scores.values())==6247
    assert sum(x["calls"] for x in scores.values())==7800
    data["rows"][0]["shortcut"]["sha256"] = "e"*64
    with pytest.raises(ValueError,match="greedy"):
        summarize(data)


def test_recurrent_cells_use_the_same_reference_text_and_training_budgets():
    data = archive("cells")
    prior = archive("continuations")
    scores = summarize(data)
    assert len(scores)==6 and data["env"]["corpus"]==prior["env"]["corpus"]
    for old,new in zip(prior["rows"],data["rows"][:2],strict=True):
        assert old["training"]==new["training"]
        for split in ("validation","test"):
            for mode,original in old[split]["scores"].items():
                for k in ("bpb","correct"):
                    assert new[split]["scores"][mode][k]==original[k]
    new = archive("retuning")
    assert data["env"]["corpus"]==new["env"]["corpus"]
    retuned = data["rows"][-1]
    assert new["env"]["training"]==retuned["training"]
    ablation = summarize(new)
    for row in new["rows"]:
        split = row["split"]
        for k in ("bpb","correct"):
            assert row["scores"]["trained"][k]==retuned[split]["scores"]["base"][k]
        assert ablation[split]["trained"]["bpb"] < min(
            item["bpb"] for key,item in ablation[split].items() if key!="trained")
        assert all(r[split]["scores"]["base"]["bpb"]>row["scores"]["trained"]["bpb"]
                   for r in data["rows"][:-1])
    new["rows"][0]["scores"]["four"]["changed"] = 0
    with pytest.raises(ValueError,match="Unpaired"):
        summarize(new)


def targets_by_hash():
    return {r["training"]["sha256"]:r for name in ("cells","continuations_large","local11m")
            for r in archive(name)["rows"]}


def test_cpu_scaling_and_all_frozen_encoders_reuse_their_references():
    data = archive("local11m")
    scores = summarize(data)
    assert len(scores)==3 and data["env"]["corpus"]==archive("cells")["env"]["corpus"]
    assert {r["training"]["lr"] for r in data["rows"]}=={.001}
    assert {r["training"]["width"] for r in data["rows"]}=={512}
    assert {r["training"]["layers"] for r in data["rows"]}=={4}
    assert archive("reopen11m")["env"]["checkpoint"]==data["rows"][0]["training"]["sha256"]
    for split in ("validation","test"):
        for mode in ("base","mixture"):
            values = [r[split]["scores"][mode]["bpb"] for r in data["rows"]]
            assert values[0]<values[1]<values[2]
    reference = archive("transfer")
    report = archive("transfer_scale")
    env = report["env"]
    targets = targets_by_hash()
    for name,digest in env["encoders"].items():
        cell = targets[digest]
        assert name=="/".join([cell["training"]["model"],str(cell["parameters"]),
                               cell["training"].get("readout","silu")])
    assert env["panels"]==reference["env"]["panels"]
    originals = {row["seed"]:row for row in reference["rows"] if row["family"]=="recurrent"}
    for i,seed in enumerate(env["seeds"]):
        row = originals[seed]
        assert row["reader"]==env["readers"][str(seed)]
        by_panel = next(r["scores"] for r in report["rows"]
                        if r["seed"]==seed and r["encoder"]=="recurrent_tree/360960/silu")
        for k,x in row["scores"].items():
            assert env["references"][k][i]==x["base"]
            assert by_panel[k]==x["both"]
    results = summarize(report)
    assert len(results)==10 and all(x["renamed"]["strict"]==419 for x in results.values())


def test_native_latency_is_paired_and_uses_the_trained_models():
    report = archive("latency")
    targets = targets_by_hash()
    assert report["env"]["corpus"]==archive("cells")["env"]["corpus"]["test"]
    for row in report["rows"]:
        run = targets[row["checkpoint"]]
        assert run["parameters"]==row["parameters"]
        assert run["training"].get("readout","silu")==row["readout"]
    results = summarize(report)
    assert len(results)==4
    for item in results.values():
        assert item["tail"]["total"]==1024 and item["prefix"]["total"]==65536
        for part in item.values():
            assert part["disagree"]==0 and part["max_logit_error"]<4e-5
    report["rows"][1]["trials"][1]["sha256"] = "e"*64
    with pytest.raises(ValueError,match="Unmatched"):
        summarize(report)
