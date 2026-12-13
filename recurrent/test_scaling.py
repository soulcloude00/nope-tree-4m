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
