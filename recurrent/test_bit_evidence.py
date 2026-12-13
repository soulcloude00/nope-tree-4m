"""Consistency checks over retained measurements. These do not execute a GPU benchmark."""
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median

from .dialogue import reasoning
from .dialogue.challenge import challenge
from .dialogue.stress import cases as stress


def artifact(name):
    return json.loads((Path(__file__).parent/"results"/"bit"/(name+".json")).read_text())


def digest(rows):
    return sha256(json.dumps(rows,separators=(",",":"),ensure_ascii=True).encode()).hexdigest()


def test_fair_byte_stream_comparison_and_kernel_agreement():
    data = artifact("gpu")
    quality = data["quality"]
    rows = {r["method"]:r for r in quality["rows"]}
    assert set(rows)=={"attention","retuned","silu","last_step"}
    assert len({r["training"]["fit"]["first_batch"] for r in rows.values()})==1
    assert len({r["generator"] for r in rows.values()})==1
    for row in rows.values():
        training = row["training"]
        assert training["fit"]["trace"][-1]["step"]==3200
        assert training["seed"]==37 and training["batch"]*training["length"]==8192
        for key,stream in row["streams"].items():
            assert stream["targets"]==quality["env"]["files"][key]["bytes"]-1
            assert 0<stream["correct"]<stream["targets"] and 0<stream["bpb"]<8 and stream["seconds"]>0
        wins = row["test_vs_retuned"]
        assert (wins["retuned_only"]-wins["other_only"]==
                rows["retuned"]["streams"]["test"]["correct"]-row["streams"]["test"]["correct"])
    a,b = (rows[key]["streams"] for key in ("retuned","attention"))
    assert a["test"]["correct"]-b["test"]["correct"]==12848
    assert sum(a[k]["bpb"]>b[k]["bpb"] for k in a if k.endswith(".txt"))==3
    for check in (data["l40s"]["check"],data["l40s"]["chunk_check"],*data["blackwell"]["check"].values()):
        assert {r["dtype"] for r in check["runs"]}=={"torch.float32","torch.bfloat16"}
        for r in check["runs"]:
            assert len(r["errors"])==3
            assert max(e["rel"] for e in r["errors"])<(4e-5 if r["dtype"]=="torch.float32" else .015)
    for timing in (data["l40s"]["chunk_speed"],data["blackwell"]["speed"]):
        assert len(timing["rows"])==6
        for row in timing["rows"]:
            assert math.prod(row["shape"])==8192
            assert 0<median(row["forward"]["seconds"])<median(row["update"]["seconds"])
    run = data["l40s"]["prefill"]
    assert run["check"]["changed"]==0 and run["check"]["logits"]["relative"]<1.e-5
    assert max(r["length"] for r in run["rows"] if r["method"]=="attention")==131072
    assert max(r["length"] for r in run["rows"] if r["method"]=="retuned")==4000000


def test_dialogue_lineage_paired_batches_and_generation_protocol():
    data = artifact("dialogue")
    inputs,models = data["data"],data["models"]
    stats = inputs["stats"]
    extra = [inputs[k] for k in ("new","third","fourth")]
    assert sum(stats[k]["dialogs"] for k in ("train0","train1"))+sum(r["kept"] for r in extra)==443720
    assert sum(stats[k]["bytes"] for k in ("train0","train1"))+sum(r["train_bytes"] for r in extra)==1567198455
    path = "result early full binary turn fresh span expand contrast broaden".split()
    edges = list(zip(path,path[1:]))+[("full","byte"),("binary","binary2"),("fresh","plain")]
    for parent,child in edges:
        assert models[child]["training"]["initial_sha256"]==models[parent]["training"]["sha256"]
    for m,n in (("byte","binary"),("turn","binary2"),("plain","span")):
        for k in ("first_batch","steps","length","batch","seed","initial_sha256"):
            assert models[m]["training"][k]==models[n]["training"][k]
    for split in ("test0","test1"):
        assert len({item["metrics"][split]["sha256"] for item in models.values()})==1
        for model in models.values():
            score = model["metrics"][split]["complete"]
            assert score["answers"]==stats[split]["answer_bytes"]
            assert score["bytes"]==stats[split]["bytes"]-1
    generation = artifact("generation")
    for key,row in generation["core"].items():
        assert row["checkpoint"]==models[key.removesuffix("-off")]["training"]["sha256"]
        assert row["prompts"]==digest([(kind,qs) for kind,qs,*_ in challenge()])
        assert sum(map(len,row["exact"].values()))==136
        for k,values in row["exact"].items():
            assert len(values)==row["scores"][k]["cases"] and set(values)<={"1","0"}
    for key,row in generation["stress"].items():
        assert row["checkpoint"]==models[key]["training"]["sha256"]
        assert row["prompts"]==digest(list(stress()))
        assert len(row["exact"])==144 and row["exact"].count("1")==sum(v["exact"] for v in row["scores"].values())
    web = generation["browser"]
    assert web["checkpoint"]==models["broaden"]["training"]["sha256"]
    assert len(web["runs"])==4 and all(row["identical"]==17 for row in web["runs"])


def test_reasoning_counterfactual_scoring():
    data = artifact("reasoning")
    assert data["digest"]==sha256(json.dumps(list(reasoning.cases())).encode()).hexdigest()
    for model in data["models"].values():
        stats = {k:reasoning.summary(r) for k,r in model["margins"].items()}
        assert stats==model["stats"] and sum(r["questions"] for r in stats.values())==240
    assert data["models"]["bit"]["sha256"]==artifact("dialogue")["models"]["broaden"]["training"]["sha256"]
    for v in data["equations"].values():
        assert len(v["exact"])==len(v["valid"])==100
        assert all(a<=b for a,b in zip(v["exact"],v["valid"],strict=True))


def test_long_passage_interventions_and_exact_reuse():
    data = artifact("long")
    reuse = artifact("reuse")
    a = data["paired"]
    b = data["independent"]
    assert a["prior_bytes"]==4*4608*4
    assert a["checkpoint"]==b["checkpoint"]==data["broaden"]["checkpoint"]==reuse["checkpoint"]
    assert a["result"]["filler"]==data["broaden"]["text"]!=reuse["text"]
    assert len(a["result"]["rows"])==8
    for row in a["result"]["rows"]:
        assert row["retained"] and row["replay_matches_original"]
        arms = {r["policy"]:r for r in row["arms"]}
        assert not any(arms[k]["exact"] for k in ("direct","boundary","mute"))
        assert all(arms[k]["exact"] for k in ("blend","unconditional","swap"))
        assert arms["swap"]["target"]!=row["value"]
    independent = b["result"]
    other = reuse["verification"]["stream"]
    assert independent["stream"]["filler_sha256"]==reuse["text"]==other["filler_sha256"]
    assert other["messages"]!=independent["stream"]["messages"]
    checks = reuse["verification"]["comparisons"]
    assert checks[0]["different"]>0 and checks[-1]["bytes"]==4000000
    assert all(c["different"]==0 and c["compared"]==4096 for c in checks[1:])
    assert reuse["verification"]["matching_answers"]==12
    assert len(reuse["rows"])==12
    for row in reuse["rows"]:
        assert all(row["retained"]) and row["prefill"]["scanned"]+row["prefill"]["reused"]==4000000
        for p in row["probes"]:
            assert [v["retain"] for v in p["arms"]]==[1,.5,.125,0]
            if p["expected"] is not None:
                assert all(v["exact"]==(v["answer"]==p["expected"]) for v in p["arms"])
