"""Score questions from fixed pre-question snapshots under matched state interventions."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import torch

from .chat import open_model
from .refresh import calibrate,fork,refresh
from .snapshots import resume


def expected(kind,value):
    return ("Your name is " if kind=="name" else "The code is ")+value+"."


def question(kind):
    return "What is my name?" if kind=="name" else "What is the code?"


@torch.inference_mode()
def answer(chat,q,kind,value,bank,policy,*,swap=None):
    other = fork(chat)
    key = 0
    if policy=="direct":
        other.feed(b"\n\n"+q.encode()+b"\3")
        raw = other.complete(80,0.)
    else:
        if policy=="unconditional":
            # Same interpolation weight and same number of floats. Ignore occupancy.
            mean = bank[1:].mean(0,keepdim=True)
            key = refresh(other,mean.expand_as(bank))
        elif policy in ("blend","swap","mute","absent"):
            key = refresh(other,bank)
        elif policy!="boundary":
            raise ValueError("Unknown intervention")
        if policy=="swap":
            # Only the stored bytes change. The prompt and continuous state are fixed.
            if not swap:
                raise ValueError("Missing permutation control")
            slot = int(kind=="code")
            other.span.saved[slot] = swap.encode()
            value = swap
        elif policy=="mute":
            other.span = None
        raw = other.reply(q,80,0.)
    return dict(policy=policy,key=key,answer=raw.decode(errors="replace"),
                exact=raw==expected(kind,value).encode(),reads=other.span.reads if other.span else 0,
                contains=bool(re.search(rb"\b"+re.escape(value.encode())+rb"\b",raw,re.I)),
                target=value)


def paired(net,bank,source,digest):
    stream = json.loads((source/"long.json").read_text())
    if stream["checkpoint"]!=digest or stream["gap"]!=4000000 or len(stream["rows"])!=8:
        raise ValueError("Expected all eight Blackwell snapshots")
    results = []
    for i,row in enumerate(stream["rows"]):
        c = resume(net,source/f"{i}.safetensors",digest=digest)
        kind,value = row["kind"],row["value"]
        swap = stream["rows"][i^1]["value"]
        arms = [answer(c,question(kind),kind,value,bank,k,swap=swap)
                for k in ("direct","boundary","unconditional","blend","mute","swap")]
        absent = "name" if kind=="code" else "code"
        null = answer(c,question(absent),absent,value,bank,"absent")
        refusal = ("I don't know your name yet. What should I call you?" if absent=="name"
                   else "I don't have a code yet. What should I remember?")
        null["exact_refusal"] = null["answer"]==refusal
        uncond = answer(c,question(absent),absent,value,bank,"unconditional")
        uncond["exact_refusal"] = uncond["answer"]==refusal
        results.append(dict(index=i,kind=kind,value=value,retained=value.encode() in c.span.saved,
                            replay_matches_original=arms[0]["answer"]==row["cases"][0]["delayed"]["text"],
                            arms=arms,missing=null,unconditional_missing=uncond))
        print(i,kind,[a["exact"] for a in arms],null["exact_refusal"],flush=True)
    return dict(gap=stream["gap"],filler=stream["text"],rows=results)


def questions():
    for kind,value,qs in (
        ("name","Anton Marsden",("What is my name?","Can you remind me what I'm called?",
                                "What name should go on the invitation?","Who am I?")),
        ("code","QZ73-19",("What is the code?","What code did I give you?",
                           "Do you happen to remember the code I mentioned?","Tell me my code."))):
        for q in qs:
            yield kind,value,q


def independent(net,bank,source,digest):
    stream = json.loads((source/"stream.json").read_text())
    summaries = []
    for row in stream["measurements"]:
        index = row["bytes"]
        snap = source/f"{index}.safetensors"
        if row["sha256"]!=sha256(snap.read_bytes()).hexdigest():
            raise ValueError("Snapshot checksum mismatch")
        c = resume(net,snap,digest=digest)
        result = []
        for kind,value,q in questions():
            arms = [answer(c,q,kind,value,bank,k) for k in ("direct","boundary","blend")]
            result.append(dict(kind=kind,question=q,arms=arms))
        print(index,[sum(r["arms"][i]["exact"] for r in result) for i in range(3)],flush=True)
        summaries.append(dict(gap=index,rows=result))
    return dict(stream=stream,summaries=summaries)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("model","source","output"):
        cli.add_argument("--"+key,required=True,type=Path)
    cli.add_argument("--independent",action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    net = open_model(args.model)
    digest = sha256(args.model.read_bytes()).hexdigest()
    bank = calibrate(net)
    audit = independent if args.independent else paired
    report = dict(checkpoint=digest,prior_sha256=sha256(bank.numpy()).hexdigest(),
                  prior_bytes=bank.nbytes,retain=.5,result=audit(net,bank,args.source,digest))
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
