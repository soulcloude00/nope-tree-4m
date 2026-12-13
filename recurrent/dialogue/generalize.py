"""Apply the same pair ranking and response tests to every dialogue model."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re

import torch

from .arithmetic import metrics
from .chat import open_model,session
from .reasoning import cases,score,summary


def transfer():
    """Unseen templates, new names, mixed directions and reordered premises."""
    rng = Random(12239)
    people = "Mina Joni Ilya Brad Gabe Ruth Zeke Olga Mira Lina Yves Ewan Abel Lyle Jade Vera Glen Drew".split()
    people = [name for name in people if name not in ("Vera","Lina")]
    colors = "blue pink gold teal gray plum".split()
    rooms = "hall yard shed barn shop cave".split()
    for i in range(24):
        a,b,c = rng.sample(people,3)
        x,y = rng.sample(colors,2)
        left,right = rng.sample(rooms,2)
        thing = rng.choice(("key","coin","map","ring","pen"))
        first = (f"{a} owns a {x} bag. ",f"{b} owns a {y} bag. ")
        stem = "".join(first[::(-1 if i%2 else 1)])
        questions = tuple(stem+f"Can you tell me what color {person}'s bag is?" for person in (a,b))
        yield "attribute",questions,("The bag is ",(x,y))
        questions = []
        for first,second in (("taller","shorter"),("shorter","taller")):
            clues = (f"{a} is {first} than {b}. ",f"{c} is {second} than {b}. ")
            questions.append("".join(clues[::(-1 if i%2 else 1)])+"Who is the tallest of the three?")
        yield "comparison",tuple(questions),("The tallest is ",(a,c))
        clues = (f"The {x} box is in the {left}. ",f"The {y} box is in the {right}. ")
        stem = "".join(clues[::(-1 if i%2 else 1)])
        questions = tuple(stem+f"The {thing} is inside the {color} box. What room contains the {thing}?"
                          for color in (x,y))
        yield "two_hop",questions,(f"The {thing} is in the ",(left,right))
        k = i%6+1
        m,n = rng.sample(range(1,10-k),2)
        questions = tuple(f"Please give the total when you add {k} and {v}." for v in (m,n))
        yield "addition",questions,("The answer is ",(str(k+m),str(k+n)))
        initial,extra = rng.randint(2,6),rng.randint(2,5)
        losses = rng.sample(range(max(1,initial+extra-9),initial+extra),2)
        questions = tuple(f"I had {initial} pens. I got {extra} more and gave {v} away. How many pens remain?"
                          for v in losses)
        yield "two_step",questions,("I have ",tuple(str(initial+extra-v) for v in losses))


def correct_answer(kind,question,prefix,target,answer):
    """Require the requested short answer, the canonical sentence or a verified sum."""
    if answer==prefix+target+"." or answer in (target,target+"."):
        return True
    if kind=="addition":
        a,b = map(int,re.findall(r"\d+",question))
        return metrics(answer,a,b)["valid"]
    return False


def evaluate(net,examples,greedy=True):
    checks = list(examples)
    margins = score(net,True,checks)
    records = {}
    if greedy:
        chat = session(net)
        for kind,qs,(prefix,answers) in checks:
            row = []
            for q,target in zip(qs,answers,strict=True):
                chat.reset()
                raw = chat.reply(q,64,0.)
                a = raw.decode(errors="replace")
                row.append(dict(answer=a,correct=correct_answer(kind,q,prefix,target,a),truncated=len(raw)==64))
            records.setdefault(kind,[]).append(row)
    return dict(prompts=sha256(json.dumps(checks).encode()).hexdigest(),margins=margins,
                stats={k:summary(v) for k,v in margins.items()},greedy=records)


def totals(group):
    result = [sum(r[k] for r in group["stats"].values()) for k in ("correct","both")]
    if group["greedy"]:
        pairs = [pair for rows in group["greedy"].values() for pair in rows]
        result += [sum(r["correct"] for pair in pairs for r in pair),sum(all(r["correct"] for r in p) for p in pairs)]
    return result


def run(model,output,rank=False):
    torch.set_num_threads(1)
    checkpoint = sha256(model.read_bytes()).hexdigest()
    net = open_model(model)
    report = dict(checkpoint=checkpoint,torch=str(torch.__version__))
    for k,fn in (("original",cases),("transfer",transfer)):
        report[k] = evaluate(net,fn(),not rank)
        print(model.stem,k,totals(report[k]),flush=True)
        output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--rank",action="store_true")
    run(**vars(cli.parse_args()))
