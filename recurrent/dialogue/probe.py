"""Greedy, multi-turn challenge for short byte/bit dialogue checkpoints."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import torch

from .model import BinaryLM
from .chat import BinaryConversation,Conversation,open_model


NAMES = ("Zora","Rafi","Kira","Pavi","Enzo","Anil","Nell","Ruth","Lenae","Iris","Evan","Amir",
         "Cleo","Drew","Tess","Lynn","Finn","Zane","Seth","Hugo","Arlo","Juneau","Toby","Omar")
CODES = ("5813","0842","4280","3971","6638","7026","2077","1546",
         "4473","8926","6972","3508","9113","8032","0027","5401")
TOPICS = (
    ("I bought six strings and a guitar. Any starting tips?",r"chord|guitar|string"),
    ("My neighbor lent me a piano. How should I begin?",r"note|scale|keyboard|piano"),
    ("Is there a simple way to brew tea?",r"\btea\b|steep"),
    ("I have a new camera. How should I practice photography?",r"picture|photo|angle"),
    ("Got advice for learning chess when I'm new to it?",r"piece|chess|board"),
    ("Drawing is my new hobby. Where do I begin?",r"draw|sketch|outline"),
    ("How do I get into gardening in an apartment?",r"basil|grow|plant|pot"),
    ("Where should I start if I'd love to learn Python?",r"python|program|print"),
    ("I could use a quick idea for making a salad.",r"tomato|lettuce|salad"),
    ("What's a good first step to improve my English?",r"sentence|english|practic"),
    ("What is a beginner exercise for singing?",r"song|sing|melody|hum"),
    ("I'm a beginner at writing fiction. What can I try?",r"story|scene|character|plot"),
)
GENERAL = (
    ("What is the only natural satellite of Earth called?",r"\bmoon\b"),
    ("Which planet is known as the red planet?",r"\bmars\b"),
    ("How many days are in a week?",r"\b(seven|7)\b"),
    ("What do bees make from nectar?",r"\bhoney\b"),
    ("What is the capital of Australia?",r"\bcanberra\b"),
    ("What is the capital of Spain?",r"\bmadrid\b"),
    ("What is the capital of Norway?",r"\boslo\b"),
    ("What is the capital of Japan?",r"\btokyo\b"),
)


def cases():
    for name in NAMES:
        yield "name",("My name is "+name+".","What is my name?"),r"\b"+name+r"\b"
        yield "reworded",("My name is "+name+".","Can you remind me what I'm called?"),r"\b"+name+r"\b"
    for code in CODES:
        yield "code",("Remember the code "+code+".","What is the code?"),r"\b"+code+r"\b"
    for q,pattern in TOPICS:
        yield "topic",(q,),pattern
    for q,pattern in GENERAL:
        yield "fact",(q,),pattern


def evaluate(path,library):
    net = open_model(path)
    session = BinaryConversation(net) if isinstance(net,BinaryLM) else Conversation(net,library)
    rows = []
    for category,questions,pattern in cases():
        session.reset()
        responses = [session.reply(q,128,0.) for q in questions]
        text = responses[-1].decode(errors="replace")
        rows.append(dict(category=category,questions=questions,
                         answers=[x.decode(errors="replace") for x in responses],
                         match=bool(re.search(pattern,text,re.I)),limit=len(responses[-1])==128))
    scores = {}
    for key in sorted(set(r["category"] for r in rows)):
        sub = [r for r in rows if r["category"]==key]
        scores[key] = dict(matches=sum(r["match"] for r in sub),cases=len(sub),
                           limit=sum(r["limit"] for r in sub))
    print(path, scores,flush=True)
    return dict(checkpoint=sha256(path.read_bytes()).hexdigest(),scores=scores,rows=rows)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("models",type=Path,nargs="+")
    cli.add_argument("--library",type=Path)
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(exist_ok=True,parents=True)
    for path in args.models:
        result = evaluate(path,args.library)
        (args.output/(result["checkpoint"][:10]+".json")).write_text(json.dumps(result,indent=2)+"\n")
