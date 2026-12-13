"""Greedy register interventions on new values and phrasings outside the added lessons."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import torch

from .chat import BinaryConversation,open_model
from .lessons import RESERVED,RESERVED_CODES
from .probe import cases


def challenge():
    for cat,questions,pattern in cases():
        yield cat,questions,pattern
    for i,(name,code) in enumerate(zip(RESERVED[:12],RESERVED_CODES,strict=True)):
        other = RESERVED[12+i]
        q = f"My name is {name}."
        c = f"The code is {code}."
        n = r"\b"+name+r"\b"
        yield "new_value",(q,"What is my name?"),n
        yield "new_phrase",(q,"Do you recall the name I used earlier?"),n
        yield "delayed",(q,"How are you?","Thanks!","Who am I?"),n
        yield "updated",(q,f"Actually, my name is {other}.","Tell me my name."),r"\b"+other+r"\b"
        yield "mixed_name",(q,c,"What is my name?"),n
        yield "mixed_code",(c,q,"What is the code?"),r"\b"+code+r"\b"
    for question in ("Who am I?","What is my name?","What do people call me?","Do you know my name?",
                     "Did I tell you my name?","What's my name?","Tell me my name.","What was my name?"):
        yield "no_name",(question,),r"\b(don't|do not|haven't|not sure|don't know|haven’t|don't have|what should I call)\b"


def expected(category,pattern):
    """Fixed full answer for the 136 memory prompts. Other probes use regex only."""
    if category in ("fact","topic","no_name"):
        return
    if not pattern.startswith(r"\b") or not pattern.endswith(r"\b"):
        raise ValueError("Expected a literal value between word boundaries")
    return ("The code is " if "code" in category else "Your name is ")+pattern[2:-2]+"."


def evaluate(path,memory):
    session = BinaryConversation(open_model(path),memory=memory)
    rows,scores = [],{}
    for category,questions,pattern in challenge():
        session.reset()
        responses = [session.reply(q,128,0.) for q in questions]
        answers = [a.decode(errors="replace") for a in responses]
        span = session.span
        match = bool(re.search(pattern,answers[-1],re.I))
        sentence = expected(category,pattern)
        limited = len(responses[-1])==128
        repeat = len(questions)>1 and any(re.search(pattern,a,re.I) for a in answers[:-1])
        row = dict(category=category,questions=list(questions),answers=answers,match=match,limit=limited,
                   exact=answers[-1]==sentence if sentence else None,
                   reads=span.reads if span else 0,writes=span.writes if span else 0,earlier_answer_match=repeat)
        rows.append(row)
        group = scores.setdefault(category,dict(matches=0,cases=0,limit=0,reads=0,writes=0))
        for key,value in (("matches",match),("cases",1),("limit",limited),("reads",row["reads"]),("writes",row["writes"])):
            group[key]+=int(value)
    print(path,memory,{k:v["matches"] for k,v in scores.items()},flush=True)
    print("Exact",sum(row["exact"] is True for row in rows),"of",sum(row["exact"] is not None for row in rows))
    return dict(checkpoint=sha256(path.read_bytes()).hexdigest(),registers=bool(session.span),
                scores=scores,rows=rows)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model",type=Path)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--disable",action="store_true")
    args = cli.parse_args()
    torch.set_num_threads(1)
    result = evaluate(args.model,not args.disable)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
