"""Exact-answer transfer audit. This module is never imported by the trainer."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import torch

from .chat import BinaryConversation,open_model


NAMES = ("Zelino","Samira","Olsen","Jimena","Walden","Sandra","Rohini","Yosef","Kailen","Emile","Ronan","Viola")
FULL = ("Ida Ames","Sam Bell","Vera Lee","Ali Jin","Ram Das","Rio Hart",
        "Cora Hill","Sarah Lane","Alex Brook","Mae Wong","Ian Wright","Kai Chen")
UTF8 = ("José","Anaïs","Søren","Chloë","Léa","Zoë","André","Sławomir","Björn","Tomáš","李白","வாணி")
DISTRACT = ("I'm exhausted.","I am excited!","I'm not ready yet.","Call me later.",
            "I am fine.","I'm just visiting.","I'm making a cake.","I'm from Oslo.",
            "I am doing well.","I go by train.","I'm here for a while.","I am reading.")


def cases():
    """Stress register boundaries separately from routing and remembering a turn."""
    for i,(name,full,other,aside) in enumerate(zip(NAMES,FULL,UTF8,DISTRACT,strict=True)):
        q = "What is my name?"
        recall = "Your name is "+name+"."
        show = "My name is "+name+"."
        for group,value in (("space",full),("unicode",other)):
            yield group,("My name is "+value+".",q),"Your name is "+value+"."
        yield "new_intro",("Just so you know, I answer to "+name+".",q),recall
        yield "new_question",(show,"Which name should be on my badge?"),recall
        yield "new_distractor",(show,aside,q),recall
        yield "no_name",(aside,q),"I don't know your name yet. What should I call you?"
        tag = sha256(("stress/67/"+str(i)).encode()).hexdigest().upper()
        for n in (8,16,24,32):
            yield "copy"+str(n),("Repeat "+tag[:n]+".",),tag[:n]
        code = tag[:4]+"-"+tag[4:8]+"-"+tag[8:12]
        yield "punctuation",("The code is "+code+".","What is the code?"),"The code is "+code+"."
        yield "replace",(show,"My name is "+NAMES[(i+1)%len(NAMES)]+".",q),(
            "Your name is "+NAMES[(i+1)%len(NAMES)]+".")


def run(path):
    chat = BinaryConversation(open_model(path))
    results,scores = [],{}
    for group,questions,expected in cases():
        chat.reset()
        answers = [chat.reply(q,96,0.) for q in questions]
        match = answers[-1]==expected.encode()
        row = dict(group=group,questions=questions,expected=expected,match=match,
                   answers=[x.decode(errors="replace") for x in answers],
                   writes=chat.span.writes if chat.span else 0,reads=chat.span.reads if chat.span else 0,
                   truncated=len(answers[-1])==96)
        results.append(row)
        record = scores.setdefault(group,dict(exact=0,cases=0))
        record["exact"]+=int(match)
        record["cases"]+=1
    print(path.stem,{k:v["exact"] for k,v in scores.items()})
    return dict(checkpoint=sha256(path.read_bytes()).hexdigest(),scores=scores,rows=results)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model",type=Path)
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    torch.set_num_threads(1)
    args.output.write_text(json.dumps(run(args.model),indent=2,allow_nan=False)+"\n")
