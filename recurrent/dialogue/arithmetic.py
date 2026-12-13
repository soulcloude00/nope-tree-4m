"""Direct equation answers with a held-out wording and a larger operand range."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re

import torch

from .chat import BinaryConversation,open_model


def cases():
    for a in range(10):
        for b in range(10):
            yield "digits",a,b,f"What is {a} + {b}?"
            yield "words",a,b,f"How much do {a} and {b} add up to?"
            yield "tens",a+10,b+10,f"What is {a+10} + {b+10}?"


def metrics(answer,a,b):
    expected = f"{a} + {b} = {a+b}."
    # Exact template vs an unambiguous mathematical expression or bare answer.
    compact = re.sub(r"\s+","",answer).removesuffix(".")
    eq = re.fullmatch(r"(\d+)\+(\d+)=(\d+)",compact)
    faithful = bool(eq and tuple(map(int,eq.groups()))==(a,b,a+b))
    return dict(exact=answer==expected,valid=faithful or compact==str(a+b))


def run(model,output):
    torch.set_num_threads(1)
    chat = BinaryConversation(open_model(model))
    report = dict(checkpoint=sha256(model.read_bytes()).hexdigest(),rows=[])
    for name,a,b,q in cases():
        chat.reset()
        text = chat.reply(q,50).decode(errors="replace")
        report["rows"].append(dict(group=name,a=a,b=b,reply=text,**metrics(text,a,b)))
    for key in ("digits","words","tens"):
        rows = [r for r in report["rows"] if r["group"]==key]
        print(key,len(rows),sum(r["exact"] for r in rows),sum(r["valid"] for r in rows))
    output.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("model",type=Path)
    cli.add_argument("output",type=Path)
    run(**vars(cli.parse_args()))
