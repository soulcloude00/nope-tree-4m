"""Paired checks of conditional predictions. Both questions have the same two candidates."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random
import re

import torch
from torch.nn import functional as F
from safetensors.torch import load_file

from ..model import ByteLM
from ..memory import rolling
from .chat import open_model,session


def cases():
    """Every pair reverses the answer. Candidate names, numbers and suffixes stay fixed."""
    rng = Random(7315)
    people = ("Finn","Jane","Alex","Lina","Rosa","Owen","Anna","Kyle","Ella","Theo")
    hues = ("blue","pink","gold","gray","teal","plum")
    rooms = ("hall","yard","shed","barn","shop","cave")
    for i in range(24):
        a,b,c = rng.sample(people,3)
        x,y = rng.sample(hues,2)
        l,r = rng.sample(rooms,2)
        thing = rng.choice(("key","coin","map","ring","pen"))
        stem = f"{a} has a {x} bag. {b} has a {y} bag. "
        qs = tuple(stem+f"What color is {t}'s bag?" for t in (a,b))
        yield "attribute",qs,("The bag is ",(x,y))
        qs = tuple(f"{a} is {adj} than {b}. {b} is {adj} than {c}. Who is tallest?"
                   for adj in ("taller","shorter"))
        yield "comparison",qs,("The tallest is ",(a,c))
        tail = f"The {x} box is in the {l}. The {y} box is in the {r}. Where is the {thing}?"
        qs = tuple(f"The {thing} is inside the {color} box. "+tail for color in (x,y))
        yield "two_hop",qs,(f"The {thing} is in the ",(l,r))
        k = i%6+1
        p,q = rng.sample(range(1,10-k),2)
        qs = tuple(f"What is {k} + {j}?" for j in (p,q))
        yield "addition",qs,("The answer is ",(str(k+p),str(k+q)))
        inc = rng.randint(1,3)
        a0,b0 = rng.sample(range(inc+1,10),2)
        qs = tuple(f"I have {k} pens. I get {j} more pens. Then I give away {k+inc}. How many pens do I have left?"
                   for j in (a0,b0))
        yield "two_step",qs,("I have ",(str(a0-inc),str(b0-inc)))


def encode(dialog,probes=None):
    for group,questions,(prefix,options) in (cases() if probes is None else probes):
        assert len(set(questions))==len(set(options))==2 and len(options[0])==len(options[1])
        for q in questions:
            raw = (b"\1\2"+q.encode()+b"\3" if dialog else q.encode()+b" ")+prefix.encode()
            for option in options:
                value = option.encode()+b"."
                yield raw+value,len(raw)-1,len(value)


@torch.inference_mode()
def score(model,dialog,probes=None):
    from .train import error
    probes = list(cases() if probes is None else probes)
    rows = list(encode(dialog,probes))
    costs = []
    for i in range(0,len(rows),16):
        part = rows[i:i+16]
        length = max(len(r[0]) for r in part)
        ids = torch.tensor([list(r[0].ljust(length,b"\0")) for r in part])
        w = torch.zeros(len(part),length-1)
        for m,(_,start,k) in zip(w,part):
            m[start:start+k] = 1.
        if dialog:
            loss,_ = error(model,ids,w,registers=True)
        else:
            x,y = ids[:,:-1],ids[:,1:]
            z,_ = model.segment(x,rolling(x,policy="phrase8_16"))
            loss = F.cross_entropy(z.flatten(0,1),y.flatten(),reduction="none").reshape_as(w)
        costs.extend((loss.double()*w).sum(1).tolist())
    out = {}
    for j,(kind,_,_) in enumerate(probes):
        a,b,c,d = costs[4*j:4*j+4]
        # Correct answers are first in the first prompt, second in the second prompt.
        out.setdefault(kind,[]).append([b-a,c-d])
    return out


def summary(margins):
    rows = torch.tensor(margins,dtype=torch.float64)
    return dict(questions=rows.numel(),correct=int((rows>0).sum()),ties=int((rows==0).sum()),
                both=int((rows>0).all(1).sum()),neither=int((rows<=0).all(1).sum()))


def generate(model,count):
    chat = session(model)
    records = {}
    for tag,questions,(_,options) in cases():
        rows = records.setdefault(tag,[])
        if len(rows)>=count:
            continue
        for q,(ok,bad) in zip(questions,(options,options[::-1])):
            chat.reset()
            answer = chat.reply(q,80,0.).decode(errors="replace")
            def found(item):
                return bool(re.search(r"\b"+re.escape(item)+r"\b",answer,re.I))
            rows.append(dict(question=q,target=ok,other=bad,answer=answer,hit=found(ok) and not found(bad)))
    return records


def run(model,base,output):
    torch.set_num_threads(1)
    checks = list(cases())
    result = dict(seed=7315,torch=str(torch.__version__),pairs=len(checks),
                  digest=sha256(json.dumps(checks).encode()).hexdigest(),models={})
    for name in ("bit","retuned","attention"):
        if name=="bit":
            net,path = open_model(model),model
        else:
            path = base/("wide-"+name+"-37.safetensors")
            info = json.loads(path.with_suffix(".json").read_text())["training"]
            if sha256(path.read_bytes()).hexdigest()!=info["sha256"]:
                raise ValueError("Digest mismatch")
            net = ByteLM(info["model"],info["width"],info["layers"],readout=info["readout"])
            net.load_state_dict(load_file(str(path)))
            net.eval()
        values = score(net,name=="bit")
        stats = {k:summary(v) for k,v in values.items()}
        print(name,[(k,v["correct"],v["both"]) for k,v in stats.items()],flush=True)
        result["models"][name] = dict(sha256=sha256(path.read_bytes()).hexdigest(),stats=stats,margins=values)
        output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    result["greedy"] = generate(open_model(model),12)
    print("greedy",{k:sum(x["hit"] for x in v) for k,v in result["greedy"].items()},flush=True)
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for item in ("model","base","output"):
        cli.add_argument("--"+item,required=True,type=Path)
    run(**vars(cli.parse_args()))
