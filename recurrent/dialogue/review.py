"""Correct false premises and mix comparison directions during dialogue training."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from random import Random
import time

import torch

from .chat import open_model
from .concepts import CONCEPTS
from .course import PEOPLE,facts,pack
from .train import checkpoint,error


# Deliberately taught subjects. The natural-language tests on these subjects
# measure response transfer, not the discovery of facts from unlabeled data.
CLAIMS = (
    ("Earth|the Earth|our planet|the world","round|nearly spherical","flat|a flat disc|perfectly flat",
     "Earth is nearly round. Gravity pulls matter toward its center from all directions."),
    ("the Sun","a star","a planet","The Sun is a star. Its core releases energy through nuclear fusion."),
    ("the Moon","a satellite of Earth","a star","The Moon is a natural satellite that orbits Earth."),
    ("ice","less dense than liquid water","denser than liquid water",
     "Ordinary ice is less dense than liquid water, so it floats."),
    ("Mars","a planet","a star","Mars is a planet that orbits the Sun."),
    ("the Pacific","an ocean","a continent","The Pacific is an ocean between Asia and the Americas."),
    ("a whale","a mammal","a fish","A whale is a mammal. It breathes air and feeds its young milk."),
    ("a spider","an arachnid","an insect","A spider is an arachnid. It has eight legs."),
    ("a square","a rectangle","a triangle","A square has four equal sides and four right angles."),
    ("a penguin","a bird","a mammal","A penguin is a bird. It has feathers and lays eggs."),
    ("a bat","a mammal","a bird","A bat is a mammal. It has fur and feeds its young milk."),
    ("glass","usually transparent","always opaque","Many kinds of glass let visible light pass through."),
)
SHAPES = (
    ("the ground","flat","We see only a small part of Earth's curved surface, so it can look flat up close."),
    ("the horizon","straight","Earth is so large that its curvature can be hard to see from the ground."),
)

def factual_pair(rng):
    """Change the premise, keeping the distractor and question style fixed."""
    pick = rng.choice
    n = 0 if rng.random()<.22 else rng.randrange(len(CLAIMS))
    names,yes,no,explain = CLAIMS[n]
    subject = pick(names.split("|"))
    form = pick(("Is {s} {v}","Is it true that {s} is {v}","Why is {s} {v}","I heard {s} is {v}. Is that right",
                 "How come {s} is {v}","Could {s} be {v}","Someone told me {s} is {v}. Are they right",
                 "Wait, isn't {s} {v}","My friend says {s} is {v}. Is that correct"))
    intro = pick(("","","But ","Hey, ",""))
    end = pick(("?","?","","?"))
    lower = rng.random()<.45
    history = b""
    if rng.random()<.58:
        concept = CONCEPTS[0] if n==0 and rng.random()<.6 else pick(CONCEPTS)
        q = pick(concept[0].split("|"))+"?"
        history = b"\2"+q.encode()+b"\3"+pick(concept[1:]).encode()+b"\4"
    for good,choice in ((True,yes),(False,no)):
        q = intro+form.format(s=subject,v=pick(choice.split("|")))+end
        if lower:
            q = q.lower()
        if good and form.startswith(("Why","How")):
            text = explain
        else:
            text = ("Yes. " if good else "No. ")+explain
        yield example(q,text,history)


def example(q,text,history=b""):
    """Only the reply, including its terminator, contributes to the loss."""
    prompt = b"\2"+q.encode()+b"\3"
    reply = text.encode()+b"\4"
    if len(prompt)+len(reply)+len(history)>256:
        history = b""
    prefix = b"\1"+history+prompt
    weights = bytes(len(prefix))+bytes([4])+bytes([1])*(len(reply)-1)
    return prefix+reply,weights


def relations(rng):
    """Choose both orientations of each edge of a three-person order."""
    a,b,c = rng.sample(PEOPLE,3)
    higher,lower,goal = rng.choice([("taller","shorter","tallest")]*4+
        [("shorter","taller","shortest"),("older","younger","oldest")])
    rev = rng.randrange(2)
    flip1,flip2 = rng.choice(((True,False),(False,True),(True,True),(False,False)))
    question = rng.choice((f"Which person is {goal}?",f"Who is {goal}?",f"Who is the {goal}?",
                           f"Of them all, who is {goal}?"))
    for best in (a,c):
        root,inv = (higher,lower) if best==a else (lower,higher)
        left = f"{b} is {inv} than {a}." if flip1 else f"{a} is {root} than {b}."
        right = f"{c} is {inv} than {b}." if flip2 else f"{b} is {root} than {c}."
        q = " ".join((right,left,question) if rev else (left,right,question))
        yield pack(("comparison",q,f"The {goal} is ",best,"."))


def rows(rng):
    for _ in range(2):
        yield from factual_pair(rng)
    yield from relations(rng)
    if rng.random()<.14:
        name,adj,answer = rng.choice(SHAPES)
        q = rng.choice((f"Why can {name} seem {adj}?",f"How come {name} looks {adj}?",
                        f"Does {name} appear {adj} up close?"))
        yield example(q,answer)
        forms,a,b = rng.choice(CONCEPTS)
        yield example(rng.choice(forms.split("|"))+"?",rng.choice((a,b)))
    else:
        for item in facts(rng):
            yield pack(item)


def delayed(rng):
    """Interleave opposite claims with varied wording after the distinguishing fact."""
    choose = rng.choice
    for _ in range(3):
        names,yes,no,explain = choose(CLAIMS)
        subject = choose(names.split("|"))
        intro = choose(("I was told ","A friend told me ","My neighbor says ","A student thinks ",
                        "I've heard ","They said ","A teacher claims ","Somebody says ","I think ",
                        "I read ","A kid at school insists ","","The author says ","I believe "))
        if rng.random()<.65:
            noun = choose(("it","that","this","that idea","the claim","what they said","this statement"))
            adj = choose(("true","correct","possible","right","factual","a fact","so","valid"))
            wording = choose(("Is {} {}?","Could {} be {}?","Would {} be {}?","Is {} really {}?"))
            end = wording.format(noun,adj)
        else:
            end = choose(("Do you agree?","Correct?","Is it a fact?","Could it be so?",
                          "Can I trust that?","Can you confirm?","True or false?","Is that right?"))
        for label,value in (("Yes. ",yes),("No. ",no)):
            text = intro+subject+" is "+choose(value.split("|"))+". "+end
            seq,w = example(text,label+explain)
            index = seq.index(3)+1
            yield seq,w[:index]+bytes([12])+w[index+1:]
    if rng.random()<.4:
        yield from factual_pair(rng)
    elif rng.random()<.5:
        yield from relations(rng)
    else:
        for item in facts(rng):
            yield pack(item)


def batch(items):
    x,w = [],[]
    for text,weight in items:
        if not 3<len(text)<=257 or len(text)!=len(weight):
            raise ValueError("Invalid review example")
        x.append(text.ljust(257,b"\x00"))
        w.append(weight.ljust(257,b"\x00"))
    def tensor(data):
        return torch.frombuffer(bytearray(b"".join(data)),dtype=torch.uint8).reshape(len(data),257)
    return tensor(x).long(),tensor(w)[:,1:].float()


def train(initial,output,*,device="cpu",steps=400,lr=.000045,seed=1931,postpone=False):
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = Random(seed)
    origin = json.loads(initial.with_suffix(".json").read_text())
    model = open_model(initial).train().to(device)
    for name,p in model.named_parameters():
        if name.startswith(("read.","events.","present","finished")):
            p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params,lr=lr,betas=(.9,.95),weight_decay=.01,foreach=False)
    info = {k:origin[k] for k in ("model","width","layers","readout","memory","task")}
    info.update(initial_sha256=origin["sha256"],schedule="review",seed=seed,lr=lr,device=device,torch=str(torch.__version__),
                trainable=sum(p.numel() for p in params),trace=[],planned_steps=steps)
    if postpone:
        info["postpone"] = True
    digest = sha256()
    total = torch.zeros((),device=device)
    start = time.monotonic()
    floor = 0
    output.parent.mkdir(parents=True,exist_ok=True)
    for i in range(1,steps+1):
        x,w = batch(delayed(rng) if postpone else rows(rng))
        if postpone:
            x,w = x[:,:129].contiguous(),w[:,:128].contiguous()
        digest.update(x.byte().numpy())
        digest.update(w.byte().numpy())
        x,w = x.to(device),w.to(device)
        opt.param_groups[0]["lr"] = lr*min(i/24,1.)*(.65+.35*math.cos(math.pi*i/steps))
        opt.zero_grad(set_to_none=True)
        cost,_ = error(model,x,w)
        loss = (cost*w).sum()/w.sum()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        total += loss.detach()
        if i in (1,5,steps) or i%50==0:
            avg = float(total)/(i-floor)/math.log(2)
            if not math.isfinite(avg+float(norm)):
                raise ArithmeticError("Nonfinite update")
            row = dict(step=i,weighted_bpb=avg,seconds=round(time.monotonic()-start,3))
            info["trace"].append(row)
            print(initial.stem,row,flush=True)
            total.zero_()
            floor = i
    checkpoint(model,output,dict(**info,steps=steps,examples=steps*8,order_sha256=digest.hexdigest()))


@torch.no_grad()
def midpoint(initial,later,output):
    """Average the two adjacent full-precision dialogue checkpoints."""
    left,right = [json.loads(p.with_suffix(".json").read_text()) for p in (initial,later)]
    keys = ("model","width","layers","readout","task","memory","schedule")
    if (left["sha256"]!=right["initial_sha256"] or not right.get("postpone") or
            any(left[k]!=right[k] for k in keys)):
        raise ValueError("Expected the reviewed parent and its matching continuation")
    net = open_model(initial)
    for p,q in zip(net.parameters(),open_model(later).parameters(),strict=True):
        p.mul_(.5).add_(q,alpha=.5)
    output.parent.mkdir(parents=True,exist_ok=True)
    checkpoint(net,output,dict(parents=[left["sha256"],right["sha256"]],fractions=[.5,.5],
                               **{k:left[k] for k in keys}))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("initial",type=Path)
    cli.add_argument("output",type=Path)
    cli.add_argument("--steps",type=int,default=400)
    cli.add_argument("--lr",type=float,default=.000045)
    cli.add_argument("--seed",type=int,default=1931)
    cli.add_argument("--device",choices=("cpu","mps","cuda"),default="cpu")
    cli.add_argument("--postpone",action="store_true",help="Vary how a verdict is requested after the claim")
    cli.add_argument("--midpoint",type=Path,help="Average with the given continuation and skip training")
    args = vars(cli.parse_args())
    path = args.pop("midpoint")
    if path:
        midpoint(args["initial"],path,args["output"])
    elif args["steps"]<=0 or not 0<args["lr"]<.01:
        cli.error("Expected a positive step count and a learning rate below 0.01")
    else:
        train(**args)
