"""Matched, separately trained controls for the two-anchor retuning experiment."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import wikitext
from .generate import load
from .model import ByteLM, RADIUS, _carry, anchor_states, exact_last_scan, lattice_gain
from .run import fit
from .stream import PackedReads


SEEDS = (37,101,149)
CONTROLS = ("mean","convex","instant","last_step")
ORIGINAL = ("silu","normalized","retuned")
EXTERNAL = ("alice29.txt","asyoulik.txt","lcet10.txt","plrabn12.txt")


def instant_scan(f,v,z,initial=None):
    """Apply each shift once, on arrival. The pole can reach zero, so avoid division by products."""
    den = 1-f*z
    pole = (f-z)/den
    drive = lattice_gain(f)*torch.sqrt(1-z.square())/den*v.float()
    if initial is not None:
        drive = torch.cat((drive[:,:1]+pole[:,:1]*initial[:,None],drive[:,1:]),1)
    states = _carry(pole,drive)
    return states,states[:,-1].clone()


class ReadControl(torch.nn.Module):
    """Change only the recurrence or its readout. No additional parameters."""

    def __init__(self,mixer,method):
        super().__init__()
        if method not in CONTROLS:
            raise ValueError("Unknown trained retuning control")
        self.base,self.method = mixer,method

    def forward(self,x,initial):
        v,f,g = self.base.input(x).chunk(3,-1)
        f = .5+.5*torch.sigmoid(f.float()+self.base.bias)
        if self.method in ("instant","last_step"):
            run = exact_last_scan if self.method=="last_step" else instant_scan
            y,state = run(f,v,RADIUS*torch.tanh(g.float()),initial)
        else:
            bank = anchor_states(f,v,initial)
            left,right = bank.chunk(2,-1)
            state = bank[:,-1].clone()
            y = .5*(left+right)
            if self.method=="convex":
                y = y+.5*torch.tanh(g.float())*(right-left)
        return self.base.output(F.silu(g)*y.to(g.dtype)),state


def control(method):
    model = ByteLM("recurrent_tree",readout="retuned")
    for block in model.blocks:
        block.mix = ReadControl(block.mix,method)
    return model


def location(directory,method,seed):
    if seed==37 and method in ORIGINAL:
        stem = "wiki37" if method=="silu" else method
    else:
        stem = method+str(seed)
    return directory/(stem+".safetensors")


def train_control(directory,method,seed):
    from safetensors.torch import save_file
    path = location(directory,method,seed)
    metadata = path.with_suffix(".json")
    if seed not in SEEDS or method not in CONTROLS or path.exists() or metadata.exists():
        raise ValueError("Expected an unused control path and matched seed")
    path.parent.mkdir(parents=True,exist_ok=True)
    corpus,digests = wikitext(torch.device("cpu"))
    torch.manual_seed(seed)
    model = control(method)
    recipe = dict(model="read_control",readout=method,seed=seed,lr=.003,width=96,layers=3,
                  steps=3200,batch=32,length=256,torch=str(torch.__version__),corpus=digests)
    resume = path.with_suffix(".resume.pt")
    stats = fit(model,corpus,torch.Generator().manual_seed(seed+1000),3200,32,256,lr=.003,
                recovery=(resume,recipe))
    save_file(model.state_dict(),str(path))
    report = dict(**recipe,fit=stats,sha256=sha256(path.read_bytes()).hexdigest())
    metadata.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    if resume.exists():
        resume.unlink()


def read_model(directory,method,seed,digests):
    from safetensors.torch import load_file
    path = location(directory,method,seed)
    recipe = json.loads(path.with_suffix(".json").read_text())
    if (recipe["seed"]!=seed or recipe.get("readout","silu")!=method
            or recipe.pop("corpus")!=digests or recipe["sha256"]!=sha256(path.read_bytes()).hexdigest()):
        raise ValueError("Unexpected checkpoint or training data")
    if method in CONTROLS:
        if recipe["model"]!="read_control":
            raise ValueError("Expected a matched control")
        model = control(method)
        model.load_state_dict(load_file(str(path)))
    else:
        model = load(path)
    return model.eval(),recipe


@torch.inference_mode()
def measure(models,text,library,*,tree=True):
    """Share the exact reads and paired targets. Reset all neural state at file boundaries."""
    total = len(text)-1
    reader = PackedReads(library) if tree else None
    states = dict.fromkeys(models)
    totals = {k:dict(bits=0.,correct=0,gained=0,lost=0,changed=0) for k in models}
    for lo in range(0,total,2048):
        hi = min(lo+2048,total)
        ids = torch.frombuffer(bytearray(text[lo:hi+1]),dtype=torch.uint8).long()
        target = ids[1:]
        reads = reader.read(text[lo:hi]) if reader else None
        for name,model in models.items():
            logits,states[name] = model.segment(ids[:-1][None],reads,states[name])
            pred = logits[0].argmax(1)
            hit = pred==target
            if name=="silu":
                original,ref = hit,pred
            entry = totals[name]
            entry["correct"] += int(hit.sum())
            entry["gained"] += int((hit&~original).sum())
            entry["lost"] += int((original&~hit).sum())
            entry["changed"] += int((pred!=ref).sum())
            loss = F.cross_entropy(logits[0],target,reduction="none")
            entry["bits"] += float(loss.double().sum())/math.log(2.)
    for name,item in totals.items():
        item["state_bytes"] = sum(s.nbytes for s in states[name])
        item["bpb"] = round(item.pop("bits")/total,8)
    return dict(targets=total,scores=totals)


def evaluate(directory,library,external,seeds,methods):
    corpus,digests = wikitext(torch.device("cpu"))
    texts = {k:corpus[k].numpy().tobytes() for k in ("validation","test")}
    inputs = {name:(external/name).read_bytes() for name in EXTERNAL}
    env = dict(task="replication",seeds=list(seeds),methods=list(methods),torch=str(torch.__version__),
               threads=torch.get_num_threads(),corpus=digests,library=sha256(library.read_bytes()).hexdigest(),
               external={k:dict(bytes=len(v),sha256=sha256(v).hexdigest()) for k,v in inputs.items()})
    rows = []
    for seed in seeds:
        trained = {k:read_model(directory,k,seed,digests) for k in methods}
        models = {k:m for k,(m,info) in trained.items()}
        training = {k:info for k,(m,info) in trained.items()}
        if len({v["fit"]["first_batch"] for v in training.values()})!=1:
            raise ValueError("Unmatched initial samples")
        row = dict(seed=seed,training=training,parameters={k:sum(p.numel() for p in m.parameters())
                   for k,m in models.items()},streams={})
        for name,data in {**texts,"no_tree":texts["test"],**inputs}.items():
            results = measure(models,data,library,tree=name!="no_tree")
            row["streams"][name] = results
            print(seed,name,{k:x["bpb"] for k,x in results["scores"].items()},flush=True)
        rows.append(row)
    return dict(env=env,rows=rows)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--directory",type=Path,default=Path("recurrent/local"))
    cli.add_argument("--library",type=Path)
    cli.add_argument("--external",type=Path,default=Path("recurrent/local/canterbury"))
    cli.add_argument("--train",choices=CONTROLS,nargs="+",help="Fit separate controls, with no evaluation")
    cli.add_argument("--seeds",type=int,nargs="+",choices=SEEDS,default=SEEDS)
    cli.add_argument("--controls",action="store_true",help="Also score the separately trained controls")
    cli.add_argument("--write",type=Path)
    args = cli.parse_args()
    if len(set(args.seeds))!=len(args.seeds):
        cli.error("Use distinct seeds")
    torch.set_num_threads(1)
    if args.train:
        if args.write or args.controls:
            cli.error("Select training or evaluation")
        for seed in args.seeds:
            for method in args.train:
                print("Fit",method,seed,flush=True)
                train_control(args.directory,method,seed)
    else:
        if not args.library or not args.write:
            cli.error("Evaluation requires --library and --write")
        methods = ORIGINAL+(CONTROLS if args.controls else ())
        result = evaluate(args.directory,args.library,args.external,args.seeds,methods)
        args.write.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
