"""Frozen-network ablations of retrospective retention on identical byte histories."""
import argparse
from functools import lru_cache
from hashlib import sha256
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import wikitext
from .generate import load
from .model import RADIUS, lattice_gain, retune_scan, scan, sensitivity_scan
from .stream import PackedReads


def anchors(order, radius=RADIUS):
    """Invert successive degree-two folds. Return the nodes and maximum residual."""
    if type(order) is not int or order not in (1,2,4,8) or not 0<radius<=RADIUS:
        raise ValueError("Expected 1, 2, 4 or 8 nodes and a radius in (0, 1/2]")
    if order==1:
        return (0.,),radius
    b = radius**2/(1+math.sqrt(1-radius**4))
    nodes, error = anchors(order//2,b)
    pos = tuple(math.sqrt((b+w)/(1+b*w)) for w in nodes)
    return tuple(-a for a in reversed(pos))+pos,error


@lru_cache(maxsize=4)
def weights(order):
    nodes,_ = anchors(order)
    return nodes,tuple(math.sqrt(1-a*a)/math.prod((a-b)/(1-a*b) for b in nodes if b!=a)
                       for a in nodes)


def interpolate(bank, z):
    """Cardinal rational interpolation. No division by z-a, including at an anchor."""
    nodes,coeff = weights(len(bank))
    prefix = [1.]
    terms, factors = [], []
    for a,c,h in zip(nodes,coeff,bank,strict=True):
        den = 1/(1-a*z)
        terms.append((h*den)*(c*prefix[-1]))
        factors.append((z-a)*den)
        prefix.append(prefix[-1]*factors[-1])
    # Nested multiplication supplies the product of factors after each node.
    total = terms[0]
    for k in range(1,len(bank)):
        total = total*factors[k]+terms[k]
    return (1-z.square()).sqrt()*total


def bank_scan(f, v, z, initial, order):
    nodes,_ = weights(order)
    if order==1:
        values = scan(f,v,initial,gain=lattice_gain(f))
    else:
        # Stack independent recurrences along the last axis for one parallel scan.
        scale = lattice_gain(f)*v.float()
        poles,drives = [],[]
        for a in nodes:
            den = 1-a*f
            poles.append((f-a)/den)
            drives.append(math.sqrt(1-a*a)*scale/den)
        values = scan(torch.cat(poles,-1),torch.cat(drives,-1),initial,gain=f.new_ones(()),group=8)
    return interpolate(values.chunk(order,-1),z),values[:,-1].clone()


# All seven paths use the same gate for the output, projection weights and input bytes.
MODES = ("trained","zero","reverse","one","tangent","four","eight")


class FrozenRead(torch.nn.Module):
    """Replace only the recurrent part of a trained retuned mixer for evaluation."""

    def __init__(self,mixer,mode):
        super().__init__()
        if mixer.readout!="retuned" or mode not in MODES:
            raise ValueError("Expected a retuned checkpoint and known ablation")
        self.base,self.mode = mixer,mode

    def forward(self,x,initial):
        v,f,g = self.base.input(x).chunk(3,dim=-1)
        f = .5+.5*(f.float()+self.base.bias).sigmoid()
        z = RADIUS*g.float().tanh()
        if self.mode in ("trained","zero","reverse"):
            if self.mode=="zero":
                z = torch.zeros_like(z)
            elif self.mode=="reverse":
                z = -z
            read,state = retune_scan(f,v,z,initial)
        elif self.mode=="tangent":
            h,j = sensitivity_scan(f,v,initial)
            read = (1-z.square()).sqrt()*(h+z*j)
            state = torch.cat((h[:,-1],j[:,-1]),-1)
        else:
            order = {"one":1,"four":4,"eight":8}[self.mode]
            read,state = bank_scan(f,v,z,initial,order)
        return self.base.output(F.silu(g)*read.to(g.dtype)),state


@torch.inference_mode()
def evaluate(path, library):
    torch.set_num_threads(1)
    corpus,digests = wikitext(torch.device("cpu"))
    recipe = json.loads(path.with_suffix(".json").read_text())
    if recipe.pop("corpus")!=digests:
        raise ValueError("Unexpected training corpus")
    models = {}
    for mode in MODES:
        model = load(path)
        for block in model.blocks:
            block.mix = FrozenRead(block.mix,mode)
        models[mode] = model
    env = dict(task="retuning",seeds=[recipe["seed"]],training=recipe,corpus=digests,
               library=sha256(library.read_bytes()).hexdigest(),torch=str(torch.__version__),
               threads=1,radius=RADIUS,horizon=4_000_000,chunk=2048)
    rows = []
    for split in ("validation","test"):
        text = corpus[split]
        raw = text.numpy().tobytes()
        memory = PackedReads(library,horizon=env["horizon"])
        total = len(text)-1
        states = dict.fromkeys(MODES)
        totals = {k:dict(bits=0.,correct=0,gained=0,lost=0,changed=0) for k in MODES}
        for start in range(0,total,env["chunk"]):
            end = min(start+env["chunk"],total)
            reads = memory.read(raw[start:end])
            ids,labels = text[None,start:end].long(),text[start+1:end+1].long()
            for name,model in models.items():
                scores,states[name] = model.segment(ids,reads,states[name])
                pred = scores[0].argmax(-1)
                hits = pred==labels
                if name=="trained":
                    ref,original = hits,pred
                stats = totals[name]
                stats["bits"] += float(F.cross_entropy(scores[0],labels,reduction="none").double().sum())/math.log(2)
                stats["correct"] += int(hits.sum())
                stats["gained"] += int((hits&~ref).sum())
                stats["lost"] += int((~hits&ref).sum())
                stats["changed"] += int((pred!=original).sum())
        assert memory.end==total
        for key,t in totals.items():
            t["bpb"] = round(t.pop("bits")/total,8)
            t["state_bytes"] = sum(s.element_size()*s.numel() for s in states[key])
        rows.append(dict(split=split,targets=total,scores=totals))
        print(split,totals,flush=True)
        del memory
    return dict(env=env,rows=rows)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint",type=Path)
    cli.add_argument("--library",type=Path,required=True)
    cli.add_argument("--write",type=Path,required=True)
    args = cli.parse_args()
    report = evaluate(args.checkpoint,args.library)
    args.write.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
