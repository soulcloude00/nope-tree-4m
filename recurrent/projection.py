"""Compare the two-state read and a direct last step with explicit retrospective replay."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random

import torch

from .data import wikitext
from .generate import load
from .model import ANCHOR, RADIUS, exact_last_scan, retune_scan


ENDS = (1,8,32,128,256)


def sample(size,seed,windows=256,length=256):
    if windows<1 or length<1 or size<windows*length:
        raise ValueError("Expected room for disjoint windows")
    rng = random.Random(seed)
    return [rng.randint(i*size//windows,(i+1)*size//windows-length) for i in range(windows)]


def coefficients(f,z):
    """FP64 row mapping each earlier value to the final read at one fixed query."""
    w = z[:,None]
    pole = (f-w)/(1-f*w)
    drive = ((1-f.square())*(1-w.square())).sqrt()/(1-f*w)
    suffix = pole[:,1:].flip(1).cumprod(1).flip(1)
    return drive*torch.cat((suffix,torch.ones_like(f[:,:1])),1)


def errors(f,v,z):
    """Return exact coefficient errors and read errors at the last time in each window."""
    f,v,z = f.double(),v.double(),z.double()
    a = ANCHOR
    truth = coefficients(f,z)
    def projected(gates):
        left = coefficients(gates,torch.full_like(z,-a))
        right = coefficients(gates,torch.full_like(z,a))
        scale = ((1+a*a)*((1-z.square())*(1-a*a)).sqrt()/(1-a*a*z.square()))
        return .5*scale[:,None]*(left+right+z[:,None]*(right-left)/a)
    pole = (f[:,-1]-z)/(1-f[:,-1]*z)
    recent = truth[:,-1:]
    if f.shape[1]>1:
        recent = torch.cat((pole[:,None]*projected(f[:,:-1]),recent),1)
    bound = ((z.square()-a*a)/(1-z.square()*a*a)).abs()
    ref = (truth*v).sum(1)
    out = dict()
    for name,k,b,run in (("two",projected(f),bound,retune_scan),
                         ("last",recent,bound*pole,exact_last_scan)):
        residual = truth-k
        norm = torch.linalg.vector_norm(residual,dim=1)
        if not (norm<=b+2e-12).all():
            raise ArithmeticError("Violated row bound")
        computed = run(f,v,z[:,None].expand_as(f))[0][:,-1].double()
        predicted = (k*v).sum(1)
        discrepancy = (computed-predicted).abs()
        if not torch.allclose(computed,predicted,rtol=2e-4,atol=2e-4):
            raise ArithmeticError("FP32 scan failed to reproduce the explicit row")
        out[name] = dict(error=(ref-predicted).abs(),operator=norm,bound=b,fp32=discrepancy)
    return ref,out


def collect(model,batch):
    values = []
    def capture(mixer):
        def hook(module,args,raw):
            v,f,g = raw.chunk(3,-1)
            decay = .5+.5*torch.sigmoid(f.float()+mixer.bias)
            values.append((decay,v,RADIUS*g.float().tanh()))
        return hook
    handles = [b.mix.input.register_forward_hook(capture(b.mix)) for b in model.blocks]
    try:
        model(batch)
    finally:
        for h in handles:
            h.remove()
    if len(values)!=len(handles):
        raise RuntimeError("Expected one projection per layer")
    return values


def aggregate(pieces):
    count = sum(x.numel() for x,_ in pieces)
    total = dict(channels=count,reference_sq=sum(float(x.square().sum()) for x,_ in pieces),
                 improved=0,worse=0)
    for _,diagnostics in pieces:
        delta = diagnostics["last"]["error"]-diagnostics["two"]["error"]
        total["improved"]+=int((delta < -1e-12).sum())
        total["worse"]+=int((delta > 1e-12).sum())
    for key in ("two","last"):
        rows = [d[key] for _,d in pieces]
        total[key] = dict(fp32=max(float(x["fp32"].max()) for x in rows))
        for metric in ("error","operator","bound"):
            total[key][metric+"_sq"] = sum(float(x[metric].square().sum()) for x in rows)
    return total


@torch.inference_mode()
def evaluate(checkpoint):
    torch.set_num_threads(1)
    corpus,metadata = wikitext(torch.device("cpu"))
    recipe = json.loads(checkpoint.with_suffix(".json").read_text())
    if recipe["corpus"]!=metadata or recipe["readout"]!="retuned":
        raise ValueError("Expected a retuned checkpoint on this corpus")
    model = load(checkpoint)
    text = corpus["validation"]
    seed = 61441
    offsets = sample(len(text),seed)
    windows = torch.stack([text[i:i+256] for i in offsets])
    env = dict(task="projection",seeds=[seed],torch=str(torch.__version__),validation=metadata["validation"],
               checkpoint=recipe["sha256"],offsets=offsets,history=sha256(windows.numpy()).hexdigest(),
               width=model.token.embedding_dim,layers=len(model.blocks),length=256)
    pieces = {(j,n):[] for j in range(len(model.blocks)) for n in ENDS}
    for i,batch in enumerate(windows.split(8)):
        for j,(f,v,z) in enumerate(collect(model,batch.long())):
            for n in ENDS:
                pieces[j,n].append(errors(f[:,:n],v[:,:n],z[:,n-1]))
        if (i+1)%8==0:
            print((i+1)*8,"windows",flush=True)
    return dict(env=env,rows=[dict(layer=j,end=n,**aggregate(data)) for (j,n),data in pieces.items()])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint",type=Path,default=Path("recurrent/local/retuned.safetensors"))
    cli.add_argument("--write",type=Path,required=True)
    args = cli.parse_args()
    args.write.write_text(json.dumps(evaluate(args.checkpoint),indent=2,allow_nan=False)+"\n")
