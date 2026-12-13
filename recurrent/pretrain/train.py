"""Time-bounded pretraining on unlabeled documents with a held-out compression test."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from safetensors.torch import save_file

from ..dialogue.model import BinaryLM,bits,load_binary
from .data import checksum
from .grow import grow,check


def read(root,device):
    metadata = json.loads((root/"corpus.json").read_text())
    data = {}
    for name in ("train","validation","test"):
        raw = bytearray((root/f"{name}.bin").read_bytes())
        part = metadata["splits"][name]
        if (len(raw)!=part["bytes"] or sha256(raw).hexdigest()!=part["sha256"]
                or not raw or min(raw)<5):
            raise ValueError("Bad raw pretraining split")
        data[name] = torch.frombuffer(raw,dtype=torch.uint8).to(device)
    return data,metadata


def raw_logits(net,frames,probes,rows):
    """Exact fast path for ordinary text. The question projection stays zero."""
    x,y = rows[:,:-1],rows[:,1:]
    h,_ = BinaryLM.through(net,net.encode(frames)[x.long()].float(),x)
    z = F.linear(net.predict(h),probes).float()
    ix = ((256+y[...,None].long())>>torch.arange(8,0,-1,device=y.device))-1
    return z.gather(-1,ix)


def raw_loss(net,rows):
    z = raw_logits(net,*net.charts(),rows)
    return F.binary_cross_entropy_with_logits(z,bits(rows[:,1:]).float(),reduction="none").sum(-1)


@torch.no_grad()
def measure(net,stream,batch,length):
    """Each target exactly once. Reset between independent windows."""
    n = len(stream)-1
    if n<length or n%length:
        raise ValueError("Use complete measurement windows")
    loss = torch.zeros((),device=stream.device,dtype=torch.float64)
    correct = torch.zeros((),device=stream.device,dtype=torch.long)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=stream.is_cuda):
        f,p = net.charts()
        for rows in stream.unfold(0,length+1,length).split(batch):
            logits = raw_logits(net,f,p,rows)
            target = bits(rows[:,1:]).float()
            cost = F.binary_cross_entropy_with_logits(logits,target,reduction="none")
            loss += cost.double().sum()
            correct += ((logits>0)==target).sum()
    result = dict(targets=n,bpb=float(loss)/(n*math.log(2)),correct_bits=int(correct))
    if not math.isfinite(result["bpb"]):
        raise ArithmeticError("Nonfinite validation")
    return result


def write_json(path,record):
    tmp = path.with_suffix(".progress")
    tmp.write_text(json.dumps(record,indent=2,allow_nan=False)+"\n")
    tmp.replace(path)


def save(net,path,metadata):
    """Store BF16 inference weights and their SHA-256, with no optimizer state."""
    temp = path.with_suffix(".part")
    weights = {k:v.detach().to(torch.bfloat16).cpu().contiguous() for k,v in net.state_dict().items()}
    save_file(weights,str(temp))
    del weights
    sha = checksum(temp)
    temp.replace(path.with_suffix(".safetensors"))
    record = dict(**metadata,sha256=sha,storage="bfloat16",optimizer_saved=False)
    write_json(path.with_suffix(".json"),record)
    print("SAVED",path.name,sha,flush=True)
    return record


def configure(net,stride,lr):
    groups = [[],[]]
    for name,param in net.named_parameters():
        if name.startswith(("turn_","present","events.","finished")):
            param.requires_grad_(False)
            continue
        new = name.startswith("blocks.") and int(name.split(".")[1])%stride!=0
        groups[int(new)].append(param)
    return [dict(params=g,lr=lr*factor,scale=factor) for g,factor in zip(groups,(.15,1.)) if g]


def run(args):
    from ..gpu.scan import enable
    start = time.monotonic()
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    data,corpus = read(args.corpus,device)
    args.output.mkdir(exist_ok=False,parents=True)
    small = load_binary(args.initial)
    net = grow(small,width=args.width,layers=args.layers)
    close = check(small,net)
    stride = args.layers//len(small.blocks)
    print("GROWN",sum(p.numel() for p in net.parameters()),close,flush=True)
    length,batch = args.length,args.batch
    windows = data["train"].unfold(0,length+1,length)
    order = torch.randperm(len(windows),generator=torch.Generator().manual_seed(args.seed))
    budget = min(len(order)//batch,args.steps)
    if budget<2:
        raise ValueError("Training split too short")
    if args.plan is not None and not 25<args.plan<=budget:
        raise ValueError("Replay plan must follow warm-up and fit in the training pool")
    order = order[:budget*batch].reshape(budget,batch).to(device)
    net = net.to(device)
    enable(net,chunked=True)
    enable(small,chunked=True)
    small = small.to(device)
    groups = configure(net,stride,args.lr)
    opt = torch.optim.AdamW(groups,betas=(.9,.95),weight_decay=.05,fused=True)
    params = [p for p in net.parameters() if p.requires_grad]
    info = dict(task="pretrain",model="span",memory=False,readout="retuned",width=net.width,
                layers=len(net.blocks),parameters=sum(p.numel() for p in net.parameters()),
                trainable=sum(p.numel() for p in params),seed=args.seed,lr=args.lr,batch=batch,length=length,
                initial_sha256=checksum(args.initial),corpus=corpus,planned_steps=budget,
                growth=close,expansion=stride,torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),
                autocast="bfloat16",initial={},trace=[])
    def elapsed():
        return time.monotonic()-start
    for name,model in (("small",small),("grown",net)):
        info["initial"][name] = {key:measure(model,data[key],batch,length) for key in ("validation","test")}
        print("INITIAL",name,info["initial"][name],round(elapsed(),2),flush=True)
    del small
    write_json(args.output/"run.json",info)
    net.train()
    running = torch.zeros((),device=device)
    best = budget
    floor = 0
    # Reserve time for validation and checkpoint serialization. Bound the
    # plan using steady-state measured throughput after initial compilation.
    for step in range(1,budget+1):
        ratio = min(1.,step/max(1,best))
        rate = args.lr*min(1.,step/100)*(.55+.45*math.cos(math.pi*ratio))
        for group in opt.param_groups:
            group["lr"] = rate*group["scale"]
        rows = windows.index_select(0,order[step-1])
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss = raw_loss(net,rows).mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        running += loss.detach()
        if step==5:
            torch.cuda.synchronize()
            begin = elapsed()
        if step==25:
            torch.cuda.synchronize()
            now = elapsed()
            cost = (now-begin)/20.
            best = args.plan or min(budget,step+max(1,int((args.seconds-now-16)/(cost*1.04))))
            info.update(estimated_steps=best,seconds_per_step=cost)
            print("PLAN",best,cost,round(now,2),flush=True)
        if step in (1,5,25) or step%50==0 or step>=best:
            avg = float(running)/((step-floor)*math.log(2))
            g = float(norm)
            if not math.isfinite(avg+g):
                raise ArithmeticError("Nonfinite update")
            floor = step
            running.zero_()
            end = step>=best or elapsed()>=args.seconds-12
            entry = dict(step=step,bpb=avg,norm=g,lr=rate,seconds=round(elapsed(),3))
            if step%500==0 and not end:
                entry["validation"] = measure(net,data["validation"],batch,length)
            info["trace"].append(entry)
            write_json(args.output/"run.json",info)
            print("TRAIN",step,round(avg,5),round(g,4),entry["seconds"],flush=True)
            if end:
                break
    opt.zero_grad(set_to_none=True)
    del opt
    net.eval()
    # Measure the same rounded parameters that an inference reload will use.
    with torch.no_grad():
        for param in net.parameters():
            param.copy_(param.bfloat16())
    info.update(steps=step,targets=step*batch*length,peak_bytes=torch.cuda.max_memory_allocated(),
                order_sha256=sha256(order[:step].cpu().numpy()).hexdigest(),
                final={key:measure(net,data[key],batch,length) for key in ("validation","test")})
    info["active_residuals"] = [[float(b.mix.output.weight.norm()),float(b.down.weight.norm())] for b in net.blocks]
    info["seconds"] = round(elapsed(),3)
    print("FINAL",step,info["targets"],info["final"],info["seconds"],flush=True)
    write_json(args.output/"run.json",info)
    save(net,args.output/"raw",info)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ("initial","corpus","output"):
        cli.add_argument("--"+key,type=Path,required=True)
    cli.add_argument("--width",type=int,default=1536)
    cli.add_argument("--layers",type=int,default=20)
    cli.add_argument("--seed",type=int,default=1427)
    cli.add_argument("--steps",type=int,default=8192)
    cli.add_argument("--plan",type=int,help="Replay the step-25 estimate from a previous run")
    cli.add_argument("--batch",type=int,default=32)
    cli.add_argument("--length",type=int,default=512)
    cli.add_argument("--seconds",type=int,required=True)
    cli.add_argument("--lr",type=float,default=.00016)
    args = cli.parse_args()
    if min(args.batch,args.length,args.steps,args.seconds)<1 or args.length%128 or not 0<args.lr<=.001:
        cli.error("Expected positive budgets and a length divisible by 128")
    run(args)
