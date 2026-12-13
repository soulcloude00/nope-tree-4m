"""Continue the upper recurrent blocks on a second corpus with raw replay."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import time

from safetensors.torch import load_file,save_file
import torch

from ..dialogue.model import load_binary
from .compare import replay
from .data import checksum
from .train import measure,raw_loss,read,write_json


def select(net,depth):
    if not 1<=depth<=len(net.blocks):
        raise ValueError("Invalid number of trainable layers")
    net.requires_grad_(False)
    for module in [*net.blocks[-depth:],net.norm,net.predict]:
        module.requires_grad_(True)
    return {k:p for k,p in net.named_parameters() if p.requires_grad}


def reload_delta(net,original,path):
    """Apply a separately stored continuation only to its verified parent."""
    info = json.loads(path.with_suffix(".json").read_text())
    if info["parent"]!=original or info["sha256"]!=checksum(path):
        raise ValueError("Wrong parent or delta")
    params = select(net,info["depth"])
    weights = load_file(str(path))
    if set(weights)!=set(params) or any(weights[k].shape!=p.shape for k,p in params.items()):
        raise ValueError("Unexpected continuation weights")
    with torch.no_grad():
        for k,p in params.items():
            p.copy_(weights[k])
    return net.eval()


def split_plan(n,seen,seed,device,batch,steps,rehearse):
    a,b = batch-rehearse,rehearse
    if b<1 or a<1 or min(n//a,len(seen)//b)<steps or steps<1:
        raise ValueError("Insufficient non-repeating training data")
    g = torch.Generator().manual_seed(seed)
    add = torch.randperm(n,generator=g)[:a*steps].reshape(steps,a).to(device)
    old = seen[torch.randperm(len(seen),generator=g)[:b*steps].to(device)].view(steps,b)
    return add,old


@torch.no_grad()
def subset(net,windows,indices,batch):
    loss = torch.zeros((),device=indices.device,dtype=torch.float64)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=indices.is_cuda):
        for chunk in indices.split(batch):
            loss += raw_loss(net,windows.index_select(0,chunk)).double().sum()
    count = len(indices)*(windows.size(1)-1)
    return dict(targets=count,bpb=float(loss)/count/math.log(2))


def run(args):
    from ..gpu.scan import enable
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    info = json.loads(args.initial.with_suffix(".json").read_text())
    base,meta = read(args.corpus,"cuda")
    new,meta2 = read(args.extra,"cuda")
    windows,seen = replay(info,meta,base["train"])
    batch,length = info["batch"],info["length"]
    stories = new["train"].unfold(0,length+1,length)
    plan,old = split_plan(len(stories),seen.flatten(),args.seed,seen.device,batch,args.steps,args.replay)
    net = load_binary(args.initial).cuda()
    enable(net,chunked=True)
    params = select(net,args.depth)
    log = dict(parent=info["sha256"],corpus=meta2,depth=args.depth,lr=args.lr,seed=args.seed,
               trainable=sum(p.numel() for p in params.values()),batch=batch,length=length,
               replay=args.replay,steps=args.steps,trace=[],storage="bfloat16",optimizer_saved=False,
               order_sha256=sha256(plan.cpu().numpy()).hexdigest(),
               replay_sha256=sha256(old.cpu().numpy()).hexdigest())
    def check():
        return {task:{split:measure(net,data[split],batch,length) for split in ("validation","test")}
                for task,data in (("original",base),("additional",new))}
    log["before"] = check()
    n = (len(base["test"])-1)//length
    log["before"]["seen"] = subset(net,windows,seen.flatten()[:n],batch)
    print("STARTED",log["before"],round(time.monotonic()-start,2),flush=True)
    net.train()
    opt = torch.optim.AdamW(list(params.values()),lr=args.lr,betas=(.9,.95),weight_decay=.05,fused=True)
    total = torch.zeros((),device=seen.device)
    floor = 0
    for step in range(1,args.steps+1):
        rows = torch.cat((stories.index_select(0,plan[step-1]),windows.index_select(0,old[step-1])))
        rate = args.lr*min(step/40,1.)*(.55+.45*math.cos(math.pi*step/args.steps))
        opt.param_groups[0]["lr"] = rate
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss = raw_loss(net,rows).mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(list(params.values()),1.)
        opt.step()
        total += loss.detach()
        if step in (1,25,args.steps) or step%100==0:
            avg = float(total)/(step-floor)/math.log(2)
            if not math.isfinite(avg+float(norm)):
                raise ArithmeticError("Nonfinite update")
            row = dict(step=step,bpb=avg,seconds=round(time.monotonic()-start,3))
            log["trace"].append(row)
            print("UPDATE",row,flush=True)
            floor = step
            total.zero_()
    net.eval()
    with torch.no_grad():
        for p in params.values():
            p.copy_(p.bfloat16())
    log["after"] = check()
    log["targets"] = {"additional":plan.numel()*length,"replayed":old.numel()*length}
    path = args.output.with_suffix(".safetensors")
    save_file({k:v.detach().bfloat16().cpu().contiguous() for k,v in params.items()},str(path))
    log["sha256"] = checksum(path)
    log["seconds"] = round(time.monotonic()-start,3)
    write_json(args.output.with_suffix(".json"),log)
    print("SAVED",log["after"],log["seconds"],log["sha256"],flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("initial","corpus","extra","output"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--steps",type=int,default=800)
    parser.add_argument("--depth",type=int,default=2)
    parser.add_argument("--replay",type=int,default=8)
    parser.add_argument("--seed",type=int,default=1729)
    parser.add_argument("--lr",type=float,default=.00016)
    run(parser.parse_args())
