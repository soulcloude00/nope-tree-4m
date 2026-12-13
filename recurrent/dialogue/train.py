"""Fine-tune the raw-byte recurrent LM on role-marked conversations with bounded GPU time."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F
from safetensors.torch import load_file, save_file

from .model import BinaryLM, TurnBinaryLM, convert
from ..model import ByteLM


def load_data(root, split, device):
    x, mask = (torch.frombuffer(bytearray((root/f"{split}.{ext}").read_bytes()), dtype=torch.uint8)
               for ext in ("bin","mask"))
    if len(x)!=len(mask) or len(x)<257 or not mask.any() or mask.max()!=1 or x[0]!=1:
        raise ValueError("Bad conversation split")
    starts = torch.where(x[:-256]==1)[0]
    return x.to(device),mask.to(device),starts.to(device)


def draw(data,batch,gen):
    x,mask,starts = data
    device = x.device
    k = batch//4
    idx = torch.cat((starts[torch.randint(len(starts),(k,),device=device,generator=gen)],
                     torch.randint(len(x)-256,(batch-k,),device=device,generator=gen)))
    rows = idx[:,None]+torch.arange(257,device=device)
    return x[rows].long(),mask[rows[:,1:]].float()


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint(net,prefix,metadata):
    path = prefix.with_suffix(".safetensors")
    tmp = path.with_suffix(".part")
    save_file({k:v.detach().contiguous().cpu() for k,v in net.state_dict().items()},str(tmp))
    sha = hashlib.sha256(tmp.read_bytes()).hexdigest()
    tmp.replace(path)
    tmp.write_text(json.dumps(dict(**metadata,sha256=sha),indent=2,allow_nan=False)+"\n")
    tmp.replace(prefix.with_suffix(".json"))


def initialize(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    recipe = meta.get("training",meta)
    if recipe["model"] not in ("recurrent_tree","transformer_tree") or recipe["sha256"]!=_digest(path):
        raise ValueError("Wrong architecture or checkpoint checksum")
    info = {k:recipe[k] for k in ("model","width","layers","readout")}
    net = ByteLM(info["model"],info["width"],info["layers"],readout=info["readout"])
    net.load_state_dict(load_file(str(path)))
    net.read.requires_grad_(False)
    return net,dict(**info,initial_sha256=recipe["sha256"])


class Permutation:
    """One shuffled pass of consecutive target windows, including the final tail."""
    def __init__(self,data,gen):
        self.x,self.mask,_ = data
        self.gen = gen
        self.starts = torch.arange(0,len(self.x)-1,256,device=self.x.device).clamp_max_(len(self.x)-257)
        self.it = None
        self.epochs = self.idx = 0

    def take(self,n):
        parts = []
        while n:
            if self.it is None or self.idx==len(self.it):
                self.it = self.starts[torch.randperm(len(self.starts),device=self.x.device,generator=self.gen)]
                self.epochs += 1
                self.idx = 0
            k = min(n,len(self.it)-self.idx)
            parts.append(self.it[self.idx:self.idx+k])
            self.idx += k
            n -= k
        rows = torch.cat(parts)[:,None]+torch.arange(257,device=self.x.device)
        return self.x[rows].long(),self.mask[rows[:,1:]].float()


def error(model,x,w,*,registers=False):
    if isinstance(model,BinaryLM):
        with torch.autocast("cuda",torch.bfloat16,enabled=x.is_cuda):
            if registers and hasattr(model,'events'):
                from .feedback import event_loss
                ce = event_loss(model,x)
            else:
                ce = model.loss(x[:,:-1],x[:,1:])
        return ce,w
    with torch.autocast("cuda",torch.bfloat16,enabled=x.is_cuda):
        logits,_ = model.segment(x[:,:-1],None)
        ce = F.cross_entropy(logits.float().flatten(0,1),x[:,1:].flatten(),reduction="none")
    return ce.reshape_as(w),w


@torch.no_grad()
def score(model,data,complete=False,*,registers=False):
    x,flags,_ = data
    counts = torch.zeros(6,dtype=torch.float64,device=x.device)
    n = len(x)-1 if complete else min(512*256,(len(x)-1)//256*256)
    for lo in range(0,n,32*256):
        stop = min(n,lo+32*256)
        span = x[lo:stop+1]
        targets = flags[lo+1:stop+1]
        k = (lo-stop)%256
        rows = F.pad(span,(0,k)).unfold(0,257,256).long()
        w = F.pad(targets,(0,k)).view(-1,256).float()
        ce,_ = error(model,rows,w,registers=registers)
        ends = (rows[:,1:]==4).float()
        counts += torch.stack(((ce*w).double().sum(),w.sum(),ce.flatten()[:stop-lo].double().sum(),
                               w.new_tensor(stop-lo),(ce*ends).double().sum(),ends.sum()))
    a,b,c,d,e,f = counts.tolist()
    if not b or not d:
        raise ValueError('No assistant targets in measured windows')
    return dict(answers=int(b),answer_bpb=a/b/math.log(2),bytes=int(d),bpb=c/d/math.log(2),
                ends=int(f),end_bpb=e/f/math.log(2) if f else None)


# Learning rate, seed, number of updates, conversation sources per stage.
STAGES = {
    "early":  (.00075,401, 4000,("train0","train1")),
    "full":   (.00068,402,28000,("train0","train1")),
    "binary": (.00036,404, 8000,("train0","train1","short","exercises")),
    "byte":   (.00036,404, 8000,("train0","train1","short","exercises")),
    "turn":   (.00032,417,10000,("train0","train1","exercises","transfer")),
    "binary2":(.00032,417,10000,("train0","train1","exercises","transfer")),
    "fresh":  (.00022,424,12000,("train0","new","exercises","transfer")),
}


def schedule(stage,step):
    """Fixed stage boundaries, including the original warmup checkpoint at 4k of 18k."""
    lr,_,steps,_ = STAGES[stage]
    p = step/(18000 if stage=="early" else steps)
    if stage=="early":
        k = 8 if p<=.65 else 16
        counts = k,32-k
    elif stage=="full":
        k = 4 if p<=.85 else 12
        counts = k,64-k
    elif stage in ("binary","byte"):
        counts = (4,12,4,12) if p<.30 else (4,8,4,16)
    elif stage in ("turn","binary2"):
        counts = (4,12,4,12) if p<.75 else (3,16,5,8)
    else:
        counts = (4,44,8,8) if p<.9 else (4,36,12,12)
    warm = {"early":160,"full":180}.get(stage,120)
    floor = .57 if stage=="full" else .55
    rate = lr*min(1.,step/warm)*(floor+(1.-floor)*math.cos(math.pi*p))
    user_weight = .3 if stage in ("early","full") else .15 if stage in ("byte","binary") else .25
    return counts,rate,user_weight


def make(path,stage,device,data):
    if stage in ("early","full","byte","binary"):
        net,spec = initialize(path)
        if not net.recurrent:
            raise ValueError("These stages require a recurrent initialization")
        net.to(device)
        if stage=="binary":
            rng = torch.Generator(device=device).manual_seed(405)
            warm = (draw(data[i%2],32,rng)[0][:,:-1] for i in range(32))
            net = convert(net,warm)
            spec.update(model="binary",calibration_seed=405,calibration_frames=32*32*256)
        return net,spec
    info = json.loads(path.with_suffix(".json").read_text())
    expected = "turn" if stage=="fresh" else "binary"
    if info["model"]!=expected or info["sha256"]!=_digest(path):
        raise ValueError("Unexpected initialization or digest")
    cls = BinaryLM if stage=="binary2" else TurnBinaryLM
    model = cls(info["width"],info["layers"])
    missing,unexpected = model.load_state_dict(load_file(str(path)),strict=False)
    allowed = {"turn_norm.weight","turn_value.weight"} if stage=="turn" else set()
    if set(missing)!=allowed or unexpected:
        raise ValueError("Unexpected checkpoint keys")
    return model.to(device),dict(model="binary" if cls==BinaryLM else "turn",initial_sha256=info["sha256"],
                                 width=model.width,layers=len(model.blocks),readout="retuned")


def run(args):
    from ..gpu.scan import enable
    start = time.monotonic()
    stage = args.stage
    lr,seed,steps,sources = STAGES[stage]
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(seed)
    args.output.mkdir(parents=True,exist_ok=False)
    train = [load_data(args.input,k,device) for k in sources]
    val = [load_data(args.input,"val"+str(i),device) for i in (0,1)]
    net,spec = make(args.initial,stage,device,train)
    if stage!="early":
        enable(net)
    params = [p for p in net.parameters() if p.requires_grad]
    optim = torch.optim.AdamW(params,lr=lr,weight_decay=.03,betas=(.9,.95),fused=True)
    other = Permutation(train[1],gen) if stage=="full" else None
    info = dict(**spec,task="dialog",memory=False,seed=seed,lr=lr,
                trainable=sum(p.numel() for p in params),planned_steps=18000 if stage=="early" else steps,
                batch=sum(schedule(stage,1)[0]),length=256,torch=str(torch.__version__),
                device=torch.cuda.get_device_name(),autocast="bfloat16",schedule=stage,
                kernel="torch" if stage=="early" else "triton")
    trace = []
    def record(step,nats):
        row = dict(step=step,train_nats=nats,val=[score(net,d) for d in val],
                   seconds=round(time.monotonic()-start,3))
        if other:
            row.update(epochs=other.epochs,index=other.idx,windows=len(other.starts))
        trace.append(row)
        print("EVAL",step,row["seconds"],[round(m["answer_bpb"],5) for m in row["val"]],flush=True)
    record(0,None)
    total = torch.zeros((),device=device)
    for step in range(1,steps+1):
        counts,rate,user_weight = schedule(stage,step)
        optim.param_groups[0]["lr"] = rate
        batch = [other.take(k) if i==1 and other else draw(d,k,gen)
                 for i,(d,k) in enumerate(zip(train,counts,strict=True))]
        x,w = (torch.cat(z) for z in zip(*batch))
        if step==1:
            info["first_batch"] = hashlib.sha256(x.byte().cpu().numpy()).hexdigest()
        optim.zero_grad(set_to_none=True)
        ce,_ = error(net,x,w)
        weights = user_weight+(1-user_weight)*w
        loss = (ce*weights).sum()/weights.sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.)
        optim.step()
        total += loss.detach()
        if step%100==0:
            nats = float(total)/(step-trace[-1]["step"])
            if not math.isfinite(nats):
                raise ArithmeticError("Nonfinite loss")
            end = time.monotonic()-start>=args.seconds or step==steps
            if step%2000==0 or end:
                record(step,nats)
                checkpoint(net,args.output/f"step-{step}",dict(**info,steps=step,fit=trace))
                total.zero_()
            if end:
                break
    print("COMPLETE" if step==steps else "PARTIAL",stage,step,step*info["batch"]*256,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--initial",type=Path,required=True)
    cli.add_argument("--input",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--stage",choices=STAGES,required=True)
    cli.add_argument("--seconds",type=int,required=True)
    args = cli.parse_args()
    if args.seconds<1:
        cli.error("Expected a positive time budget")
    run(args)
