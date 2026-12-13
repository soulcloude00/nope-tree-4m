"""Compare a recurrent bit model with and without learned write/read control."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .model import SpanBinaryLM, bits, load_binary
from .train import Permutation, checkpoint, draw, load_data, score


def labeled(root,device):
    x,mask,starts = load_data(root,"lessons",device)
    extra = []
    for suffix in ("events","ends"):
        a = torch.frombuffer(bytearray((root/f"lessons.{suffix}").read_bytes()),dtype=torch.uint8)
        if len(a)!=len(x) or a.max()>(7 if suffix=="events" else 1):
            raise ValueError("Invalid action labels")
        extra.append(a.to(device))
    return (x,mask,starts,*extra)


def minibatch(corpus,ordered,dialogs,n,gen):
    """The first n rows start exactly at a synthetic conversation boundary."""
    x,mask,starts,events,ends = dialogs
    idx = starts[torch.randint(len(starts),(n,),device=x.device,generator=gen)]
    rows = idx[:,None]+torch.arange(257,device=x.device)
    labels = events[rows[:,:-1]]
    finished = ends[rows[:,:-1]]
    extras = [draw(corpus[0],2,gen),draw(corpus[1],6,gen),ordered.take(56-n)]
    inputs,answers = [torch.cat(parts) for parts in zip((x[rows].long(),mask[rows[:,1:]].float()),*extras)]
    return inputs,answers,labels.long(),finished.float()


def objective(model,batch):
    x,answer,labels,finished = batch
    context,target = x[:,:-1],x[:,1:]
    n = len(labels)
    span = isinstance(model,SpanBinaryLM)
    if span:
        available = model.availability(context[:n],labels)
        available = F.pad(available,(0,0,0,0,0,len(x)-n))
        finished = F.pad(finished,(0,0,0,len(x)-n))
    else:
        available = finished = None
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=x.is_cuda):
        h,z = model.features(context,target,available,finished)
        ce = F.binary_cross_entropy_with_logits(z,bits(target).float(),reduction="none").sum(-1)
        weights = .2+.8*answer
        lm = (ce*weights).sum()/weights.sum()
        if not span:
            return lm,lm.new_zeros(())
        # Public dialogues supply low-weight idle targets. Earlier synthetic
        # examples contain unannotated copies, so they have no event loss.
        logits = model.events(h).float()
        actions = F.pad(labels,(0,0,0,len(x)-n))
        event_weight = .15+torch.zeros_like(weights)
        event_weight[:n] = 1.+19.*(labels!=0)
        event_weight[n+2:n+8] = 0.
        nll = F.cross_entropy(logits.flatten(0,1),actions.flatten(),reduction="none").view_as(weights)
        aux = (nll*event_weight).sum()/event_weight.sum()
    return lm,aux


def begin(path,mode):
    source = load_binary(path)
    if mode in ("expand","broaden"):
        if not isinstance(source,SpanBinaryLM):
            raise ValueError("Expansion starts from the trained register model")
        return source.train()
    if not hasattr(source,"turn_value") or hasattr(source,"events"):
        raise ValueError("Start from the same register-free turn model")
    if mode=="plain":
        return source.train()
    model = SpanBinaryLM(source.width,len(source.blocks))
    missing,extra = model.load_state_dict(source.state_dict(),strict=False)
    if set(missing)!={"events.weight","events.bias","present","finished"} or extra:
        raise ValueError("Mismatched bit model")
    return model.train()


def train(root,initial,out,mode,seconds,steps,seed,lesson_root=None):
    from ..gpu.scan import enable
    torch.set_num_threads(2)
    start = time.monotonic()
    torch.manual_seed(seed)
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(seed)
    net = begin(initial,mode).to(device)
    enable(net)
    out.mkdir(exist_ok=False,parents=True)
    dialogs = labeled(lesson_root or root,device)
    corpus = [load_data(root,name,device) for name in ("train0","exercises")]
    expansion = mode=="expand"
    key = "fourth" if expansion else "third"
    ordered = Permutation(load_data(root,key,device),gen)
    val = [load_data(root,"val"+str(i),device) for i in (0,1)]
    lr = .00016 if mode=="broaden" else .00024 if expansion else .00034
    params = list(net.parameters())
    opt = torch.optim.AdamW(params,lr=lr,weight_decay=.03,betas=(.9,.95),fused=True)
    info = dict(task="dialog",schedule=mode,model="turn" if mode=="plain" else "span",
                memory=False,width=net.width,layers=len(net.blocks),readout="retuned",seed=seed,
                initial_sha256=sha256(initial.read_bytes()).hexdigest(),planned_steps=steps,
                batch=64,length=256,lr=lr,trainable=sum(p.numel() for p in params),
                kernel="triton",device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                autocast="bfloat16",ordered=key,ordered_windows=len(ordered.starts))
    trace = []
    def record(step,losses):
        row = dict(step=step,nats=losses[0],action_nats=losses[1],
                   val_without_registers=[score(net,d) for d in val],
                   epoch=ordered.epochs,index=ordered.idx,seconds=round(time.monotonic()-start,3))
        trace.append(row)
        print("EVAL",mode,step,row["seconds"],[round(x["answer_bpb"],6)
              for x in row["val_without_registers"]],row["index"],flush=True)
    record(0,[None,None])
    total = torch.zeros(2,device=device)
    for step in range(1,steps+1):
        p = step/steps
        opt.param_groups[0]["lr"] = lr*min(1.,step/160)*(.6+.4*math.cos(math.pi*p))
        n = (6 if p<.9 else 12) if expansion else (22 if p<.75 else 16)
        sample = minibatch(corpus,ordered,dialogs,n,gen)
        if step==1:
            info["first_batch"] = sha256(sample[0].byte().cpu().numpy()).hexdigest()
        opt.zero_grad(set_to_none=True)
        lm,aux = objective(net,sample)
        loss = lm+.3*aux
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        total += torch.stack((lm.detach(),aux.detach()))
        if step%100==0 or step==steps:
            losses = (total/(step-trace[-1]["step"])).tolist()
            if not all(map(math.isfinite,losses)):
                raise ArithmeticError("Nonfinite objective")
            elapsed = time.monotonic()-start
            if step%1000==0 or step==100:
                print("TRAIN",mode,step,round(elapsed,2),[round(x,5) for x in losses],flush=True)
            end = elapsed>=seconds or step==steps
            if step%4000==0 or end:
                record(step,losses)
                checkpoint(net,out/f"step-{step}",dict(**info,steps=step,fit=trace))
                total.zero_()
            if end:
                break
    print("COMPLETE" if step==steps else "PARTIAL",mode,step,step*16384,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input",required=True,type=Path)
    cli.add_argument("--initial",required=True,type=Path)
    cli.add_argument("--mode",choices=("span","plain","expand","broaden"),required=True)
    cli.add_argument("--lessons",type=Path)
    cli.add_argument("--output",required=True,type=Path)
    cli.add_argument("--steps",type=int,default=8000)
    cli.add_argument("--seconds",type=int,required=True)
    cli.add_argument("--seed",type=int,default=557)
    args = cli.parse_args()
    if min(args.steps,args.seconds)<1:
        cli.error("Invalid training budget")
    if (args.mode=="broaden")!=(args.lessons is not None):
        cli.error("Supply a separate --lessons directory only for broaden")
    train(args.input,args.initial,args.output,args.mode,args.seconds,args.steps,args.seed,args.lessons)
