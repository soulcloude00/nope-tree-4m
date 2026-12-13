"""Compare equal-input byte models and continue the binary model on paired lessons."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from .model import SpanBinaryLM,bits,load_binary
from .span_train import labeled
from .train import Permutation,checkpoint,draw,initialize,load_data,score


def shuffled(root,device):
    """Store pairs in different windows, followed by shuffled independent exercises."""
    meta = json.loads((root/"course.json").read_text())
    def read(suffix,key):
        buf = (root/("course."+suffix)).read_bytes()
        if sha256(buf).hexdigest()!=meta[key]:
            raise ValueError("Bad course digest")
        return np.frombuffer(buf,dtype=np.uint8)
    data,weights = read("bin","text"),read("weights","weight")
    align = read("pairs","paired").reshape(-1,4)
    starts = np.flatnonzero(data==1)
    if (len(starts)!=2*len(align) or len(data)!=len(weights) or starts[0]!=0 or
            np.diff(np.append(starts,len(data))).max()>257):
        raise ValueError("Mismatched training pairs")
    # Keep first prompts complete. Adjacent rows in the original file would
    # otherwise allow the second question to see the first question's answer.
    size = np.diff(np.append(starts,len(data)))
    rng = np.random.default_rng(meta["seed"])
    order = rng.permutation(len(size))
    offsets = size[order].cumsum()-size[order]
    first = np.empty_like(starts)
    first[order] = offsets
    gather = np.arange(len(data))+np.repeat(starts[order]-offsets,size[order])
    def padded(array):
        packed = array[gather]
        return torch.from_numpy(np.concatenate((packed,packed[:256]))).to(device)
    return (padded(data),padded(weights),torch.from_numpy(first).to(device),
            torch.from_numpy(align.copy()).to(device).long(),meta)


class Batches:
    def __init__(self,root,course,device,seed):
        self.g = torch.Generator(device=device).manual_seed(seed)
        self.drills = shuffled(course,device)
        self.annotated = labeled(course,device)
        self.real = Permutation(load_data(root,"train1",device),self.g)
        self.talk = [load_data(root,key,device) for key in ("train0","transfer")]
        self.cols = torch.arange(257,device=device)
        self.parity = self.cols[:2]

    def next(self):
        """8 annotated rows, 36 paired rows, 2 Everyday, 4 transfer, 14 public."""
        x,w,starts,events,ends = self.annotated
        device = x.device
        idx = starts[torch.randint(len(starts),(8,),device=device,generator=self.g)]
        sl = idx[:,None]+self.cols
        e,f = events[sl[:,:-1]].long(),ends[sl[:,:-1]].float()
        a,b,initial,choices,_ = self.drills
        pair = torch.randint(len(choices),(18,),device=device,generator=self.g)
        k = (2*pair[:,None]+self.parity).flatten()
        p = initial[k,None]+self.cols
        items = [(x[sl].long(),w[sl[:,1:]].float()),(a[p].long(),b[p[:,1:]].float()),
                 draw(self.talk[0],2,self.g),draw(self.talk[1],4,self.g),self.real.take(14)]
        seq,weights = (torch.cat(v) for v in zip(*items,strict=True))
        return seq,weights,e,f,choices[pair]


def difference_loss(logits,target,choices):
    """Compare only the first divergent decision given the shared reply prefix.

    The second prompt wants the opposite decision. Subtracting the log
    odds cancels any context-independent bias between these two outcomes.
    """
    m = len(choices)
    i = torch.arange(2*m,device=target.device)
    ix = choices[:,:2].flatten()
    z = logits[i,ix].float()
    labels = target[i,ix]
    if z.size(-1)==8:
        position = choices[:,2,None].expand(-1,2).reshape(-1)
        sign = (((labels>>(7-position))&1)*2-1).float()
        margins = z[i,position]*sign
    else:
        margins = z[i,labels]-z[i,labels[i^1]]
    delta = margins.view(-1,2).mean(1)
    mask = choices[:,3].float()
    return (F.softplus(-delta)*mask).sum()/mask.sum().clamp_min(1.)


def objective(net,batch):
    seq,weights,events,ends,choices = batch
    x,y = seq[:,:-1],seq[:,1:]
    n = len(events)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=seq.is_cuda):
        if isinstance(net,SpanBinaryLM):
            visible = F.pad(net.availability(x[:n],events),(0,0,0,0,0,len(seq)-n))
            closed = F.pad(ends,(0,0,0,len(seq)-n))
            h,logits = net.features(x,y,visible,closed)
            ce = F.binary_cross_entropy_with_logits(logits,bits(y).float(),reduction="none").sum(-1)
            scores = net.events(h).float()
            labels = F.pad(events,(0,0,0,len(seq)-n))
            w = torch.full_like(weights,.15)
            w[:n] = 1.+19.*(events!=0)
            w[46:50] = 0.  # Unlabelled synthetic memory exercises.
            actions = F.cross_entropy(scores.flatten(0,1),labels.flatten(),reduction="none").view_as(w)
            aux = (actions*w).sum()/w.sum()
        else:
            logits,_ = net.segment(x,None)
            ce = F.cross_entropy(logits.float().flatten(0,1),y.flatten(),reduction="none").view_as(weights)
            aux = ce.new_zeros(())
        pair = difference_loss(logits[n:],y[n:],choices)
        w = .12+.88*weights
        nll = (ce*w).sum()/w.sum()
    return nll,aux,pair


def fingerprint(batch):
    h = sha256()
    for part in batch:
        h.update(part.detach().contiguous().byte().cpu().numpy())
    return h.hexdigest()


def train(root,course,initial,output,steps,seconds,seed,paired):
    from ..gpu.scan import enable
    start = time.monotonic()
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    output.mkdir(exist_ok=False,parents=True)
    source = json.loads(initial.with_suffix(".json").read_text())
    binary = source.get("model")=="span"
    if binary:
        net = load_binary(initial)
        spec = dict(model="span",initial_sha256=source["sha256"],width=net.width,
                    layers=len(net.blocks),readout="retuned")
    else:
        net,spec = initialize(initial)
    net.to(device).train()
    if net.recurrent:
        enable(net)
    samples = Batches(root,course,device,seed)
    val = [load_data(root,"val"+str(i),device) for i in (0,1)]
    params = [p for p in net.parameters() if p.requires_grad]
    high = .00026 if binary else .00062
    opt = torch.optim.AdamW(params,lr=high,weight_decay=.03,betas=(.9,.95),fused=True)
    meta = dict(**spec,seed=seed,task="dialog",memory=False,schedule="course",planned_steps=steps,
                length=256,batch=64,lr=high,paired=paired,trainable=sum(p.numel() for p in params),
                device=torch.cuda.get_device_name(),torch=str(torch.__version__),autocast="bfloat16",
                course=samples.drills[-1],practice=json.loads((course/"lessons.json").read_text()),
                sources=json.loads((root/"sources.json").read_text())[:2],samples={})
    trace = []
    total = torch.zeros(3,device=device)
    def record(step,loss):
        row = dict(step=step,loss=loss,val=[score(net,v) for v in val],
                   seconds=round(time.monotonic()-start,3),rng=sha256(samples.g.get_state().numpy()).hexdigest())
        trace.append(row)
        print("EVAL",output.name,step,row["seconds"],[round(r["answer_bpb"],6) for r in row["val"]],flush=True)
    record(0,None)
    for step in range(1,steps+1):
        ratio = step/steps
        opt.param_groups[0]["lr"] = high*min(1.,step/200)*(.56+.44*math.cos(math.pi*ratio))
        batch = samples.next()
        if step==1 or step%1000==0:
            meta["samples"][step] = fingerprint(batch)
        opt.zero_grad(set_to_none=True)
        lm,aux,pair = objective(net,batch)
        loss = lm+.3*aux+paired*pair
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        total += torch.stack((lm.detach(),aux.detach(),pair.detach()))
        if step%100==0 or step==steps:
            losses = (total/(step-trace[-1]["step"])).tolist()
            if not all(map(math.isfinite,losses)):
                raise ArithmeticError("Nonfinite objective")
            elapsed = time.monotonic()-start
            end = step==steps or elapsed>=seconds
            if step%1000==0 or step==100:
                print("TRAIN",output.name,step,round(elapsed,2),[round(v,5) for v in losses],flush=True)
            if step%4000==0 or end:
                record(step,losses)
                checkpoint(net,output/f"step-{step}",dict(**meta,steps=step,fit=trace))
                total.zero_()
            if end:
                break
    print("COMPLETE" if step==steps else "PARTIAL",output.name,step,flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("input","course","initial","output"):
        cli.add_argument("--"+name,type=Path,required=True)
    cli.add_argument("--steps",type=int,default=12000)
    cli.add_argument("--seconds",type=int,required=True)
    cli.add_argument("--seed",type=int,default=971)
    cli.add_argument("--paired",type=float,default=.08)
    args = cli.parse_args()
    if min(args.steps,args.seconds)<1 or not 0<=args.paired<=1:
        cli.error("Expected a positive training budget and a pair weight in [0,1]")
    train(args.input,args.course,args.initial,args.output,args.steps,args.seconds,args.seed,args.paired)
