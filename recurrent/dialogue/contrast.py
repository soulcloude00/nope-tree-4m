"""Compare a true reply against the identical reply after a different user turn."""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .model import SpanBinaryLM,load_binary
from .span_train import labeled,minibatch,objective
from .train import Permutation,checkpoint,load_data,score


def first_pairs(path):
    """Only a first response has no dependence on earlier conversation turns."""
    for record in path.read_bytes().split(b"\1")[1:]:
        q,a = record.split(b"\4",1)[0].split(b"\3")
        yield q[1:],a+b"\4"


def normalized(x):
    return b" ".join(x.lower().strip(b" \t\n.!?").split())


def examples(root):
    """Deduplicate questions and rotate equal-length prompts within each bucket."""
    banned = set()
    for source in ("test0","test1","val0","val1"):
        for turn in (root/(source+".bin")).read_bytes().split(b"\2")[1:]:
            banned.add(normalized(turn.split(b"\3",1)[0]))
    buckets = defaultdict(list)
    for source in ("train0","train1","new","third","fourth"):
        for q,a in first_pairs(root/(source+".bin")):
            key = normalized(q)
            if (not 8<=len(q)<=124 or not 10<=len(a)<=640 or b"\n" in q
                    or len(key)<5 or key in banned):
                continue
            banned.add(key)
            buckets[len(q)].append((q,a))
    for size,items in sorted(buckets.items()):
        if len(items)<2:
            continue
        for i,(q,a) in enumerate(items):
            wrong,other = items[(i+1)%len(items)]
            if a==other:
                continue
            # The positives use up to 253-size answer bytes, including
            # a natural end marker if present. Both prompts start at zero.
            prefix = b"\1\2"
            tail = b"\3"+a[:254-size]
            yield ((prefix+q+tail).ljust(257,b"\0"),
                   (prefix+wrong+tail).ljust(257,b"\0"),2+size,len(tail)-1)


def pairs(root,device):
    pack = bytearray()
    for pos,neg,start,num in examples(root):
        assert len(pos)==len(neg)==257
        pack.extend(pos+neg+bytes([start,num]))
    if len(pack)<516*2:
        raise ValueError("Too few pairs")
    return torch.frombuffer(pack,dtype=torch.uint8).view(-1,516).to(device),sha256(pack).hexdigest()


def relevance(net,items):
    """A bounded-gradient ranking loss, measuring both prompts at the same offsets."""
    k = len(items)
    x = torch.cat((items[:,:257],items[:,257:514])).long()
    idx = torch.arange(256,device=x.device)
    start,n = items[:,514:].long().T
    answer = (idx>=start[:,None]) & (idx<(start+n)[:,None])
    with torch.autocast("cuda",torch.bfloat16,enabled=x.is_cuda):
        ce = net.loss(x[:,:-1],x[:,1:])
        costs = (ce.view(2,k,256)*answer).sum(-1)/n
        correct,wrong = costs.unbind()
        positive = correct.mean()
        # Give the strongest signal to nearby, confusing questions. Saturate
        # on correctly ranked pairs and keep an absolute positive objective.
        margin = F.softplus(1.+6.*(correct-wrong)).mean()/6.
    return positive,margin


def train(root,path,output,steps,seconds,seed):
    from ..gpu.scan import enable
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    device = torch.device("cuda")
    gen = torch.Generator(device=device).manual_seed(seed)
    t0 = time.monotonic()
    net = load_binary(path).to(device).train()
    if not isinstance(net,SpanBinaryLM):
        raise ValueError("Expected a trained span checkpoint")
    enable(net)
    output.mkdir(parents=True,exist_ok=False)
    dialogs = labeled(root,device)
    corpus = [load_data(root,key,device) for key in ("train0","exercises")]
    ordered = Permutation(load_data(root,"third",device),gen)
    val = [load_data(root,"val"+str(i),device) for i in (0,1)]
    data,digest = pairs(root,device)
    lr = .00011
    opt = torch.optim.AdamW(net.parameters(),lr=lr,betas=(.9,.95),weight_decay=.03,fused=True)
    info = dict(task="dialog",schedule="contrast",model="span",memory=False,width=net.width,
                layers=len(net.blocks),readout="retuned",seed=seed,planned_steps=steps,
                initial_sha256=sha256(path.read_bytes()).hexdigest(),batch=64,length=256,lr=lr,
                trainable=sum(p.numel() for p in net.parameters()),pair_batch=16,pair_examples=len(data),
                pair_sha256=digest,kernel="triton",device=torch.cuda.get_device_name(),
                torch=str(torch.__version__),autocast="bfloat16",ordered="third",
                ordered_windows=len(ordered.starts))
    print("PAIRS",len(data),digest,flush=True)
    trace = []
    total = torch.zeros(4,device=device)
    for step in range(1,steps+1):
        opt.param_groups[0]["lr"] = lr*min(1.,step/80)*(.6+.4*math.cos(math.pi*step/steps))
        batch = minibatch(corpus,ordered,dialogs,8,gen)
        q = data[torch.randint(len(data),(16,),device=device,generator=gen)]
        if step==1:
            info["first_batch"] = sha256(batch[0].byte().cpu().numpy()).hexdigest()
        opt.zero_grad(set_to_none=True)
        lm,aux = objective(net,batch)
        (lm+.3*aux).backward()
        pos,rank = relevance(net,q)
        (.25*pos+.10*rank).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
        total += torch.stack([v.detach() for v in (lm,aux,pos,rank)])
        if step%100==0 or step==steps:
            elapsed = time.monotonic()-t0
            end = elapsed>=seconds or step==steps
            if step%1000==0 or end or step==100:
                n = step-(trace[-1]["step"] if trace else 0)
                losses = (total/n).tolist()
                if not all(map(math.isfinite,losses)):
                    raise ArithmeticError("Nonfinite losses")
                trace.append(dict(step=step,seconds=round(elapsed,3),losses=losses))
                print("TRAIN",step,round(elapsed,3),losses,flush=True)
                total.zero_()
            if end:
                trace[-1]["val_without_registers"] = [score(net,d) for d in val]
                checkpoint(net,output/"final",dict(**info,fit=trace,steps=step))
                break


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input",type=Path,required=True)
    cli.add_argument("--initial",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--seconds",type=int,required=True)
    cli.add_argument("--steps",type=int,default=4000)
    cli.add_argument("--seed",type=int,default=619)
    args = cli.parse_args()
    if min(args.seconds,args.steps)<1:
        cli.error("Expected positive training budget")
    train(args.input,args.initial,args.output,args.steps,args.seconds,args.seed)
