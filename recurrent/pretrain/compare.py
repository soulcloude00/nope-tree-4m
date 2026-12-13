"""Replay one raw training run with the smaller byte and binary controls."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import time

from safetensors.torch import load_file
import torch
from torch.nn import functional as F

from ..dialogue.model import BinaryLM,load_binary
from ..model import ByteLM
from .data import checksum
from .train import configure,measure,raw_loss,read,save,write_json


def replay(info,corpus,train):
    if corpus!=info["corpus"]:
        raise ValueError("Corpus differs from reference")
    batch,length,n = (info[k] for k in ("batch","length","steps"))
    windows = train.unfold(0,length+1,length)
    order = torch.randperm(len(windows),generator=torch.Generator().manual_seed(info["seed"]))
    order = order[:n*batch].reshape(n,batch)
    if (sha256(order.numpy()).hexdigest()!=info["order_sha256"] or
            info["targets"]!=batch*length*n):
        raise ValueError("Training order differs from reference")
    return windows,order.to(train.device)


def byte_control(path,meta):
    if checksum(path)!=meta["sha256"] or meta["memory"]:
        raise ValueError("Unexpected control weights")
    net = ByteLM(meta["model"],meta["width"],meta["layers"],readout=meta["readout"])
    net.load_state_dict(load_file(str(path)))
    net.read.requires_grad_(False)
    return net


def byte_loss(net,rows):
    logits,_ = net.segment(rows[:,:-1].long(),None)
    labels = rows[:,1:].long()
    loss = F.cross_entropy(logits.float().flatten(0,1),labels.flatten(),reduction="none")
    return loss.view_as(labels),logits


@torch.no_grad()
def evaluate(net,stream,batch,length):
    if isinstance(net,BinaryLM):
        return measure(net,stream,batch,length)
    if (len(stream)-1)%length or len(stream)<=length:
        raise ValueError("Incomplete measurement windows")
    loss = torch.zeros((),device=stream.device,dtype=torch.float64)
    correct = torch.zeros((),device=stream.device,dtype=torch.long)
    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=stream.is_cuda):
        for rows in stream.unfold(0,length+1,length).split(batch):
            cost,scores = byte_loss(net,rows)
            loss += cost.double().sum()
            correct += (scores.argmax(-1)==rows[:,1:]).sum()
    n = len(stream)-1
    return dict(targets=n,bpb=float(loss)/(n*math.log(2)),correct_bytes=int(correct))


def fit(net,info,data,windows,order,lr):
    from ..gpu.scan import enable
    net = net.to(order.device)
    binary = isinstance(net,BinaryLM)
    if binary or net.recurrent:
        enable(net,chunked=True)
    if binary:
        configure(net,1,lr)
    params = [p for p in net.parameters() if p.requires_grad]
    batch,length = info["batch"],info["length"]
    result = dict(lr=lr,trainable=sum(x.numel() for x in params),trace=[])
    def metrics():
        return {k:evaluate(net,data[k],batch,length) for k in ("validation","test")}
    result["before"] = metrics()
    opt = torch.optim.AdamW(params,lr=lr,betas=(.9,.95),weight_decay=.05,fused=True)
    net.train()
    total = torch.zeros((),device=order.device)
    floor = 0
    torch.cuda.synchronize()
    start = time.monotonic()
    for step in range(1,len(order)+1):
        rate = lr*min(1.,step/100)*(.55+.45*math.cos(math.pi*step/len(order)))
        opt.param_groups[0]["lr"] = rate
        rows = windows.index_select(0,order[step-1])
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss = (raw_loss(net,rows) if binary else byte_loss(net,rows)[0]).mean()
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params,1.)
        opt.step()
        total += loss.detach()
        if step in (1,100,len(order)) or step%500==0:
            avg = float(total)/(step-floor)/math.log(2)
            if not math.isfinite(avg+float(norm)):
                raise ArithmeticError("Nonfinite update")
            elapsed = round(time.monotonic()-start,3)
            result["trace"].append(dict(step=step,bpb=avg,seconds=elapsed))
            print("STEP",step,round(avg,5),elapsed,flush=True)
            total.zero_()
            floor = step
    result["seconds"] = elapsed
    net.eval()
    with torch.no_grad():
        for param in net.parameters():
            param.copy_(param.bfloat16())
    result["after"] = metrics()
    return result


def run(args):
    info = json.loads(args.reference.read_text())
    torch.set_num_threads(2)
    torch.manual_seed(info["seed"])
    data,corpus = read(args.corpus,"cuda")
    windows,order = replay(info,corpus,data["train"])
    records = {k:json.loads((args.controls/(k+".json")).read_text()) for k in ("attn","scan")}
    for k in ("steps","samples","batch","length","seed","practice","sources","course","lr","paired"):
        if records["attn"][k]!=records["scan"][k]:
            raise ValueError("Unmatched prior controls at "+k)
    if [x["model"] for x in records.values()]!=["transformer_tree","recurrent_tree"]:
        raise ValueError("Expected both controls")
    results = {k:info[k] for k in ("seed","batch","length","steps","targets","order_sha256")}
    results.update(reference=info["sha256"],gpu=torch.cuda.get_device_name(),torch=str(torch.__version__),runs={})
    args.output.mkdir(parents=True,exist_ok=True)
    for name,rec in records.items():
        print("BEGIN",name,flush=True)
        net = byte_control(args.controls/(name+".safetensors"),rec)
        row = fit(net,info,data,windows,order,args.lr)
        row.update(initial_sha256=rec["sha256"],**{k:rec[k] for k in ("model","width","layers","readout")})
        row.update(task="pretrain",memory=False,steps=info["steps"],order_sha256=info["order_sha256"])
        results["runs"][name] = save(net,args.output/name,row)
        print("MEASURED",name,row["after"],flush=True)
        write_json(args.output/"comparison.json",results)
        del net
    if args.binary:
        if checksum(args.binary)!=info["initial_sha256"]:
            raise ValueError("Wrong starting binary model")
        net = load_binary(args.binary)
        row = fit(net,info,data,windows,order,args.lr)
        row.update(initial_sha256=info["initial_sha256"],model="span",width=net.width,
                   layers=len(net.blocks),readout="retuned",task="pretrain",memory=False,
                   steps=info["steps"],order_sha256=info["order_sha256"])
        results["runs"]["bit"] = save(net,args.output/"bit",row)
        print("MEASURED","bit",row["after"],flush=True)
        write_json(args.output/"comparison.json",results)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("reference","corpus","controls","output"):
        parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--binary",type=Path)
    parser.add_argument("--lr",type=float,default=.00036)
    run(parser.parse_args())
