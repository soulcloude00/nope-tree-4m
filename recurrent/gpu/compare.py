"""Matched GPU training on verified byte splits. No infrastructure creation or credentials."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from ..ablation import timings
from ..memory import rolling
from ..model import ByteLM
from ..replication import EXTERNAL, ReadControl
from ..run import fit, precision, sync


PRIMARY = ("retuned","silu","attention","last_step")


def architecture(method):
    if method not in PRIMARY:
        raise ValueError("Unknown GPU comparison")
    kind = "transformer_tree" if method=="attention" else "recurrent_tree"
    model = ByteLM(kind,512,4,readout="retuned" if method=="retuned" else "silu")
    if method=="last_step":
        for block in model.blocks:
            block.mix = ReadControl(block.mix,method)
    return model,dict(model=kind if method!="last_step" else "read_control",width=512,
                      layers=4,lr=.001,readout=method if method!="attention" else "silu")


def digest(x):
    return sha256(x.contiguous().cpu().numpy()).hexdigest()


def read_inputs(path):
    data = {}
    for name in ("train","validation","test",*EXTERNAL):
        part = bytearray((path/name).read_bytes())
        if len(part)<2:
            raise ValueError("Expected a nonempty split")
        data[name] = torch.frombuffer(part,dtype=torch.uint8)
    metadata = {k:dict(bytes=v.numel(),sha256=digest(v)) for k,v in data.items()}
    return data,metadata


@torch.inference_mode()
def evaluate(model,text):
    """Compute every next-byte loss with an empty initial state per split."""
    device = text.device
    model.eval()
    if not model.recurrent:
        for b in model.blocks:
            b.mix.window,b.mix.cached = 256,True
    sync(device)
    start = time.perf_counter()
    ids = text[None,:-1].long()
    target = text[1:].long()
    memory = rolling(ids,policy="phrase8_16") if model.read is not None else None
    states = None
    totals = torch.zeros(2,dtype=torch.float64,device=device)
    predicted = []
    with precision(device):
        for i in range(0,len(target),2048):
            sl = slice(i,i+2048)
            reads = None if memory is None else tuple(x[:,sl] for x in memory)
            logits,states = model.segment(ids[:,sl],reads,states)
            loss = F.cross_entropy(logits[0].float(),target[sl],reduction="none")
            pred = logits[0].argmax(1)
            predicted.append(pred.byte())
            totals += torch.stack((loss.double().sum(),(pred==target[sl]).sum()))
    sync(device)
    elapsed = time.perf_counter()-start
    nats,correct = totals.tolist()
    if not math.isfinite(nats) or nats<=0:
        raise ArithmeticError("Invalid evaluation loss")
    return dict(targets=len(target),bpb=nats/(math.log(2)*len(target)),correct=int(correct),
                seconds=elapsed),torch.cat(predicted)


def execute(inputs,output,seconds):
    from safetensors.torch import save_file
    start = time.monotonic()
    device = torch.device("cuda")
    torch.set_num_threads(2)
    data,files = read_inputs(inputs)
    corpus = {k:files[k] for k in ("train","validation","test")}
    for k in data:
        if k!="train":
            data[k] = data[k].to(device)
    env = dict(task="gpu_retuning",torch=str(torch.__version__),device=torch.cuda.get_device_name(),
               cuda=str(torch.version.cuda),files=files,batch=32,length=256,steps=3200,chunk=2048,
               attention_window=256,policy="phrase8_16",autocast="bfloat16",seeds=[37])
    print("DEVICE",env["device"],env["torch"],flush=True)
    output.mkdir(exist_ok=True,parents=True)
    def write(name,payload):
        tmp = output/(name+".part")
        tmp.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")
        tmp.replace(output/name)
    write("env.json",env)
    seed = 37
    for method in PRIMARY:
        remaining = seconds-(time.monotonic()-start)
        if remaining<55:
            break
        key = f"wide-{method}-{seed}"
        if (output/(key+".json")).exists():
            raise FileExistsError(key)
        torch.manual_seed(seed)
        net,spec = architecture(method)
        generator = torch.Generator().manual_seed(seed+1000)
        torch.cuda.reset_peak_memory_stats()
        net = net.to(device)
        print("BEGIN",key,round(remaining),"seconds left",flush=True)
        training = fit(net,data,generator,3200,32,256,lr=spec["lr"],max_seconds=remaining-25)
        if training["trace"][-1]["step"]!=3200:
            write("partial.json",dict(key=key,fit=training))
            print("INCOMPLETE",key,flush=True)
            break
        weights = output/(key+".safetensors")
        save_file({k:v.detach().cpu().contiguous() for k,v in net.state_dict().items()},str(weights))
        recipe = dict(**spec,seed=seed,steps=3200,batch=32,length=256,fit=training,torch=env["torch"],
                      corpus=corpus,device=env["device"],autocast=env["autocast"],
                      sha256=sha256(weights.read_bytes()).hexdigest())
        row = dict(family="wide",method=method,seed=seed,training=recipe,parameters=sum(p.numel() for p in net.parameters()),
                   generator=digest(generator.get_state()),peak_train_bytes=torch.cuda.max_memory_allocated(),
                   streams={})
        for name in ("validation","test",*EXTERNAL):
            stats,pred = evaluate(net,data[name])
            stats["sha256"] = digest(pred)
            row["streams"][name] = stats
            if name=="test":
                (output/(key+".top")).write_bytes(pred.cpu().numpy().tobytes())
        row["timing"] = timings(net,data["test"])
        write(key+".json",row)
        print("DONE",key,round(row["streams"]["test"]["bpb"],7),
              row["streams"]["test"]["correct"],round(time.monotonic()-start,1),flush=True)
        del net
    print("FINISHED",round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--inputs",required=True,type=Path)
    cli.add_argument("--output",required=True,type=Path)
    cli.add_argument("--seconds",type=int,default=1800)
    args = cli.parse_args()
    if not 1<=args.seconds<=2160:
        cli.error("Expected a budget of 1 to 2160 seconds")
    execute(args.inputs,args.output,args.seconds)
