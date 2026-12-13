"""Compare a Transformer and a recurrent model on the very same test windows."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
import torch

from .compare import byte_control,byte_loss
from .train import write_json


def intervals(delta,*,group=16,repetitions=10000,seed=113):
    """Resample contiguous groups of paired window losses to retain local dependence."""
    x = np.asarray(delta,dtype=np.float64)
    if (group<1 or repetitions<1 or x.ndim!=1 or len(x)<2*group or
            len(x)%group or not np.isfinite(x).all()):
        raise ValueError("Need at least two equal, finite groups")
    blocks = x.reshape(-1,group).mean(1)
    rng = np.random.default_rng(seed)
    means = []
    for i in range(0,repetitions,512):
        rows = rng.choice(blocks,(min(512,repetitions-i),len(blocks)),replace=True)
        means.extend(rows.mean(1))
    return dict(windows_per_group=group,groups=len(blocks),negative=int((blocks<0).sum()),
                difference=float(x.mean()),repetitions=repetitions,seed=seed,
                interval=np.quantile(means,[.025,.975]).tolist())


@torch.inference_mode()
def per_window(net,x,length,batch):
    if (len(x)-1)%length or len(x)<=length or batch<=0:
        raise ValueError("Expected a whole number of evaluation windows")
    cost,correct = [],[]
    for rows in x.unfold(0,length+1,length).split(batch):
        ce,scores = byte_loss(net,rows)
        cost.extend((ce.double().mean(1)/math.log(2)).tolist())
        correct.extend((scores.argmax(-1)==rows[:,1:]).sum(1).tolist())
    return cost,correct


def evaluate(folder,corpus,output):
    torch.set_num_threads(2)
    record = json.loads((folder/"raw.json").read_text())
    controls = json.loads((folder/"comparison.json").read_text())
    if controls["reference"]!=record["sha256"] or controls["order_sha256"]!=record["order_sha256"]:
        raise ValueError("Control experiment used different inputs")
    length = record["length"]
    report = dict(length=length,order_sha256=record["order_sha256"],torch=str(torch.__version__),splits={})
    nets = {}
    for key in ("attn","scan"):
        info = controls["runs"][key]
        if info["order_sha256"]!=record["order_sha256"] or info["steps"]!=record["steps"]:
            raise ValueError("Control run stopped early or diverged")
        nets[key] = byte_control(folder/(key+".safetensors"),info).eval()
    for split in ("validation","test"):
        data = (corpus/(split+".bin")).read_bytes()
        digest = sha256(data).hexdigest()
        if digest!=record["corpus"]["splits"][split]["sha256"] or min(data)<5:
            raise ValueError("Bad evaluation file")
        x = torch.frombuffer(bytearray(data),dtype=torch.uint8)
        row = dict(stream=digest,targets=len(x)-1)
        for key,net in nets.items():
            bpb,correct = per_window(net,x,length,8)
            row[key] = dict(sha256=controls["runs"][key]["sha256"],bpb=np.mean(bpb).item(),
                            correct=sum(correct),per_window=bpb,correct_bytes=correct)
            print(split,key,row[key]["bpb"],row[key]["correct"],flush=True)
        delta = np.subtract(row["scan"]["per_window"],row["attn"]["per_window"])
        row["scan_minus_attention"] = [intervals(delta,group=n) for n in (8,16,32,64)]
        print(split,row["scan_minus_attention"][1],flush=True)
        report["splits"][split] = row
        write_json(output,report)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder","corpus","output"):
        cli.add_argument(name,type=Path)
    evaluate(**vars(cli.parse_args()))
