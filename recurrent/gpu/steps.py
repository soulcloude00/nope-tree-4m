"""Time isolated optimizer steps and independent forward windows of equal shape."""
import argparse
import gc
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import time

import torch
from torch.nn import functional as F

from ..model import ByteLM
from .scan import enable


def build(method):
    torch.manual_seed(37)
    model = ByteLM("transformer_tree" if method=="attention" else "recurrent_tree",
                   512,4,readout="silu" if method in ("silu","attention") else "retuned")
    if method in ("fused","chunk"):
        enable(model,chunked=method=="chunk")
    return model.cuda()


def benchmark(method,x,y):
    model = build(method)
    opt = torch.optim.AdamW(model.parameters(),lr=.0003,fused=True)
    def step(update):
        if update:
            opt.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(update),torch.autocast("cuda",torch.bfloat16):
            z,_ = model.segment(x,None)
            loss = F.cross_entropy(z.flatten(0,1),y.flatten())
        if update:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
        return loss
    data = {}
    for update in (False,True):
        for _ in range(6):
            loss = step(update)
        durations = []
        for _ in range(5):
            torch.cuda.synchronize()
            start = time.perf_counter()
            for _ in range(10):
                loss = step(update)
            torch.cuda.synchronize()
            durations.append((time.perf_counter()-start)/10)
        data["update" if update else "forward"] = dict(seconds=durations,loss=float(loss.detach()))
    return data


def run(path,out,chunked):
    torch.set_num_threads(2)
    raw = path.read_bytes()
    data = torch.frombuffer(bytearray(raw),dtype=torch.uint8).long().cuda()
    payload = dict(torch=str(torch.__version__),gpu=torch.cuda.get_device_name(),raw=sha256(raw).hexdigest(),
                   dtype="bfloat16",targets=8192,seed=37,rows=[])
    for shape in [(32,256),(4,2048),(1,8192)]:
        batch,n = shape
        x,y = data[:8192].view(*shape),data[1:8193].view(*shape)
        methods = ("chunk","attention") if chunked else ("retuned","fused","attention","silu")
        for method in methods:
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            row = benchmark(method,x,y)
            row.update(peak=torch.cuda.max_memory_allocated(),shape=list(shape),method=method)
            payload["rows"].append(row)
            print(method,shape,*(round(median(row[k]["seconds"])*1e3,3) for k in ("forward","update")),
                  row["peak"],flush=True)
            out.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--text",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    cli.add_argument("--chunked",action="store_true")
    args = cli.parse_args()
    run(args.text,args.output,args.chunked)
