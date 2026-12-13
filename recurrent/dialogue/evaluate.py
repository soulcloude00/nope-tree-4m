"""Whole-split byte loss and paired intervention on the user turn."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from safetensors.torch import load_file
from .model import BINARY_MODELS
from .train import initialize,load_data,error,score


def trials(raw):
    """One longest question per chat. Rotate questions after sorting by length."""
    pairs = []
    for row in raw.split(b"\1")[1:]:
        turns = [part.split(b"\3",1) for part in row.split(b"\2")[1:]]
        q,a = max(turns,key=lambda p:len(p[0]))
        if len(q)>8 and len(a)>3:
            pairs.append((q[-124:],a[:128]))
    pairs.sort(key=lambda p:len(p[0]))
    for i,(q,a) in enumerate(pairs):
        alt = pairs[(i+1)%len(pairs)][0]
        if q!=alt:
            yield q,alt,a


@torch.inference_mode()
def pair_score(net,raw,device):
    """Score exactly the same answer bytes, retaining or replacing the question."""
    pairs = list(trials(raw))
    rows = []
    for q,alt,a in pairs:
        for prompt in (q,alt):
            prefix = b"\1\2"+prompt+b"\3"
            x = (prefix+a).ljust(257,b"\0")
            mask = (b"\0"*(len(prefix)-1)+b"\1"*len(a)).ljust(256,b"\0")
            rows.append((x,mask))
    if not rows:
        raise ValueError("No distinct held-out questions")
    values = []
    for start in range(0,len(rows),32):
        items = rows[start:start+32]
        x = torch.tensor([list(b) for b,_ in items],device=device)
        w = torch.tensor([list(b) for _,b in items],device=device,dtype=torch.float32)
        ce,_ = error(net,x,w,registers=True)
        values.append(((ce*w).double().sum(1)/w.sum(1))/math.log(2))
    true,wrong = torch.cat(values).reshape(-1,2).cpu().T
    return dict(pairs=len(pairs),gained=int((true<wrong).sum()),lost=int((true>wrong).sum()),
                actual=float(true.mean()),rotated=float(wrong.mean()),
                mean_difference=float((wrong-true).mean()))


def evaluate(path,root,device,accelerate=True):
    info = json.loads(path.with_suffix(".json").read_text())
    meta = info.get("training",info)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=meta["sha256"]:
        raise ValueError("Unexpected checkpoint checksum")
    if meta["model"] in BINARY_MODELS:
        net = BINARY_MODELS[meta["model"]](meta["width"],meta["layers"])
        net.load_state_dict(load_file(str(path)))
    else:
        net,_ = initialize(path)
    net.to(device).eval()
    if accelerate and net.recurrent:
        from ..gpu.scan import enable
        enable(net)
    out = {}
    for i in (0,1):
        split = "test"+str(i)
        data = load_data(root,split,device)
        raw = (root/(split+".bin")).read_bytes()
        out[split] = dict(complete=score(net,data,True,registers=True),prompt=pair_score(net,raw,device),
                          sha256=hashlib.sha256(raw).hexdigest())
        print(path.stem,split,out[split],flush=True)
    return dict(training=meta,metrics=out)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("models",nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(2)
    device = torch.device("cuda")
    results = {}
    for item in args.models:
        key,path = item.split("=",1)
        results[key] = evaluate(Path(path),args.input,device)
        args.output.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
