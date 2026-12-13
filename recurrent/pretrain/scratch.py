"""Controlled small models starting with random weights on identical TinyStories bytes."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import time

from safetensors.torch import save_file
import torch

from ..dialogue.model import BinaryLM,convert
from ..model import ByteLM
from .compare import byte_loss
from .continuity import pairs,margins
from .data import checksum
from .train import raw_loss,write_json


def order(stream,record,steps):
    """Replay a prefix of the fresh TinyStories draws, splitting each window in half."""
    if record["length"]!=512 or record["corpus"]["splits"]["train"]["sha256"]!=sha256(stream).hexdigest():
        raise ValueError("Wrong reference stream or length")
    n = record["targets"]["additional"]//512
    if steps<1 or steps*4>n:
        raise ValueError("Exceeds the reference set")
    windows = torch.frombuffer(bytearray(stream),dtype=torch.uint8).unfold(0,513,512)
    ids = torch.randperm(len(windows),generator=torch.Generator().manual_seed(record["seed"]))[:n]
    if sha256(ids.numpy()).hexdigest()!=record["order_sha256"]:
        raise ValueError("Wrong reference sample")
    draws = windows.index_select(0,ids[:4*steps]).unfold(1,257,256).reshape(steps,8,257)
    return draws,sha256(draws.numpy()).hexdigest()


def initialize(kind,seed,first):
    if kind not in ("attn","scan","bit"):
        raise ValueError("Unknown model")
    torch.manual_seed(seed)
    attn = kind=="attn"
    model = ByteLM("transformer_tree" if attn else "recurrent_tree",96,3,
                   readout="silu" if attn else "retuned")
    model.read.requires_grad_(False)
    # All weight matrices, input and output tables start byte-identical.
    common = sha256()
    for key,p in model.named_parameters():
        if p.requires_grad and not key.endswith("mix.bias"):
            common.update(key.encode())
            common.update(p.detach().numpy())
    if kind=="bit":
        # Initialize from the random recurrent control on its first training
        # batch only. No trained teacher, validation text or external data.
        model = convert(model,[first[:,:-1].long()])
    return model,common.hexdigest()


def loss(net,x):
    return raw_loss(net,x) if isinstance(net,BinaryLM) else byte_loss(net,x)[0]


@torch.inference_mode()
def costs(net,windows,batch=8):
    return torch.cat([loss(net,x).double().sum(1) for x in windows.split(batch)])/math.log(2)


def fit(kind,seed,draws,streams,challenge,output):
    model,common = initialize(kind,seed,draws[0])
    params = [p for p in model.parameters() if p.requires_grad]
    # A Walsh projection sums 256 signed terms. Reduce the elementwise
    # step for the two projected maps by sqrt(256) in the binary arm.
    if kind=="bit":
        full,small = [],[]
        for key,p in model.named_parameters():
            (small if key.startswith(("encode.","predict.")) else full).append(p)
        groups = [dict(params=full,scale=1.),dict(params=small,scale=1/16)]
    else:
        groups = [dict(params=params,scale=1.)]
    opt = torch.optim.AdamW(groups,lr=.003,betas=(.9,.95),weight_decay=.05)
    record = dict(kind=kind,seed=seed,trainable=sum(p.numel() for p in params),initial=common,
                  order=sha256(draws.numpy()).hexdigest(),trace=[])
    start = time.monotonic()
    total = 0.
    for step,x in enumerate(draws,1):
        frac = step/len(draws)
        rate = .003*min(1.,20*frac)*(.55+.45*math.cos(math.pi*frac))
        for group in opt.param_groups:
            group["lr"] = rate*group["scale"]
        opt.zero_grad(set_to_none=True)
        value = loss(model,x).mean()
        value.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        total += float(value.detach())/math.log(2)
        if step in (1,32,len(draws)) or step%128==0:
            item = dict(step=step,average_bpb=total/step,seconds=round(time.monotonic()-start,3))
            record["trace"].append(item)
            print(seed,kind,item,flush=True)
    model.eval()
    record["scores"] = {k:float(costs(model,x).mean()/256) for k,x in streams.items()}
    record["continuity"] = margins(costs(model,challenge))
    path = output/(str(seed)+"-"+kind+".safetensors")
    save_file(model.state_dict(),str(path))
    record["sha256"] = checksum(path)
    print("DONE",seed,kind,record["scores"],record["continuity"]["correct"],flush=True)
    return record


def run(folder,reference,output,steps=1024,seeds=(37,101,149)):
    output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    record = json.loads(reference.read_text())
    draws,digest = order((folder/"train.bin").read_bytes(),record,steps)
    streams = {}
    for split in ("validation","test"):
        raw = (folder/(split+".bin")).read_bytes()
        if record["corpus"]["splits"][split]["sha256"]!=sha256(raw).hexdigest() or (len(raw)-1)%256:
            raise ValueError("Wrong evaluation stream")
        streams[split] = torch.frombuffer(bytearray(raw),dtype=torch.uint8).unfold(0,257,256)
    challenge,info = pairs(raw)
    plan = dict(torch=str(torch.__version__),device="cpu",threads=2,order=digest,length=256,
                batch=8,steps=steps,targets=steps*8*256,seeds=list(seeds),challenge=info,
                reference=record["order_sha256"],splits=record["corpus"]["splits"])
    path = output/"scratch.json"
    report = json.loads(path.read_text()) if path.exists() else dict(plan=plan,runs=[])
    if plan!=report["plan"]:
        raise ValueError("Incompatible previous experiment")
    names = ["attn","scan","bit"]
    for i,seed in enumerate(seeds):
        first = None
        for kind in names[i%3:]+names[:i%3]:
            previous = [r for r in report["runs"] if (r["kind"],r["seed"])==(kind,seed)]
            if previous:
                result, = previous
                if result["sha256"]!=checksum(output/(str(seed)+"-"+kind+".safetensors")):
                    raise ValueError("Wrong saved checkpoint")
            else:
                result = fit(kind,seed,draws,streams,challenge,output)
                report["runs"].append(result)
            if result["order"]!=digest or (first is not None and first!=result["initial"]):
                raise ValueError("The starting weights or examples differed")
            first = result["initial"]
            write_json(path,report)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder","reference","output"):
        cli.add_argument(name,type=Path)
    cli.add_argument("--steps",type=int,default=1024)
    cli.add_argument("--seeds",type=int,nargs="+",default=(37,101,149))
    run(**vars(cli.parse_args()))
