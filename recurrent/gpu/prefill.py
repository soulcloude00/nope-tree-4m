"""Batch-one prefill of raw UTF-8 streams with state across GPU tiles."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import time
from types import MethodType

import torch
import triton
import triton.language as tl
from safetensors.torch import load_file

from ..model import ANCHOR,ByteLM
from .scan import _summary,_forward


@triton.jit
def _carry_inout(H,P,START,END,N: tl.constexpr,D: tl.constexpr,W: tl.constexpr):
    b = tl.program_id(0)//(2*D//W)
    d = tl.program_id(0)%(2*D//W)*W+tl.arange(0,W)
    s = tl.load(START+2*b*D+d)
    for i in tl.range(0,N,num_stages=3):
        addr = (b*N+i)*2*D+d
        a = tl.load(P+addr)
        c = tl.load(H+addr)
        tl.store(H+addr,s)
        s = s*a+c
    tl.store(END+2*b*D+d,s)


def prefill(self,x,initial,*,active=None):
    if torch.is_grad_enabled() or active is not None or self.readout!="retuned":
        raise ValueError("Expected inference with unpadded retuned recurrence")
    v = self.input(x)
    batch,t,d = x.shape
    if (not v.is_cuda or not v.is_contiguous() or v.numel()>=2**31 or d%32 or t%128 or t<128 or
            self.bias.dtype!=torch.float32 or not self.bias.is_contiguous() or
            self.bias.device!=v.device or self.bias.shape!=(d,) or v.dtype not in (torch.float32,torch.bfloat16)):
        raise ValueError("Expected GPU input of full 128-byte blocks")
    n = t//128
    if initial is None:
        initial = torch.zeros((batch,2*d),device=x.device,dtype=torch.float32)
    if (initial.shape!=(batch,2*d) or initial.device!=v.device or
            initial.dtype!=torch.float32 or not initial.is_contiguous()):
        raise ValueError("Invalid initial state")
    h = initial.new_empty((batch,n,2*d))
    p = torch.empty_like(h)
    final = torch.empty_like(initial)
    scratch = initial.new_empty((batch,t,2*d))
    out = v.new_empty((batch,t,d))
    groups = (batch*n*d//32,)
    spec = (128,d,32,ANCHOR,math.sqrt(1-ANCHOR**2))
    with torch.cuda.device(v.device):
        _summary[groups](v,self.bias,v,h,p,*spec,False,num_warps=1)
        _carry_inout[(2*batch*d//32,)](h,p,initial,final,n,d,32,num_warps=1)
        _forward[groups](v,self.bias,scratch,out,h,*spec,num_warps=1)
    return self.output(out),final


def fast(net):
    if not net.recurrent or any(b.mix.readout!='retuned' for b in net.blocks):
        raise ValueError('Expected the retuned recurrent model')
    for block in net.blocks:
        block.mix.forward = MethodType(prefill,block.mix)
    return net


def checkpoint(path):
    info = json.loads(path.with_suffix(".json").read_text())["training"]
    if info["sha256"]!=sha256(path.read_bytes()).hexdigest():
        raise ValueError("Checkpoint digest mismatch")
    net = ByteLM(info["model"],info["width"],info["layers"],readout=info["readout"])
    net.load_state_dict(load_file(str(path)))
    return net.cuda().eval(),info["sha256"]


def run(net,ids,size):
    end = None
    width = ids.shape[1] if size is None else size
    for x in ids.split(width,1):
        pos = torch.tensor([x.size(1)-1],device=x.device)
        logits,end = net.segment(x,None,end,positions=pos)
    return logits,end


def timing(fn,repeats):
    _ = fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    durations = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        logits,states = fn()
        torch.cuda.synchronize()
        durations.append(time.perf_counter()-start)
    if not logits.isfinite().all():
        raise RuntimeError("Nonfinite inference")
    return dict(seconds=durations,peak=torch.cuda.max_memory_allocated(),last=int(logits[0,-1].argmax()),
                state_bytes=sum(x.nbytes for x in states if x is not None))


def delta(a,b):
    return dict(max=float((a-b).abs().max()),relative=float((a-b).float().norm()/a.float().norm()))


@torch.inference_mode()
def main(root,text,output):
    torch.set_num_threads(2)
    plain,rsha = checkpoint(root/"wide-retuned-37.safetensors")
    net = fast(checkpoint(root/"wide-retuned-37.safetensors")[0])
    attention,asha = checkpoint(root/"wide-attention-37.safetensors")
    raw = text.read_bytes()[:4000000]
    if len(raw)!=4000000:
        raise ValueError("Need four million bytes")
    ids = torch.frombuffer(bytearray(raw),dtype=torch.uint8).long().cuda()[None]
    # Compare two ways of dividing the same stream. Exercise nonzero initial states.
    ref,rstate = plain.segment(ids[:,:8192],None)
    state,out = None,[]
    for x in ids[:,:8192].split([128,1024,4096,2944],dim=1):
        y,state = net.segment(x,None,state)
        out.append(y)
    logits = torch.cat(out,dim=1)
    check = dict(logits=delta(ref,logits),states=[delta(a,b) for a,b in zip(rstate,state)],
                 changed=int((ref.argmax(-1)!=logits.argmax(-1)).sum()),length=8192)
    print("FP32",check,flush=True)
    if not all(s["relative"]<.001 for s in [check["logits"],*check["states"]]):
        raise ArithmeticError("Chunk accuracy check failed")
    payload = dict(device=torch.cuda.get_device_name(),torch=str(torch.__version__),
                   sha256=sha256(raw).hexdigest(),retuned=rsha,attention=asha,check=check,
                   dtype="bfloat16",phrase=False,rows=[])
    with torch.autocast("cuda",torch.bfloat16):
        for n in (8192,32768,65536,131072,1048576,4000000):
            for name,model in (("retuned",net),("attention",attention)):
                if name=="attention" and n>131072:
                    continue
                tile = min(n,16384) if name=="retuned" else None
                stats = timing(lambda:run(model,ids[:,:n],tile),5 if n<=65536 else 3)
                payload["rows"].append(dict(length=n,method=name,tile=tile,**stats))
                print("PREFILL",n,name,round(median(stats["seconds"]),6),stats["peak"],flush=True)
                output.write_text(json.dumps(payload,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,required=True)
    cli.add_argument("--text",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    main(args.root,args.text,args.output)
