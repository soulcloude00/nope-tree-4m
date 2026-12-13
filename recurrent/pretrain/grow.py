"""Widen and deepen a recurrent bit model without changing its initial function."""
import math

import torch

from ..dialogue.model import SpanBinaryLM


@torch.no_grad()
def widen(dst,src,*,groups=1,noise=.04):
    """Repeat outputs inside each gate and split fan-in weights across input copies.

    Every input column has a family of descendants. Their coefficients
    must sum to the original column in each output row. A perturbation
    with zero sum across descendants gives the copies different gradients.
    """
    y,x = dst.weight,src.weight
    rows,cols = x.shape
    rep,fan = y.size(0)//rows,y.size(1)//cols
    if (groups<1 or rows%groups or y.shape!=(rep*rows,fan*cols) or
            min(rep,fan)<1 or not 0<=noise<=1 or (src.bias is None)!=(dst.bias is None)):
        raise ValueError("Incompatible growth dimensions")
    parts = y.view(groups,rep,rows//groups,fan,cols)
    base = x.view(groups,1,rows//groups,1,cols)
    if fan==1 or not noise:
        parts.copy_(base/fan)
    else:
        parts.normal_(0.,noise/math.sqrt(y.size(1)))
        parts.sub_(parts.mean(3,keepdim=True))
        parts.add_(base/fan)
    if src.bias is not None:
        dst.bias.view(groups,rep,-1).copy_(src.bias.view(groups,1,-1))


@torch.no_grad()
def grow(source,*,width=1536,layers=20,noise=.04):
    """Replicate channels, preserve the turn boundary, insert identity residual blocks."""
    depth = len(source.blocks)
    if (not isinstance(source,SpanBinaryLM) or width%source.width or width<source.width or
            layers<depth or layers%depth or depth%2 or not 0<=noise<=1 or
            source.probe.dtype!=torch.float32 or source.probe.device.type!="cpu"):
        raise ValueError("Expected an even-depth FP32 CPU span model and integer expansion")
    factor,stride = width//source.width,layers//depth
    net = SpanBinaryLM(width,layers)
    net.probe.copy_(source.probe)
    net.multiplier.copy_(source.multiplier)
    for dst,src in ((net.encode,source.encode),(net.predict,source.predict),
                    (net.turn_value,source.turn_value),(net.events,source.events)):
        widen(dst,src,noise=noise)
    net.norm.weight.copy_(source.norm.weight.repeat(factor))
    net.turn_norm.weight.copy_(source.turn_norm.weight.repeat(factor))
    net.finished.copy_(source.finished.repeat(factor))
    net.present.copy_(source.present.repeat(1,factor))
    for i,block in enumerate(net.blocks):
        if i%stride:
            block.mix.output.weight.zero_()
            block.down.weight.zero_()
            continue
        original = source.blocks[i//stride]
        for new,old in ((block.pre,original.pre),(block.post,original.post)):
            new.weight.copy_(old.weight.repeat(factor))
        block.mix.bias.copy_(original.mix.bias.repeat(factor))
        for dst,src,n in ((block.mix.input,original.mix.input,3),(block.mix.output,original.mix.output,1),
                          (block.up,original.up,2),(block.down,original.down,1)):
            widen(dst,src,groups=n,noise=noise)
    return net.eval()


@torch.inference_mode()
def check(small,large):
    """FP32 check with nonempty register features, control bytes and UTF-8."""
    prompts = [b"\1\2My name is Rae.\3Hello Rae!\4\2What is my name?\3Your name is Rae.\4",
               "\1\2João, ça va ?\3Bonjour.\4\2What is 4 + 8?\3".encode(),
               b"An ordinary paragraph. Every next bit follows its own prefix."]
    rows = torch.tensor([list(x.ljust(80,b" ")) for x in prompts])
    x,y = rows[:,:-1],rows[:,1:]
    flags = torch.zeros(*x.shape,3)
    flags[0,:,0] = (x[0]==3).float()
    flags[1,:,1] = (x[1]==3).float()
    closed = (x==33).float()
    def read(net):
        h,v = net.features(x,y,flags,closed)
        return v,net.events(h)
    rows = {}
    for key,a,b in zip(("bits","events"),read(small),read(large),strict=True):
        err = (a-b).abs()
        rows[key] = dict(positions=a.numel(),different_signs=int(((a>0)!=(b>0)).sum()),
                         max=float(err.max()),relative=float(err.norm()/a.norm().clamp_min(1e-6)))
        if not torch.isfinite(b).all() or rows[key]["relative"]>1e-4:
            raise ArithmeticError(f"Growth check failed on {key}")
    return rows
