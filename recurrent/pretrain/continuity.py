"""Pair continuations with the correct prefixes, controlling for ending frequency."""
from hashlib import sha256
from random import Random
import re

import torch


def pairs(stream,count=56,seed=871,prefix=96,suffix=64):
    """Draw distinct passages. All four combinations cross the same '. ' boundary."""
    if count<1 or prefix<2 or suffix<1:
        raise ValueError("Invalid dimensions")
    rng = Random(seed)
    passages = []
    used = set()
    for paragraph in stream.split(b"\n\n"):
        cuts = [m.end() for m in re.finditer(rb"\. (?=[A-Z])",paragraph)
                if prefix<=m.end()<=len(paragraph)-suffix]
        if not cuts:
            continue
        mid = rng.choice(cuts)
        a,b = paragraph[mid-prefix:mid],paragraph[mid:mid+suffix]
        if a in used or b in used:
            continue
        used.update((a,b))
        passages.append((a,b))
    if len(passages)<2*count:
        raise ValueError("Insufficient eligible passages")
    chosen = rng.sample(passages,count*2)
    rows = []
    for (a,x),(b,y) in zip(chosen[::2],chosen[1::2],strict=True):
        rows.extend([a+x,a+y,b+x,b+y])
    raw = b"".join(rows)
    info = dict(pairs=count,eligible=len(passages),prefix=prefix,suffix=suffix,seed=seed,
                stream=sha256(stream).hexdigest(),sha256=sha256(raw).hexdigest())
    return torch.frombuffer(bytearray(raw),dtype=torch.uint8).view(-1,prefix+suffix),info


def margins(loss):
    """Bits saved by the original assignment. Both prefix costs cancel exactly."""
    if loss.ndim!=1 or not loss.numel() or loss.numel()%4 or not torch.isfinite(loss).all():
        raise ValueError("Expected four finite sequence losses per pair")
    ax,ay,bx,by = loss.double().reshape(-1,4).unbind(1)
    gap = (ay-ax)+(bx-by)
    return dict(correct=int((gap>0).sum()),ties=int((gap==0).sum()),count=len(gap),
                median_bits=float(gap.quantile(.5)),margins=gap.tolist())
