"""Inspect plain continuations or probe the original dialogue interface."""
import argparse
import json
import math
from pathlib import Path

import torch

from ..dialogue.model import load_binary
from .continue_raw import reload_delta


def leaf_logprob(odds):
    """Combine eight conditional decisions without assuming independent bits."""
    if odds.shape[-1]!=255:
        raise ValueError("Need a complete eight-level binary tree")
    z = odds.float()
    a,b = torch.nn.functional.logsigmoid(-z),torch.nn.functional.logsigmoid(z)
    scores = torch.zeros_like(a[...,:1])
    for level in range(8):
        nodes = slice(2**level-1,2**(level+1)-1)
        scores = torch.stack((scores+a[...,nodes],scores+b[...,nodes]),-1).flatten(-2)
    return scores


def choose(features,net,probes,generators,temperature,joint):
    if joint:
        odds = torch.nn.functional.linear(features,probes)
        scores = leaf_logprob(odds)
        if not temperature:
            return scores.argmax(-1)
        # One independent stream per example on any backend.
        p = (scores/temperature).softmax(-1).cpu()
        return torch.stack([torch.multinomial(row,1,generator=g)[0]
                            for row,g in zip(p,generators,strict=True)]).to(features.device)
    fast = features
    byte = torch.zeros(len(fast),dtype=torch.long,device=fast.device)
    for i in range(8):
        z = (fast*net.probe[i]).sum(-1)
        if temperature:
            u = torch.stack([torch.rand((),generator=g) for g in generators]).to(fast.device)
            bit = (u<torch.sigmoid(z/temperature)).long()
        else:
            bit = (z>0).long()
        byte = 2*byte+bit
        fast = fast*net.multiplier[i].index_select(0,bit)
    return byte


@torch.inference_mode()
def complete(net,prompts,*,limit=192,temperature=0.,seed=37,joint=False):
    """Batched independent streams. Sample each bit from its own conditional."""
    if not prompts or limit<1 or not math.isfinite(temperature) or temperature<0:
        raise ValueError("Invalid generation parameters")
    device = net.probe.device
    frames,probes = net.charts()
    table = net.encode(frames)
    states,features = [],[]
    generators = [torch.Generator().manual_seed(seed+i) for i in range(len(prompts))]
    for prompt in prompts:
        if not isinstance(prompt,bytes) or not prompt or min(prompt)<5:
            raise ValueError("Expected plain nonempty text")
        state = None
        for off in range(0,len(prompt),512):
            x = torch.tensor(list(prompt[off:off+512]),device=device)[None]
            h,state = net.through(table[x],x,state)
        states.append(state)
        features.append(h[:,-1])
    stack = [torch.cat(items,0) for items in zip(*states,strict=True)]
    fast = net.predict(torch.cat(features,0))
    out = [bytearray() for _ in prompts]
    ended = set()
    for _ in range(limit):
        byte = choose(fast,net,probes,generators,temperature,joint)
        for j,value in enumerate(byte.tolist()):
            if value<=4:
                ended.add(j)
            if j not in ended:
                out[j].append(value)
        if len(ended)==len(out):
            break
        h,stack = net.through(table[byte,None],byte[:,None],stack)
        fast = net.predict(h[:,0])
    return [bytes(o) for o in out]


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoint",type=Path)
    cli.add_argument("--delta",type=Path)
    cli.add_argument("--prompt",action="append",required=True)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--joint",action="store_true",help="Select by probability of the entire eight-bit path")
    mode.add_argument("--chat",action="store_true",help="Treat prompts as successive turns in one dialogue")
    cli.add_argument("--seed",type=int,default=37)
    cli.add_argument("--temperature",type=float,default=0.)
    cli.add_argument("--limit",type=int,default=192)
    cli.add_argument("--threads",type=int,default=3)
    args = cli.parse_args()
    torch.set_num_threads(args.threads)
    net = load_binary(args.checkpoint)
    if args.delta:
        parent = json.loads(args.checkpoint.with_suffix(".json").read_text())["sha256"]
        reload_delta(net,parent,args.delta)
    if args.chat:
        from ..dialogue.chat import BinaryConversation
        chat = BinaryConversation(net,args.seed)
        replies = (chat.reply(q,args.limit,args.temperature) for q in args.prompt)
    else:
        replies = complete(net,[s.encode() for s in args.prompt],temperature=args.temperature,
                           seed=args.seed,limit=args.limit,joint=args.joint)
    for prompt,reply in zip(args.prompt,replies,strict=True):
        print(json.dumps(dict(prompt=prompt,completion=reply.decode(errors="replace")),ensure_ascii=True),flush=True)
