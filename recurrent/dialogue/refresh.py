"""Calibrate a bounded prior on slow states at conversational boundaries."""
from collections import defaultdict
import copy
import torch

from .lessons import lessons
from .model import SpanBinaryLM


def examples(count=64):
    """First training prefixes at end-of-answer, bucketed by two persistent slots."""
    if type(count)!=int or not 1<=count<=512:
        raise ValueError("Use 1 to 512 prefixes per bucket")
    buckets = [[(b"\1",b"\0")],[],[],[]]
    for raw,_,labels in lessons(10000,seed=550):
        # The third register serves immediate echo exercises only.
        if 3 in labels:
            continue
        active = 0
        for i,(byte,event) in enumerate(zip(raw,labels,strict=True)):
            if event in (1,2):
                active |= 1<<(event-1)
            if byte==4 and active and len(buckets[active])<count:
                buckets[active].append((raw[:i+1],labels[:i+1]))
                if active==3:
                    break
        if all(len(group)>=count for group in buckets[1:]):
            return buckets
    raise ValueError("Insufficient calibration examples")


@torch.inference_mode()
def calibrate(net,count=64):
    """Conditional sample means. No optimizer, gradients or evaluation questions."""
    if not isinstance(net,SpanBinaryLM) or net.training:
        raise ValueError("Expected a frozen span model")
    frames = net.encode(net.charts()[0])
    bank = []
    for rows in examples(count):
        groups = defaultdict(list)
        for row,labels in rows:
            groups[len(row)].append((row,labels))
        states = []
        for group in groups.values():
            x,a = [torch.tensor([list(r) for r in part],device=frames.device)
                   for part in zip(*group,strict=True)]
            _,end = net.through(frames[x],x,available=net.availability(x,a))
            states.append(torch.cat([s.flatten(1) for s in end],1))
        bank.append(torch.cat(states).mean(0))
    return torch.stack(bank)


def fork(chat):
    """Copy only mutable dialogue state. Slow tensors are replaced on update."""
    other = copy.copy(chat)
    other.span = copy.deepcopy(chat.span)
    other.rng = torch.Generator().set_state(chat.rng.get_state())
    return other


@torch.inference_mode()
def refresh(chat,bank,retain=.5):
    """Blend at an explicit new user turn. Preserve register values verbatim.

    No information about the new question or desired response enters this step.
    This is an intervention for long histories, not part of base likelihood.
    """
    if not 0<=retain<=1 or chat.state[0] or chat.state[3] is None:
        raise ValueError("Expected an initialized whole-frame state and valid blend")
    slots = chat.span.saved if chat.span is not None else ()
    key = sum(1<<i for i,raw in enumerate(slots[:2]) if raw)
    if not key:
        return 0
    slow = chat.state[3]
    widths = [s.numel() for s in slow]
    if bank.shape!=(4,sum(widths)) or not torch.isfinite(bank).all():
        raise ValueError("Malformed prior")
    states = [s*retain+mu.reshape_as(s)*(1-retain)
              for s,mu in zip(slow,bank[key].split(widths),strict=True)]
    chat.state = (*chat.state[:3],states,*chat.state[4:])
    chat.needs_frame = True
    return key
