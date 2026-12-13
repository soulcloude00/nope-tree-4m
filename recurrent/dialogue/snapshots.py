"""Portable continuation at an ordinary user frame with no answer in progress."""
from hashlib import sha256
import json

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .chat import BinaryConversation


def dump_states(path,chats,*,digest):
    """Export only slow states and bounded slot data for replaying the next frame."""
    tensors,slots = {},[]
    for j,c in enumerate(chats):
        d = c.span
        if c.state[0] or (d and (not d.user or d.offset is not None)):
            raise ValueError("Expected a user-side frame boundary")
        slots.append(dict(saved=[r.hex() for r in d.saved],
                          pending=d.pending.hex() if d.pending is not None else None,
                          dest=getattr(d,"dest",0),writes=d.writes) if d else None)
        for k,s in enumerate(c.state[3]):
            tensors[f"{j}.{k}"] = s.detach().cpu().clone().contiguous()
    save_file(tensors,str(path),metadata={"slots":json.dumps(slots),"checkpoint":digest})
    return sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def resume(model,path,*,digest,index=0):
    """Continue by observing one or more entire frames before answering."""
    with safe_open(str(path),framework="pt",device="cpu") as source:
        meta = source.metadata()
        if meta.get("checkpoint")!=digest:
            raise ValueError("Snapshot belongs to another checkpoint")
        slot = json.loads(meta["slots"])[index]
        c = BinaryConversation(model,memory=slot is not None)
        c.feed(b"\1\2")
        c.fresh = False
        if slot is not None:
            if not c.span:
                raise ValueError("Slots need the span model")
            c.span.saved = [bytes.fromhex(s) for s in slot["saved"]]
            pending = slot["pending"]
            c.span.pending = None if pending is None else bytearray.fromhex(pending)
            c.span.dest = slot["dest"]
            c.span.writes = slot["writes"]
            values = c.span.saved+[c.span.pending or b""]
            if (len(values)!=4 or c.span.dest not in range(3) or
                    any(len(v)>c.span.LIMIT or (v and min(v)<5) for v in values)):
                raise ValueError("Malformed slot state")
        states = [source.get_tensor(f"{index}.{k}") for k in range(len(c.state[3]))]
        for s,t in zip(states,c.state[3],strict=True):
            if s.shape!=t.shape or s.dtype!=t.dtype or not torch.isfinite(s).all():
                raise ValueError("Unexpected slow state")
        # The next frame will replace the fast readout. No predictions are
        # valid at this boundary until the caller has consumed that frame.
        c.state = (*c.state[:3],states,*c.state[4:])
        c.needs_frame = True
        return c
