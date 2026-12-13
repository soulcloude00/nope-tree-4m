"""Teacher-forced measurement with learned memory decisions and no label hints."""
import torch
from torch.nn import functional as F

from .memory import Span
from .model import bits


def replay(row,events,logits):
    """Replay one predicted control trace, conditioning on the observed next bits."""
    memory = Span()
    visible = []
    closed = []
    corrected = []
    for i,(byte,action,pred) in enumerate(zip(row[:-1],events,logits,strict=True)):
        # Only a boundary reads the register presence, before processing its event.
        visible.append(memory.availability() if byte==3 else [0,0,0])
        closed.append(float(memory.completed))
        memory.observe(byte,action)
        if memory.offset is None:
            corrected.append(pred)
        else:
            new = []
            for j,z in enumerate(pred):
                new.append(memory.predict(z))
                memory.accept((row[i+1]>>(7-j))&1)
            corrected.append(new)
    return visible,closed,corrected


def event_loss(model,rows):
    """Batched fixed point of *causal* feedback within independent windows.

    Each sweep fixes at least one additional position since flags only depend
    on earlier events. Rows with no predicted write cannot change.
    """
    x,y = rows[:,:-1],rows[:,1:]
    h,z = model.features(x,y)
    proba = model.events(h).float().softmax(-1)
    which = torch.where((proba[:,:,1:4]>.5).any(dim=(1,2)))[0]
    if which.numel():
        seq = rows[which].tolist()
        flags = h.new_zeros((len(seq),x.shape[1],3),dtype=torch.float32)
        closed = torch.zeros_like(flags[:,:,0])
        events,out = proba[which],z[which]
        for _ in range(1+x.shape[1]):
            sims = [replay(*args) for args in zip(seq,events.tolist(),out.tolist(),strict=True)]
            v,c,corrected = zip(*sims)
            actual,ends = flags.new_tensor(v),closed.new_tensor(c)
            if torch.equal(flags,actual) and torch.equal(closed,ends):
                z = z.clone()
                z[which] = z.new_tensor(corrected)
                break
            flags,closed = actual,ends
            states,out = model.features(x[which],y[which],flags,closed)
            events = model.events(states).float().softmax(-1)
        else:
            raise ArithmeticError("Causal memory replay did not settle")
    return F.binary_cross_entropy_with_logits(z,bits(y).float(),reduction="none").sum(-1)
