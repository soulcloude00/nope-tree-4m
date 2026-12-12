"""Small language models with matched recurrent and Transformer controls."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .memory import lookup


def _carry(a, b):
    """Prefix composition of x -> a*x+b using a binary reduction and expansion."""
    n = a.size(1)
    if n == 1:
        return b
    if n % 2:
        a, b = F.pad(a, (0, 0, 0, 1), value=1.), F.pad(b, (0, 0, 0, 1))
    left, right = a[:, ::2], a[:, 1::2]
    after = _carry(right*left, right*b[:, ::2]+b[:, 1::2])
    before = left*F.pad(after[:, :-1], (0, 0, 1, 0))+b[:, ::2]
    return torch.stack((before, after), 2).flatten(1, 2)[:, :n]


def scan(decay, value, initial=None):
    """Evaluate h[t] = decay[t]*h[t-1] + (1-decay[t])*value[t].

    Within each 32-row group a prefix product is at least 2^-32 because
    decay >= 0.5. Only the group summaries enter the longer binary scan.
    """
    decay, value = decay.float(), value.float()
    n = decay.size(1)
    if n == 1:
        out = (1-decay)*value
        return out if initial is None else out+decay*initial[:, None]
    pad = (-n) % 32
    if pad:
        decay = F.pad(decay, (0, 0, 0, pad), value=1.)
        value = F.pad(value, (0, 0, 0, pad))
    a = decay.unflatten(1, (-1, 32))
    b = (1-a) * value.unflatten(1, (-1, 32))
    p = a.cumprod(2)
    within = p * (b/p).cumsum(2)
    if p.size(1) == 1 and initial is None:
        return within[:, 0, :n]
    tails = within[:, :, -1]
    if initial is not None:
        tails = torch.cat((tails[:, :1]+p[:, :1, -1]*initial[:, None], tails[:, 1:]), 1)
    end = _carry(p[:, :, -1], tails)
    start = torch.zeros_like(end[:, :1]) if initial is None else initial[:, None]
    offset = torch.cat((start, end[:, :-1]), 1)
    return (within + p * offset[:, :, None]).flatten(1, 2)[:, :n]


class Recurrent(nn.Module):
    """A diagonal recurrent state with a token-dependent decay and output gate."""

    def __init__(self, width):
        super().__init__()
        self.input = nn.Linear(width, 3*width, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        self.bias = nn.Parameter(torch.linspace(-3., 4., width))

    def forward(self, x, initial):
        v, f, g = self.input(x).chunk(3, -1)
        y = scan(.5+.5*torch.sigmoid(f.float()+self.bias), v, initial)
        return self.output(y.to(g.dtype) * F.silu(g)), y[:, -1].clone()


class Attention(nn.Module):
    """Causal RoPE control."""

    def __init__(self, width):
        super().__init__()
        self.input = nn.Linear(width, 3*width, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        self.register_buffer("freq", torch.exp(-math.log(10000.)*torch.arange(16)/16))
        self.window = None

    def forward(self, x, initial):
        if initial is not None:
            raise ValueError("The attention control needs the whole sequence")
        angle = torch.arange(x.size(1), device=x.device)[:, None]*self.freq
        q, k, v = (part.unflatten(-1, (-1, 32)).transpose(1, 2) for part in self.input(x).chunk(3, -1))
        c, s = angle.cos().to(q.dtype), angle.sin().to(q.dtype)

        def rotate(t):
            l, r = t.chunk(2, -1)
            return torch.cat((l*c-r*s, r*c+l*s), -1)

        visible = None
        if self.window is not None:
            if self.window < 1:
                raise ValueError("The causal window must include the current byte")
            t = torch.arange(x.size(1), device=x.device)
            age = t[:, None]-t[None, :]
            visible = (age >= 0) & (age < self.window)
        out = F.scaled_dot_product_attention(rotate(q), rotate(k), v,
                                             attn_mask=visible, is_causal=visible is None)
        return self.output(out.transpose(1, 2).flatten(2)), None


class Read(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.gate = nn.Linear(width, width)
        self.bias = nn.Embedding(4, width)
        self.value = nn.Embedding(256, width)

    def forward(self, x, value, depth, remote=None, weight=None):
        gate = self.gate(self.norm(x))
        g = torch.sigmoid(gate+self.bias(depth))
        update = (depth != 0).unsqueeze(-1)*g*self.value(value)
        if remote is not None:
            distant = torch.sigmoid(gate+self.bias.weight[3])*self.value(remote)
            update = torch.lerp(update, distant, weight.unsqueeze(-1))
        return x + update


class Block(nn.Module):
    def __init__(self, width, hidden, mixer):
        super().__init__()
        self.mix = mixer(width)
        self.pre = nn.RMSNorm(width, eps=1e-5)
        self.post = nn.RMSNorm(width, eps=1e-5)
        self.up = nn.Linear(width, 2*hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x, state):
        y, state = self.mix(self.pre(x), state)
        x = x+y
        a, b = self.up(self.post(x)).chunk(2, -1)
        return x+self.down(F.silu(a)*b), state


MODELS = ("recurrent", "recurrent_tree", "transformer", "transformer_tree")


class ByteLM(nn.Module):
    """Shared embeddings and output design. Models train independently from scratch."""

    def __init__(self, kind, width=96, layers=3):
        super().__init__()
        if kind not in MODELS or width < 32 or width % 32 or layers < 1:
            raise ValueError("Unknown variant or invalid model dimensions")
        self.recurrent = kind.startswith("recurrent")
        self.token = nn.Embedding(256, width)
        self.read = Read(width) if kind.endswith("_tree") else None
        # Allocate the tree reader's parameter budget to the control MLPs.
        hidden = 2*width + (0 if self.read else 4*round((width+262)/(12*layers)))
        mixer = Recurrent if self.recurrent else Attention
        self.blocks = nn.ModuleList(Block(width, hidden, mixer) for _ in range(layers))
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.head = nn.Linear(width, 256, bias=False)

    def segment(self, ids, memory, states=None, positions=None):
        """Process one segment with precomputed causal reads and return the new states."""
        if states is None:
            states = [None]*len(self.blocks)
        if len(states) != len(self.blocks):
            raise ValueError("Expected one state per layer")
        x = self.token(ids)
        new = []
        for i, (block, state) in enumerate(zip(self.blocks, states)):
            if i == len(self.blocks)//2 and memory is not None:
                x = self.read(x, *memory)
            x, state = block(x, state)
            new.append(state)
        if positions is not None:
            x = x.index_select(1, positions)
        return self.head(self.norm(x)), new

    def forward(self, ids, positions=None, *, use_memory=True, chunk=None):
        """Score every row or selected positions. Limit working state for long recurrent scans."""
        memory = lookup(ids) if self.read and use_memory else None
        if chunk is None or chunk >= ids.size(1):
            return self.segment(ids, memory, positions=positions)[0]
        if not self.recurrent or chunk < 1:
            raise ValueError("Chunked prefill requires a recurrent model and positive chunk size")
        if positions is None:
            positions = torch.arange(ids.size(1), device=ids.device)
        positions, order = positions.sort()
        edges = torch.arange(0, ids.size(1)+chunk, chunk, device=ids.device).clamp_max(ids.size(1))
        cuts = torch.searchsorted(positions, edges).tolist()
        if cuts[0] or cuts[-1] != len(positions):
            raise ValueError("Readout outside the supplied segment")
        states, pieces = None, []
        for i, start in enumerate(range(0, ids.size(1), chunk)):
            stop = start+chunk
            reads = None if memory is None else tuple(z[:, start:stop] for z in memory)
            active = positions[cuts[i]:cuts[i+1]]
            scores, states = self.segment(ids[:, start:stop], reads, states, active-start)
            pieces.append(scores)
        return torch.cat(pieces, dim=1).index_select(1, order.argsort())
