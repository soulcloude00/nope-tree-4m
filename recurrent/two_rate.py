"""Causal recurrent byte model with a slower stack driven by forecast errors."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .memory import lookup
from .model import Block, Read, Recurrent


def clock(prob, ids, phase, *, adaptive):
    """The latest observation is ids[t]. prob[t] was predicted at t-1."""
    if adaptive:
        energy = 1 + prob.square().sum(-1) - 2*prob.gather(2, ids[..., None]).squeeze(-1)
        ticks = 64 + (384*energy.clamp(0, 2)).round().long()
    else:
        ticks = torch.full_like(ids, 256)
    total = phase + ticks.cumsum(1)
    after = total // 1024
    before = (total-ticks) // 1024
    return before, after, total[:, -1:] % 1024


class TwoRateLM(nn.Module):
    """The large stack sees only completed groups. There is no attention or KV cache."""

    recurrent = True

    def __init__(self, width=512, layers=4, fast=128, *, adaptive=True, innovation=True):
        super().__init__()
        if min(width, fast) < 32 or width % 32 or fast % 32 or layers < 1:
            raise ValueError("Expected positive layers and widths divisible by 32")
        self.adaptive, self.innovation = adaptive, innovation
        self.token = nn.Embedding(256, fast)
        self.encode = Block(fast, 2*fast, Recurrent)
        self.local_norm = nn.RMSNorm(fast, eps=1e-5)
        self.local = nn.Linear(fast, 256, bias=False)
        self.pack = nn.Linear(2*fast, width, bias=False)
        self.blocks = nn.ModuleList(Block(width, 2*width, Recurrent) for _ in range(layers))
        self.slow_norm = nn.RMSNorm(width, eps=1e-5)
        self.unpack = nn.Linear(width, fast, bias=False)
        self.read = Read(fast)
        self.decode = Block(fast, 2*fast, Recurrent)
        self.norm = nn.RMSNorm(fast, eps=1e-5)
        self.head = nn.Linear(fast, 256, bias=False)

    def initial(self, ids):
        b = len(ids)
        first = self.token.weight.new_zeros(b, self.token.embedding_dim)
        slow = self.token.weight.new_zeros(b, self.pack.out_features)
        zero = ids.new_zeros(b, 1)
        return [first, first, first.new_full((b, 1, 256), 1/256), zero, first, zero, first,
                *[slow for _ in self.blocks]]

    def _segment(self, ids, memory, states=None, positions=None):
        if ids.ndim != 2 or not ids.size(0) or not ids.size(1):
            raise ValueError("Expected a nonempty batch of byte sequences")
        if states is None:
            states = self.initial(ids)
        if len(states) != 7+len(self.blocks):
            raise ValueError("Invalid two-rate state")
        enc, dec, prior, phase, partial, size, held, *slow = states
        x, enc = self.encode(self.token(ids), enc)
        h = self.local_norm(x)
        local = self.local(h)
        # Offset by exactly one observation. The routing probabilities have
        # their own CE objective and do not receive gradients via the clock.
        probs = local.detach().float().softmax(-1)
        previous = torch.cat((prior, probs[:, :-1]), dim=1)
        before, after, phase = clock(previous, ids, phase, adaptive=self.adaptive)
        count = after[:, -1]
        n = int(count.max())
        b, t, d = h.shape
        rows = torch.arange(b, device=ids.device)
        # With innovation enabled this is proportional to the negative
        # derivative of the previous local loss w.r.t. the normalized feature.
        delta = F.embedding(ids, self.local.weight)
        if self.innovation:
            delta = delta - previous @ self.local.weight
        delta = delta * math.sqrt(3*d)

        # The tail at index count is still open. It is never passed through
        # the slow stack until its last byte has actually been observed.
        groups = delta.new_zeros(b, n+1, d)
        groups[:, 0] = partial
        groups.scatter_add_(1, before[..., None].expand(-1, -1, d), delta)
        lengths = ids.new_zeros(b, n+1)
        lengths[:, :1] = size
        lengths.scatter_add_(1, before, torch.ones_like(ids))
        partial = groups[rows, count]
        size = lengths[rows, count, None]
        new_slow = []
        if n:
            endpoints = h.new_zeros(b, n+1, d)
            closed = (after != before)[..., None]
            endpoints.scatter_add_(1, before[..., None].expand(-1, -1, d), h*closed)
            scaled = groups[:, :n] / lengths[:, :n, None].clamp_min(1).sqrt()
            z = self.pack(torch.cat((endpoints[:, :n], scaled), -1))
            active = torch.arange(n, device=ids.device)[None, :] < count[:, None]
            for layer, state in zip(self.blocks, slow, strict=True):
                z, end = layer(z, state, active=active)
                new_slow.append(end)
            decoded = self.unpack(self.slow_norm(z))
            available = torch.cat((held[:, None], decoded), dim=1)
            held = available[rows, count]
            context = available.gather(1, after[..., None].expand(-1, -1, d))
        else:
            new_slow = slow
            context = held[:, None]
        x = x + context
        if memory is not None:
            x = self.read(x, *memory)
        x, dec = self.decode(x, dec)
        if positions is not None:
            x = x.index_select(1, positions)
        scores = self.head(self.norm(x))
        new = [enc, dec, probs[:, -1:].clone(), phase, partial, size, held, *new_slow]
        return scores, new, local, count

    def segment(self, ids, memory, states=None, positions=None):
        scores, new, _, _ = self._segment(ids, memory, states, positions)
        return scores, new

    def forward(self, ids, positions=None, *, use_memory=True):
        return self.segment(ids, lookup(ids) if use_memory else None, positions=positions)[0]

    def objective(self, ids, labels):
        scores, _, local, _ = self._segment(ids, lookup(ids))
        target = labels.flatten()
        return (F.cross_entropy(scores.flatten(0, 1), target)
                + .15*F.cross_entropy(local.flatten(0, 1), target))
