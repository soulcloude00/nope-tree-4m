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


def scan(decay, value, initial=None, *, gain=None, group=32):
    """Evaluate h[t] = decay[t]*h[t-1] + gain[t]*value[t], default gain 1-decay.

    In a 32-row group ordinary decays >= .5 give products >= 2^-32. Use
    16 rows for retuned decays > .17 to bound the reciprocal squared in FP32.
    Only group summaries enter the longer binary scan.
    """
    decay, value = decay.float(), value.float()
    drive = ((1-decay) if gain is None else gain.float()) * value
    n = decay.size(1)
    if n == 1:
        return drive if initial is None else drive+decay*initial[:, None]
    pad = (-n) % group
    if pad:
        decay = F.pad(decay, (0, 0, 0, pad), value=1.)
        drive = F.pad(drive, (0, 0, 0, pad))
    a = decay.unflatten(1, (-1, group))
    b = drive.unflatten(1, (-1, group))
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


READOUTS = ("silu", "signed", "boundary", "normalized", "lattice", "sensitivity", "retuned")


def lattice_gain(decay):
    """Orthogonal two-port update. Saturated retention uses an exact identity."""
    power = (1-decay)*(1+decay)
    return power.clamp_min(1.e-12).sqrt().masked_fill(power == 0, 0.)


def sensitivity_scan(decay, value, initial=None):
    """State and negative derivative under a shared shift in atanh(retention).

    The two states use the same prefix products. The second receives the
    orthogonal complement of the first, never its raw input alone.
    """
    first, second = (None,None) if initial is None else initial.chunk(2,dim=-1)
    gain = lattice_gain(decay)
    h = scan(decay,value,first,gain=gain)
    residual = (value.float()-gain*h)/decay
    sensitivity = scan(decay,residual,second,gain=gain)
    return h, sensitivity


# For queries |z| <= 1/2 these two anchors minimize the maximum two-factor
# residual. See retuning.md for the time-varying recurrence and proof.
RADIUS = .5
ANCHOR = RADIUS/math.sqrt(1+math.sqrt(1-RADIUS**4))


def anchor_states(decay, value, initial=None):
    """Two alternative histories with the same projected drive."""
    f, a = decay.float(), ANCHOR
    # Both independent recurrences share the value, its gain and one parallel scan.
    source = lattice_gain(f)*math.sqrt(1-a*a)*value.float()
    den = torch.cat((1+a*f, 1-a*f), dim=-1)
    poles = torch.cat((f+a, f-a), dim=-1)/den
    return scan(poles, torch.cat((source,source),dim=-1), initial, gain=den.reciprocal(), group=16)


def project_anchors(bank,query):
    """Project the two stored states onto the requested common shift."""
    z,a = query.float(),ANCHOR
    left,right = bank.chunk(2,dim=-1)
    scale = (1+a*a)*math.sqrt(1-a*a)*torch.sqrt(1-z.square())/(1-(a*z).square())
    return scale*(.5*(left+right) + (.5/a)*z*(right-left))


def retune_scan(decay, value, query, initial=None):
    """Read a counterfactual retention shift chosen *after* processing the history."""
    bank = anchor_states(decay,value,initial)
    return project_anchors(bank,query),bank[:, -1].clone()


def exact_last_scan(decay,value,query,initial=None):
    """Retune the preceding prefix and take the newest step exactly, using the same two states."""
    f,z = decay.float(),query.float()
    bank = anchor_states(f,value,initial)
    start = torch.zeros_like(bank[:,:1]) if initial is None else initial[:,None]
    previous = torch.cat((start,bank[:,:-1]),dim=1)
    # Form the gain before multiplying by the input. It is exactly one
    # at f = z = 1/2, and avoids subtracting an almost-unit pole from one.
    power = (1-f)*(1+f)*(1-z.square())
    den = 1-f*z
    gain = power.clamp_min(1.e-12).sqrt().masked_fill(power==0,0.)/den
    read = ((f-z)/den)*project_anchors(previous,z)+gain*value.float()
    return read,bank[:,-1].clone()


class Recurrent(nn.Module):
    """A diagonal recurrent state with a token-dependent decay and output gate."""

    def __init__(self, width):
        super().__init__()
        self.input = nn.Linear(width, 3*width, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        self.bias = nn.Parameter(torch.linspace(-3., 4., width))
        self.readout = "silu"

    def forward(self, x, initial, *, active=None):
        v, f, g = self.input(x).chunk(3, -1)
        decay = .5+.5*torch.sigmoid(f.float()+self.bias)
        if active is not None:
            # Identity transitions preserve state past the last complete group.
            decay = decay.masked_fill(~active[..., None], 1.)
        if self.readout == "retuned":
            read, state = retune_scan(decay, v, RADIUS*g.float().tanh(), initial)
            return self.output(F.silu(g)*read.to(g.dtype)), state
        if self.readout == "sensitivity":
            h, response = sensitivity_scan(decay, v, initial)
            use_state = F.silu(g)
            out = use_state*h.to(g.dtype) + (g-use_state)*response.to(g.dtype)
            return self.output(out), torch.cat((h[:, -1],response[:, -1]),dim=-1)
        if self.readout == "boundary":
            if active is not None:
                raise ValueError("The boundary readout requires unpadded transitions")
            if initial is None:
                past = torch.zeros_like(v[:, :1])
            else:
                initial, last = initial.chunk(2, dim=-1)
                past = last[:, None]
        gain = lattice_gain(decay) if self.readout in ("normalized","lattice") else None
        y = scan(decay, v, initial, gain=gain)
        state = y[:, -1].clone()
        if self.readout == "lattice":
            # [y, innovation] = [[f,s],[-s,f]] [past, value].
            # Recover the second output without shifting or retaining past.
            innovation = ((v.float()-gain*y)/decay).to(g.dtype)
            use_state = F.silu(g)
            out = use_state*y.to(g.dtype) + (g-use_state)*innovation
        elif self.readout == "boundary":
            # Restart only the output at the preceding value. The next step
            # still inherits the full memory. g - SiLU(g) = g*sigmoid(-g).
            previous = torch.cat((past, v[:, :-1]), dim=1)
            short = torch.lerp(v.float(), previous.float(), decay).to(g.dtype)
            use_long = F.silu(g)
            out = use_long*y.to(g.dtype) + (g-use_long)*short
            state = torch.cat((state, v[:, -1].float()), dim=-1)
        else:
            out = y.to(g.dtype) * (g if self.readout == "signed" else F.silu(g))
        return self.output(out), state


class Attention(nn.Module):
    """Causal RoPE control."""

    def __init__(self, width):
        super().__init__()
        self.input = nn.Linear(width, 3*width, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        self.register_buffer("freq", torch.exp(-math.log(10000.)*torch.arange(16)/16))
        self.window = None
        self.cached = False

    def forward(self, x, initial):
        if initial is not None and not self.cached:
            raise ValueError("The attention control needs the whole sequence")
        q, k, v = (part.unflatten(-1, (-1, 32)).transpose(1, 2) for part in self.input(x).chunk(3, -1))
        new = None
        if self.cached:
            if self.window is None or self.window < 1:
                raise ValueError("Cached attention requires a positive causal window")
            if initial is not None:
                k = torch.cat((initial[0], k), dim=2)
                v = torch.cat((initial[1], v), dim=2)
            start = max(0, k.size(2)-self.window+1)
            new = k[:, :, start:].clone(), v[:, :, start:].clone()
        # Rebase both rotations to the oldest retained unrotated key.
        angle = torch.arange(k.size(2), device=x.device)[:, None]*self.freq
        c, s = angle.cos().to(q.dtype), angle.sin().to(q.dtype)

        def rotate(t):
            l, r = t.chunk(2, -1)
            cos, sin = c[-t.size(2):], s[-t.size(2):]
            return torch.cat((l*cos-r*sin, r*cos+l*sin), -1)

        visible = None
        if self.window is not None:
            if self.window < 1:
                raise ValueError("The causal window must include the current byte")
            t = torch.arange(k.size(2), device=x.device)
            age = t[-q.size(2):, None]-t[None, :]
            visible = (age >= 0) & (age < self.window)
        out = F.scaled_dot_product_attention(rotate(q), rotate(k), v,
                                             attn_mask=visible, is_causal=visible is None)
        return self.output(out.transpose(1, 2).flatten(2)), new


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

    def forward(self, x, state, *, active=None):
        kwargs = {} if active is None else {"active": active}
        y, state = self.mix(self.pre(x), state, **kwargs)
        x = x+y
        a, b = self.up(self.post(x)).chunk(2, -1)
        return x+self.down(F.silu(a)*b), state


MODELS = ("recurrent", "recurrent_tree", "transformer", "transformer_tree")


class ByteLM(nn.Module):
    """Shared embeddings and output design. Models train independently from scratch."""

    def __init__(self, kind, width=96, layers=3, *, readout="silu"):
        super().__init__()
        if kind not in MODELS or width < 32 or width % 32 or layers < 1:
            raise ValueError("Unknown variant or invalid model dimensions")
        self.recurrent = kind.startswith("recurrent")
        if readout not in READOUTS or (not self.recurrent and readout != "silu"):
            raise ValueError("Unknown or incompatible recurrent readout")
        self.token = nn.Embedding(256, width)
        self.read = Read(width) if kind.endswith("_tree") else None
        # Allocate the tree reader's parameter budget to the control MLPs.
        hidden = 2*width + (0 if self.read else 4*round((width+262)/(12*layers)))
        mixer = Recurrent if self.recurrent else Attention
        self.blocks = nn.ModuleList(Block(width, hidden, mixer) for _ in range(layers))
        if self.recurrent:
            for block in self.blocks:
                block.mix.readout = readout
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
