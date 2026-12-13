"""A two-rate binary transducer. The fast state consumes one bit per update."""
import torch
from torch import nn
from torch.nn import functional as F

from ..model import Block, Recurrent


def bits(x):
    shift = torch.arange(7,-1,-1,device=x.device)
    return (x[...,None].long()>>shift)&1


class BinaryLM(nn.Module):
    """Multiplicative fast state, one Bernoulli read and a slower recurrent stack.

    Frames are eight raw bits, most significant first. The same bit-dependent
    factors update both the input statistics and the fast predictive state.
    """
    def __init__(self,width=512,layers=4):
        super().__init__()
        if width%32 or width<32 or layers<1:
            raise ValueError("Invalid recurrent dimensions")
        self.recurrent = True
        self.width = width
        self.blocks = nn.ModuleList(Block(width,2*width,Recurrent) for _ in range(layers))
        for b in self.blocks:
            b.mix.readout = "retuned"
        self.norm = nn.RMSNorm(width,eps=1e-5)
        # Initialize the factors to signed Walsh characters. At phase j,
        # multiplying by one new sign distinguishes every j-bit prefix.
        signs = 1.-2*bits(torch.arange(256)).float().T
        self.multiplier = nn.Parameter(torch.stack((torch.ones_like(signs),signs),1))
        self.probe = nn.Parameter(signs.clone())
        self.encode = nn.Linear(256,width,bias=False)
        self.predict = nn.Linear(width,256,bias=True)

    def charts(self):
        """Expand all prefixes once for parallel training, in breadth-first order."""
        rows = []
        s = self.multiplier.new_ones((1,256))
        for m,p in zip(self.multiplier.unbind(),self.probe.unbind()):
            rows.append(s*p)
            s = (s[:,None,:]*m[None,:,:]).flatten(0,1)
        return s,torch.cat(rows)

    def through(self,x,control,state=None,available=None):
        if state is None:
            state = [None]*len(self.blocks)
        new = []
        for block,s in zip(self.blocks,state,strict=True):
            x,h = block(x,s)
            new.append(h)
        return self.norm(x),new

    def features(self,x,y,available=None,closed=None):
        """Eight causal logits for the observed high-to-low bits of y.

        The prefix indices cannot depend on the bit being predicted. The
        compiled matrices are derived tensors, never trainable lookup tables.
        """
        frames,probes = self.charts()
        vectors = self.encode(frames)
        h,_ = self.through(vectors[x.long()].float(),x,available=available)
        if closed is not None:
            h = h+closed[...,None]*self.finished
        scores = F.linear(self.predict(h),probes).float()
        # A node at depth i has a leading 1, then the i observed bits.
        where = ((256+y[...,None].long())>>torch.arange(8,0,-1,device=y.device))-1
        return h,scores.gather(-1,where)

    def logits(self,x,y):
        return self.features(x,y)[1]

    def loss(self,x,y):
        logits = self.logits(x,y)
        return F.binary_cross_entropy_with_logits(logits,bits(y).float(),reduction="none").sum(-1)

    def start(self,batch=1):
        zero = self.probe.new_zeros(batch,256)
        return 0,zero+1,zero,None,torch.zeros(batch,device=zero.device,dtype=torch.long),None

    def log_odds(self,state):
        i,_,fast = state[:3]
        return (fast*self.probe[i]).sum(-1)

    def tick(self,bit,state,available=None,*,closed=False):
        """Advance by exactly one observed bit, without a frame lookup or softmax."""
        i,feature,fast,slow,control,_ = state
        factor = self.multiplier[i].index_select(0,bit.long())
        feature = feature*factor
        control = 2*control+bit
        if i<7:
            return i+1,feature,fast*factor,slow,control,None
        h,slow = self.through(self.encode(feature)[:,None],control[:,None],slow,available)
        if closed:
            h = h+self.finished
        actions = self.events(h[:,0]) if hasattr(self,'events') else None
        return 0,torch.ones_like(feature),self.predict(h[:,0]),slow,control*0,actions


class TurnBinaryLM(BinaryLM):
    """Project the last question once, then retain it until the next boundary."""

    def __init__(self,width=512,layers=4):
        if layers<2:
            raise ValueError('The register needs at least two layers')
        super().__init__(width,layers)
        self.turn_norm = nn.RMSNorm(width,eps=1e-5)
        self.turn_value = nn.Linear(width,width,bias=False)
        nn.init.zeros_(self.turn_value.weight)

    def through(self,x,control,state=None,available=None):
        """Freeze one projection when entering the answer and hold it until exit."""
        if state is None:
            state = [None]*(len(self.blocks)+1)
        reg = state[-1]
        new = []
        for i,(block,s) in enumerate(zip(self.blocks,state[:-1],strict=True)):
            x,h = block(x,s)
            new.append(h)
            if i+1==len(self.blocks)//2:
                projected = self.turn_value(self.turn_norm(x)).float()
                if available is not None:
                    projected = projected + (available@self.present).float()
                write = control==3
                change = (control<=4)&(control>0)
                entries = projected*write[...,None]
                if reg is None:
                    reg = torch.zeros_like(entries[:,:1])
                pos = torch.arange(1,1+x.shape[1],device=x.device)
                index = (change*pos).cummax(1).values
                held = torch.cat((reg,entries),1).gather(1,index[...,None].expand_as(x))
                reg = held[:,-1:].clone()
                x = x+held
        return self.norm(x),new+[reg]


class SpanBinaryLM(TurnBinaryLM):
    """Predict whether to open, close or reuse a run of raw bits."""

    def __init__(self,width=512,layers=4):
        super().__init__(width,layers)
        self.events = nn.Linear(width,8)
        self.present = nn.Parameter(torch.zeros(3,width))
        self.finished = nn.Parameter(torch.zeros(width))

    @staticmethod
    def availability(x,events):
        """Teacher availability for auxiliary examples. A new dialogue clears all slots."""
        t = torch.arange(1,1+x.shape[1],device=x.device)
        reset = torch.cummax(t*(x==1),dim=1).values
        opened = events[...,None]==torch.arange(1,4,device=x.device)
        saved = torch.cummax(t[None,:,None]*opened,dim=1).values
        return (saved>reset[...,None]).float()


BINARY_MODELS = {"binary":BinaryLM,"turn":TurnBinaryLM,"span":SpanBinaryLM}


def tree_odds(logits):
    """Conditional log odds at each binary prefix from a teacher distribution."""
    if logits.shape[-1]!=256:
        raise ValueError("Expected one complete frame")
    parts = []
    x = logits.float()
    for _ in range(8):
        l,r = x[...,::2],x[...,1::2]
        parts.append(r-l)
        x = torch.logaddexp(l,r)
    return torch.cat(parts[::-1],-1)


@torch.no_grad()
def convert(base,calibration,ridge=.001):
    """Warm start from a byte LM using only hidden states on the training split."""
    if (not base.recurrent or base.read is None or any(b.mix.readout!="retuned" for b in base.blocks)
            or ridge<=0):
        raise ValueError("Expected the two-anchor recurrent training model")
    model = BinaryLM(base.token.embedding_dim,len(base.blocks)).to(base.token.weight.device)
    model.blocks.load_state_dict(base.blocks.state_dict())
    model.norm.load_state_dict(base.norm.state_dict())
    frames,probes = model.charts()
    model.encode.weight.copy_(base.token.weight.T@frames/256)
    d = model.width+1
    gram = frames.new_zeros(d,d,dtype=torch.float64)
    cross = frames.new_zeros(d,255,dtype=torch.float64)
    n = 0
    for x in calibration:
        h,_ = model.through(base.token(x),x)
        h = h.flatten(0,1)
        z = tree_odds(base.head(h))
        features = F.pad(h,(0,1),value=1.)
        gram += features.T@features
        cross += features.T@z
        n += len(h)
    if not n:
        raise ValueError("Empty calibration set")
    gram.diagonal()[:-1].add_(ridge*n)
    weights = torch.linalg.solve(gram,cross).float()@probes/256
    model.predict.weight.copy_(weights[:-1].T)
    model.predict.bias.copy_(weights[-1])
    return model


def load_binary(path):
    from hashlib import sha256
    import json
    from safetensors.torch import load_file
    info = json.loads(path.with_suffix(".json").read_text())
    digest = sha256()
    with path.open("rb") as src:
        for block in iter(lambda:src.read(4*1024**2),b""):
            digest.update(block)
    if info["model"] not in BINARY_MODELS or digest.hexdigest()!=info["sha256"]:
        raise ValueError("Unexpected binary checkpoint or digest")
    # Keep the original initialization and random-number stream for FP32
    # parents. Larger BF16 checkpoints can skip allocating a second model.
    if info.get("storage")=="bfloat16":
        with torch.device("meta"):
            net = BINARY_MODELS[info["model"]](info["width"],info["layers"])
        net.load_state_dict(load_file(str(path)),assign=True)
        return net.float().eval()
    net = BINARY_MODELS[info["model"]](info["width"],info["layers"])
    net.load_state_dict(load_file(str(path)))
    return net.eval()
