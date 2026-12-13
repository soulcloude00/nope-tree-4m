"""Optional fused CUDA training path for unpadded, zero-initialized retuned blocks."""
import math

import torch
import triton
import triton.language as tl

from ..model import ANCHOR


@triton.jit
def _coefficients(x, g, A: tl.constexpr, C: tl.constexpr):
    f = 0.5 + 0.5*tl.sigmoid(x)
    q = (1.-f)*(1.+f)
    t = tl.sqrt(q)*C
    ip, im = 1./(1.+A*f), 1./(1.-A*f)
    pl,pr = (f+A)*ip, (f-A)*im
    sl,sr = t*ip, t*im
    z = tl.sigmoid(2.*g)-0.5
    scale = (1.+A*A)*C * tl.sqrt(1.-z*z)/(1.-A*A*z*z)
    return f,pl,pr,sl,sr,z,scale


@triton.jit
def _forward(X, B, H, Y, Start, T: tl.constexpr, D: tl.constexpr, W: tl.constexpr,
             A: tl.constexpr, C: tl.constexpr):
    b = tl.program_id(0)//(D//W)
    d = tl.program_id(0)%(D//W)*W + tl.arange(0,W)
    bias = tl.load(B+d).to(tl.float32)
    if Start is None:
        l = tl.full((W,),0.,tl.float32)
        r = tl.full((W,),0.,tl.float32)
    else:
        l = tl.load(Start+2*b*D+d)
        r = tl.load(Start+2*b*D+D+d)
    for i in tl.range(0,T,num_stages=3):
        offset = (b*T+i)*D
        v = tl.load(X+3*offset+d).to(tl.float32)
        x = tl.load(X+3*offset+D+d).to(tl.float32)+bias
        g = tl.load(X+3*offset+2*D+d).to(tl.float32)
        f,pl,pr,sl,sr,z,scale = _coefficients(x,g,A,C)
        tl.store(H+2*offset+d,l)
        tl.store(H+2*offset+D+d,r)
        l = pl*l+sl*v
        r = pr*r+sr*v
        read = scale*(.5*(l+r)+(.5/A)*z*(r-l))
        tl.store(Y+offset+d,(g*tl.sigmoid(g))*read)


@triton.jit
def _backward(X, B, H, G, DX, Start, T: tl.constexpr, D: tl.constexpr, W: tl.constexpr,
              A: tl.constexpr, C: tl.constexpr):
    b = tl.program_id(0)//(D//W)
    d = tl.program_id(0)%(D//W)*W + tl.arange(0,W)
    bias = tl.load(B+d).to(tl.float32)
    if Start is None:
        dl = tl.full((W,),0.,tl.float32)
        dr = tl.full((W,),0.,tl.float32)
    else:
        dl = tl.load(Start+2*b*D+d)
        dr = tl.load(Start+2*b*D+D+d)
    for j in tl.range(0,T,num_stages=3):
        offset = (b*T+T-1-j)*D
        v = tl.load(X+3*offset+d).to(tl.float32)
        x = tl.load(X+3*offset+D+d).to(tl.float32)+bias
        g = tl.load(X+3*offset+2*D+d).to(tl.float32)
        dy = tl.load(G+offset+d).to(tl.float32)
        l0 = tl.load(H+2*offset+d)
        r0 = tl.load(H+2*offset+D+d)
        f,pl,pr,sl,sr,z,scale = _coefficients(x,g,A,C)
        l,r = pl*l0+sl*v,pr*r0+sr*v
        sig = tl.sigmoid(g)
        gate = g*sig
        t = (.5/A)*z
        value = .5*(l+r)+t*(r-l)
        slope = -z/(1.-z*z)+2.*A*A*z/(1.-A*A*z*z)
        dz = .5-2.*z*z
        dw = sig+gate*(1.-sig)
        dg = dy*scale*(dw*value+gate*dz*(slope*value+(.5/A)*(r-l)))
        dl = dl+dy*gate*scale*(.5-t)
        dr = dr+dy*gate*scale*(.5+t)
        dv = dl*sl+dr*sr
        # d(atanh(f))/dx = (2f-1)/(1+f), including the limiting product
        # with sl,sr at a saturated unit gate. Avoid derivatives of sqrt(0).
        dx = (2.*f-1.)/(1.+f)*(dl*sl*(sl*l0-pl*v)+dr*sr*(sr*r0-pr*v))
        tl.store(DX+3*offset+d,dv)
        tl.store(DX+3*offset+D+d,dx)
        tl.store(DX+3*offset+2*D+d,dg)
        dl = dl*pl
        dr = dr*pr



@triton.jit
def _summary(X, B, G, H, P, T: tl.constexpr, D: tl.constexpr, W: tl.constexpr,
             A: tl.constexpr, C: tl.constexpr, REV: tl.constexpr):
    # For each block, send only the two affine maps that cross its boundary.
    b = tl.program_id(0)//(D//W)
    d = tl.program_id(0)%(D//W)*W + tl.arange(0,W)
    bias = tl.load(B+d).to(tl.float32)
    l = tl.full((W,),0.,tl.float32)
    r = tl.full((W,),0.,tl.float32)
    u = tl.full((W,),1.,tl.float32)
    w = tl.full((W,),1.,tl.float32)
    for j in tl.range(0,T,num_stages=3):
        i = T-1-j if REV else j
        offset = (b*T+i)*D
        x = tl.load(X+3*offset+D+d).to(tl.float32)+bias
        g = tl.load(X+3*offset+2*D+d).to(tl.float32)
        f,pl,pr,sl,sr,z,scale = _coefficients(x,g,A,C)
        if REV:
            dy = tl.load(G+offset+d).to(tl.float32)
            ds = dy*scale*g*tl.sigmoid(g)
            l = pl*(l+ds*(.5-(.5/A)*z))
            r = pr*(r+ds*(.5+(.5/A)*z))
        else:
            v = tl.load(X+3*offset+d).to(tl.float32)
            l = pl*l+sl*v
            r = pr*r+sr*v
            u = u*pl
            w = w*pr
    dst = 2*b*D+d
    tl.store(H+dst,l)
    tl.store(H+dst+D,r)
    if not REV:
        tl.store(P+dst,u)
        tl.store(P+dst+D,w)


@triton.jit
def _exclusive(H, P, N: tl.constexpr, D: tl.constexpr, W: tl.constexpr, REV: tl.constexpr):
    b = tl.program_id(0)//(2*D//W)
    d = tl.program_id(0)%(2*D//W)*W + tl.arange(0,W)
    s = tl.full((W,),0.,tl.float32)
    for j in tl.range(0,N,num_stages=3):
        i = N-1-j if REV else j
        addr = (b*N+i)*2*D+d
        a = tl.load(P+addr)
        c = tl.load(H+addr)
        tl.store(H+addr,s)
        s = s*a+c


class FusedRead(torch.autograd.Function):
    """One directional scan per channel or two passes across short chunks."""
    @staticmethod
    def forward(ctx,x,bias,chunked):
        batch,t,wide = x.shape
        d = wide//3
        if (not x.is_cuda or x.device!=bias.device or bias.dtype!=torch.float32 or
                x.dtype not in (torch.float32,torch.bfloat16) or d%32 or 3*d!=wide or
                not x.is_contiguous() or not bias.is_contiguous() or bias.shape!=(d,) or
                min(batch,t,d)<1 or x.numel()>=2**31 or (chunked and t%128)):
            raise ValueError("Expected full contiguous CUDA projections and FP32 bias")
        states = torch.empty((batch,t,2*d),device=x.device,dtype=torch.float32)
        out = x.new_empty((batch,t,d))
        ctx.n = t//128 if chunked else 1
        ctx.grid = (2*batch*d//32,)
        ctx.groups = (batch*ctx.n*d//32,)
        ctx.spec = (t//ctx.n,d,32,ANCHOR,math.sqrt(1-ANCHOR**2))
        with torch.cuda.device(x.device):
            h = p = None
            if chunked:
                h = states.new_empty((batch,ctx.n,2*d))
                p = torch.empty_like(h)
                _summary[ctx.groups](x,bias,x,h,p,*ctx.spec,False,num_warps=1)
                _exclusive[ctx.grid](h,p,ctx.n,d,32,False,num_warps=1)
            _forward[ctx.groups](x,bias,states,out,h,*ctx.spec,num_warps=1)
        ctx.save_for_backward(x,bias,states,p)
        return out

    @staticmethod
    def backward(ctx,dy):
        x,bias,states,p = ctx.saved_tensors
        dx = torch.empty_like(x)
        with torch.cuda.device(x.device):
            dy = dy.contiguous()
            h = None
            if p is not None:
                h = torch.empty_like(p)
                _summary[ctx.groups](x,bias,dy,h,p,*ctx.spec,True,num_warps=1)
                _exclusive[ctx.grid](h,p,ctx.n,len(bias),32,True,num_warps=1)
            _backward[ctx.groups](x,bias,states,dy,dx,h,*ctx.spec,num_warps=1)
        return dx,dx.chunk(3,-1)[1].sum(dim=(0,1),dtype=torch.float32),None


def enable(net,*,chunked=False):
    """Activate only for independent training windows. See prefill.py for streaming."""
    from types import MethodType

    if not net.recurrent or any(b.mix.readout!="retuned" for b in net.blocks):
        raise ValueError("Expected retuned recurrence")

    def forward(self,x,initial,*,active=None):
        if initial is not None or active is not None or self.readout!="retuned":
            raise ValueError("Fused training uses unpadded independent windows")
        return self.output(FusedRead.apply(self.input(x),self.bias,chunked)),None

    for block in net.blocks:
        block.mix.forward = MethodType(forward,block.mix)

def check(chunked):
    from ..model import retune_scan
    from torch.nn.functional import silu
    def ref(x,b):
        v,t,g = x.chunk(3,-1)
        h,_ = retune_scan(.5+.5*torch.sigmoid(t.float()+b),v,.5*g.float().tanh())
        return h.to(g.dtype)*silu(g)
    torch.manual_seed(222)
    runs = []
    shapes = ((2,384,96),(32,256,512),(1,8192,512)) if chunked else ((2,17,96),(32,256,512))
    for dtype in (torch.float32,torch.bfloat16):
        for n,t,d in shapes:
            x = torch.randn(n,t,d*3,device="cuda",dtype=dtype,requires_grad=True)
            bias = torch.linspace(-4.,6.,d,device="cuda",requires_grad=True)
            dy = torch.randn_like(x[:,:,:d]).contiguous()
            def go(fn):
                out = fn(x,bias)
                return out,*torch.autograd.grad(out,(x,bias),dy)
            def stat(a,b):
                diff = (a.float()-b.float()).detach()
                return dict(max=float(diff.abs().max()),rel=float(diff.norm()/a.detach().float().norm()))
            err = [stat(a,b) for a,b in zip(go(ref),go(lambda x,b:FusedRead.apply(x,b,chunked)))]
            print(dtype,n,t,d,err,flush=True)
            if not all(e["rel"]<(4e-5 if dtype==torch.float32 else .015) for e in err):
                raise RuntimeError("Unexpected gradient mismatch")
            runs.append(dict(dtype=str(dtype),shape=[n,t,d],errors=err))
    return dict(torch=str(torch.__version__),triton=str(triton.__version__),
                device=torch.cuda.get_device_name(),runs=runs)


if __name__=="__main__":
    import argparse
    import json
    from pathlib import Path
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output",type=Path,required=True)
    args = cli.parse_args()
    args.output.write_text(json.dumps(dict(fused=check(False),chunk=check(True)),indent=2,allow_nan=False)+"\n")
