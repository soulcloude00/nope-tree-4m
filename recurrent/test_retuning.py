"""Independent checks of the higher-order read and its worst-case error."""
import math

import pytest
import torch

from .model import RADIUS, Recurrent, retune_scan
from .retuning import MODES, FrozenRead, anchors, bank_scan, interpolate


def product(z,nodes):
    return math.prod((z-a)/(1-a*z) for a in nodes)


@pytest.mark.parametrize("order",[1,2,4,8])
def test_folds_equioscillate_and_the_independent_bank_is_exact_at_each_anchor(order):
    nodes,bound = anchors(order)
    x = torch.linspace(-RADIUS,RADIUS,10001,dtype=torch.float64)
    residual = product(x,nodes)
    radius = RADIUS
    for _ in range(order.bit_length()-1):
        radius = radius**2/(1+math.sqrt(1-radius**4))
        x = (x.square()-radius)/(1-radius*x.square())
    torch.testing.assert_close(residual,x,rtol=1e-11,atol=1e-15)
    assert bound==pytest.approx(float(residual.abs().max()),abs=1e-14)
    signs = residual[residual!=0].sign()
    assert int((signs[1:]!=signs[:-1]).sum())==order
    # Independent products evaluated directly at a node should not divide by zero.
    values = torch.eye(order,dtype=torch.float64).unbind()
    for i,node in enumerate(nodes):
        z = torch.tensor(node,dtype=torch.float64,requires_grad=True)
        out = interpolate(values,z)
        torch.testing.assert_close(out,values[i],atol=1e-12,rtol=0.)
        out.sum().backward()
        assert torch.isfinite(z.grad)


@pytest.mark.parametrize("order",[1,2,4,8])
def test_whole_error_kernel_has_the_claimed_norm_while_the_gate_varies(order):
    nodes,bound = anchors(order)
    f = torch.linspace(.5,.98,193,dtype=torch.float64)
    f[::4] = 1.
    q = torch.linspace(-RADIUS,RADIUS,103,dtype=torch.float64)

    def kernels(x):
        c = (f-x)/(1-f*x)
        s = (1-c.square()).sqrt()
        return torch.cat((c[:,1:].flip(1).cumprod(1).flip(1),torch.ones_like(c[:,:1])),1)*s

    query = q[:,None]
    bank = kernels(torch.tensor(nodes,dtype=f.dtype)[:,None])
    exact = kernels(query)
    residual = exact-interpolate(bank.unbind(),query)
    assert (residual.norm(dim=1)<=product(q,nodes).abs()+2e-12).all()
    assert float(residual.norm(dim=1).max())==pytest.approx(bound,rel=.0001)
    assert ((residual@bank.T).abs().max()<2e-7)


@pytest.mark.parametrize("order",[1,2,4,8])
def test_bank_scan_finite_gradients_and_streaming_with_fast_and_saturated_poles(order):
    torch.manual_seed(1825)
    f = .5+.5*torch.rand(1,71,12)
    f[:,:,0]=.5
    f[:,:,1]=1.
    f.requires_grad_()
    v = torch.randn_like(f,requires_grad=True)
    z = (torch.rand_like(f)-.5).requires_grad_()
    out,state = bank_scan(f,v,z,None,order)
    a,old = bank_scan(f[:,:29],v[:,:29],z[:,:29],None,order)
    b,new = bank_scan(f[:,29:],v[:,29:],z[:,29:],old,order)
    assert state.shape==(1,order*f.size(-1))
    torch.testing.assert_close(out,torch.cat((a,b),1),rtol=1e-5,atol=3e-6)
    torch.testing.assert_close(new,state,rtol=1e-5,atol=3e-6)
    if order==2:
        reference,_ = retune_scan(f,v,z)
        torch.testing.assert_close(out,reference,rtol=1e-5,atol=3e-6)
    (out.square().mean()+state.square().mean()).backward()
    for x in (f,v,z):
        assert torch.isfinite(x.grad).all()


@torch.inference_mode()
def test_frozen_intervention_cannot_change_weights_or_leak_later_inputs():
    torch.manual_seed(893)
    mixer = Recurrent(32)
    mixer.readout = "retuned"
    x = torch.randn(2,63,32)
    ref,ref_state = mixer(x,None)
    for mode in MODES:
        changed = FrozenRead(mixer,mode)
        out,state = changed(x,None)
        first,old = changed(x[:,:21],None)
        tail,new = changed(x[:,21:],old)
        torch.testing.assert_close(out,torch.cat((first,tail),1))
        torch.testing.assert_close(state,new)
        if mode=="trained":
            torch.testing.assert_close(out,ref,atol=0,rtol=0)
        if mode in ("zero","reverse","trained"):
            torch.testing.assert_close(state,ref_state,atol=0,rtol=0)
        assert all(p is q for p,q in zip(mixer.parameters(),changed.parameters(),strict=True))
    with pytest.raises(ValueError):
        anchors(3)
