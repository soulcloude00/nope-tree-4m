"""A short alternative readout and a cached attention control."""
import pytest
import torch
import torch.nn.functional as F

from .extrapolation import configure, segments
from .memory import lookup
from .model import ByteLM, Recurrent, lattice_gain, scan


def test_boundary_readout_has_the_same_parameters_and_an_exact_recent_branch():
    torch.manual_seed(33)
    normal = Recurrent(32)
    torch.manual_seed(33)
    mixed = Recurrent(32)
    mixed.readout = "boundary"
    for p,q in zip(normal.parameters(),mixed.parameters(),strict=True):
        assert torch.equal(p,q)
    x = torch.randn(3,53,32)
    v,f,g = mixed.input(x).chunk(3,dim=-1)
    decay = .5+.5*(f+mixed.bias).sigmoid()
    output, state = mixed(x,None)
    hidden = previous = torch.zeros_like(x[:,0])
    sequential = []
    for j in range(x.shape[1]):
        new = decay[:,j]*hidden + (1-decay[:,j])*v[:,j]
        recent = new + decay[:,j]*(previous-hidden)
        gate = g[:,j].sigmoid()
        sequential.append(g[:,j]*(gate*new+(1-gate)*recent))
        previous,hidden = v[:,j],new
    torch.testing.assert_close(output,mixed.output(torch.stack(sequential,1)),rtol=1e-5,atol=1e-6)
    torch.testing.assert_close(state,torch.cat((hidden,previous),1))
    torch.testing.assert_close(normal(x,None)[1],state[:,:32])
    identity = F.silu(g)-F.silu(-g)
    torch.testing.assert_close(identity,g)


@pytest.mark.parametrize("readout", ["signed","boundary","normalized","lattice"])
def test_readout_is_causal_under_streaming_and_has_finite_gradients(readout):
    torch.manual_seed(754)
    net = ByteLM("recurrent_tree",64,3,readout=readout)
    ids = torch.randint(256,(2,69))
    full = net(ids)
    for chunk in (1,7,16):
        torch.testing.assert_close(full,net(ids,chunk=chunk),atol=5e-6,rtol=1e-5)
    changed = ids.clone()
    changed[:,47:] = 1
    torch.testing.assert_close(full[:,:47],net(changed)[:,:47])
    full.square().mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())


@pytest.mark.parametrize("window,chunk",[(1,1),(1,15),(17,8),(32,37),(256,129)])
@torch.inference_mode()
def test_kv_cache_reproduces_the_original_window_and_limits_retained_states(window,chunk):
    torch.manual_seed(41)
    ids = torch.randint(256,(2,373 if window==256 else 65))
    net = ByteLM("transformer_tree",64,3).eval()
    configure(net,[b.mix.freq.clone() for b in net.blocks],"window")
    for b in net.blocks:
        b.mix.window = window
    reads = lookup(ids)
    full = net.segment(ids,reads)[0]
    previous = torch.cat([y for _,y in segments(net,ids,reads,chunk,carry=True)],dim=1)
    torch.testing.assert_close(previous,full,rtol=1.e-5,atol=1.e-5)
    for b in net.blocks:
        b.mix.cached = True
    cached = torch.cat([y for _,y in segments(net,ids,reads,chunk,carry=True)],dim=1)
    torch.testing.assert_close(cached,full,rtol=1.e-5,atol=1.e-5)
    _,states=net.segment(ids,reads)
    for key,value in states:
        assert key.size(2)==value.size(2)==window-1
        assert key.untyped_storage().nbytes()==key.numel()*key.element_size()
        assert value.untyped_storage().nbytes()==value.numel()*value.element_size()


def test_lattice_energy_inverse_and_recovery_at_saturated_retention():
    torch.manual_seed(15)
    raw = torch.rand(2,71,32)
    raw[:,::5] = 1
    f = (.5+.5*raw).requires_grad_()
    v = torch.randn_like(f,requires_grad=True)
    initial = torch.randn_like(f[:,0])
    gain = lattice_gain(f)
    h = scan(f, v, initial, gain=gain)
    r = (v-gain*h)/f
    prev = torch.cat((initial[:,None],h[:,:-1]),1)
    torch.testing.assert_close(r,f*v-gain*prev,atol=3.e-6,rtol=1e-5)
    torch.testing.assert_close(f*h-gain*r,prev,atol=3.e-6,rtol=1e-5)
    torch.testing.assert_close(gain*h+f*r,v)
    torch.testing.assert_close(h[:,-1].square()+r.square().sum(1),
                               initial.square()+v.square().sum(1),rtol=2e-6,atol=1e-5)
    (r.sum()+h.square().mean()).backward()
    assert torch.isfinite(f.grad).all() and torch.isfinite(v.grad).all()


def test_lattice_complement_uses_only_the_existing_state_and_projection():
    torch.manual_seed(121)
    mixer = Recurrent(32)
    mixer.readout = "lattice"
    x = torch.randn(3,43,32)
    actual, final = mixer(x,None)
    v,f,g = mixer.input(x).chunk(3,dim=-1)
    f = .5+.5*(f+mixer.bias).sigmoid()
    h = torch.zeros_like(x[:,0])
    out = []
    for k in range(x.size(1)):
        s = (1-f[:,k].square()).sqrt()
        h,r = f[:,k]*h+s*v[:,k],f[:,k]*v[:,k]-s*h
        out.append(F.silu(g[:,k])*h-F.silu(-g[:,k])*r)
    torch.testing.assert_close(actual,mixer.output(torch.stack(out,1)))
    torch.testing.assert_close(final,h)
    mixer.readout = "normalized"
    torch.testing.assert_close(final,mixer(x,None)[1])


def test_incompatible_readouts_and_unbounded_cache_are_rejected():
    with pytest.raises(ValueError):
        ByteLM("transformer_tree",64,3,readout="boundary")
    with pytest.raises(ValueError):
        ByteLM("recurrent",readout="unknown")
    net = ByteLM("transformer",32,1)
    net.blocks[0].mix.cached = True
    with pytest.raises(ValueError,match="window"):
        net(torch.tensor([[1,2,3]]))
