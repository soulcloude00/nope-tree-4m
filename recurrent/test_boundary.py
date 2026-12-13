"""A short alternative readout and a cached attention control."""
import pytest
import torch
import torch.nn.functional as F

from .extrapolation import configure, segments
from .memory import lookup
from .model import ANCHOR, RADIUS, ByteLM, Recurrent, lattice_gain, retune_scan, scan, sensitivity_scan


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


@pytest.mark.parametrize("readout", ["signed","boundary","normalized","lattice","sensitivity","retuned"])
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


def test_shift_sensitivity_matches_differentiation_and_two_rotations():
    torch.manual_seed(219)
    f = .5 + .5*torch.rand(2,97,32)
    f[:,::5] = 1  # identity step, including in the derivative
    v = torch.randn_like(f,requires_grad=True)
    h0, j0 = torch.randn(2,2,32)
    gain = lattice_gain(f)
    h,j = sensitivity_scan(f,v,torch.cat((h0,j0),dim=-1))

    # Differentiate the original single recurrence. This equivalent shift
    # avoids atanh(1) and lets us include exactly saturated gates.
    def shifted(a):
        u = a.tanh()
        d = (f+u)/(1+f*u)
        g = gain*(1-u.square()).sqrt()/(1+f*u)
        return scan(d,v,h0-a*j0,gain=g)

    expected, deriv = torch.autograd.functional.jvp(shifted,torch.zeros(()),torch.ones(()))
    torch.testing.assert_close(h,expected)
    torch.testing.assert_close(j,-deriv,atol=1e-5,rtol=2e-5)
    hp, jp = h0,j0
    loss = 0.
    for k in range(f.size(1)):
        d,s = f[:,k],gain[:,k]
        x = v[:,k]
        hp,r = d*hp+s*x, d*x-s*hp
        jp,z = d*jp+s*r, d*r-s*jp
        torch.testing.assert_close(hp,h[:,k],atol=3e-6,rtol=2e-5)
        torch.testing.assert_close(jp,j[:,k],atol=3e-6,rtol=2e-5)
        loss = loss+z.square()
    torch.testing.assert_close(hp.square()+jp.square()+loss,
                               h0.square()+j0.square()+v.square().sum(1),rtol=2e-6,atol=1e-5)
    (h+j).square().mean().backward()
    assert torch.isfinite(v.grad).all()


def test_incompatible_readouts_and_unbounded_cache_are_rejected():
    with pytest.raises(ValueError):
        ByteLM("transformer_tree",64,3,readout="boundary")
    with pytest.raises(ValueError):
        ByteLM("recurrent",readout="unknown")
    net = ByteLM("transformer",32,1)
    net.blocks[0].mix.cached = True
    with pytest.raises(ValueError,match="window"):
        net(torch.tensor([[1,2,3]]))


def _replay(f,v,z):
    """One fixed query applied to every past position, using a slow serial loop."""
    state = torch.zeros_like(v[:,0])
    output = []
    for ft,vt in zip(f.double().unbind(1),v.double().unbind(1),strict=True):
        c = (ft-z)/(1-ft*z)
        state = c*state+torch.sqrt(1-c*c)*vt
        output.append(state)
    return torch.stack(output,dim=1)


def test_two_anchors_reconstruct_replay_at_both_nodes_and_bound_every_other_query():
    torch.manual_seed(207)
    f = .5+.5*torch.rand(3,83,9)
    f[:,::7] = 1
    v = torch.randn_like(f)
    a = ANCHOR
    # Independent residual cascade with the same input-dependent retentions.
    residual = v.double()
    projected = []
    for node in (-a,a):
        c = (f.double()-node)/(1-node*f.double())
        h = _replay(f,residual,node)
        before = F.pad(h[:,:-1],(0,0,1,0))
        residual = c*residual-(1-c.square()).sqrt()*before
        projected.append(h)
    budget = v.double().square().cumsum(1)-sum(h.square() for h in projected)
    torch.testing.assert_close(budget,residual.square().cumsum(1))
    for z in (-RADIUS,-a,-.142,0.,.076,a,RADIUS):
        read,states = retune_scan(f,v,torch.full_like(f,z))
        truth = _replay(f,v,z)
        error = truth-read.double()
        factor = (z*z-a*a)/(1-z*z*a*a)
        assert abs(factor)<=a*a+1.e-15
        torch.testing.assert_close(error,factor*_replay(f,residual,z),atol=4e-6,rtol=2e-5)
        assert (error.abs()<=abs(factor)*budget.clamp_min(0).sqrt()+5e-6).all()
        if z in (-a,a):
            torch.testing.assert_close(read,truth.float(),atol=4e-6,rtol=2e-5)
        if z in (-RADIUS,0.,RADIUS):
            assert abs(factor)==pytest.approx(a*a)
    for i,node in enumerate((-a,a)):
        torch.testing.assert_close(states.chunk(2,-1)[i],_replay(f,v,node)[:,-1].float(),
                                   atol=4e-6,rtol=2e-5)


def test_retuning_can_change_the_query_after_the_prefix_without_rewriting_state():
    torch.manual_seed(1403)
    f = .5+.5*torch.rand(2,48,3)
    v = torch.randn_like(f)
    z = torch.rand_like(f)-.5
    read,state = retune_scan(f,v,z)
    _,other = retune_scan(f,v,-z)
    torch.testing.assert_close(state,other,rtol=0,atol=0)
    for i in range(f.shape[1]):
        replay = _replay(f[:,:i+1],v[:,:i+1],z[:,i].double())[:,-1]
        bound = ANCHOR**2*torch.linalg.vector_norm(v[:,:i+1],dim=1)
        assert ((read[:,i]-replay).abs()<=bound+5e-6).all()


def test_retuned_short_pole_and_saturated_gate_have_finite_scan_gradients():
    f = torch.tensor([.5,1.,.999999]).expand(1,129,3).clone().requires_grad_()
    v = torch.ones_like(f,requires_grad=True)
    query = torch.full_like(f,RADIUS,requires_grad=True)
    read,state = retune_scan(f,v,query)
    assert torch.equal(read[:,:,1],torch.zeros_like(read[:,:,1]))
    (read.square().sum()+state.square().sum()).backward()
    for x in (f,v,query):
        assert torch.isfinite(x.grad).all()


def test_retuned_backward_matches_independent_double_precision_serial_updates():
    torch.manual_seed(332)
    f = .5+.46*torch.rand(2,77,4)
    f[:,:,0] = .5
    f.requires_grad_()
    v = torch.randn_like(f,requires_grad=True)
    z = (torch.rand_like(f)-.5).requires_grad_()
    x,state = retune_scan(f,v,z)
    weights = torch.randn_like(x)
    actual = torch.autograd.grad((x*weights).sum()+state.sum(),(f,v,z))
    a = ANCHOR
    slow = _replay(f,v,-a)
    fast = _replay(f,v,a)
    # Solve for the coordinates in the orthogonal cascade independently.
    u = (z.double()+a)/(1+a*z.double())
    w = (z.double()-a)/(1-a*z.double())
    b = 2*a/(1+a*a)
    second = (fast-(1-b*b)**.5*slow)/b
    answer = (1-u*u).sqrt()*slow+u*(1-w*w).sqrt()*second
    reference = torch.autograd.grad((answer*weights).sum()+slow[:,-1].sum()+fast[:,-1].sum(),(f,v,z))
    for obtained,expected in zip(actual,reference,strict=True):
        torch.testing.assert_close(obtained,expected,atol=3e-5,rtol=3e-5)


def test_kernel_identity_and_sharp_bound_from_inputs_invisible_to_both_summaries():
    a = ANCHOR
    for z in (-RADIUS,-.17,0.,.24,RADIUS):
        nodes = torch.tensor([-a,a,z],dtype=torch.float64)[:,None]
        # A variable gate with a few exact identities and a contracting tail.
        f = torch.linspace(.5,.83,256,dtype=torch.float64)
        f[::7] = 1.
        poles = (f-nodes)/(1-f*nodes)
        gains = (1-poles.square()).sqrt()
        suffix = F.pad(poles.flip(1).cumprod(1).flip(1)[:,1:],(0,1),value=1.)
        rows = gains*suffix
        limit = ((1-nodes.square())*(1-nodes.T.square())).sqrt()/(1-nodes*nodes.T)
        for start in (0,232,248,254):
            tail = poles[:,start:].prod(1,keepdim=True)
            torch.testing.assert_close(rows[:,start:]@rows[:,start:].T,limit*(1-tail*tail.T),
                                       atol=1e-13,rtol=1e-13)
        bank = rows[:2]
        rhs = rows[-1]
        residual = rhs-bank.T@torch.linalg.solve(bank@bank.T,bank@rhs)
        v = F.normalize(residual,dim=0)
        torch.testing.assert_close(bank@v,torch.zeros(2,dtype=torch.float64),atol=1e-13,rtol=0)
        bound = abs((z*z-a*a)/(1-z*z*a*a))
        assert float(v@rhs)==pytest.approx(bound,abs=1e-12)
        read,states = retune_scan(f[None,:,None],v[None,:,None],torch.tensor(z))
        assert states.abs().max()<2e-6 and abs(float(read[0,-1,0]))<2e-6


def test_exact_last_step_is_a_free_moving_interpolation_node():
    from .model import exact_last_scan
    torch.manual_seed(271)
    f = .5+.5*torch.rand(3,64,8)
    f[:,::8] = .5
    f[:,4::9] = 1.
    x = torch.randn_like(f)
    z = torch.rand_like(f)-.5
    z[:,::8] = .5
    y,state = exact_last_scan(f,x,z)
    _,ordinary_state = retune_scan(f,x,z)
    assert torch.equal(state,ordinary_state)
    assert torch.equal(y[f==z],x[f==z])
    for i in range(f.size(1)):
        # At each time compare with independent full replay at this fixed query.
        a,q = f[:,i].double(),z[:,i].double()
        full = _replay(f[:,:i+1],x[:,:i+1],q)[:,-1]
        if i==0:
            torch.testing.assert_close(y[:,i].double(),full,rtol=2e-6,atol=2e-6)
            continue
        query = q.float()[:,None].expand_as(f[:,:i])
        proj,_ = retune_scan(f[:,:i],x[:,:i],query)
        past = _replay(f[:,:i],x[:,:i],q)[:,-1]
        pole = (a-q)/(1-a*q)
        error = full-y[:,i].double()
        torch.testing.assert_close(error,pole*(past-proj[:,-1].double()),rtol=3e-5,atol=3e-6)
        factor = (q.square()-ANCHOR**2)/(1-ANCHOR**2*q.square())
        bound = pole*factor.abs()*torch.linalg.vector_norm(x[:,:i].double(),dim=1)
        assert (error.abs()<=bound+4e-6).all()
    for position in (1,17,63):
        first,cache = exact_last_scan(f[:,:position],x[:,:position],z[:,:position])
        after,end = exact_last_scan(f[:,position:],x[:,position:],z[:,position:],cache)
        torch.testing.assert_close(torch.cat((first,after),1),y,atol=3e-6,rtol=3e-6)
        torch.testing.assert_close(end,state,atol=3e-6,rtol=3e-6)


def test_last_step_has_finite_gradients_when_the_requested_pole_is_zero():
    from .model import exact_last_scan
    f = torch.full((2,97,8),.5,requires_grad=True)
    z = torch.full_like(f,.5,requires_grad=True)
    x = torch.randn_like(f,requires_grad=True)
    val,_ = exact_last_scan(f,x,z)
    val.sum().backward()
    assert all(t.grad.isfinite().all() for t in (f,z,x))
    torch.testing.assert_close(x.grad,torch.ones_like(x))
