"""The new read is tested against full, independent impulse responses and real gates."""
import pytest
import torch

from .projection import ENDS, coefficients, errors, sample
from .summarize import summarize
from .test_scaling import archive


def test_coefficients_use_one_last_query_for_every_earlier_step():
    torch.manual_seed(821)
    f = .5+.5*torch.rand(4,159,7,dtype=torch.float64)
    f[:,::8] = 1
    f[:,4::9] = .5
    v = torch.randn_like(f)
    z = torch.rand_like(f[:,-1])-.5
    z[0] = .5
    state = torch.zeros_like(z)
    for gate,x in zip(f.unbind(1),v.unbind(1),strict=True):
        pole = (gate-z)/(1-gate*z)
        state = pole*state+torch.sqrt((1-pole)*(1+pole))*x
    torch.testing.assert_close((coefficients(f,z)*v).sum(1),state,atol=5e-13,rtol=1e-11)
    ref,stats = errors(f,v,z)
    torch.testing.assert_close(ref,state,atol=5e-13,rtol=1e-11)
    for key in ("two","last"):
        assert (stats[key]["operator"]<=stats[key]["bound"]+2e-12).all()


def test_exact_step_sharpness_for_a_fixed_last_gate():
    from .model import ANCHOR
    f = torch.full((4,320,1),.79,dtype=torch.float64)
    f[:,-1,0] = torch.tensor([.5,.66,.75,1.])
    z = torch.full_like(f[:,-1],-.5)
    # Approximate the minimax witness with a long, finite prefix. Remove its
    # two anchor components and append a zero value at the last time.
    past = f[:,:-1]
    basis = torch.cat([coefficients(past,z*0+a) for a in (-ANCHOR,ANCHOR)],-1)
    q,_ = torch.linalg.qr(basis)
    direction = coefficients(past,z)
    residual = direction-q@(q.transpose(1,2)@direction)
    witness = residual/torch.linalg.vector_norm(residual,dim=1,keepdim=True)
    torch.testing.assert_close(basis.transpose(1,2)@witness,torch.zeros_like(basis[:,:2,:1]),
                               atol=1e-12,rtol=1e-12)
    x = torch.cat((witness,torch.zeros_like(f[:,:1])),dim=1)
    response = (coefficients(f,z)*x).sum(1)
    sharp = ANCHOR**2*(f[:,-1]-z)/(1-f[:,-1]*z)
    torch.testing.assert_close(response,sharp,atol=1e-12,rtol=1e-12)


def test_projection_archive_replays_the_validation_schedule_and_checks_all_bounds():
    data = archive("projection")
    env = data["env"]
    cells = archive("cells")
    assert cells["env"]["corpus"]["validation"]==env["validation"]
    assert cells["rows"][-1]["training"]["sha256"]==env["checkpoint"]
    assert env["offsets"]==sample(env["validation"]["bytes"],61441)
    results = summarize(data)
    assert sorted(map(int,results))==list(ENDS)
    assert all(r["channels"]==73728 for r in results.values())
    assert all(r["last"]["error"]<r["two"]["error"] for r in results.values())
    assert results["256"]["worse"]>0
    assert results["256"]["last"]["error"]/results["256"]["two"]["error"]==pytest.approx(.8014,abs=.0001)
    data["rows"][2]["last"]["operator_sq"] = 10000.
    with pytest.raises(ValueError,match="bound"):
        summarize(data)
    with pytest.raises(ValueError,match="room"):
        sample(255,61441,windows=1)
