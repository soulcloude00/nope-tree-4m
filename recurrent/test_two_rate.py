"""Time alignment, forecast gradients, streaming and optimizer recovery."""
from hashlib import sha256
import json

import pytest
import torch

from .generate import generate, load, train
from .memory import lookup
from .stream import Stream
from .two_rate import TwoRateLM, clock


def test_fractional_clock_bounds_and_alignment():
    ids = torch.zeros(3, 64, dtype=torch.long)
    p = torch.zeros(3, 64, 256)
    p[0, :, 0] = 1.
    p[1, :, 1] = 1.
    p[2, :, :] = 1/256
    before, after, phase = clock(p, ids, torch.zeros(3,1,dtype=torch.long), adaptive=True)
    assert ((after-before >= 0) & (after-before <= 1)).all()
    assert after[:, -1].tolist() == [4,52,27]
    assert torch.equal(before[:,1:], after[:,:-1])
    assert (phase < 1024).all() and (phase >= 0).all()
    assert (after[:,15] >= 1).all()


@pytest.mark.parametrize("adaptive,innovation", [(True, True),(False, True),(True, False),(False, False)])
def test_delayed_groups_causal_chunked_and_differentiable(adaptive, innovation):
    torch.manual_seed(511)
    model = TwoRateLM(64, 2, 32, adaptive=adaptive, innovation=innovation)
    # Make the previous forecast sharp enough to force unequal batch lengths.
    with torch.no_grad():
        model.local.weight.mul_(15.)
        ids = torch.randint(256,(3,79))
        ids[0].zero_()
        ids[1, :12] = ids[1, 12:24]
        reads = lookup(ids)
        full, state, local, count = model._segment(ids, reads)
        if adaptive:
            assert len(set(count.tolist())) > 1
        else:
            assert count.tolist() == [19]*3
        zero = torch.zeros_like(ids[:, :1])
        # An independent explicit one-step shift catches a clock that uses
        # the new forecast for the byte it just observed.
        p = torch.cat((torch.full_like(local[:, :1],1/256), local[:,:-1].softmax(-1)),1)
        _, last, phase = clock(p, ids, zero, adaptive=adaptive)
        assert torch.equal(last[:,-1], count) and torch.equal(state[3], phase)
        actual, prior = [], None
        boundaries = [0,1,3,4,6,11,14,39,46,78,79]
        for a,b in zip(boundaries,boundaries[1:]):
            y, prior = model.segment(ids[:,a:b], tuple(v[:,a:b] for v in reads), prior)
            actual.append(y)
        torch.testing.assert_close(torch.cat(actual,1),full,atol=3.e-5,rtol=3.e-5)
        for a,b in zip(prior,state,strict=True):
            torch.testing.assert_close(a,b,atol=3.e-5,rtol=3.e-5)
        for cut in [1,3,7,33,54]:
            changed = ids.clone()
            changed[:,cut:] = torch.randint_like(changed[:,cut:],256)
            torch.testing.assert_close(model(changed)[:,:cut],full[:,:cut],atol=2e-5,rtol=2e-5)
        pos = torch.tensor([78,4,22,22])
        torch.testing.assert_close(model(ids,pos),full[:,pos])
    loss = model.objective(ids[:,:-1],ids[:,1:])
    loss.backward()
    assert torch.isfinite(loss)
    for p in model.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_delta_matches_loss_derivative_and_stream_forks():
    torch.manual_seed(7)
    model = TwoRateLM(64,2,32)
    h = torch.randn(7,32,requires_grad=True)
    y = torch.randint(256,(7,))
    scores = model.local(h)
    loss = torch.nn.functional.cross_entropy(scores,y,reduction="sum")
    delta = model.local.weight[y]-scores.softmax(-1)@model.local.weight
    torch.testing.assert_close(delta,-torch.autograd.grad(loss,h)[0])
    stream = Stream(model.eval())
    prefix = b"rain rain rain"
    stream.feed(prefix)
    left, right = stream.fork(), stream.fork()
    for other, continuation in ((left,b"ing"),(right,b" fall"),(stream,b" again")):
        torch.testing.assert_close(other.feed(continuation), Stream(model).feed(prefix+continuation),
                                   atol=1e-5,rtol=1e-5)


@pytest.mark.parametrize("groups", [None,dict(fast=32,adaptive=True,innovation=True)])
def test_cpu_recovery_restores_optimizer_and_sampling(tmp_path, monkeypatch, groups):
    from . import data
    import torch.optim

    def local(device):
        return {"train": torch.arange(2048,device=device).to(torch.uint8)}, {"seed":42}

    monkeypatch.setattr(data,"wikitext",local)
    uninterrupted, recovered = [tmp_path/(name+".safetensors") for name in ("a","b")]
    options = dict(steps=3, width=64, layers=2, lr=.001, groups=groups, recover=True)
    train(uninterrupted, **options)
    original = torch.optim.AdamW.step
    counter = 0

    def fail_once(self,*args,**kwargs):
        nonlocal counter
        counter += 1
        if counter == 2:
            raise RuntimeError("planned interruption")
        return original(self,*args,**kwargs)

    with monkeypatch.context() as local_patch:
        local_patch.setattr(torch.optim.AdamW,"step",fail_once)
        with pytest.raises(RuntimeError, match="planned interruption"):
            train(recovered, **options)
    partial = recovered.with_suffix(".resume.pt")
    assert partial.is_file() and not recovered.exists()
    with pytest.raises(ValueError, match="different training run"):
        train(recovered, **dict(options,lr=.002))
    train(recovered, **options)
    assert not partial.exists()
    a,b = load(uninterrupted), load(recovered)
    for w,v in zip(a.parameters(),b.parameters(),strict=True):
        assert torch.equal(w,v)
    assert generate(a,b"Into the",8,temperature=0)==generate(b,b"Into the",8,temperature=0)
    meta = json.loads(recovered.with_suffix(".json").read_text())
    assert meta["sha256"] == sha256(recovered.read_bytes()).hexdigest()
    assert meta["width"]==64 and meta["layers"]==2 and meta["lr"]==.001
    assert [t["step"] for t in meta["fit"]["trace"]] == [1,2,3]
