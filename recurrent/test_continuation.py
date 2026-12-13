"""A direct distribution-level reference for the bounded continuation memory."""
from copy import copy
import math
import os

import pytest
import torch

from .model import ByteLM
from .posterior import Continuation, CopyPosterior
from .stream import Stream


@pytest.fixture(scope="module")
def library():
    path = os.environ.get("RECURRENT_CONTINUATION")
    if not path:
        pytest.skip("Set RECURRENT_CONTINUATION to the combined local build")
    return path


def reference(text, scores, horizon, information):
    """Independent brute-force enumeration of earlier locations and all mixture experts."""
    p = scores.double().softmax(-1)
    output = p.clone()
    prior = torch.tensor([.5]+[.5/9]*9, dtype=torch.double)
    masses = torch.tensor((0, *CopyPosterior.MASSES), dtype=torch.double)[:,None]
    banks, hits = {}, 0
    for stop in range(5,len(text)+1):
        start = max(0,stop-horizon)
        q = torch.zeros(256,dtype=torch.double)
        longest = 0
        key = int.from_bytes(text[stop-4:stop], "big")

        def bucket(k):
            return ((k * 0x9e3779b97f4a7c15) % (2**64) >> 32) % (horizon//4)

        locations = [j for j in range(stop-1,start+3,-1)
                     if bucket(key)==bucket(int.from_bytes(text[j-4:j], "big"))]
        for j in locations[:24]:
            if text[j-4:j] != text[stop-4:stop]:
                continue
            longest_here = max(k for k in range(4,min(j-start,64)+1)
                               if text[j-k:j] == text[stop-k:stop])
            longest = max(longest,longest_here)
            scale = 1.
            total = 0.
            for k in range(1,longest_here+1):
                observed = float(p[stop-k-1,text[stop-k]])
                scale *= .875 / max(observed, 1/256) if information else 2
                if k >= 4:
                    total += scale
            q[text[j]] += math.sqrt(total/(stop-j))
        if not longest:
            continue
        hits += 1
        q /= q.sum()
        t = stop-1
        # Resolve an exact tie by recency, as in the online implementation.
        best = next(text[j] for j in locations[:24]
                    if text[j-4:j] == text[stop-4:stop] and q[text[j]] == q.max())
        depth = sum(longest>n for n in [4,5,6,8,12,16,24])
        conf = sum(float(p[t,best]) >= n for n in (1/64,1/4))
        bank = depth, conf, float(q[best]) >= .75
        w = banks.setdefault(bank,prior.clone())
        candidates = (1-masses)*p[t] + masses*q
        output[t] = w @ candidates
        if stop < len(text):
            w *= candidates[:,text[stop]]
            w /= w.sum()
    assert hits > 5
    return output, len(banks)


@pytest.mark.parametrize("mode", ["information","length"])
@pytest.mark.parametrize("horizon",[5,19,89,8192])
def test_all_sparse_scores_against_brute_force_including_wraps_and_collisions(library, mode, horizon):
    text = b"a"*80 + (b"abc\x00xyzE" + b"abc\x00xyzz" + b"abc\x00xyq")*4 + bytes(range(16))*2
    gen = torch.Generator().manual_seed(221)
    s = torch.randn((len(text),512),generator=gen)[:,::2]
    s[:,97] += 3.
    s[:65,97] -= 5.
    before = s.clone()
    expected,bins = reference(text,s,horizon,mode=="information")
    mem = Continuation(library,horizon,mode=mode)
    storage = mem.storage
    actual = mem.apply(text,s)
    assert mem.end == len(text) and mem.storage == storage and torch.equal(s,before)
    torch.testing.assert_close(actual.double().softmax(-1),expected,rtol=3e-6,atol=1e-7)
    prefix = Continuation(library,horizon,mode=mode)
    output = [prefix.apply(text[:45],s[:45])]
    branch = copy(prefix)
    for start in range(45,len(text),7):
        output.append(prefix.apply(text[start:start+7],s[start:start+7]))
    torch.testing.assert_close(actual,torch.cat(output),atol=1e-5,rtol=1e-6)
    torch.testing.assert_close(actual[45:],branch.apply(text[45:],s[45:]))
    y = torch.tensor(list(text[1:]))
    idx = torch.arange(len(y))
    cost = -actual.double().log_softmax(-1)[idx,y]
    base = -s.double().log_softmax(-1)[idx,y]
    assert ((cost-base).cumsum(0) <= bins*math.log(2)+1e-5).all()


def test_no_future_leakage_independent_forks_and_extreme_probabilities(library):
    torch.manual_seed(90)
    x = b"abcdeZ" * 70
    y = x[:82] + b"zzzzz" * 8
    s = torch.randn(len(x),256)
    s[:,90] -= 1500
    a,b = Continuation(library,128),Continuation(library,128)
    whole = a.apply(x,s)
    prefix = b.apply(y,s[:len(y)])
    assert torch.isfinite(whole).all()
    torch.testing.assert_close(whole[:82],prefix[:82],rtol=0,atol=0)
    net = ByteLM("recurrent_tree",32,2)
    for opts in (dict(adapt=True),dict(mix=True),{}):
        def stream():
            return Stream(net,window=16,horizon=128,library=library,continuation="mixture",
                          adapt=opts.get("adapt",False))
        source = stream()
        source.feed(x[:82],mix=opts.get("mix",False))
        for branch, suffix in ((source.fork(),x[82:]),(source,y[82:])):
            scored = branch.feed(suffix, mix=opts.get("mix",False))
            expected = stream().feed(x[:82]+suffix,last=False,mix=opts.get("mix",False))
            torch.testing.assert_close(scored,expected[-1],atol=1e-5,rtol=1e-5)
    with pytest.raises(ValueError, match="FP32"):
        a.apply(b"a",s[:1].double())
    with pytest.raises(ValueError, match="history"):
        Continuation(library,4)


def test_mixture_equals_enumeration_of_every_rule_assignment(library):
    text = b"".join(b"which of these paths again " + bytes([65+i%4]) + b" in the wind\n" for i in range(16))
    torch.manual_seed(12)
    s = torch.randn(len(text),256)
    s[:,32] += 5
    horizon = 65536
    states = Continuation(library,horizon)
    all_scores = states.apply(text,s,controls=True)
    assert states.storage < horizon*6+20000
    for name, observed in all_scores.items():
        other = Continuation(library,horizon,mode=name)
        torch.testing.assert_close(other.apply(text,s),observed,rtol=0,atol=0)
    # Three global policies and every assignment to the eight match bands.
    # Only likelihoods for the observed outcomes update these 259 weights.
    table = torch.tensor([[j>>k & 1 for k in range(8)] for j in range(256)])
    prior = torch.tensor([.5,.125,.125]+[.25/256]*256,dtype=torch.float64)
    w = prior.clone()
    p, left, right, mixture = [a.double().softmax(-1) for a in
        (s, all_scores["length"], all_scores["information"], all_scores["mixture"])]
    logcost = torch.zeros_like(w)
    actual = 0
    bands = set()
    for t in range(len(text)-1):
        end = t+1
        # Reconstruct the bounded candidate set by scanning text directly.
        best = 0
        if end>=5:
            def bucket(j):
                key = int.from_bytes(text[j-4:j],"big")
                return ((key * 0x9e3779b97f4a7c15) % (2**64) >> 32) % (horizon//4)
            candidates = [k for k in range(end-1,3,-1) if bucket(k)==bucket(end)]
            for j in candidates[:24]:
                for n in range(4,min(j,64)+1):
                    if text[j-n:j] != text[end-n:end]:
                        break
                    best = max(best,n)
        b = sum(best>n for n in [4,5,6,8,12,16,24])
        if best:
            bands.add(b)
        use = torch.cat((torch.tensor([0,1,2]),1+table[:,b]))
        coeff = torch.zeros(3,dtype=torch.double).scatter_add_(0,use,w)
        expected = coeff[0]*p[t] + coeff[1]*left[t] + coeff[2]*right[t]
        torch.testing.assert_close(mixture[t],expected,rtol=7e-5,atol=1e-6)
        y = text[end]
        observed = torch.stack([p[t,y],left[t,y],right[t,y]])[use]
        w *= observed
        w /= w.sum()
        actual -= mixture[t,y].log2()
        logcost -= observed.log2()
        assert actual <= (logcost-prior.log2()).min()+1e-3
    assert len(bands)==8
    torch.testing.assert_close(actual,-torch.logsumexp(prior.log()-math.log(2)*logcost,0)/math.log(2),
                               rtol=0,atol=1e-3)


@pytest.mark.parametrize("history,rolling",[(16,1),(19,7),(65,64),(256,128)])
def test_trial_restores_wrapped_indexes_banks_and_partial_chunks_after_exceptions(library,history,rolling):
    torch.manual_seed(240)
    model = ByteLM("recurrent_tree",32,2)
    args = dict(window=rolling,horizon=history,library=library,continuation="mixture",adapt=True)
    stream = Stream(model,**args)
    prior = b"echoes 007" * 9
    stream.feed(prior)
    ref = stream.fork()
    for tail in (b"echoes 014", b"\x00"*320 + prior, bytes(range(256)), b"echoes 007"*4):
        original = ref.fork().feed(tail,last=False)
        with stream.trial(len(tail)) as reserved:
            assert reserved > 0
            first = stream.feed(tail[:4],last=False)
            rest = stream.feed(tail[4:],last=False)
            torch.testing.assert_close(torch.cat((first,rest)),original,rtol=1e-5,atol=1e-5)
            with pytest.raises(ValueError,match="limit"):
                stream.feed(b"X")
            with pytest.raises(ValueError,match="Fork"):
                stream.fork()
            with pytest.raises(ValueError,match="non-nested"):
                with stream.trial(10):
                    pytest.fail("Nested a transaction")
        assert stream.memory.end == stream.continuation.end == len(prior)
        with pytest.raises(RuntimeError,match="cancelled"):
            with stream.trial(513):
                stream.feed(b"q"*513)
                raise RuntimeError("cancelled")
        torch.testing.assert_close(stream.states,ref.states)
        torch.testing.assert_close(stream.posterior.weights,ref.posterior.weights)
    torch.testing.assert_close(stream.feed(prior,last=False),ref.feed(prior,last=False),rtol=0,atol=0)
    with pytest.raises(ValueError,match="compiled"):
        with Stream(model).trial(1):
            pytest.fail("Expected a compiled reader")


def test_empty_trials_can_be_reused_with_no_new_state(library):
    net = ByteLM("recurrent_tree",32,2)
    stream = Stream(net,library=library,horizon=64,window=32)
    with stream.trial(64):
        stream.feed(b"abcdef"*10)
    assert stream.states is None and stream.memory.end==0
    with stream.trial(1):
        pass
    torch.testing.assert_close(stream.feed(b"abc123"),Stream(net).feed(b"abc123"))
