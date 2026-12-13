"""Check posterior evidence against explicit normalized experts and sequential updates."""
import math
import torch
import pytest

from .memory import rolling
from .model import ByteLM
from .posterior import CopyPosterior
from .stream import Stream, mix_successor


def nll(scores, targets):
    lp = scores.double().log_softmax(-1)
    return -lp.gather(1,targets[:,None]).sum()/math.log(2)


def test_single_bin_equals_bayesian_mixture_of_full_sequence_probabilities():
    ids = torch.tensor([42,3,3,3,7,9,3,5,3,1,3,3])
    # Verify all but the last prediction, which has no observed outcome yet.
    scores = torch.zeros(len(ids),256,dtype=torch.double)
    candidate = torch.full_like(ids,3)
    zero = torch.zeros_like(ids)
    reads = (candidate,zero+2,zero,zero.float())
    post = CopyPosterior()
    original = scores.clone()
    result = post.apply(scores,ids,reads)
    assert torch.equal(scores,original)
    experts = []
    for tilt in post.TILTS:
        z = scores.clone()
        z[:,3] += tilt
        experts.append(z.softmax(-1))
    for mass in post.MASSES:
        p = (1-mass)*scores.softmax(-1)
        p[:,3] += mass
        experts.append(p)
    expected = torch.stack(experts)
    weights = torch.full((len(expected),), .5/(len(expected)-1),dtype=torch.double)
    weights[0] = .5
    seq = torch.zeros_like(weights)
    for t,p in enumerate(result.softmax(-1)):
        torch.testing.assert_close(p, (weights @ expected[:,t]),atol=1e-12,rtol=1e-12)
        if t+1 < len(ids):
            prob = expected[:,t,ids[t+1]]
            weights *= prob
            weights /= weights.sum()
            seq -= prob.log2()
    total = nll(result[:-1],ids[1:])
    assert total <= seq[0]+1+1e-9
    assert total <= seq.min()+math.log2(2*(len(expected)-1))+1e-9


def test_online_batch_prefix_equivalence_and_fixed_policy_bound():
    torch.manual_seed(605)
    ids = torch.randint(50,54,(1001,))
    ids[370:560] = ids[:190]
    scores = torch.randn(len(ids),256,dtype=torch.double)
    reads = tuple(x[0] for x in rolling(ids[None],window=64,policy="phrase8_16"))
    assert (reads[3] == .5).any()
    whole = CopyPosterior()
    result = whole.apply(scores,ids,reads)
    split = CopyPosterior()
    pieces = []
    for a,b in zip([0,1,3,218,346,378,379,565],[1,3,218,346,378,379,565,len(ids)]):
        pieces.append(split.apply(scores[a:b],ids[a:b],tuple(x[a:b] for x in reads)))
    torch.testing.assert_close(torch.cat(pieces),result,atol=1e-10,rtol=1e-10)
    torch.testing.assert_close(split.weights,whole.weights)
    fixed = mix_successor(scores,*reads[2:])
    cost = nll(result[:-1],ids[1:])
    assert cost <= nll(scores[:-1],ids[1:]) + whole.BINS + 1e-9
    assert cost <= nll(fixed[:-1],ids[1:]) + whole.BINS*math.log2(2*(len(whole.TILTS)+len(whole.MASSES)-1))
    # Later targets and scores cannot affect any earlier decision.
    altered = ids.clone()
    altered[415:] = 250
    later = scores.clone()
    later[415:] = -17
    rerun = CopyPosterior().apply(later,altered,tuple(x[0] for x in rolling(
        altered[None],window=64,policy="phrase8_16")))
    torch.testing.assert_close(result[:415],rerun[:415],atol=1e-12,rtol=1e-12)


def test_adaptive_stream_uses_observed_next_byte_and_forks_independently():
    torch.manual_seed(143)
    net = ByteLM("recurrent_tree",32,2).eval()
    stream = Stream(net,adapt=True)
    base = b"abc123"*5
    stream.feed(base)
    assert stream.posterior.pending is not None
    with pytest.raises(ValueError,match="fixed or adaptive"):
        stream.feed(b"x",mix=True)
    for branch,data in ((stream.fork(),b"a"),(stream.fork(),b"x"),(stream,b"b12abc")):
        actual = branch.feed(data,last=False)
        expect = Stream(net,adapt=True).feed(base+data,last=False)
        torch.testing.assert_close(actual,expect[-len(data):],atol=1e-5,rtol=1e-5)
