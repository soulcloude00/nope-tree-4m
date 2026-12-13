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


def reference(text, scores, horizon, mode, origin=0):
    """Independent brute-force enumeration of earlier locations and all mixture experts."""
    p = scores.double().softmax(-1)
    output = p.clone()
    prior = torch.tensor([.5]+[.5/9]*9, dtype=torch.double)
    masses = torch.tensor((0, *CopyPosterior.MASSES), dtype=torch.double)[:,None]
    banks, hits, leader = {}, 0, None
    for stop in range(5,len(text)+1):
        start = max(0,stop-horizon)
        q = torch.zeros(256,dtype=torch.double)
        longest = 0
        key = int.from_bytes(text[stop-4:stop], "big")

        def bucket(k):
            return ((k * 0x9e3779b97f4a7c15) % (2**64) >> 32) % (horizon//4)

        locations = [j for j in range(stop-1,start+3,-1)
                     if bucket(key)==bucket(int.from_bytes(text[j-4:j], "big"))]
        if stop == origin+1:
            leader = None
        choices = locations[:24]
        if mode == "cursor" and leader and text[leader] == text[stop-1]:
            choices = [leader+1, *choices]
        leader = None
        for j in choices:
            if text[j-4:j] != text[stop-4:stop]:
                continue
            longest_here = max(k for k in range(4,min(j-start,64)+1)
                               if text[j-k:j] == text[stop-k:stop])
            if mode == "cursor":
                if stop > origin:
                    longest_here = min(longest_here,stop-origin)
                    if longest_here < 4:
                        continue
                # Re-read the entire matched substring, even for an advancing source.
                if (longest_here,j) > (longest,leader or 0):
                    longest, leader = longest_here,j
                continue
            longest = max(longest,longest_here)
            scale = 1.
            total = 0.
            for k in range(1,longest_here+1):
                observed = float(p[stop-k-1,text[stop-k]])
                scale *= .875 / max(observed, 1/256) if mode == "information" else 2
                if k >= 4:
                    total += scale
            q[text[j]] += math.sqrt(total/(stop-j))
        if not longest:
            continue
        hits += 1
        if mode == "cursor":
            q[text[leader]] = 1.
        q /= q.sum()
        t = stop-1
        # Resolve an exact tie by recency, as in the online implementation.
        best = text[leader] if mode == "cursor" else next(text[j] for j in locations[:24]
                    if text[j-4:j] == text[stop-4:stop] and q[text[j]] == q.max())
        depth = sum(longest>n for n in [4,5,6,8,12,16,24])
        conf = sum(float(p[t,best]) >= n for n in (1/64,1/4))
        bank = depth, conf, float(q[best]) >= .75
        w = banks.setdefault(bank,prior.clone())
        candidates = (1-masses)*p[t] + masses*q
        output[t] = w @ candidates
        if stop < len(text) and stop != origin:
            w *= candidates[:,text[stop]]
            w /= w.sum()
    assert hits > 5
    return output, len(banks)


@pytest.mark.parametrize("mode", ["information","length","cursor"])
@pytest.mark.parametrize("horizon",[5,19,89,8192])
def test_all_sparse_scores_against_brute_force_including_wraps_and_collisions(library, mode, horizon):
    text = b"a"*80 + (b"abc\x00xyzE" + b"abc\x00xyzz" + b"abc\x00xyq")*4 + bytes(range(16))*2
    gen = torch.Generator().manual_seed(221)
    s = torch.randn((len(text),512),generator=gen)[:,::2]
    s[:,97] += 3.
    s[:65,97] -= 5.
    before = s.clone()
    expected,bins = reference(text,s,horizon,mode)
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


def test_prompt_boundary_excludes_accidental_older_context_without_clearing_history(library):
    # The old answer has a longer global match. Within the question both
    # candidates match completely, so the later update should win.
    question = b"where was the bird "
    filler = b"end of a line\n"
    past = filler+question+b"A" + b"replacement section "+question+b"B" + filler
    text = past+question+b"B\n"*4
    s = torch.zeros(len(text),256)
    base = Continuation(library,8192,mode="cursor")
    base.apply(past,s[:len(past)])
    before = copy(base)
    assert before.apply(question,s[:len(question)])[-1].argmax() == ord("A")
    base.start_prompt(extend=False,adapt=False)
    moved = torch.cat([base.apply(bytes([c]), s[:1]) for c in text[len(past):]])
    assert moved[len(question)-1].argmax() == ord("B")
    assert torch.equal(moved[:3],s[:3])
    ref,_ = reference(text,s,8192,"cursor",origin=len(past))
    torch.testing.assert_close(moved.double().softmax(-1),ref[len(past):],rtol=3e-6,atol=1e-7)
    with pytest.raises(ValueError,match="cursor"):
        Continuation(library,256).start_prompt()


@pytest.mark.parametrize("tail,capped",[(bytes(range(128)), "B"), (b" which still has a shared description"*4," ")])
def test_advancing_verified_match_can_outgrow_the_initial_search_limit(library,tail,capped):
    # A periodic cue can even select an earlier position in the query itself.
    first, other = b"Old retrieval key: ", b"New unrelated key: "
    prefix = first+tail+b"A" + other+tail+b"B"
    question = first+tail
    base = Continuation(library,65536,mode="cursor")
    base.apply(prefix,torch.zeros(len(prefix),256))
    for extend,answer in ((False,capped),(True,"A")):
        branch = copy(base)
        branch.start_prompt(extend=extend,adapt=False)
        for start in range(0,len(question),11):
            piece = question[start:start+11]
            output = branch.apply(piece,torch.zeros(len(piece),256))
        assert output[-1].argmax() == ord(answer)


def test_generate_accepts_a_history_file_and_starts_matching_at_the_question(library,tmp_path):
    from .generate import generate
    model = ByteLM("recurrent_tree",32,2)
    with torch.no_grad():
        model.head.weight.zero_()  # uniform reference so a single match decides
    question = b"which symbol next "
    filler = b"older text\n"
    past = bytes(range(256))*9 + filler+question+b"X" + b"another text "+question+b"Y" + filler
    path = tmp_path/"history"
    path.write_bytes(past)
    kw = dict(count=1,temperature=0,library=library,continuation="cursor")
    assert generate(model,past+question,**kw) == b"X"
    assert generate(model,question,history=path,**kw) == b"Y"


def test_prompt_bank_is_a_one_bit_overlay_on_verified_streaming_predictions(library):
    prefix = b"prefix for the old record is "
    tail = bytes(range(100,211))
    history = prefix + tail + b"v" + prefix + tail + b"x07#"
    # Supply a wrong continuation to test loss and the end of the exact match.
    question = prefix+tail+b"z03 and no source remains"
    gen = torch.Generator().manual_seed(71)
    memory = Continuation(library,16384,mode="cursor")
    memory.apply(history, torch.randn(len(history),256,generator=gen))
    s = torch.randn(len(question),256,generator=gen)
    reference = copy(memory)
    reference.start_prompt(adapt=False)
    p = reference.apply(question,s).double().softmax(-1)
    memory.start_prompt()
    observed = torch.cat([memory.apply(question[i:i+11],s[i:i+11])
                          for i in range(0,len(question),11)]).double().softmax(-1)
    masses = torch.tensor((0.,*CopyPosterior.MASSES),dtype=torch.double)[:,None]
    w = torch.tensor([.5]+[.5/9]*9,dtype=torch.double)
    cost = 0.
    for i in range(1,len(question)):
        q = p[i-1]
        at = history.rfind(question[:i])
        if i>=4 and at>=0:
            full = (1-masses)*q
            full[:,history[at+i]] += masses[:,0]
            q = w @ full
            w *= full[:,question[i]]
            w /= w.sum()
        torch.testing.assert_close(observed[i-1],q,atol=2e-6,rtol=5e-5)
        cost += math.log2(p[i-1,question[i]] / observed[i-1,question[i]])
        assert cost <= 1+1e-4


def test_prompt_marker_is_local_to_a_stream_trial(library):
    torch.manual_seed(140)
    net = ByteLM("recurrent_tree",32,2)
    stream = Stream(net,library=library,horizon=128,window=32,continuation="cursor")
    stream.feed(b"a repeated line\n"*8)
    ref = stream.fork()
    tail = b"a repeated phrase" * 5
    with stream.trial(len(tail)):
        stream.continuation.start_prompt()
        stream.feed(tail)
    torch.testing.assert_close(stream.feed(tail,last=False),ref.feed(tail,last=False),atol=0,rtol=0)


def test_advancing_source_survives_crowding_and_stops_on_mismatch(library):
    key = b"unusual long prefix abcd"
    text = key + b"XYZ" + b"bcdXR" * 42 + key + b"X"
    s = torch.zeros(len(text),256)
    memory = Continuation(library,8192)
    out = memory.apply(text,s,controls=True)
    assert out["cursor"][-1,ord("Y")] > 0
    assert out["mixture"][-1,ord("Y")] == 0
    assert out["mixture"][-1,ord("R")] > 0
    after = memory.apply(b"!",s[:1],controls=True)
    assert torch.equal(after["cursor"],s[:1])
    ref,_ = reference(text,s,8192,"cursor")
    torch.testing.assert_close(out["cursor"].double().softmax(-1),ref,rtol=3e-6,atol=1e-7)


@pytest.mark.parametrize("mode", ["mixture","cursor"])
def test_no_future_leakage_independent_forks_and_extreme_probabilities(library,mode):
    torch.manual_seed(90)
    x = b"abcdeZ" * 70
    y = x[:82] + b"zzzzz" * 8
    s = torch.randn(len(x),256)
    s[:,90] -= 1500
    a,b = Continuation(library,128,mode=mode),Continuation(library,128,mode=mode)
    whole = a.apply(x,s)
    prefix = b.apply(y,s[:len(y)])
    assert torch.isfinite(whole).all()
    torch.testing.assert_close(whole[:82],prefix[:82],rtol=0,atol=0)
    net = ByteLM("recurrent_tree",32,2)
    for opts in (dict(adapt=True),dict(mix=True),{}):
        def stream():
            return Stream(net,window=16,horizon=128,library=library,continuation=mode,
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
@pytest.mark.parametrize("mode", ["mixture","cursor"])
def test_trial_restores_wrapped_indexes_banks_and_partial_chunks_after_exceptions(library,history,rolling,mode):
    torch.manual_seed(240)
    model = ByteLM("recurrent_tree",32,2)
    args = dict(window=rolling,horizon=history,library=library,continuation=mode,adapt=True)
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


def test_certified_completion_matches_all_logits_even_against_strong_counterpredictions(library):
    import random
    rng = random.Random(2111)
    seen = 0
    for i in range(60):
        width = (9,17,33,63,64,65,132,256)[i%8]
        count = (8,32,97)[i%3]
        question = rng.randbytes(width)
        answer = rng.randbytes(count)
        text = rng.randbytes(56)+question+rng.randbytes(count)+rng.randbytes(46)+question+answer
        horizon = len(text)+len(question)+count
        mem = Continuation(library,horizon,mode="cursor")
        assert mem.certified_tail(1) is None
        mem.apply(text,torch.zeros(len(text),256))
        mem.start_prompt()
        scores = mem.apply(question,torch.zeros(len(question),256))[-1]
        tail = mem.certified_tail(count)
        if tail is None:
            continue
        seen += 1
        assert mem.certified_tail(count)==tail==answer
        assert mem.end==len(text)+width
        assert int(scores.argmax())==answer[0]
        # The bound is independent of future network probabilities. Try
        # to make every other symbol the winner by an overwhelming margin.
        future = torch.full((count-1,256),-85.)
        for j,c in enumerate(answer[1:]):
            future[j,c^255] = 85.
        result = mem.apply(answer[:-1],future)
        assert bytes(result.argmax(1).tolist())==answer[1:]
    assert seen>=40


def test_certificate_respects_prompt_origin_source_end_and_ring_horizon(library):
    question = b"The designated key for the latest assembly number is "
    suffix = bytes(range(40))
    history = question+suffix
    horizon = len(history)+len(question)+3
    mem = Continuation(library,horizon,mode="cursor")
    mem.apply(history,torch.zeros(len(history),256))
    old = copy(mem)
    mem.start_prompt()
    mem.apply(question,torch.zeros(len(question),256))
    assert mem.certified_tail(4)==suffix[:4]
    assert mem.certified_tail(5) is None
    assert mem.certified_tail(2**32-1) is None
    for n in (0,-1,2**32,False):
        with pytest.raises(ValueError):
            mem.certified_tail(n)
    old.start_prompt(adapt=False)
    old.apply(question,torch.zeros(len(question),256))
    assert old.certified_tail(1) is None
    full = Continuation(library,4096,mode="cursor")
    full.apply(history,torch.zeros(len(history),256))
    full.start_prompt()
    full.apply(question,torch.zeros(len(question),256))
    assert full.certified_tail(40)==suffix
    assert full.certified_tail(41) is None
    full.apply(b"x",torch.zeros(1,256))
    assert full.certified_tail(1) is None


def test_shortcut_refuses_ambiguous_evicted_sources_and_caps(library):
    question = b"This is a long and unambiguous record heading ABcd"
    history = question+b"0123456789"+b"xABcd!"*60
    cursor = Continuation(library,4096,mode="cursor")
    cursor.apply(history,torch.zeros(len(history),256))
    cursor.start_prompt()
    cursor.apply(question,torch.zeros(len(question),256))
    # The cursor has a valid source, but 24 probes cannot establish uniqueness.
    assert cursor.certified_tail(1)==b"0"
    assert cursor.certified_tail(2) is None
    capped = Continuation(library,4096,mode="cursor")
    capped.apply(history,torch.zeros(len(history),256))
    capped.start_prompt(extend=False)
    capped.apply(question[:-4],torch.zeros(len(question)-4,256))
    assert capped.certified_tail(64) is None


def test_generator_fast_exit_matches_normal_execution_and_refuses_sampling(library,tmp_path):
    from .generate import generate
    torch.manual_seed(101)
    model = ByteLM("recurrent_tree",32,1).eval()
    cue = b"Identifier for a long record with a definite and verifiable beginning "
    expected = b"0123456789ab"*4
    log = tmp_path/"log"
    log.write_bytes(cue+expected)
    args = dict(temperature=0,library=library,continuation="cursor",history=log)
    whole = generate(model,cue,len(expected),**args)
    calls = []
    handle = model.head.register_forward_hook(lambda *a:calls.append(1))
    try:
        fast = generate(model,cue,len(expected),certify=True,**args)
    finally:
        handle.remove()
    assert whole==fast==expected and len(calls)<len(expected)+1
    for change in (dict(temperature=.5),dict(continuation="mixture"),dict(history=None)):
        with pytest.raises(ValueError,match="greedy"):
            generate(model,cue,8,certify=True,**(args|change))
