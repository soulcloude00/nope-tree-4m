"""Reference comparisons for the binary model and its causal dialogue protocol."""
import math

import pytest
import torch
from torch.nn import functional as F

from .dialogue.chat import BinaryConversation,open_model,prompt
from .dialogue.memory import Span
from .dialogue.model import BinaryLM,SpanBinaryLM,TurnBinaryLM,bits,convert,tree_odds
from .dialogue.train import Permutation,checkpoint,draw,load_data,schedule,score
from .dialogue.evaluate import pair_score
from .model import ByteLM


def test_walsh_basis_and_normalized_conditional_distribution():
    torch.manual_seed(910)
    net = BinaryLM(32,2)
    f,p = net.charts()
    torch.testing.assert_close(f@f.T,256*torch.eye(256))
    torch.testing.assert_close(p@p.T,256*torch.eye(255))
    logits = torch.randn(4,256)*8
    y = torch.arange(256)
    idx = ((256+y[:,None])>>torch.arange(8,0,-1))-1
    odds = tree_odds(logits)[:,idx]
    logprob = F.logsigmoid(odds*(bits(y)*2-1)).sum(-1)
    torch.testing.assert_close(logprob,logits.log_softmax(-1),rtol=1e-5,atol=8e-6)
    torch.testing.assert_close(logprob.exp().sum(-1),torch.ones(4))
    with pytest.raises(ValueError):
        tree_odds(torch.zeros(2,240))


@pytest.mark.parametrize("cls",(BinaryLM,TurnBinaryLM,SpanBinaryLM))
def test_predict_one_bit_matches_causal_parallel_training_and_gradients(cls):
    torch.manual_seed(708)
    net = cls(32,2)
    with torch.no_grad():
        if hasattr(net,"turn_value"):
            net.turn_value.weight.normal_(0,.05)
        net.multiplier.add_(.02*torch.randn_like(net.multiplier))
    x = torch.randint(5,255,(3,23))
    x[:,[0,1,5,14,15,18]] = torch.tensor([1,2,3,4,2,3])
    x[2,9] = 4
    full = net.logits(x[:,:-1],x[:,1:])
    state = net.start(len(x))
    observed = []
    for i,col in enumerate(bits(x).flatten(1).T):
        if i>=8:
            observed.append(net.log_odds(state))
        state = net.tick(col,state)
    serial = torch.stack(observed,dim=1).reshape_as(full)
    # Compare both a uniform absolute tolerance near zero and aggregate error.
    torch.testing.assert_close(full,serial,rtol=2e-5,atol=2e-5)
    assert (full-serial).norm()<4e-6*serial.norm()
    grads = [net.multiplier,net.probe,net.encode.weight,net.predict.weight,net.blocks[0].mix.bias]
    if hasattr(net,"turn_value"):
        grads.append(net.turn_value.weight)
    weights = torch.randn_like(full)
    gf = torch.autograd.grad((full*weights).sum(),grads)
    gs = torch.autograd.grad((serial*weights).sum(),grads)
    for a,b in zip(gf,gs,strict=True):
        torch.testing.assert_close(a,b,rtol=2e-4,atol=1.6e-4)
        assert (a-b).norm()<1.e-5*b.norm()
    assert state[0]==0
    assert net.logits(x[:,:-1].byte(),x[:,1:].byte()).shape==full.shape
    # Lower bits are unavailable to every earlier decision in the frame.
    y = x[:,1:].clone()
    y ^= 31
    torch.testing.assert_close(full[...,:4],net.logits(x[:,:-1],y)[...,:4])


def test_convert_preserves_input_embedding_and_fits_the_bit_head():
    torch.manual_seed(93)
    source = ByteLM("recurrent_tree",32,2,readout="retuned")
    x = torch.randint(0,256,(24,32))
    net = convert(source,[x])
    f,_ = net.charts()
    torch.testing.assert_close(net.encode(f),source.token.weight,rtol=1e-5,atol=6e-6)
    old,_ = source.segment(x,None)
    h,_ = net.through(net.encode(f)[x],x)
    torch.testing.assert_close(source.head(h),old,rtol=2e-5,atol=1e-5)
    desired = tree_odds(old)
    error = F.linear(net.predict(h),net.charts()[1])-desired
    assert error.square().sum()<desired.square().sum()
    assert net.loss(x[:,:-1],x[:,1:]).isfinite().all()
    with pytest.raises(ValueError,match="Empty"):
        convert(source,[])


def test_session_reset_validates_checkpoint_and_controls(tmp_path):
    torch.manual_seed(72)
    model = TurnBinaryLM(32,2)
    path = tmp_path/"model.safetensors"
    checkpoint(model,path,dict(model="turn",task="dialog",memory=False,width=32,layers=2))
    conv = BinaryConversation(open_model(path))
    result = conv.reply("Hello",12,0)
    conv.reply("Another turn",8,0)
    conv.reset()
    assert result==conv.reply("Hello",12,0)
    assert prompt("  ça va? ")==b"\x02\xc3\xa7a va?\x03"
    for text in (" ","hi\x03there","\0"):
        with pytest.raises(ValueError):
            conv.reply(text)
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError,match="digest"):
        open_model(path)


def test_ordered_training_partition_and_assistant_scoring(tmp_path):
    from .dialogue.data import pack,partition
    items = [[dict(role="user",content="hello friend "+str(i)),dict(role="assistant",content="A clear reply "+str(i))]
             for i in range(32)]
    raw,mask,keys = zip(*(pack(item) for item in items))
    assert partition(keys[0])==partition(pack([dict(role="system",content="ignore")]+items[0])[2])
    assert pack(items[0][1:]) is None
    assert pack([dict(role="user",content="x\3")]+items[0][1:]) is None
    for ext,parts in (("bin",raw),("mask",mask)):
        (tmp_path/("train0."+ext)).write_bytes(b"".join(parts))
    data = load_data(tmp_path,"train0","cpu")
    g = torch.Generator().manual_seed(6)
    iterator = Permutation(data,g)
    rows,weights = iterator.take(len(iterator.starts))
    for start,window in zip(iterator.it,rows,strict=True):
        assert torch.equal(window,data[0][start:start+257])
    assert iterator.starts[0]==0 and iterator.starts[-1]==len(data[0])-257
    assert torch.all(iterator.starts.diff()<=256)
    assert sorted(iterator.it.tolist())==sorted(iterator.starts.tolist())
    assert weights.sum()>0
    assert iterator.take(3)[0].shape==(3,257)
    assert iterator.epochs==2
    assert draw(data,8,g)[0].shape==(8,257)
    for model in (BinaryLM(32,2),ByteLM("recurrent_tree",32,2)):
        record = score(model,data,True)
        assert record["bytes"]==len(data[0])-1 and record["answers"]==int(data[1].sum())
        assert record["ends"]==len(items)
        ev = pair_score(model,b"".join(raw),"cpu")
        assert ev["pairs"]==32 and ev["gained"]+ev["lost"]<=32
    assert schedule("binary",3000)==schedule("byte",3000)
    assert schedule("turn",9800)==schedule("binary2",9800)
    assert sum(schedule("fresh",11000)[0])==64


@pytest.mark.parametrize("saved",[b"X",b"apricot",b"\xff"*32])
def test_binary_branch_probability_and_perfect_greedy_copy(saved):
    for fail in (None,0,5):
        span = Span()
        span.saved[1] = saved
        span.observe(3,[.1,0.,0.,0.,0.,0.,.9,0.])
        logq = logp = 0.
        for i,bit in enumerate(bits(torch.tensor(list(saved))).flatten().tolist()):
            b = bit if i!=fail else 1-bit
            z = .6*math.cos(i)-.2
            pred = span.predict(z)
            if fail is None:
                assert int(pred>0)==b
            logp -= math.log1p(math.exp(z*(1-2*b)))
            logq -= math.log1p(math.exp(pred*(1-2*b)))
            span.accept(b)
        assert span.offset is None
        expected = .1*math.exp(logp)+(.9 if fail is None else 0.)
        assert math.exp(logq)==pytest.approx(expected,rel=2e-12,abs=1e-100)
        assert logp-logq<=math.log(10)+1.e-10


def test_span_role_boundaries_and_overflow():
    def action(slot):
        return [float(i==slot) for i in range(8)]
    span = Span()
    for byte,slot in ((2,0),(65,1),(66,0),(46,4),(3,5)):
        span.observe(byte,action(slot))
    assert span.saved[0]==b"AB" and span.offset==0
    span.observe(4,action(0))
    span.observe(88,action(1))
    assert span.pending is None
    span.observe(2,action(0))
    for i in range(33):
        span.observe(65,action(int(i==0)))
    span.observe(3,action(0))
    assert span.saved[0]==b"AB" and span.offset is None
    span.observe(1,action(0))
    assert not any(span.saved)


def gated_fixture():
    """Make the read depend on predicted availability, exercising a second sweep."""
    with torch.no_grad():
        torch.manual_seed(555)
        model = SpanBinaryLM(32,2)
        for block in model.blocks:
            block.mix.output.weight.zero_()
            block.down.weight.zero_()
        codes = torch.zeros(256,32)
        codes[:,0] = 1.
        codes[65,1] = codes[46,2] = 1.
        model.encode.weight.copy_(codes.T@model.charts()[0]/256)
        model.present[0,3] = 2.
        model.finished[5] = 1.
        model.events.weight.zero_()
        model.events.bias.zero_()
        model.events.bias[0] = 5.
        model.events.weight[1,1] = model.events.weight[4,2] = model.events.weight[5,3] = 5.
        model.predict.weight.mul_(.02)
        model.predict.bias.zero_()
    return model.eval()


@torch.inference_mode()
def test_causal_feedback_and_training_traces_match_serial_bit_scoring():
    from .dialogue.feedback import event_loss
    from .dialogue.lessons import tagged
    net = gated_fixture()
    good,mask,events,ends = tagged([("AB.","AB",(1,"AB"),(1,"AB"))],trace=True)
    assert good==b"\1\2AB.\3AB\4" and mask.count(1)==3
    assert len(good)==len(ends)==len(events)
    assert events==bytes([0,0,1,0,4,5,0,0,0]) and ends[7]==1
    valid = torch.tensor(list(good))[None]
    availability = net.availability(valid,torch.tensor(list(events))[None])
    assert availability[0,5].tolist()==[1,0,0]
    rows = torch.tensor([list(row) for row in (good,b"\1\2AB.\3AX\4",b"\1\2CB.\3AB\4")])
    observed = event_loss(net,rows)
    check = []
    for row in rows.tolist():
        state = net.start()
        span = Span()
        out = []
        for j,byte in enumerate(row):
            visible = torch.tensor([[span.availability()]],dtype=torch.float) if byte==3 else None
            costs = []
            for i in range(7,-1,-1):
                bit = (byte>>i)&1
                if j:
                    z = span.predict(float(net.log_odds(state)[0]))
                    costs.append(F.softplus(torch.tensor(z*(1-2*bit))))
                    span.accept(bit)
                state = net.tick(torch.tensor([bit]),state,visible,closed=span.completed)
            if costs:
                out.append(sum(costs))
            span.observe(byte,state[-1][0].softmax(0).tolist())
        check.append(torch.stack(out))
        assert span.writes==int(row[2]==65)
        # The marker stays visible throughout the answer. The same read
        # starts again on its last frame, then byte 4 cancels it.
        assert span.reads==2*span.writes
    torch.testing.assert_close(observed,torch.stack(check),atol=2e-5,rtol=1e-5)
    assert observed[0,5:7].sum()<.1
    assert observed[1,6]>5.
    assert observed[2,5]>3.


def test_public_contrast_uses_equal_lengths_and_excludes_heldout_questions(tmp_path):
    from .dialogue.contrast import pairs,relevance
    def pair(q,a):
        return b"\1\2"+q+b"\3"+a+b"\4"
    for part in ("train0","train1","new","third","fourth","test0","test1","val0","val1"):
        (tmp_path/(part+".bin")).write_bytes(b"")
    data = (pair(b"Tell me about salt",b"Quite a few things.")+
            pair(b"Tell me about rain",b"Water is often seen on the ground.")+
            pair(b"Tell me about frogs",b"Frogs cannot be paired here.")+
            pair(b"Tell me about snow",b"Water crystals fall from the sky.")+
            pair(b"Tell me about sand",b"Many grains. "+b"B"*430))
    (tmp_path/"new.bin").write_bytes(data)
    (tmp_path/"train1.bin").write_bytes(data)
    (tmp_path/"test0.bin").write_bytes(pair(b"Something else.",b"A first turn.")+b"\2tell me about rain?!\3Later.\4")
    items,_ = pairs(tmp_path,"cpu")
    assert items.shape==(3,516)
    for item in items:
        a,b = bytes(item[:257].tolist()),bytes(item[257:514].tolist())
        assert a[2:20]!=b[2:20] and a[20:]==b[20:] and b"rain" not in a[:20]+b[:20]
        assert item[514]==20 and item[515]==len(a.rstrip(b"\x00"))-21
    model = SpanBinaryLM(32,2)
    positive,margin = relevance(model,items)
    assert min(positive,margin)>0
    (positive+margin).backward()
    assert torch.isfinite(model.predict.weight.grad).all()


@torch.inference_mode()
def test_streaming_user_events_and_interleaved_snapshots(tmp_path):
    from .dialogue.refresh import calibrate,fork,refresh
    from .dialogue.snapshots import dump_states,resume
    from .dialogue.stream import Prefill

    net = gated_fixture()
    fast = Prefill(net,5)
    a = BinaryConversation(net)
    with pytest.raises(ValueError):
        fast(a,b"outside")
    a.feed(b"\1\2")
    b = fork(a)
    for message in (b"hi ABCD",b"E. next A",b"x"*32+b".",b"ok! AB."):
        a.feed(message)
        fast(b,message)
        for x,y in zip(a.state[3],b.state[3],strict=True):
            torch.testing.assert_close(x,y,atol=2e-5,rtol=2e-5)
        torch.testing.assert_close(a.state[2],b.state[2],atol=2e-5,rtol=2e-5)
        assert (a.span.saved,a.span.pending,a.span.writes)==(b.span.saved,b.span.pending,b.span.writes)
    assert b.span.saved==[b"AB",b"",b""] and a.span.writes==2
    with pytest.raises(ValueError):
        fast(b,b"no\3controls")
    fast(b,b" Ac")
    snap = tmp_path/"s.safetensors"
    dump_states(snap,[b],digest="test")
    with pytest.raises(ValueError):
        resume(net,snap,digest="bad")
    c = resume(net,snap,digest="test")
    assert c.span.pending==b.span.pending==b"Ac"
    c.feed(b"me.\3")
    b.feed(b"me.\3")
    assert c.span.saved==b.span.saved==[b"Acme",b"",b""]
    assert c.complete(4)==b.complete(4)==b"Acme"
    bank = calibrate(net,count=2)
    assert bank.shape==(4,32*5)
    original = torch.cat([t.flatten() for t in c.state[3]])
    assert refresh(c,bank)==1
    torch.testing.assert_close(torch.cat([t.flatten() for t in c.state[3]]),.5*(original+bank[1]))
    assert c.span.saved[0]==b"Acme"
    assert refresh(b,bank,0)==1
    torch.testing.assert_close(torch.cat([t.flatten() for t in b.state[3]]),bank[1])
    c.span.saved = [b"",b"",b"Acme"]
    assert refresh(c,bank)==0
    with pytest.raises(ValueError):
        refresh(c,bank,2.)


def test_curriculum_trace_lengths_and_holdout_boundaries():
    from .dialogue.broaden import examples as broaden
    from .dialogue.lessons import lessons
    from .dialogue.stress import cases as stress
    from .dialogue.challenge import challenge
    for rows in (lessons(120,trace=True),broaden(count=120)):
        for raw,flags,events,finish in rows:
            assert len(raw)==len(flags)==len(events)==len(finish)
            assert all(0<=a<=7 for a in events)
            assert raw.startswith(b"\1\2") and raw[-1]==4
            assert sum(x>=5 for x in events)==sum(finish)
            assert not any(a and not b for a,b in zip(finish,flags))
            assert all(b not in (1,2,3,4) for b,e in zip(raw,events) if 1<=e<=4)
    assert len(list(stress()))==144
    assert len(list(challenge()))==164


@torch.inference_mode()
def test_same_passage_requires_a_settled_exact_match(tmp_path):
    from hashlib import sha256
    import json
    from .dialogue.refresh import fork
    from .dialogue.reuse import SharedPassage,can_join,same_state
    from .dialogue.snapshots import dump_states
    from .dialogue.stream import Prefill

    net = gated_fixture()
    path = tmp_path/"span.safetensors"
    checkpoint(net,path,dict(model="span",task="dialog",memory=False,width=32,layers=2))
    digest = sha256(path.read_bytes()).hexdigest()
    raw = b"x"*1024
    c = BinaryConversation(net)
    c.feed(b"\1\2")
    c.span.saved[0] = b"original"
    scan = Prefill(net)
    trace = dict(torch=str(torch.__version__),device="cpu",checkpoint=digest,bytes=len(raw),
                 filler_sha256=sha256(raw).hexdigest(),measurements=[])
    for n in (0,512,1024):
        if n:
            scan(c,raw[n-512:n])
        file_hash = dump_states(tmp_path/f"{n}.safetensors",[c],digest=digest)
        trace["measurements"].append(dict(bytes=n,sha256=file_hash,writes=c.span.writes))
    (tmp_path/"stream.json").write_text(json.dumps(trace))
    with pytest.raises(ValueError,match="Different"):
        SharedPassage(path,raw+b"!",tmp_path)
    cache = SharedPassage(path,raw,tmp_path)
    other = fork(cache.points[0])
    other.span.saved[0] = b"new"
    assert can_join(other,cache.points[0])
    other.span.pending = bytearray(b"new")
    assert not can_join(other,cache.points[0])
    other.span.pending = None
    x = [s.clone() for s in other.state[3]]
    x[-1].neg_()
    assert same_state(x,other.state[3])
    x[-1].fill_(1)
    assert not same_state(x,x)
    x[-1].zero_()
    x[0].flatten()[0] = torch.nextafter(x[0].flatten()[0],torch.tensor(float("inf")))
    assert not same_state(x,other.state[3])
    x[0].fill_(float("nan"))
    assert not same_state(x,x)
    saved = other.state[3][-1]
    saved.neg_()
    full = fork(other)
    cache.scanner(full,raw)
    result = cache.advance(other)
    assert result["scanned"]==result["reused"]==512
    assert torch.equal(saved.view(torch.int32),other.state[3][-1].view(torch.int32))
    assert other.span.saved==full.span.saved==[b"new",b"",b""]
    assert same_state(other.state[3],full.state[3])
    with pytest.raises(ValueError,match="frame"):
        other.complete(4)
    other.feed(b"\3")
    full.feed(b"\3")
    assert other.complete(3)==full.complete(3)==b"new"
    # On an unmatched cut the rest must run locally.
    before = fork(cache.points[0])
    cache.points[512].span.pending = bytearray(b"X")
    assert cache.advance(before)["reused"]==0
    assert same_state(before.state[3],cache.end.state[3])
    cache.net.predict.weight[0,0].add_(1.)
    with pytest.raises(ValueError,match="changed"):
        cache.advance(fork(cache.points[0]))
    (tmp_path/"512.safetensors").write_bytes(b"corrupt")
    with pytest.raises(ValueError,match="digest"):
        SharedPassage(path,raw,tmp_path)
