"""Numerical and API checks for the optional CBLAS evaluator."""
import os

import pytest
import torch

from .inference import Native
from .model import ByteLM, READOUTS
from .stream import Stream


@pytest.fixture(scope="module")
def library():
    path = os.environ.get("RECURRENT_INFERENCE")
    if not path:
        pytest.skip("Set RECURRENT_INFERENCE to the library with inference.cpp")
    return path


@pytest.mark.parametrize("readout", READOUTS)
def test_native_probabilities_states_and_arbitrary_chunk_boundaries(library,readout):
    torch.manual_seed(313)
    model = ByteLM("recurrent_tree",64,3,readout=readout).eval()
    data = b"alpha and omega " + bytes(range(256))*2 + b"alpha and omega " + b"a"*48
    kw = dict(library=library,horizon=512,window=64)
    fast,torch_ref = Stream(model,native=True,**kw), Stream(model,**kw)
    start = 0
    for stop in (1,18,47,256,257,530,len(data)):
        x = data[start:stop]
        last = len(x)==1 or stop==47
        expected = torch_ref.feed(x,last=last)
        actual = fast.feed(x,last=last)
        torch.testing.assert_close(actual,expected,rtol=3e-5,atol=2e-5)
        torch.testing.assert_close(fast.states,torch.cat(torch_ref.states),rtol=3e-5,atol=2e-5)
        start = stop


@pytest.mark.parametrize("adaptive,mode,mix",[(False,None,True),(True,None,False),
                                             (True,"mixture",False),(False,"cursor",False)])
def test_combined_policies_retain_independent_state_and_restore_after_trial(library,adaptive,mode,mix):
    torch.manual_seed(906)
    model = ByteLM("recurrent_tree",32,2).eval()
    kw = dict(library=library,window=32,horizon=512,continuation=mode,adapt=adaptive)
    fast,ref = Stream(model,native=True,**kw),Stream(model,**kw)
    line = b"The named source is found at "
    text = line+b"1234. "+line+b"0190."
    a,b = fast.feed(text,mix=mix),ref.feed(text,mix=mix)
    torch.testing.assert_close(a,b,rtol=3e-5,atol=2e-5)
    old = fast.states.clone()
    branch = fast.fork()
    with fast.trial(len(line)):
        if mode=="cursor":
            for s in (fast,ref,branch):
                s.continuation.start_prompt()
        y = fast.feed(line,last=False,mix=mix)
        torch.testing.assert_close(branch.feed(line,last=False,mix=mix),y,atol=0,rtol=0)
        torch.testing.assert_close(ref.feed(line,last=False,mix=mix),y,rtol=5e-5,atol=3e-5)
    assert torch.equal(old,fast.states) and fast.memory.end==len(text)


def test_long_input_and_shape_checks_prevent_invalid_native_calls(library):
    torch.manual_seed(42)
    model = ByteLM("recurrent_tree",32,1).eval()
    kw = dict(library=library,window=32,horizon=512,native=True)
    data = b"pattern "*610
    stream = Stream(model,**kw)
    with pytest.raises(ValueError,match="boolean"):
        stream.feed(b"abc",last=2)
    assert stream.memory.end == 0 and stream.states is None
    all_scores = stream.feed(data,last=False)
    one = Stream(model,**kw).feed(data)
    torch.testing.assert_close(all_scores[-1],one)
    engine = stream.engine
    valid = torch.zeros(4,1,2,dtype=torch.uint8)
    with pytest.raises(ValueError,match="state"):
        engine.segment(b"ab",valid,torch.zeros(1,16),True)
    with pytest.raises(ValueError,match="byte segment"):
        engine.segment(b"ab",valid[:2],None,True)
    valid[1,0,1] = 190
    with pytest.raises(ValueError,match="packed"):
        engine.segment(b"ab",valid,None,True)
    with pytest.raises(ValueError,match="FP32"):
        Native(model.double(),library)
    with pytest.raises(ValueError,match="single-rate"):
        Native(ByteLM("transformer_tree"),library)


def test_benchmark_keeps_input_pairs_disjoint_and_restores_thread_settings(library):
    from pathlib import Path
    from .latency import compare, single_thread, windows
    from .summarize import summarize

    with pytest.raises(ValueError,match="even"):
        windows(30,10,3)
    with pytest.raises(ValueError,match="disjoint"):
        windows(29,10,2)
    raw = bytes(range(256))*2
    before = torch.get_num_threads()
    with single_thread(Path(library)) as threads:
        model = ByteLM("recurrent_tree",32,1).eval()
        spec = dict(prefix=32,steps=8,repeats=4)
        trials = compare(model,library,raw,chunk=11,horizon=2048,**spec)
    assert torch.get_num_threads()==before
    data = dict(env=dict(task="latency",seeds=[37],corpus={"bytes":len(raw)},threads=threads,**spec),
                rows=[dict(parameters=123,readout="silu",checkpoint="0"*64,trials=trials)])
    stats = summarize(data)["123/silu"]
    assert stats["prefix"]["total"] == 128 and stats["tail"]["total"] == 32
    assert stats["tail"]["max_logit_error"]<.0001
    trials[0]["native_first"]=False
    with pytest.raises(ValueError,match="order"):
        summarize(data)
