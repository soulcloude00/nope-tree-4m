"""The compact save is only sufficient for a fresh, marked cursor question."""
import os
import random

import pytest
import torch

from .model import ByteLM, READOUTS
from .prefix import CursorPrefix, _index, _tracking


@pytest.fixture(scope="module")
def library():
    path = os.environ.get("RECURRENT_INFERENCE")
    if not path:
        pytest.skip("Set RECURRENT_INFERENCE to the native library")
    return path


def trial(prefix,blocks):
    stream = prefix._stream
    with stream.trial(sum(map(len,blocks))):
        stream.continuation.start_prompt()
        return torch.cat([stream.feed(x,last=False) for x in blocks]),stream.states.clone()


@pytest.mark.parametrize("readout",READOUTS)
def test_exact_reopen_at_every_position_during_wraps_and_conflicting_cues(tmp_path,library,readout):
    torch.manual_seed(211)
    model = ByteLM("recurrent_tree",32,2,readout=readout).eval()
    history = b"history\0"+random.Random(313).randbytes(90)+b"xabc1xy"*10+b"xabc0023"*24
    path = tmp_path/"state.safetensors"
    opts = dict(horizon=len(history),window=61)
    original = CursorPrefix(model,library,history,**opts)
    n = original.save(path)
    assert 1920<n==path.stat().st_size<4096
    assert path.stat().st_mode&0o077==0
    with pytest.raises(FileExistsError):
        original.save(path)
    rebuilt = CursorPrefix(model,library,history,saved=path,**opts)
    assert original.index_bytes==rebuilt.index_bytes
    for question in (b"x",history[32:92],history[-188:-20],b"a"*512,b"\0\0"+bytes(range(256))):
        blocks = [question,b"x",b"abc",history,b"new ending!"]
        before,after = trial(original,blocks),trial(rebuilt,blocks)
        assert all(torch.equal(x,y) for x,y in zip(before,after,strict=True))
        expected = original.ask(question,16,certify=False)
        assert expected==rebuilt.ask(question,16)==rebuilt.ask(question,16,certify=False)
    assert rebuilt._stream.memory.end==rebuilt._stream.continuation.end==len(history)
    assert torch.equal(_tracking(original._stream.continuation),_tracking(rebuilt._stream.continuation))


@pytest.mark.parametrize("n",[1,2,3,4,5,7,11,16,24,63,2049,4398])
def test_partial_indexes_restore_pending_buckets_and_empty_banks(tmp_path,library,n):
    torch.manual_seed(101)
    model = ByteLM("recurrent_tree",32,1).eval()
    data = (bytes(range(16))*300)[:n]
    kw = dict(horizon=5000,window=48)
    a = CursorPrefix(model,library,data,**kw)
    p = tmp_path/"new"
    a.save(p)
    b = CursorPrefix(model,library,data,saved=p,**kw)
    blocks = [b"\0\1",bytes(range(16))*8,bytes(range(128))]
    assert torch.equal(trial(a,blocks)[0],trial(b,blocks)[0])


def test_damaged_or_incompatible_states_fail_before_answering(tmp_path,library):
    from safetensors.torch import save,load
    torch.manual_seed(313)
    model = ByteLM("recurrent_tree",32,1).eval()
    source = b"History of a private event."
    kw = dict(horizon=127,window=50)
    a = CursorPrefix(model,library,source,**kw)
    p = tmp_path/"save"
    a.save(p)
    raw = p.read_bytes()
    for bad in (raw[:-1],raw[:-1]+bytes([raw[-1]^1]),b"z"*8000,b"0"):
        p.write_bytes(bad)
        with pytest.raises(ValueError):
            CursorPrefix(model,library,source,saved=p,**kw)
    for key in ("digest","banks","state"):
        t = load(raw)
        t[key] = t[key].flatten()[:1]
        p.write_bytes(save(t))
        with pytest.raises(ValueError):
            CursorPrefix(model,library,source,saved=p,**kw)
    p.write_bytes(raw)
    for data,opt in ((source[:-1],kw),(source[::-1],kw),(source,kw|dict(window=32)),
                     (source,kw|dict(horizon=129))):
        with pytest.raises(ValueError,match="match"):
            CursorPrefix(model,library,data,saved=p,**opt)
    for data in ([4],b"",bytes(128)):
        with pytest.raises(ValueError):
            CursorPrefix(model,library,data,**kw)
    for q,n in ((b"",5),("test",3),(b"a",0),(b"a",True)):
        with pytest.raises(ValueError):
            a.ask(q,n)
    with a._stream.trial(5),pytest.raises(ValueError):
        a.save(tmp_path/"cannot-save")
    with torch.no_grad():
        model.token.weight[0,0] += .01
    with pytest.raises(ValueError,match="match"):
        CursorPrefix(model,library,source,saved=p,**kw)


def test_native_import_rejects_invalid_banks_and_initialized_streams(library):
    from .stream import Stream
    model = ByteLM("recurrent_tree",32,1).eval()
    opt = dict(horizon=64,window=20)
    first = CursorPrefix(model,library,b"hiya",**opt)
    banks = _tracking(first._stream.continuation)
    with pytest.raises(ValueError):
        _index(first._stream,b"more",banks)
    stream = Stream(model,library=library,native=True,continuation="cursor",**opt)
    for v in (-1.,.01,float("inf"),float("nan")):
        wrong = banks.clone()
        wrong[-1,-1] = v
        with pytest.raises(ValueError):
            _index(stream,b"valid",wrong)
    with pytest.raises(ValueError):
        _index(stream,b"Z"*65,banks)
    _index(stream,b"hiya",banks)
    assert stream.memory.end==stream.continuation.end==4


def test_saved_histories_reproduce_the_original_positions_answers_and_scores():
    from .summarize import summarize
    from .test_scaling import archive

    prior = archive("quotes")
    data = archive("reopen")
    scores = summarize(data)
    for key in ("history","checkpoint","threads","torch","seeds","bytes"):
        assert data["env"][key]==prior["env"][key]
    assert scores["positions"]==15864 and scores["answers"]==72
    assert scores["saved_bytes"]==3312
    expected = prior["rows"]
    trials = [trial for row in data["rows"] for trial in row["cases"]]
    for a,b in zip(expected,trials,strict=True):
        assert all(a[k]==b[k] for k in ("start","width","count"))
        assert a["ordinary"]["sha256"]==b["restored"]["sha256"]
    trials[0]["restored"]["scores"] = "0"*64
    with pytest.raises(ValueError,match="logits"):
        summarize(data)


def test_optional_partial_replay_keeps_all_literal_matches_separate_from_neural_state(tmp_path,library):
    torch.manual_seed(927)
    model = ByteLM("recurrent_tree",32,1).eval()
    cue = b"Please bring the original payment record for station 847922 from the service desk "
    data = cue+b"38293432"+random.Random(317).randbytes(6017)
    def start(**kw):
        return CursorPrefix(model,library,data,horizon=8192,**kw)
    full = start()
    full_weights = full._stream.states.clone()
    partial = start(neural_tail=0)
    assert partial.skipped==len(data) and partial._stream.states is None
    assert partial.ask(cue,8)==b"38293432"
    assert start(neural_tail=128).ask(cue,8)==b"38293432"
    for bad in (-1,1.,False):
        with pytest.raises(ValueError):
            start(neural_tail=bad)
    p = tmp_path/"prefix"
    with pytest.raises(ValueError,match="partial"):
        partial.save(p)
    full.save(p)
    with pytest.raises(ValueError,match="fresh"):
        start(neural_tail=10,saved=p)
    assert torch.equal(start(neural_tail=len(data))._stream.states,full_weights)
    assert torch.equal(full_weights,full._stream.states)


@pytest.mark.parametrize("suffix",["","11m"])
def test_faster_index_and_budgeted_first_opening_recheck_every_reference_answer(suffix):
    from .summarize import summarize
    from .test_scaling import archive

    quotes = archive("quotes")
    older,data = archive("reopen"+suffix),archive("opening"+suffix)
    summary = summarize(data)
    assert summarize(older)["positions"]==15864
    for key in ("history","threads","torch","seeds","bytes"):
        assert data["env"][key]==older["env"][key]==quotes["env"][key]
    assert data["env"]["checkpoint"]==older["env"]["checkpoint"]
    assert data["env"]["news"]==quotes["env"]["parts"][-1]["sha256"]
    assert data["env"]["news_offset"]==4_000_000-sum(p["bytes"] for p in quotes["env"]["parts"][:-1])
    tests = [c for row in older["rows"] for c in row["cases"]]
    for original,trial in zip(quotes["rows"],tests,strict=True):
        assert all(original[k]==trial[k] for k in ("start","width","count"))
    ref = [c["ordinary"]["sha256"] for c in tests]
    assert data["rows"][0]["quotes"]["answers"]==ref
    targets = [r["expected"] for r in quotes["rows"]]
    for run in data["rows"]:
        pred = run["quotes"]
        changes = [(x==y,z==y) for x,y,z in zip(ref,targets,pred["answers"],strict=True)]
        assert sum(b for _,b in changes)==pred["correct"]
        assert sum(a and not b for a,b in changes)==pred["lost"]
        assert sum(not a and b for a,b in changes)==pred["gained"]
    assert summary["full"]["correct"]==summary["2048"]["correct"]==60
    assert summary["2048"]["changed"]>0 and summary["2048"]["all"]["changed"]>0
    assert summary["saved"]["changed"]==0
    next(r for r in data["rows"] if r["method"]=="saved")["quotes"]["answers"][0] = "0"*64
    with pytest.raises(ValueError,match="identical"):
        summarize(data)
