"""Small CPU controls for growth and raw next-bit training."""
from hashlib import sha256
import json

import pytest
import torch

from .dialogue.model import SpanBinaryLM,load_binary
from .pretrain.data import materialize,partition
from .pretrain.grow import grow,check
from .pretrain.train import configure,measure,raw_loss,read,save


def test_unlabeled_splits_are_document_disjoint_and_digest_checked(tmp_path):
    pool = {part:[] for part in ("train","validation","test")}
    for i in range(10000):
        s = f"Document {i} "+("x"*160)
        pool[partition(sha256(s.encode()).digest())].append(s)
    rows = [None,"abc","\x01"+"A"*200]
    for g in pool.values():
        rows.extend((g[0],g[0],g[1]))
    portions = materialize(rows,tmp_path,train=256,evaluation=256)
    assert all(p["documents"]==2 and p["bytes"]==257 for p in portions.values())
    (tmp_path/"corpus.json").write_text(json.dumps(dict(splits=portions)))
    data,info = read(tmp_path,"cpu")
    for name,tensor in data.items():
        assert bytes(tensor.tolist()).startswith((pool[name][0]+"\n\n"+pool[name][1][:25]).encode())
    (tmp_path/"test.bin").write_bytes(b"X"*257)
    with pytest.raises(ValueError):
        read(tmp_path,"cpu")
    with pytest.raises(ValueError):
        materialize(rows[:2],tmp_path,train=256,evaluation=256)


def test_expansion_preserves_gate_order_and_trains_every_added_block(tmp_path):
    torch.manual_seed(54)
    first = SpanBinaryLM(32,2)
    with torch.no_grad():
        first.turn_value.weight.normal_(0,.03)
        first.present.normal_(0,.05)
        first.finished.normal_(0,.04)
    new = grow(first,width=96,layers=6)
    audit = check(first,new)
    assert max(r["relative"] for r in audit.values())<1.e-5
    with pytest.raises(ValueError):
        grow(first,width=96,layers=5)
    before = new.blocks[0].mix.output.weight.clone()
    assert not torch.equal(before[:32],before[32:64])
    data = torch.randint(5,256,(3,65))
    torch.testing.assert_close(raw_loss(first,data),raw_loss(new,data),rtol=1.e-5,atol=1.e-5)
    torch.testing.assert_close(raw_loss(new,data),new.loss(data[:,:-1],data[:,1:]))
    groups = configure(new,3,.00016)
    opt = torch.optim.AdamW(groups)
    for _ in range(3):
        opt.zero_grad()
        value = raw_loss(new,data).mean()
        value.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in new.parameters() if p.requires_grad)
        opt.step()
    assert not torch.equal(before,new.blocks[0].mix.output.weight)
    for block in new.blocks:
        assert block.mix.output.weight.count_nonzero()>0
        assert block.down.weight.count_nonzero()>0 and block.mix.input.weight.grad.norm()>0
    assert not new.turn_value.weight.requires_grad
    stream = torch.randint(5,256,(129,),dtype=torch.uint8)
    report = measure(new,stream,3,32)
    ref = raw_loss(new,stream.unfold(0,33,32)).mean().item()/0.6931471805599453
    assert report["bpb"]==pytest.approx(ref)
    assert report["targets"]==128 and 0<=report["correct_bits"]<=1024
    record = save(new,tmp_path/"raw",dict(model="span",task="pretrain",width=96,layers=6))
    copy = load_binary(tmp_path/"raw.safetensors")
    for a,b in zip(new.parameters(),copy.parameters(),strict=True):
        torch.testing.assert_close(a.bfloat16().float(),b,rtol=0,atol=0)
    assert record["storage"]=="bfloat16"


def test_large_architecture_has_no_token_table_or_attention():
    from .model import Recurrent
    with torch.device("meta"):
        net = SpanBinaryLM(1536,20)
    assert sum(p.numel() for p in net.parameters())==475125000
    assert all(isinstance(block.mix,Recurrent) for block in net.blocks)
    assert not any(isinstance(m,(torch.nn.Embedding,torch.nn.MultiheadAttention)) for m in net.modules())
    assert sum(p.numel() for g in configure(net,5,.00016) for p in g["params"])==472745728


def test_replay_and_byte_metric_are_matched_and_exact(tmp_path):
    from .model import ByteLM
    from .pretrain.compare import byte_loss,evaluate,replay
    from .pretrain.continue_raw import split_plan,subset
    torch.manual_seed(71)
    train = torch.randint(5,250,(257,),dtype=torch.uint8)
    reference = torch.randperm(16,generator=torch.Generator().manual_seed(102))[:12]
    info = dict(seed=102,length=16,batch=4,steps=3,targets=192,corpus={"tag":"test"},
                order_sha256=sha256(reference.numpy()).hexdigest())
    windows,order = replay(info,info["corpus"],train)
    assert torch.equal(order.flatten(),reference)
    assert torch.equal(windows[reference[3]],train[16*reference[3]:16*reference[3]+17])
    with pytest.raises(ValueError):
        replay(info,{},train)
    with pytest.raises(ValueError):
        replay(dict(info,seed=1),info["corpus"],train)
    plan,old = split_plan(32,reference,42,"cpu",4,5,1)
    assert plan.shape==(5,3) and len(set(plan.flatten().tolist()))==15
    assert old.shape==(5,1) and set(old.flatten().tolist())<=set(reference.tolist())
    with pytest.raises(ValueError):
        split_plan(5,reference,42,"cpu",4,5,1)
    for model in ("transformer_tree","recurrent_tree"):
        net = ByteLM(model,32,2)
        loss,logits = byte_loss(net,windows)
        metric = evaluate(net,train,3,16)
        assert metric["targets"]==256
        assert metric["correct_bytes"]==int((logits.argmax(-1)==windows[:,1:]).sum())
        assert metric["bpb"]==pytest.approx(loss.detach().mean().item()/0.6931471805599453)
        loss.mean().backward()
        assert net.head.weight.grad.norm()>0 and net.read.value.weight.grad is None
    bits_net = SpanBinaryLM(32,2)
    assert subset(bits_net,windows,torch.arange(16),3)["bpb"]==pytest.approx(
        measure(bits_net,train,2,16)["bpb"])


def test_top_layer_continuation_checks_its_parent_and_scope(tmp_path):
    from safetensors.torch import save_file
    from .pretrain.continue_raw import reload_delta,select
    from .pretrain.data import checksum
    net = SpanBinaryLM(32,4)
    frozen = net.blocks[1].up.weight.clone()
    with pytest.raises(ValueError):
        select(net,0)
    tensors = select(net,2)
    assert len(tensors)>0 and all(k.startswith(("blocks.2.","blocks.3.","norm.","predict.")) for k in tensors)
    assert sum(p.requires_grad for p in net.parameters())==len(tensors)
    file = tmp_path/"delta.safetensors"
    data = {k:v.detach().bfloat16()+1 for k,v in tensors.items()}
    save_file(data,str(file))
    info = dict(parent="base",depth=2,sha256=checksum(file))
    file.with_suffix(".json").write_text(json.dumps(info))
    with pytest.raises(ValueError):
        reload_delta(net,"wrong",file)
    reload_delta(net,"base",file)
    assert torch.equal(frozen,net.blocks[1].up.weight)
    assert torch.equal(data["predict.weight"].float(),net.predict.weight)
    info.update(depth=3)
    file.with_suffix(".json").write_text(json.dumps(info))
    with pytest.raises(ValueError):
        reload_delta(net,"base",file)


def test_compiled_continuations_reproduce_bit_ticks():
    from .pretrain.sample import complete
    from .dialogue.chat import BinaryConversation
    torch.manual_seed(172)
    net = SpanBinaryLM(32,2).eval()
    questions = [b"A fox saw a lake.",b"A",b"F"*514]
    for temperature in (0.,.8):
        predicted = complete(net,questions,limit=12,temperature=temperature,seed=11)
        for i,question in enumerate(questions):
            chat = BinaryConversation(net,11+i,memory=False)
            chat.feed(question)
            assert predicted[i]==chat.complete(12,temperature)
    with pytest.raises(ValueError):
        complete(net,[b"\2"])


def test_block_intervals_pair_rows_and_reproduce_the_estimate():
    from .pretrain.paired import intervals,per_window
    from .pretrain.compare import evaluate
    from .model import ByteLM
    net = ByteLM("transformer",32,2).eval()
    stream = torch.randint(5,256,(129,),dtype=torch.uint8)
    cost,correct = per_window(net,stream,16,3)
    ref = evaluate(net,stream,3,16)
    assert len(cost)==len(correct)==8
    assert sum(cost)/8==pytest.approx(ref["bpb"])
    assert sum(correct)==ref["correct_bytes"]
    test = intervals([1,-3]*8,group=2,repetitions=50)
    assert test["interval"]==[-1,-1] and test["negative"]==8
    with pytest.raises(ValueError):
        intervals([1.,2.,3.],group=2)


def test_joint_bit_decoding_is_normalized_and_can_change_the_decision():
    from .pretrain.sample import leaf_logprob,complete
    from .dialogue.model import tree_odds
    torch.manual_seed(554)
    logits = torch.randn(2,5,256)*5
    lp = leaf_logprob(tree_odds(logits))
    torch.testing.assert_close(lp,logits.log_softmax(-1),atol=1.e-5,rtol=1.e-5)
    skew = torch.zeros(256)
    skew[128] = 4.
    z = tree_odds(skew[None])
    assert z[0,0]>0
    skew[0:128] = .5
    z = tree_odds(skew[None])
    assert z[0,0]<0 and leaf_logprob(z)[0].argmax()==128
    with pytest.raises(ValueError):
        leaf_logprob(torch.ones(254))
    net = SpanBinaryLM(32,2)
    prefix = b"Tree"
    x = torch.tensor(list(prefix))[None]
    f,probes = net.charts()
    h,_ = net.through(net.encode(f)[x],x)
    target = leaf_logprob(net.predict(h[:,-1])@probes.T).argmax(-1).item()
    assert complete(net,[prefix],joint=True,limit=1)==[bytes([target]) if target>4 else b""]


def test_token_proxy_tracks_target_order_and_excludes_context(tmp_path):
    tokenizers = pytest.importorskip("tokenizers")
    from .pretrain.equivalent import count
    source = tmp_path/"test.bin"
    source.write_bytes(b"!abc defg")
    model = tmp_path/"tokenizer.json"
    tok = tokenizers.Tokenizer(tokenizers.models.WordLevel(
        vocab={"[unk]":0,"abc":1,"defg":2},unk_token="[unk]"))
    tok.pre_tokenizer = tokenizers.pre_tokenizers.Whitespace()
    tok.save(str(model))
    params = dict(length=4,batch=1,steps=2,seed=22)
    record = count(source,model,**params)
    assert record["tokens"]==2 and record["bytes"]==8
    expected = dict(order_sha256=record["order_sha256"],corpus={"splits":{"train":{"sha256":record["stream"]}}})
    assert count(source,model,**params,expected=expected)==record
    with pytest.raises(ValueError):
        count(source,model,**params,expected=dict(expected,order_sha256="wrong"))


def test_fineweb_record_compares_the_same_targets_and_parent():
    from pathlib import Path
    root = Path(__file__).parent/"results"/"bit"
    record = json.loads((root/"pretrain.json").read_text())
    big,controls = record["large"],record["controls"]
    length,steps,batch = big["length"],big["steps"],big["batch"]
    n = (big["corpus"]["splits"]["train"]["bytes"]-1)//length
    ids = torch.randperm(n,generator=torch.Generator().manual_seed(big["seed"]))[:steps*batch]
    assert sha256(ids.numpy()).hexdigest()==big["order_sha256"]==controls["order_sha256"]
    assert steps*batch*length==big["targets"]==controls["targets"]==59244544
    assert big["parameters"]==475125000 and big["trainable"]==472745728
    assert len(big["active_residuals"])==20 and all(min(x)>0 for x in big["active_residuals"])
    assert controls["reference"]==big["sha256"]
    assert big["initial_sha256"]==controls["runs"]["bit"]["initial_sha256"]
    assert controls["runs"]["bit"]["before"]==big["initial"]["small"]
    for run in controls["runs"].values():
        assert run["order_sha256"]==big["order_sha256"]
        assert run["trace"][-1]["step"]==run["steps"]==steps
        assert all(run["after"][k]["targets"]==big["final"][k]["targets"]==524288
                   for k in ("test","validation"))
    assert len(record["external_token_counts"])==2
    for count in record["external_token_counts"]:
        assert count["order_sha256"]==big["order_sha256"]
        assert count["stream"]==big["corpus"]["splits"]["train"]["sha256"]
        assert count["bytes"]==big["targets"]


def test_lesson_recall_repeats_the_earlier_passage_and_probes():
    from pathlib import Path
    root = Path(__file__).parent/"results"/"bit"
    previous = json.loads((root/"reuse.json").read_text())
    record = json.loads((root/"lesson-recall.json").read_text())
    first,second = record["independent"],record["transfer"]
    assert first["checkpoint"]==second["checkpoint"]!=previous["checkpoint"]
    assert first["prior_sha256"]==second["prior_sha256"]
    assert first["result"]["stream"]["filler_sha256"]==second["text"]==previous["text"]
    assert first["result"]["summaries"][-1]["gap"]==second["length"]==4000000
    assert len(second["rows"])==len(previous["rows"])==12
    selected = []
    for old,new in zip(previous["rows"],second["rows"],strict=True):
        assert (old["name"],old["code"])==(new["name"],new["code"])
        assert new["retained"]==[True,True]
        assert new["prefill"]["scanned"]+new["prefill"]["reused"]==second["length"]
        for a,b in zip(old["probes"],new["probes"],strict=True):
            assert (a["question"],a["expected"])==(b["question"],b["expected"])
            assert [arm["retain"] for arm in b["arms"]]==[1.,.5,.125,0.]
            selected.append((b["expected"],b["arms"][1]))
    assert sum(expected==arm["answer"] for expected,arm in selected if expected)==22
    assert sum(bool(arm["reads"]) for expected,arm in selected if not expected)==0


def test_paired_record_reproduces_intervals_and_correct_counts():
    from pathlib import Path
    import numpy as np
    from .pretrain.paired import intervals
    root = Path(__file__).parent/"results"/"bit"
    original = json.loads((root/"pretrain.json").read_text())
    audit = json.loads((root/"paired-audit.json").read_text())
    assert audit["order_sha256"]==original["large"]["order_sha256"]
    assert set(audit["splits"])=={"validation","test"}
    for name,data in audit["splits"].items():
        assert data["stream"]==original["large"]["corpus"]["splits"][name]["sha256"]
        means = {}
        for key in ("attn","scan"):
            row = data[key]
            assert row["sha256"]==original["controls"]["runs"][key]["sha256"]
            means[key] = np.array(row["bpb_by_eight_windows"])
            assert means[key].size==len(row["correct_by_eight_windows"])==128
            assert means[key].size*8*audit["length"]==data["targets"]
            assert means[key].mean()==pytest.approx(row["bpb"])
            assert sum(row["correct_by_eight_windows"])==row["correct"]
        for saved in data["scan_minus_attention"]:
            got = intervals(means["scan"]-means["attn"],group=saved["windows_per_group"]//8,
                            seed=saved["seed"],repetitions=saved["repetitions"])
            for key in ("groups","negative","difference","interval"):
                assert got[key]==pytest.approx(saved[key],abs=1.e-12)


def test_stories_record_recovers_order_replay_and_evaluation():
    from pathlib import Path
    from .pretrain.continue_raw import split_plan
    root = Path(__file__).parent/"results"/"bit"
    original = json.loads((root/"pretrain.json").read_text())
    archive = json.loads((root/"stories.json").read_text())
    large,run = original["large"],archive["run"]
    assert run["parent"]==large["sha256"]==archive["dialogue"]["parent"]
    assert run["before"]["original"]==large["final"]
    size = lambda r:(r["corpus"]["splits"]["train"]["bytes"]-1)//r["length"]
    old = torch.randperm(size(large),generator=torch.Generator().manual_seed(large["seed"]))
    seen = old[:large["steps"]*large["batch"]]
    new,reused = split_plan(size(run),seen,run["seed"],"cpu",run["batch"],run["steps"],run["replay"])
    assert sha256(new.numpy()).hexdigest()==run["order_sha256"]
    assert sha256(reused.numpy()).hexdigest()==run["replay_sha256"]
    assert run["targets"]==dict(additional=new.numel()*512,replayed=reused.numel()*512)
    assert run["trace"][-1]["step"]==run["steps"]==800
    for task,record in (("original",large),("additional",run)):
        for split in ("validation","test"):
            n = record["corpus"]["splits"][split]["bytes"]-1
            assert run["before"][task][split]["targets"]==run["after"][task][split]["targets"]==n
    for token,more,total in zip(original["external_token_counts"],archive["external_token_counts"],
                                [15243737,15649398],strict=True):
        assert token["tokenizer"]==more["tokenizer"]
        assert more["order_sha256"]==run["order_sha256"]
        assert more["stream"]==run["corpus"]["splits"]["train"]["sha256"]
        assert more["bytes"]==new.numel()*512 and token["tokens"]+more["tokens"]==total
    assert len(archive["samples"]["rows"])==8
    chat = archive["dialogue"]
    assert len(chat["rows"])==5 and all(len(row["completion"].encode())==chat["byte_limit"] for row in chat["rows"])
