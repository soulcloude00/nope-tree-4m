"""Check paired supervision, transfer prompts and the two dialogue backbones."""
import pytest
import torch

from .dialogue import arithmetic,course,generalize,learn,reasoning
from .dialogue.chat import open_model,session
from .dialogue.lessons import lessons
from .dialogue.model import SpanBinaryLM
from .dialogue.practice import practice
from .dialogue.train import checkpoint,initialize
from .model import ByteLM


def test_course_mask_and_counterfactual_alignment(tmp_path):
    info = course.prepare(tmp_path,count=300)
    data,weights,starts,pairs,meta = learn.shuffled(tmp_path,"cpu")
    assert meta==info and sum(meta["counts"].values())==600
    assert meta["valid_pairs"]==int(pairs[:,3].sum())>150
    banned = {course.canonical(q) for _,qs,_ in (*reasoning.cases(),*generalize.transfer()) for q in qs}
    banned.update(course.canonical(q) for k,_,_,q in arithmetic.cases() if k!="digits")
    for n,(a,b,phase,active) in enumerate(pairs.tolist()):
        answers = []
        for j,end in enumerate((a,b)):
            at = int(starts[2*n+j])
            text = bytes(data[at:at+257].tolist()).split(b"\4")[0]
            q,reply = text[2:].split(b"\3")
            assert course.canonical(q.decode()) not in banned
            mask = weights[at:at+len(text)+1]
            k = text.index(b"\3")+1
            assert not mask[:k].any() and mask[k:].min()>=1
            if active:
                assert k<=end+1<len(text)
                assert mask[end+1]>=5 or text[end+1:]==b"."
                answers.append((text[k:end+1],text[end+1]))
        if active:
            (p,x),(r,y) = answers
            assert p==r and x!=y and phase==8-(x^y).bit_length()
    (tmp_path/"course.weights").write_bytes(b"damaged")
    with pytest.raises(ValueError,match="digest"):
        learn.shuffled(tmp_path,"cpu")


@pytest.mark.parametrize("dim",(8,256))
def test_pair_loss_removes_shared_preference_and_only_updates_first_difference(dim):
    z = torch.zeros(4,7,dim,requires_grad=True)
    target = torch.zeros(4,7,dtype=torch.long)
    target[0,2] = 98
    target[1,4] = 99
    choices = torch.tensor([[2,4,7,1],[0,0,0,0]])
    def measure(values):
        return learn.difference_loss(values,target,choices)
    loss = measure(z)
    assert loss.item()==pytest.approx(.69314718)
    loss.backward()
    assert measure(z-z.grad).item()<loss.item()
    assert z.grad[2:].count_nonzero()==0
    assert z.grad[0,2].abs().sum()+z.grad[1,4].abs().sum()==z.grad.abs().sum()
    common = torch.randn(dim)
    assert float(measure(z.detach()+common))==pytest.approx(.69314718)
    torch.testing.assert_close(z.grad[0,2],-z.grad[1,4])
    assert learn.difference_loss(z[2:],target[2:],choices[1:]).item()==0


def test_new_question_styles_are_disjoint_and_unambiguous():
    original = {course.canonical(q) for _,qs,_ in reasoning.cases() for q in qs}
    checks = list(generalize.transfer())
    assert len(checks)==120 and len(list(reasoning.encode(True,checks)))==480
    for kind,qs,(prefix,answers) in checks:
        assert len(set(qs))==2 and len(set(answers))==2
        for i,q in enumerate(qs):
            assert course.canonical(q) not in original
            assert generalize.correct_answer(kind,q,prefix,answers[i],prefix+answers[i]+".")
            assert not generalize.correct_answer(kind,q,prefix,answers[i],prefix+answers[1-i]+".")
    assert generalize.correct_answer("addition","Add 3 and 4.","The answer is ","7","3 + 4 = 7.")
    assert not generalize.correct_answer("addition","Add 3 and 4.","The answer is ","7","2 + 5 = 7.")


def test_batch_identity_and_gradients(tmp_path):
    course.prepare(tmp_path,count=120)
    rows = list(practice(32))+list(lessons(32,trace=True))
    for name,parts in zip(("bin","mask","events","ends"),zip(*rows,strict=True),strict=True):
        (tmp_path/("lessons."+name)).write_bytes(b"".join(parts))
        if name in ("bin","mask"):
            for split in ("train0","transfer","train1"):
                (tmp_path/(split+"."+name)).write_bytes(b"".join(parts))
    batch = learn.Batches(tmp_path,tmp_path,"cpu",971).next()
    assert batch[0].shape==(64,257)
    assert learn.fingerprint(batch)==learn.fingerprint(learn.Batches(tmp_path,tmp_path,"cpu",971).next())
    assert learn.fingerprint(batch)!=learn.fingerprint(learn.Batches(tmp_path,tmp_path,"cpu",972).next())
    for net in (ByteLM("transformer_tree",32,2),ByteLM("recurrent_tree",32,2,readout="retuned"),SpanBinaryLM(32,2)):
        if hasattr(net,"read"):
            net.read.requires_grad_(False)
        lm,aux,extra = learn.objective(net,batch)
        assert lm>0 and extra>0 and bool(aux>0)==isinstance(net,SpanBinaryLM)
        (lm+.3*aux+.08*extra).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters() if p.requires_grad)


@torch.no_grad()
def test_attention_control_trains_and_decodes_with_an_explicit_cache(tmp_path):
    torch.manual_seed(801)
    path = tmp_path/"test.safetensors"
    meta = dict(model="transformer_tree",width=32,layers=2,readout="silu",memory=False,task="dialog")
    checkpoint(ByteLM("transformer_tree",32,2),path,meta)
    net,_ = initialize(path)
    assert not net.recurrent and not any(p.requires_grad for p in net.read.parameters())
    x = torch.randint(5,256,(1,60))
    full,_ = net.segment(x,None)
    chat = session(open_model(path))
    chat.feed(bytes(x[0,:32].tolist()))
    actual = chat.feed(bytes(x[0,32:].tolist()))
    torch.testing.assert_close(full[0,-1],actual,rtol=2e-5,atol=2e-5)
    chat.reset()
    assert chat.state is None


def test_paired_results_match_prompts_and_sampling_checkpoints():
    import json
    from hashlib import sha256
    from pathlib import Path

    report = json.loads((Path(__file__).parent/"results"/"bit"/"paired.json").read_text())
    train = report["training"]
    for tag in ("attn","nopair","bit8"):
        for k in ("steps","batch","length","seed","samples"):
            assert train[tag][k]==train["scan"][k]
        assert train[tag]["fit"][-1]["rng"]==train["scan"]["fit"][-1]["rng"]
    assert train["scan"]["steps"]==8000 and train["bit"]["steps"]==18000
    assert train["scan"]["initial_sha256"]==train["nopair"]["initial_sha256"]
    assert train["bit"]["initial_sha256"]==train["bit8"]["initial_sha256"]
    assert train["scan"]["paired"]==.08 and train["nopair"]["paired"]==0
    for key,source in report["overlap"].items():
        assert source["withheld"]==0
        assert source["matches"]==([["original",8,"addition",1]] if key in ("train0","train1") else [])
    for name,model in report["reasoning"].items():
        if name in train:
            assert model["sha256"]==train[name]["sha256"]
        for k,fn in (("original",reasoning.cases),("transfer",generalize.transfer)):
            panel = model[k]
            prompts = list(fn())
            assert panel["prompts"]==sha256(json.dumps(prompts).encode()).hexdigest()
            assert len(panel["rank"])==len(panel["answer"])==240
            groups = {}
            for i,(group,_,_) in enumerate(prompts):
                row = groups.setdefault(group,[0,0,0,0])
                for j,col in enumerate(("rank","answer")):
                    pair = panel[col][2*i:2*i+2]
                    row[2*j]+=pair.count("1")
                    row[2*j+1]+=int(pair=="11")
            assert panel["groups"]==groups
            assert panel["totals"]==list(map(sum,zip(*groups.values(),strict=True)))
    assert report["memory"]["core"]=="1"*136
    assert report["memory"]["stress"].count("1")==136
