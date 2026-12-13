"""The reviewed facts are supervised examples. Keep the separately worded prompts unseen."""
from random import Random

import torch

from .dialogue import check_review,review
from .dialogue.course import canonical
from .dialogue.generalize import transfer


def test_review_dialogues_are_bounded_and_independent_of_the_evaluation_phrasing():
    banned = {canonical(q) for _,pair,_ in check_review.probes() for q in pair}
    banned.update(canonical(q) for group,questions,_ in transfer() if group=="comparison" for q in questions)
    rng = Random(1931)
    for _ in range(400):
        examples = list(review.rows(rng))
        assert len(examples)==8
        for i,(raw,w) in enumerate(examples):
            assert raw[:2]==b"\1\2" and raw[-1:]==b"\4" and len(raw)==len(w)<=257
            assert 0<sum(w) and max(w)<=10
            prefix,reply = raw.rsplit(b"\3",1)
            assert not any(w[:len(prefix)+1]) and len(reply)>=2
            q = prefix.rsplit(b"\2",1)[1].decode()
            assert canonical(q) not in banned
        assert examples[4][0].split(b"\3")[-1]!=examples[5][0].split(b"\3")[-1]
    x,w = review.batch(examples)
    assert x.shape==(8,257) and w.shape==(8,256)
    assert torch.equal(w[x[:,1:]==0],torch.zeros_like(w[x[:,1:]==0]))
    for i,(text,targets) in enumerate(examples):
        assert w[i,:len(text)-1].tolist()==list(targets[1:])


def test_delayed_examples_are_not_scored_templates():
    probes = {canonical(q) for _,_,pair in check_review.frames() for q in pair}
    rng = Random(3107)
    for _ in range(220):
        items = list(review.delayed(rng))
        x,w = review.batch(items)
        for i,(row,_) in enumerate(items[:6]):
            prefix,reply = row.rsplit(b"\3",1)
            assert canonical(prefix[2:].decode()) not in probes
            assert reply.startswith(b"Yes. " if i%2==0 else b"No. ")
            assert len(prefix)+4<=128 and w[i,len(prefix)]==12
            assert x[i,len(prefix)+1]==reply[0]


@torch.inference_mode()
def test_early_answer_ranking_uses_the_entire_first_letter():
    from .dialogue.model import SpanBinaryLM,bits
    from .dialogue.chat import BinaryConversation,prompt
    from .model import ByteLM
    model = SpanBinaryLM(32,2).eval()
    result = check_review.rank(model)
    assert len(result)==2 and all(len(v)==5 for v in result.values())
    _,_,qs = next(check_review.frames())
    for q,r in zip(qs,result["taught"]["direct"][0],strict=True):
        for label,lp in zip(b"YN",r,strict=True):
            chat = BinaryConversation(model,memory=False)
            chat.feed(b"\1"+prompt(q))
            state = chat.state
            total = 0.
            for b in bits(torch.tensor([label]))[0]:
                total += torch.nn.functional.logsigmoid(model.log_odds(state)*(2*b-1))
                state = model.tick(b[None],state)
            torch.testing.assert_close(torch.tensor(lp),total.detach()[0])
    other = ByteLM("transformer_tree",32,2).eval()
    ref = check_review.rank(other)
    for q,r in zip(qs,ref["taught"]["direct"][0],strict=True):
        row = torch.tensor([list(b"\1"+prompt(q))])
        logits = other.segment(row,None)[0][0,-1]
        torch.testing.assert_close(torch.tensor(r),logits.log_softmax(-1)[[89,78]])


def test_published_review_records_keep_controls_and_continuation_distinct():
    import json
    from pathlib import Path

    data = json.loads((Path(__file__).parent/"results"/"bit"/"review.json").read_text())
    assert set(data)=={"attn","scan","bit","delayed","midpoint"}
    assert len({data[key]["training"]["order_sha256"] for key in ("attn","scan","bit")})==1
    assert data["delayed"]["training"]["initial_sha256"]==data["bit"]["training"]["sha256"]
    assert data["midpoint"]["training"]["parents"]==[data[k]["training"]["sha256"] for k in ("bit","delayed")]
    assert data["midpoint"]["training"]["fractions"]==[.5,.5]
    targets = {"attn":(31,15,5),"scan":(31,9,6),"bit":(19,7,0),"delayed":(52,21,12),"midpoint":(42,16,9)}
    for key,result in data.items():
        totals = check_review.summarize_ranks(result["rank"])
        assert (sum(totals["taught"].values()),sum(totals["additional"].values()),
                sum(result["exact"]))==targets[key]
        assert len(result["comparison"])==24 and not any(all(x) for x in result["comparison"])


def test_midpoint_preserves_the_digest_chain(tmp_path):
    import json
    import pytest
    from .dialogue.chat import open_model
    from .dialogue.model import SpanBinaryLM
    from .dialogue.train import checkpoint
    torch.manual_seed(79)
    x = SpanBinaryLM(32,2)
    y = SpanBinaryLM(32,2)
    record = dict(model="span",width=32,layers=2,readout="retuned",task="dialog",memory=False,schedule="review")
    checkpoint(x,tmp_path/"start",record)
    digest = json.loads((tmp_path/"start.json").read_text())["sha256"]
    checkpoint(y,tmp_path/"last",dict(**record,initial_sha256=digest,postpone=True))
    review.midpoint(tmp_path/"start.safetensors",tmp_path/"last.safetensors",tmp_path/"average")
    net = open_model(tmp_path/"average.safetensors")
    for p,a,b in zip(net.parameters(),x.parameters(),y.parameters(),strict=True):
        torch.testing.assert_close(p,(a+b)*.5,rtol=0,atol=0)
    checkpoint(y,tmp_path/"bad",dict(**record,initial_sha256="wrong",postpone=True))
    with pytest.raises(ValueError):
        review.midpoint(tmp_path/"start.safetensors",tmp_path/"bad.safetensors",tmp_path/"never")
