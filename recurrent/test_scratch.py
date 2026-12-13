"""Check matched initialization, window order and the story assignment statistic."""
from hashlib import sha256

import pytest
import torch

from .pretrain.continuity import margins,pairs
from .pretrain.scratch import costs,initialize,order


def test_exact_training_prefix_and_common_initial_parameters():
    examples = torch.randint(5,125,(512*12+1,),generator=torch.Generator().manual_seed(91),dtype=torch.uint8)
    stream = examples.numpy().tobytes()
    ids = torch.randperm(12,generator=torch.Generator().manual_seed(9))
    info = dict(length=512,seed=9,corpus={"splits":{"train":{"sha256":sha256(stream).hexdigest()}}},
                targets={"additional":512*12},order_sha256=sha256(ids.numpy()).hexdigest())
    draws,digest = order(stream,info,2)
    assert draws.shape==(2,8,257) and digest==sha256(draws.numpy()).hexdigest()
    rows = draws.reshape(-1,2,257)
    for batch,index in zip(rows,ids[:8],strict=True):
        torch.testing.assert_close(batch.flatten()[0:257],examples[512*index:512*index+257])
        torch.testing.assert_close(batch[1],examples[512*index+256:512*index+513])
    with pytest.raises(ValueError):
        order(stream,info,4)
    with pytest.raises(ValueError):
        order(stream,dict(info,seed=11),1)
    with pytest.raises(ValueError):
        order(stream[1:],info,1)
    attention,a = initialize("attn",37,draws[0])
    recurrent,r = initialize("scan",37,draws[0])
    binary,b = initialize("bit",37,draws[0])
    assert a==r==b
    for name,p in attention.named_parameters():
        assert torch.equal(p,dict(recurrent.named_parameters())[name])
    with torch.no_grad():
        converted = binary.encode(binary.charts()[0])
    torch.testing.assert_close(converted,recurrent.token.weight,atol=3.e-6,rtol=3.e-6)
    assert [sum(p.numel() for p in model.parameters() if p.requires_grad)
            for model in (attention,recurrent,binary)]==[326304,326592,332992]
    for model in (attention,recurrent,binary):
        assert torch.isfinite(costs(model,draws[0][:2])).all()


def test_story_matching_counts_only_pair_specific_evidence():
    stream = b"\n\n".join(f"Story {i}. Ending number {i}.".encode() for i in range(8))
    x,meta = pairs(stream,count=3,prefix=7,suffix=15)
    assert x.shape==(12,22) and meta["sha256"]==sha256(x.numpy()).hexdigest()
    assert torch.equal(x,pairs(stream,count=3,prefix=7,suffix=15)[0])
    ax,ay,bx,by = x.view(-1,4,22).unbind(1)
    for a,b in ((ax,ay),(bx,by)):
        assert torch.equal(a[:,:7],b[:,:7])
    for a,b in ((ax,bx),(ay,by)):
        assert torch.equal(a[:,7:],b[:,7:])
    vals = torch.tensor([1,4,3,2,2,0,1,4,1,1,3,3])
    score = margins(vals)
    assert score["correct"]==1 and score["ties"]==1 and score["margins"]==[4.,-5.,0.]
    # Same prefix and suffix offsets on both sides must cancel.
    assert margins(vals+torch.tensor([1+2,1+4,3+2,3+4]*3))==score
    with pytest.raises(ValueError):
        pairs(stream,count=5,prefix=7,suffix=15)
    with pytest.raises(ValueError):
        margins(vals[:-1])
