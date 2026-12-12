from dataclasses import replace

import pytest
import torch

from .sampling import sample_remainder
from .test_tree import CFG, model
from .tree import PageIndex, sparse_attention, invariant_dims


def test_remainder_sampling_covers_disjoint_strata_in_the_complement():
    gen = torch.Generator().manual_seed(9)
    for n in (0, 2, 6, 10, 29, 125, 62500, 100000):
        top = torch.randperm(n, generator=gen)[:min(4,n//2)]+2
        ids = torch.full((2,1,5), -1, dtype=torch.long)
        ids[:,:,:len(top)] = top
        k, bias = sample_remainder(ids, torch.tensor([n+2]), 2, 6)
        available = torch.ones(n, dtype=torch.bool)
        available[top-2] = False
        rest = torch.arange(2,n+2)[available]
        num = min(6,len(rest))
        for h in range(2):
            for j in range(num):
                lo, hi = j*len(rest)//num, (j+1)*len(rest)//num
                assert lo <= (rest == k[h,0,j]).nonzero().item() < hi
                assert round(bias[h,0,j].exp().item()) == hi-lo
            assert (k[h,0,num:] == -1).all()
            assert not bias[h,0,num:].count_nonzero()
        assert torch.equal(k, sample_remainder(ids, torch.tensor([n+2]), 2, 6)[0])


@pytest.mark.parametrize("roots",[3,1024])
def test_sampled_support_has_fixed_budget_and_never_depends_on_future(roots):
    torch.manual_seed(195)
    cfg = replace(CFG, retrieve=6, sample=3, roots=roots, beam=4)
    raw = torch.randn(2, 224, 32)
    q = torch.randn(4, 21, 32)
    idx = PageIndex(cfg, len(raw[0]), raw, torch.arange(16))
    idx.append(0, raw, torch.nn.Identity())
    pages, bias = idx.route(q, 181, return_bias=True)
    for h in range(2):
        for i,row in enumerate(pages[h]):
            limit = (181+cfg.tile*i)//cfg.block-cfg.local
            active = row[row >= 0]
            assert len(active.unique()) == len(active)
            remote = (row >= cfg.sinks) & (row < limit)
            assert remote.sum() == cfg.retrieve
            assert round(bias[h,i,remote].exp().sum().item()) == limit-cfg.sinks
            assert not bias[h,i,~remote].count_nonzero()
    raw[:,182:] = 10000
    q[:,1:] = -20000
    idx.append(0, raw, torch.nn.Identity())
    other, weights = idx.route(q, 181, return_bias=True)
    assert torch.equal(pages[:,0],other[:,0]) and torch.equal(bias[:,0],weights[:,0])


def test_weighted_attention_matches_manual_grouped_softmax():
    m = model()
    layer = m.model.layers[1].self_attn
    rotary = m.model.rotary_emb
    raw = torch.randn(2, 191, 32)
    cfg = replace(CFG, retrieve=6, sample=3)
    idx = PageIndex(cfg, 220, raw, invariant_dims(rotary.full_attention_inv_freq))
    idx.append(0,raw,layer.k_norm)
    q = torch.zeros(4, 1, 32)
    actual = sparse_attention(idx, q, 190, layer, rotary)[0,0]
    pages,bias = idx.route(q, 190, return_bias=True)
    for h in range(2):
        for g in range(2):
            weights = torch.zeros(191)
            for p,b in zip(pages[h,0],bias[h,0]):
                if p >= 0:
                    weights[p*4:(p+1)*4] = b.exp()
            ref = (weights/weights.sum()) @ layer.v_norm(raw[h])
            torch.testing.assert_close(actual[2*h+g],ref,rtol=1e-5,atol=1e-5)


def test_sample_validation():
    with pytest.raises(ValueError):
        replace(CFG, sample=CFG.retrieve)
    with pytest.raises(ValueError):
        sample_remainder(torch.zeros(1,1,2,dtype=torch.long), torch.zeros(1), 1, 0)


def test_sampling_report_weights_predictions_and_pairs_methods():
    import json
    from pathlib import Path
    from .routing_summary import vocabulary

    root = Path(__file__).parents[1]/"results"
    data = json.loads((root/"gemma4_sampling.json").read_text())
    teacher = json.loads((root/"gemma4_calibration.json").read_text())["env"]
    assert data["env"]["split"] not in (teacher["train"],teacher["test"])
    assert max(data["env"]["kernel_relative_l2"].values()) < .003
    stats = vocabulary(data)
    assert stats["original64"]["agreed"] == 694
    assert stats["half_weighted"]["agreed"] == 798
    assert stats["half_weighted"]["predictions"] == 1088
    assert stats["half_weighted"]["nll"] == pytest.approx(5.874004)
    data["rows"][1]["methods"].pop("mix_weighted")
    with pytest.raises(ValueError, match="Unpaired"):
        vocabulary(data)
