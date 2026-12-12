"""Distillation and causal checks on small CPU tensors and a real tiny Gemma model."""
import pytest
import torch

from .test_tree import model, CFG
from .routing import calibrated_scores, evaluate, fit, install, page_features, teacher_mass
from .tree import PageIndex, invariant_dims


def test_teacher_uses_causal_positions_groups_and_all_rows():
    torch.manual_seed(2)
    q, k = torch.randn(6, 6, 8), torch.randn(2, 24, 8)
    p = torch.tensor([[3,4],[9,11],[19,21]])
    actual = teacher_mass(q, k, p, .5, 4, batch=2)
    logits = torch.einsum("hmd,hnd->hmn", q, k.repeat_interleave(3, dim=0))*.5
    probs = logits.masked_fill(torch.arange(24)>p.reshape(-1,1), -torch.inf).softmax(-1)
    ref = probs.view(2,3,3,2,6,4).sum(-1).mean((1,3))
    torch.testing.assert_close(actual, ref)
    k[:, 12:] *= 1000
    torch.testing.assert_close(teacher_mass(q,k,p,.5,4)[:,:2], actual[:,:2])


def test_masks_remove_ineligible_boxes_from_all_features_and_scores():
    scores = torch.randn(2, 4, 8, 16)
    votes = torch.randn_like(scores)
    ids = torch.arange(16).expand(2,4,-1)
    first = torch.tensor([2,8,13,15])
    valid = (ids > 0) & (ids < first[:,None]-3)
    f = page_features(scores, votes, ids, valid, first)
    assert torch.isfinite(f).all()
    scores.masked_fill_(~valid.unsqueeze(2), 10000)
    votes.masked_fill_(~valid.unsqueeze(2), float("nan"))
    assert torch.equal(f, page_features(scores,votes,ids,valid,first))
    with pytest.raises(ValueError):
        calibrated_scores(f, torch.rand(2,5))


def test_fit_handles_head_specific_signs_and_ignores_padding():
    torch.manual_seed(165)
    f = torch.randn(2,40,24,6)
    valid = torch.rand(2,40,24) > .2
    f[~valid] = 0
    expected = torch.tensor([1., -1.])[:,None,None]*f[...,0]
    target = (.8*expected).masked_fill(~valid, -torch.inf).softmax(-1)
    sample = (f, valid, target)
    w = fit([sample], steps=70)
    report = evaluate(sample, {}, w, (4,))
    assert w[0,0] > .5 and w[1,0] < -.5
    assert report["kept"]["trained4"] >= .98*target.topk(4).values.sum()
    with pytest.raises(ValueError):
        fit([(f,valid,torch.ones_like(target))])


def test_calibrated_ranking_uses_only_prefix_even_in_incomplete_parent():
    from dataclasses import replace

    torch.manual_seed(7)
    cfg = replace(CFG, retrieve=4, beam=5)
    raw = torch.randn(2, 512, 32)
    idx = PageIndex(cfg, 512, raw, torch.arange(16))
    idx.calibration = torch.randn(2,6)
    idx.append(0, raw, torch.nn.Identity())
    q = torch.randn(4, 24, 32)
    pages = idx.route(q, 384)
    raw[:, 385:] = 1000
    idx.append(0, raw, torch.nn.Identity())
    q[:,1:] *= 10000
    assert torch.equal(pages[:,0], idx.route(q,384)[:,0])


def test_tiny_dense_extraction_matches_full_logits_and_replays_in_model():
    from dataclasses import replace
    from .calibrate import trajectory
    from .runner import Context

    m = model()
    ids = torch.randint(3, 90, (128,))
    cfg = replace(CFG, roots=128, retrieve=4)
    args = dict(chunk=16, skip=48, stride=8, offsets=(0,2,4,6), budgets=(4,))
    stats, ref, sample = trajectory(m, ids, cfg, teacher=True, **args)
    expected = m(ids[None], use_cache=False).logits[0,48::8].log_softmax(-1)
    torch.testing.assert_close(ref, expected, atol=1e-5, rtol=1e-5)
    assert stats["predictions"] == 10
    w = fit([sample["1"][0]], steps=8)
    stats, calibrated, _ = trajectory(m, ids, cfg, teacher=False, weights={"1":w}, **args)
    assert torch.isfinite(calibrated).all() and ref.shape == calibrated.shape
    assert m.model.layers[1].self_attn.index.calibration is w
    with pytest.raises(ValueError):
        install(m, {})
    with pytest.raises(ValueError):
        install(m, {"1": w * float("nan")})
    ctx = Context(m, 128)
    with pytest.raises(ValueError):
        install(ctx.model, {"1":w})


def test_published_router_measurements_are_paired_and_bounded():
    import json
    from pathlib import Path
    from .routing_summary import summarize

    data = json.loads((Path(__file__).parents[1]/"results"/"gemma4_calibration.json").read_text())
    result = summarize(data)
    assert result["head_tiles"] == 43520
    assert result["vocabulary"]["trained64"]["predictions"] == 1088
    data["rows"][0]["scores"]["5"]["kept"]["trained64"] = 1e9
    with pytest.raises(ValueError, match="retained"):
        summarize(data)
