"""Check support selection before the token mask, including unaligned boundaries."""
from dataclasses import replace

import pytest
import torch

from hssa_core import HSSAConfig, build_causal_tree, hssa_attention, route_blocks_hierarchical


CFG = HSSAConfig(block_size=1, q_block_size=4, branch_factor=4, beam_width=1, top_k_blocks=1,
                 local_window_blocks=0, sink_blocks=0, dense_fallback_len=0)


def first(q, k, start, strict):
    cfg = replace(CFG, strict_causal=strict, min_root_nodes=6)
    v = torch.arange(k.size(2)).float()[None, None, :, None].expand_as(k)
    return hssa_attention(q, k, v, cfg, q_start_pos=start, use_triton=False)[0, 0, 0, 0]


def test_future_queries_can_redirect_tile_mean():
    assert HSSAConfig().strict_causal
    k = torch.zeros(1, 1, 24, 2)
    k[0, 0, 4, 0], k[0, 0, 8, 1] = 2, 3
    q = torch.tensor([1., 0.]).repeat(1, 1, 4, 1)
    changed = q.clone()
    changed[..., 1:, :] = torch.tensor([0., 10.])
    for strict in (False, True):
        same = first(q, k, 20, strict) == first(changed, k, 20, strict)
        assert bool(same) == strict


def test_checkpointed_sparse_training_matches_explicit_causal_gradients():
    torch.manual_seed(801)
    cfg = HSSAConfig(block_size=4, q_block_size=3, branch_factor=3, min_root_nodes=4,
                     top_k_blocks=2, beam_width=2, local_window_blocks=1, sink_blocks=1,
                     radius_weight=.1, dense_fallback_len=0, routing_mode="nope", nope_start_dim=4)
    # 35 tiles, including one partial tile, force two backward checkpoints.
    q = torch.randn(1,4,104,16,requires_grad=True)
    k,v = (torch.randn(1,2,111,16,requires_grad=True) for _ in range(2))
    out = hssa_attention(q,k,v,cfg,q_start_pos=7,use_triton=False)
    levels = build_causal_tree(k,4,3,4)
    pages, _ = route_blocks_hierarchical(q,levels,cfg,7)
    position = torch.arange(111)
    support = (pages[...,None] == position//4).any(-2).repeat_interleave(3,2)[:,:,:104]
    visible = support & (position[None] <= torch.arange(7,111)[:,None])
    ref = torch.nn.functional.scaled_dot_product_attention(
        q,k.repeat_interleave(2,1),v.repeat_interleave(2,1),
        attn_mask=visible.repeat_interleave(2,1))
    torch.testing.assert_close(out,ref,rtol=1e-5,atol=1e-6)
    weight = torch.randn_like(out)
    weight[:,:,83:] = 0
    left = torch.autograd.grad(out,(q,k,v),weight)
    right = torch.autograd.grad(ref,(q,k,v),weight)
    for a,b in zip(left,right):
        torch.testing.assert_close(a,b,rtol=1e-5,atol=2e-6)
    assert left[0][:,:,83:].count_nonzero() == 0
    assert all(g[:,:,90:].count_nonzero() == 0 for g in left[1:])


def test_future_key_can_redirect_incomplete_parent():
    k = torch.zeros(1, 1, 24, 2)
    k[0, 0, 4, 0], k[0, 0, 16, 0] = 2, 1
    q = torch.ones(1, 1, 6, 2)
    changed = k.clone()
    changed[0, 0, 19, 0] = 1000
    for strict in (False, True):
        same = first(q, k, 18, strict) == first(q, changed, 18, strict)
        assert bool(same) == strict


@pytest.mark.parametrize("depth_cap", [2, 5, 100])
def test_fringe_reachable_without_duplicate_pages(depth_cap):
    cfg = replace(CFG, strict_causal=True, min_root_nodes=depth_cap, route_tile_chunk=2,
                  top_k_blocks=3, local_window_blocks=1, sink_blocks=1, block_size=2)
    k = torch.arange(141).float().repeat(2, 2, 1, 1).transpose(-1, -2)
    levels = build_causal_tree(k, cfg.block_size, cfg.branch_factor, cfg.min_root_nodes)
    q = torch.ones(2, 4, 134, 1)
    pages, counts = route_blocks_hierarchical(q, levels, cfg, q_start_pos=7)
    for t in range(pages.size(2)):
        start = 7 + t * cfg.q_block_size
        last = min(140, start + cfg.q_block_size - 1) // 2
        bound = max(0, start // 2 - cfg.local_window_blocks)
        valid = sorted({0, *range(max(0, bound-3), last+1)})
        # A narrow ancestor beam may leave fewer than three remote pages.
        for row, count in zip(pages[:, :, t].reshape(-1, pages.size(-1)), counts[:, :, t].flatten()):
            ids = row[:count].tolist()
            assert ids == sorted(set(ids))
            assert set(ids) <= set(valid)
            assert {0, *range(bound-1, last+1)} <= set(ids)


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_adversarial_suffix_invariance(seed):
    torch.manual_seed(seed)
    cfg = replace(CFG, strict_causal=True, min_root_nodes=3, top_k_blocks=3, beam_width=2,
                  local_window_blocks=2, sink_blocks=1, block_size=3, q_block_size=5)
    q = torch.randn(1, 4, 179, 16)
    k, v = torch.randn(2, 1, 2, 179, 16)
    out = hssa_attention(q, k, v, cfg, use_triton=False)
    for cut in [23, 64, 89, 125, 167]:
        changed = [x.clone() for x in (q, k, v)]
        for x in changed:
            x[:, :, cut:] *= -100
        other = hssa_attention(*changed, cfg, use_triton=False)
        torch.testing.assert_close(other[:, :, :cut], out[:, :, :cut], atol=0, rtol=0)


@pytest.mark.parametrize("rotary", [0, 8, 16])
def test_omitted_softmax_mass_bounds_one_head(rotary):
    """Check the paper's error analysis on full, partial and unrotated queries."""
    torch.manual_seed(915)
    for scale in (.05, 1., 15.):
        q = torch.randn(16, dtype=torch.float64) * scale
        k = torch.randn(24, 8, 16, dtype=torch.float64)
        v = torch.randn(24, 8, 16, dtype=torch.float64)
        keep = torch.arange(24) % 3 == 0
        logits = k @ q / 4
        dense = (logits.flatten().softmax(0) @ v.flatten(0, 1))
        sparse = (logits[keep].flatten().softmax(0) @ v[keep].flatten(0, 1))
        low = k[..., rotary:].amin(1)
        high = k[..., rotary:].amax(1)
        u = (low+high) @ q[rotary:]/2 + (high-low) @ q[rotary:].abs()/2
        u += q[:rotary].norm()*k[..., :rotary].norm(dim=-1).amax(1)
        upper = u / 4
        assert torch.all(upper + 1.e-10 >= logits.amax(1))
        z_kept = logits[keep].flatten().logsumexp(0)
        z_missing = logits[~keep].flatten().logsumexp(0)
        z_bound = (upper[~keep] + torch.log(q.new_tensor(8.))).logsumexp(0)
        epsilon = (z_missing - z_kept).sigmoid()
        assert epsilon <= (z_bound - z_kept).sigmoid() + 1.e-10
        assert (dense-sparse).norm() <= 2*epsilon*v.norm(dim=-1).amax() + 1.e-10


def test_uniform_pages_are_causal_disjoint_and_repeat_free():
    cfg = replace(CFG, block_size=2, q_block_size=1, strict_causal=True, coverage_blocks=8,
                  local_window_blocks=2, top_k_blocks=2, sink_blocks=1, min_root_nodes=6)
    k = torch.randn(2, 2, 177, 8)
    q = torch.randn(2, 4, 177, 8)
    levels = build_causal_tree(k, cfg.block_size, cfg.branch_factor, cfg.min_root_nodes)
    ids, counts = route_blocks_hierarchical(q, levels, cfg)
    for i in range(177):
        end = i//2
        span = max(0, end-3)
        expected = set(range(max(0, end-2), end+1)) | {0}
        if span:
            expected.update(1+(span*(2*j+1))//16 for j in range(8))
        row = ids[0, 0, i, :counts[0,0,i]].tolist()
        assert expected <= set(row)
        assert row == sorted(set(row)) and max(row) == end
        assert len(row) <= 14
    with pytest.raises(ValueError):
        route_blocks_hierarchical(q, levels, replace(cfg, strict_causal=False))
