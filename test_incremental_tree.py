"""The incremental index must agree with a full rebuild on every eligible page."""
from dataclasses import replace

import pytest
import torch

from hssa_core import HSSAConfig, build_causal_tree, route_blocks_hierarchical
from incremental_tree import IncrementalTree
from qwen35_hssa import HSSAFp8KVBuffer


@pytest.mark.parametrize("routing_mode", ["full", "nope"])
@pytest.mark.parametrize("roots", [2, 7, 256])
def test_incremental_matches_complete_boxes_and_routes(routing_mode, roots):
    torch.manual_seed(173)
    cfg = HSSAConfig(strict_causal=True, routing_mode=routing_mode, nope_start_dim=8,
                     block_size=4, branch_factor=3, min_root_nodes=roots, q_block_size=3,
                     top_k_blocks=2, beam_width=3, local_window_blocks=2, radius_weight=.1)
    keys = torch.randn(2, 2, 417, 32).bfloat16()
    tree = IncrementalTree(keys, cfg)
    first = 8 if routing_mode == "nope" else 0
    for _ in range(2):
        tree.reset()
        keys.normal_()
        lo = 0
        for end in [1, 2, 4, 7, 8, 16, 29, 43, 45, 70, 111, 130, 217, 220, 221, 410, 417]:
            packed = tree.append(lo, keys[:, :, lo:end])
            ref = build_causal_tree(keys[:, :, :end], cfg.block_size, cfg.branch_factor, roots)
            assert len(packed.levels) == len(ref)
            for i, ((m, r), data) in enumerate(zip(ref, packed.levels)):
                assert data.data_ptr() == tree.levels[i].data_ptr()
                count = end // (cfg.block_size * cfg.branch_factor**i)
                target = torch.cat((m[..., first:], r[..., first:]), -1)
                assert target.shape == data.shape
                torch.testing.assert_close(data[:, :, :count], target[:, :, :count], atol=0, rtol=0)
            q = torch.randn(2, 4, end-lo, 32).bfloat16()
            expected = route_blocks_hierarchical(q, ref, cfg, lo)
            got = route_blocks_hierarchical(q, packed, cfg, lo)
            for left, right in zip(expected, got):
                torch.testing.assert_close(left, right, rtol=0, atol=0)
            lo = end


def test_protects_incomplete_geometry_and_reset():
    cfg = HSSAConfig(strict_causal=True, block_size=4, branch_factor=2, min_root_nodes=4)
    x = torch.randn(1, 2, 36, 32).bfloat16()
    buf = HSSAFp8KVBuffer(36, 2, 32, 4, 2, x.device, stream_cfg=cfg)
    _, _, packed = buf.append(x[:, :, :32], x[:, :, :32])
    for invalid in [replace(cfg, strict_causal=False), replace(cfg, branch_factor=4)]:
        with pytest.raises(ValueError):
            route_blocks_hierarchical(x[:, :, :1], packed, invalid, 31)
    buf.append(x[:, :, 32:34], x[:, :, 32:34], index=False)
    with pytest.raises(ValueError):
        buf.append(x[:, :, 34:], x[:, :, 34:])
    assert buf.seq_len == 34
    buf.reset()
    assert buf.append(x, x)[2].levels[0].size(2) == 9


@pytest.mark.parametrize("use_index", [True, False])
def test_dense_transition_rejected_before_mutation(use_index):
    cfg = HSSAConfig(strict_causal=True, block_size=4, branch_factor=2, min_root_nodes=4)
    x = torch.randn(1, 2, 36, 32).bfloat16()
    buf = HSSAFp8KVBuffer(36, 2, 32, 4, 2, x.device, stream_cfg=cfg if use_index else None)
    buf.append(x[:, :, :12], x[:, :, :12], index=False)
    with pytest.raises(ValueError, match="unindexed"):
        buf.append(x[:, :, 12:], x[:, :, 12:])
    assert buf.seq_len == 12
    assert buf.append(x[:, :, 12:], x[:, :, 12:], index=False)[0].size(2) == 36
    buf.reset()
    with pytest.raises(ValueError, match="compatible"):
        buf.append(x, x[:, :, :-1])
    assert buf.seq_len == 0 and buf.append(x, x)[2] is not None
