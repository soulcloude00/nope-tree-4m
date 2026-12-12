"""Hierarchical Content-Routed Sparse Attention (H-SSA).

Bounded beam search over key boxes, followed by softmax on selected keys.
For fixed beam, branch, root cap and tile size, search is O(N log N).
A full-coordinate box gives an upper bound in exact arithmetic with radius
weight 1. Damped scores or projections onto unrotated dimensions are heuristics.
Strict mode uses only prefix information for every tile. The original mode
retains the pooled query and crossing-parent behavior for reproducibility.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False


if HAS_TRITON:
    @triton.jit
    def _scan_kv(Q, K, V, Partial, Lse, Activate, bias, rows, keys, kv_stride, scale,
                  G: tl.constexpr, SPLIT: tl.constexpr, M: tl.constexpr, D: tl.constexpr):
        # One program per group, strip of query rows and contiguous key interval.
        part = tl.program_id(0).to(tl.int64)
        head = tl.program_id(1).to(tl.int64)
        row = tl.program_id(2) * M + tl.arange(0, M)
        offset = head * G * rows + row
        d = tl.arange(0, D)
        valid = row < G * rows
        q = tl.load(Q + offset[:, None] * D + d[None, :], mask=valid[:, None], other=0.)
        query_pos = keys - rows + row % rows
        peak = tl.full([M], float("-inf"), tl.float32)
        total = tl.zeros([M], tl.float32)
        acc = tl.zeros([M, D], tl.float32)
        for block in range(0, tl.cdiv(tl.minimum(SPLIT, keys - part * SPLIT), 64)):
            pos = part * SPLIT + block * 64 + tl.arange(0, 64)
            addr = head * kv_stride + pos[:, None] * D + d[None, :]
            k = tl.load(K + addr, mask=pos[:, None] < keys, other=0.).to(q.dtype)
            logits = tl.dot(q, tl.trans(k)) * scale
            if Activate is not None:
                when = tl.load(Activate + part * (SPLIT // 64) + block)
                logits += tl.where(query_pos >= when, bias, 0.)[:, None]
            keep = pos[None, :] <= query_pos[:, None]
            logits = tl.where(keep, logits, float("-inf"))
            new_peak = tl.maximum(peak, tl.max(logits, 1))
            shift = tl.where(new_peak == float("-inf"), 0., new_peak)
            factor = tl.exp2(peak - shift)
            probs = tl.exp2(logits - shift[:, None])
            total = total * factor + tl.sum(probs, 1)
            v = tl.load(V + addr, mask=pos[:, None] < keys, other=0.).to(q.dtype)
            acc = acc * factor[:, None] + tl.dot(probs.to(q.dtype), v)
            peak = new_peak
        target = part * tl.num_programs(1) * G * rows + offset
        tl.store(Partial + target[:, None] * D + d[None, :],
                 acc / tl.maximum(total[:, None], 1.e-12), mask=valid[:, None])
        tl.store(Lse + target, (peak + tl.log2(tl.maximum(total, 1.e-12))) * 0.6931471805599453, mask=valid)

    @triton.jit
    def _pull_pages(Archive, Page, Dest, WIDTH: tl.constexpr, CHUNK: tl.constexpr):
        task = tl.program_id(0)
        i = task // (WIDTH // CHUNK)
        j = (task % (WIDTH // CHUNK)) * CHUNK + tl.arange(0, CHUNK)
        src = tl.load(Page + i).to(tl.int64)
        x = tl.load(Archive + src * WIDTH + j)
        tl.store(Dest + i.to(tl.int64) * WIDTH + j, x)


def pull_mapped_pages(ids, *archives):
    """Gather validated physical pages from pinned host storage on the current stream.

    Each archive has a linear page axis. The router owns validation of its page
    offsets. Synchronize once before returning so callers may safely reuse storage.
    """
    if (not HAS_TRITON or not ids.is_cuda or ids.ndim != 1 or not ids.is_contiguous()
            or ids.dtype != torch.long or not archives):
        raise ValueError("Expected contiguous CUDA page offsets and mapped archives")
    count = archives[0].size(0)
    for bank in archives:
        if (not bank.is_pinned() or not bank.is_contiguous() or bank.size(0) != count
                or (bank.dtype, bank.shape[1:]) not in ((torch.bfloat16, (64, 512)),
                                                       (torch.float8_e4m3fn, (64, 256)))):
            raise ValueError("Expected pinned BF16 or FP8 pages")
    with torch.cuda.device(ids.device):
        result = [bank.new_empty((ids.numel(), *bank.shape[1:]), device=ids.device) for bank in archives]
        if ids.numel():
            for bank, dst in zip(archives, result):
                if bank.dtype == torch.float8_e4m3fn:
                    bank, dst = bank.view(torch.uint8), dst.view(torch.uint8)
                width = bank.size(1) * bank.size(2)
                _pull_pages[(ids.numel()*(width//2048),)](bank, ids, dst, width, 2048)
            torch.cuda.current_stream().synchronize()
    return result


def split_read(q, k, v, scale, split=16384, hints=None):
    """Read contiguous KV intervals in parallel. Merge independent key intervals by their softmax mass."""
    if not HAS_TRITON or not q.is_cuda or q.device != k.device or q.device != v.device:
        raise ValueError("The split read requires CUDA tensors and Triton")
    _, hq, rows, d = q.shape
    _, hk, keys, _ = k.shape
    if (q.size(0) != 1 or k.size(0) != 1 or k.shape != v.shape or k.size(3) != d
            or (d, k.dtype) not in ((256, torch.float8_e4m3fn), (512, torch.bfloat16))
            or k.dtype != v.dtype or q.dtype != torch.bfloat16 or not hk or hq % hk
            or not 0 < rows <= min(512, keys) or k.stride() != v.stride() or k.stride()[-2:] != (d, 1)
            or split < 64 or split % 64):
        raise ValueError("Expected a BF16 suffix with a matching 256d FP8 or 512d BF16 cache")
    n = triton.cdiv(keys, split)
    if n * hq * rows * d > 2**29:
        raise ValueError("Increase split length to limit readout workspace")
    partial = q.new_empty((n, hq, rows, d))
    lse = q.new_empty((n, hq, rows), dtype=torch.float32)
    group = hq // hk
    tile = 32 if d == 512 else 64
    grid = (n, hk, triton.cdiv(rows*group, tile))
    activate, bias = hints if hints is not None else (None, 0.)
    if activate is not None and (activate.device != q.device or activate.dtype != torch.int32
            or not activate.is_contiguous() or activate.numel() < triton.cdiv(keys, 64)):
        raise ValueError("Expected one activation position per key page")
    _scan_kv[grid](q.contiguous(), k, v, partial, lse, activate, bias*1.4426950408889634,
                    rows, keys, k.stride(1), scale*1.4426950408889634, group, split, tile, d,
                    num_warps=8 if d == 512 else 4, num_stages=1 if d == 512 else 2)
    weights = torch.softmax(lse, dim=0)
    return (partial * weights.unsqueeze(-1)).sum(0, keepdim=True).to(q.dtype)


@dataclass
class HSSAConfig:
    block_size: int = 64
    q_block_size: int = 32
    branch_factor: int = 16
    top_k_blocks: int = 32         # 32 * 64 = 2,048 retrieved tokens
    local_window_blocks: int = 16  # 16 * 64 = 1,024 local tokens (+ current block)
    sink_blocks: int = 1           # 1 * 64 = 64 sink tokens
    beam_width: int = 16           # nodes kept per level during top-down tree search
    min_root_nodes: int = 4096     # stop tree coarsening once level has <= this many nodes (keeps boxes <= 1024 toks at 4M!)
    radius_weight: float = 1.0     # lambda in q·k_mid + lambda*|q|·k_rad (1.0 = exact upper bound, <1.0 = damped for diverse prose)
    routing_mode: str = "full"     # "full" (exact upper bound) or "nope" (position-invariant dims)
    nope_start_dim: int = 64       # Qwen3.5 partial_rotary_factor=0.25 -> dims [64:256] are NoPE
    dense_fallback_len: int = 2048 # use dense SDPA when L_k <= this threshold
    route_tile_chunk: int = 1024   # chunk query tiles during routing to keep peak memory O(1)
    strict_causal: bool = True     # set False only to reproduce the original router
    fused_children: bool = False   # score indexed child boxes in registers on BF16 CUDA
    heads_per_program: int = 1     # pack query heads that share an identical routed KV list
    coverage_blocks: int = 0       # optional uniformly spaced distant pages in strict mode


# ---------------------------------------------------------------------------
# 1. Causal Hierarchical Bounding-Box Tree (O(N) build, O(log N) query route)
# ---------------------------------------------------------------------------

def build_causal_tree(
    k: torch.Tensor,
    block_size: int = 64,
    branch_factor: int = 16,
    min_root_nodes: int = 64,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Build causal [k_mid, k_rad] bounding-box hierarchy over key blocks.

    Args:
        k: [B, H_kv, L_k, D]
    Returns:
        levels: list of (k_mid, k_rad), from level 0 (leaf blocks) to root level.
                Each tensor has shape [B, H_kv, N_l, D].
                Node j at level l covers leaf blocks [j * b^l, (j+1) * b^l).
    """
    B, H_kv, L_k, D = k.shape
    num_leaf = (L_k + block_size - 1) // block_size
    pad_len = num_leaf * block_size - L_k
    if pad_len > 0:
        # Pad with last valid key so min/max bounds aren't polluted by zeros
        pad_val = k[:, :, -1:, :].expand(B, H_kv, pad_len, D)
        k_padded = torch.cat([k, pad_val], dim=2)
    else:
        k_padded = k

    k_blocks = k_padded.view(B, H_kv, num_leaf, block_size, D)
    cur_min = k_blocks.amin(dim=3)
    cur_max = k_blocks.amax(dim=3)
    return build_tree_from_minmax(cur_min, cur_max, branch_factor=branch_factor, min_root_nodes=min_root_nodes)


def build_tree_from_minmax(
    leaf_min: torch.Tensor,
    leaf_max: torch.Tensor,
    branch_factor: int = 16,
    min_root_nodes: int = 64,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Build upper causal [k_mid, k_rad] tree levels from precomputed leaf min/max bounds."""
    B, H_kv, _, D = leaf_min.shape
    cur_min, cur_max = leaf_min, leaf_max
    levels: list[tuple[torch.Tensor, torch.Tensor]] = []
    while True:
        k_mid = 0.5 * (cur_max + cur_min)
        k_rad = 0.5 * (cur_max - cur_min)
        levels.append((k_mid, k_rad))
        n_nodes = cur_min.shape[2]
        if n_nodes <= min_root_nodes:
            break
        n_parent = (n_nodes + branch_factor - 1) // branch_factor
        pad_n = n_parent * branch_factor - n_nodes
        if pad_n > 0:
            cur_min = torch.cat([cur_min, cur_min[:, :, -1:, :].expand(B, H_kv, pad_n, D)], dim=2)
            cur_max = torch.cat([cur_max, cur_max[:, :, -1:, :].expand(B, H_kv, pad_n, D)], dim=2)
        cur_min = cur_min.view(B, H_kv, n_parent, branch_factor, D).amin(dim=3)
        cur_max = cur_max.view(B, H_kv, n_parent, branch_factor, D).amax(dim=3)

    return levels


def _score_nodes_upper_bound(
    q_aug: torch.Tensor,
    k_mid: torch.Tensor,
    k_rad: torch.Tensor,
) -> torch.Tensor:
    """Compute exact upper bound q·k_mid + |q|·k_rad via single matmul.

    Args:
        q_aug: [B, H_kv, N_q, G, 2*D]  where last dim is concat(q, |q|)
        k_mid, k_rad: [B, H_kv, N_nodes, D]
    Returns:
        scores: [B, H_kv, N_q, N_nodes] (max across the G query heads in each KV group)
    """
    k_aug = torch.cat([k_mid, k_rad], dim=-1)  # [B, H_kv, N_nodes, 2*D]
    B, H_kv, N_q, G, D2 = q_aug.shape
    q_flat = q_aug.reshape(B * H_kv, N_q * G, D2)
    k_flat = k_aug.reshape(B * H_kv, -1, D2)
    scores = torch.bmm(q_flat, k_flat.transpose(1, 2))  # [B*H_kv, N_q*G, N_nodes]
    scores = scores.view(B, H_kv, N_q, G, -1).amax(dim=3)  # max over GQA heads
    return scores


if HAS_TRITON:
    @triton.jit
    def _score_children(Q, Boxes, Ids, Out, tiles, head_stride, count, G: tl.constexpr,
                        D: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
        row = tl.program_id(0)
        head = row // tiles
        col = tl.program_id(1) * N + tl.arange(0, N)
        group = tl.arange(0, 16)
        # Each tile has different parents, but all its query heads share them.
        # Read just the selected boxes instead of expanding [head,tile,child,2D].
        ix = tl.load(Ids + row * count + col, mask=col < count, other=0).to(tl.int64)
        offset = head.to(tl.int64) * head_stride + ix * D
        scores = tl.zeros((16, N), tl.float32)
        for segment in tl.static_range(0, D, K):
            d = segment + tl.arange(0, K)
            q = tl.load(Q + (row * G + group[:, None]) * D + d[None, :],
                        mask=group[:, None] < G, other=0.)
            box = tl.load(Boxes + offset[:, None] + d[None, :])
            scores = tl.dot(q, tl.trans(box), scores)
        # Round at the same point as BF16 einsum before pooling across the group.
        rounded = scores.to(tl.bfloat16).to(tl.float32)
        best = tl.max(tl.where(group[:, None] < G, rounded, -float("inf")), 0)
        tl.store(Out + row * count + col, best, mask=col < count)


def score_children(queries, boxes, ids, fused):
    b, h, t, g, d = queries.shape
    n = ids.size(-1)
    if (fused and HAS_TRITON and queries.is_cuda and queries.dtype == boxes.dtype == torch.bfloat16
            and g <= 16 and d in (384, 512, 768, 1024) and torch.cuda.get_device_capability(queries.device)[0] >= 8):
        out = queries.new_empty((b, h, t, n))
        # A packed prefix view has excess capacity between heads. Pass the
        # physical stride so the launch does not copy the entire archive.
        boxes = boxes.flatten(0, 1)
        if boxes.stride()[-2:] != (d, 1):
            boxes = boxes.contiguous()
        with torch.cuda.device(queries.device):
            _score_children[(b*h*t, triton.cdiv(n, 64))](
                queries.contiguous(), boxes, ids.contiguous(), out,
                t, boxes.stride(0), n, g, d, 64, 64, num_warps=4, num_stages=2,
            )
        return out
    selected = torch.gather(boxes, 2, ids.reshape(b, h, t*n, 1).expand(-1, -1, -1, d))
    return torch.einsum("bhtgd,bhtcd->bhtgc", queries, selected.view(b, h, t, n, d)).amax(dim=3)


@torch.no_grad()
def route_blocks_hierarchical(
    q: torch.Tensor,
    levels: list[tuple[torch.Tensor, torch.Tensor]],
    cfg: HSSAConfig,
    q_start_pos: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Causal top-down beam search over the bounding-box tree.

    Args:
        q: [B, H_q, L_q, D]
        levels: output of build_causal_tree (level 0 = leaves, level -1 = root)
        cfg: HSSAConfig
        q_start_pos: absolute token index of q[:, :, 0] (0 for full prefill, past_len for decode/chunk)
    Returns:
        block_indices: [B, H_kv, N_q_tiles, M_max] int32 key-block indices (-1 for padding)
        num_blocks:    [B, H_kv, N_q_tiles] int32 valid block count per query tile
    """
    B, H_q, L_q, D = q.shape
    device = q.device
    B_blk, B_q, branch = cfg.block_size, cfg.q_block_size, cfg.branch_factor
    first = cfg.nope_start_dim if cfg.routing_mode == "nope" and cfg.nope_start_dim < D else 0
    q_r = q[..., first:]
    if isinstance(levels, list):
        k_aug_levels = [torch.cat((m[..., first:], r[..., first:]), -1) for m, r in levels]
    else:
        if (not cfg.strict_causal or levels.first_dim != first or levels.block_size != B_blk
                or levels.branch != branch):
            raise ValueError("Packed index requires matching strict routing geometry")
        k_aug_levels = levels.levels
    H_kv, num_leaf = k_aug_levels[0].shape[1:3]
    G = H_q // H_kv
    D_r = q_r.shape[-1]

    # Group queries into tiles of size B_q (for decode L_q=1, N_q_tiles=1)
    N_q_tiles = (L_q + B_q - 1) // B_q
    pad_q = N_q_tiles * B_q - L_q
    if pad_q > 0:
        q_pad = torch.cat([q_r, q_r[:, :, -1:, :].expand(B, H_q, pad_q, D_r)], dim=2)
    else:
        q_pad = q_r

    # Representative query per tile: mean over tile tokens for midpoint + max |q| for radius
    # Shape: [B, H_kv, N_q_tiles, G, D_r]
    q_tiles = q_pad.view(B, H_kv, G, N_q_tiles, B_q, D_r).permute(0, 1, 3, 2, 4, 5)
    if cfg.strict_causal:
        # The first query is visible to every row sharing this support.
        q_rep = q_tiles[..., 0, :]
        q_abs = q_rep.abs() * cfg.radius_weight
    else:
        q_rep = q_tiles.mean(dim=4)
        q_abs = q_tiles.abs().amax(dim=4) * cfg.radius_weight
    q_aug = torch.cat([q_rep, q_abs], dim=-1)  # [B, H_kv, N_q_tiles, G, 2*D_r]

    # Compute causal boundaries per query tile (in key-block coordinates)
    tile_idx = torch.arange(N_q_tiles, device=device)
    q_pos_start = q_start_pos + tile_idx * B_q
    q_pos_end = torch.clamp(q_pos_start + B_q - 1, max=q_start_pos + L_q - 1)
    max_causal_blk = torch.clamp(q_pos_end // B_blk, max=num_leaf - 1)  # inclusive
    # Local window covers [local_start_blk .. max_causal_blk]
    local_start_blk = torch.clamp((q_pos_start // B_blk) - cfg.local_window_blocks, min=0)
    # Distant region eligible for tree retrieval: [cfg.sink_blocks, local_start_blk)
    distant_end_blk = local_start_blk  # exclusive

    top_level = len(k_aug_levels) - 1
    n_top = k_aug_levels[top_level].shape[2]
    stride_top = branch ** top_level
    node_start_top = torch.arange(n_top, device=device) * stride_top
    node_end_top = node_start_top + stride_top
    offsets_branch = torch.arange(branch, device=device)

    max_local_span = cfg.local_window_blocks + (B_q // B_blk) + 2
    local_off = torch.arange(max_local_span, device=device)[None, :]
    sentinel = num_leaf + 1

    out_block_indices = []
    out_num_blocks = []

    # Process query tiles in chunks so peak memory stays O(1) even at 4M tokens
    for t0 in range(0, N_q_tiles, cfg.route_tile_chunk):
        t1 = min(t0 + cfg.route_tile_chunk, N_q_tiles)
        cur_tiles = t1 - t0

        q_aug_c = q_aug[:, :, t0:t1, :, :]  # [B, H_kv, cur_tiles, G, 2*D_r]
        distant_end_c = distant_end_blk[t0:t1]
        local_start_c = local_start_blk[t0:t1]
        max_causal_c = max_causal_blk[t0:t1]

        # Root level scoring
        q_flat = q_aug_c.reshape(B * H_kv, cur_tiles * G, 2 * D_r)
        k_top_flat = k_aug_levels[top_level].reshape(B * H_kv, n_top, 2 * D_r)
        scores = torch.bmm(q_flat, k_top_flat.transpose(1, 2)).view(B, H_kv, cur_tiles, G, n_top).amax(dim=3)

        if cfg.strict_causal:
            valid_top = (node_end_top[None, :] <= distant_end_c[:, None]) & (node_end_top[None, :] > cfg.sink_blocks)
        else:
            valid_top = (node_start_top[None, :] < distant_end_c[:, None]) & (node_end_top[None, :] > cfg.sink_blocks)
        scores = scores.masked_fill(~valid_top[None, None, :, :], float("-inf"))

        k_select = min(cfg.top_k_blocks if top_level == 0 else cfg.beam_width, n_top)
        top_scores, cand_idx = torch.topk(scores, k=k_select, dim=-1)

        # Descend remaining levels
        for lvl in range(top_level - 1, -1, -1):
            k_aug_l = k_aug_levels[lvl]
            n_l = k_aug_l.shape[2]
            stride_l = branch ** lvl

            if cfg.strict_causal:
                # At most one parent crosses the end of the distant region.
                # Its box may contain future information. Descend its already
                # complete children directly, outside the scored parent beam.
                cand_idx = cand_idx.masked_fill(~torch.isfinite(top_scores), -1)
                fringe = (distant_end_c // (stride_l * branch))[None, None, :, None]
                cand_idx = torch.cat((cand_idx, fringe.expand(B, H_kv, -1, -1)), dim=-1)
            child_idx = (cand_idx.unsqueeze(-1) * branch + offsets_branch).reshape(B, H_kv, cur_tiles, -1)
            in_bounds = child_idx < n_l
            if cfg.strict_causal:
                in_bounds &= child_idx >= 0
            child_idx_safe = child_idx.clamp(min=0, max=n_l - 1)

            N_cand = child_idx_safe.shape[-1]
            child_scores = score_children(q_aug_c, k_aug_l, child_idx_safe, cfg.fused_children)

            child_leaf_start = child_idx_safe * stride_l
            child_leaf_end = child_leaf_start + stride_l
            valid_child = (
                in_bounds
                & (child_leaf_start < distant_end_c[None, None, :, None])
                & (child_leaf_end > cfg.sink_blocks)
            )
            if cfg.strict_causal:
                valid_child &= child_leaf_end <= distant_end_c[None, None, :, None]
            child_scores = child_scores.masked_fill(~valid_child, float("-inf"))

            k_next = min(cfg.top_k_blocks if lvl == 0 else cfg.beam_width, N_cand)
            top_scores, sel_pos = torch.topk(child_scores, k=k_next, dim=-1)
            cand_idx = torch.gather(child_idx_safe, dim=-1, index=sel_pos)

        retrieved = torch.where(torch.isfinite(top_scores), cand_idx, torch.full_like(cand_idx, -1))

        sink_ids = torch.arange(cfg.sink_blocks, device=device)[None, :].expand(cur_tiles, -1)
        sink_ids = torch.where(sink_ids < local_start_c[:, None], sink_ids, torch.full_like(sink_ids, -1))
        sink_ids = sink_ids[None, None, :, :].expand(B, H_kv, -1, -1)

        local_ids = local_start_c[:, None] + local_off
        local_ids = torch.where(local_ids <= max_causal_c[:, None], local_ids, torch.full_like(local_ids, -1))
        local_ids = local_ids[None, None, :, :].expand(B, H_kv, -1, -1)

        if cfg.coverage_blocks:
            if not cfg.strict_causal or cfg.coverage_blocks < 0:
                raise ValueError("Coverage pages require strict routing and a positive count")
            # Choose the midpoint of each equal-width stratum in the distant
            # region. Compact duplicates after merging with the semantic beam.
            j = torch.arange(cfg.coverage_blocks, device=device)
            span = (local_start_c[:, None] - cfg.sink_blocks).clamp_min(0)
            uniform = cfg.sink_blocks + (span * (2*j+1)) // (2*cfg.coverage_blocks)
            uniform.masked_fill_(span == 0, -1)
            retrieved = torch.cat((retrieved, uniform[None,None].expand(B, H_kv, -1, -1)), -1)
        all_blocks = torch.cat([sink_ids, retrieved, local_ids], dim=-1).to(torch.int32)
        sortable = torch.where(all_blocks >= 0, all_blocks, torch.full_like(all_blocks, sentinel))
        sorted_blocks, _ = torch.sort(sortable, dim=-1)
        if cfg.coverage_blocks:
            duplicate = sorted_blocks[..., 1:] == sorted_blocks[..., :-1]
            sorted_blocks[..., 1:].masked_fill_(duplicate, sentinel)
            sorted_blocks = sorted_blocks.sort(-1).values
        valid_mask = sorted_blocks < sentinel
        out_block_indices.append(torch.where(valid_mask, sorted_blocks, torch.full_like(sorted_blocks, -1)))
        out_num_blocks.append(valid_mask.sum(dim=-1).to(torch.int32))

    return torch.cat(out_block_indices, dim=2), torch.cat(out_num_blocks, dim=2)


# ---------------------------------------------------------------------------
# 2. Fused Triton Block-Sparse FlashAttention Kernel
# ---------------------------------------------------------------------------

if HAS_TRITON:
    @triton.jit
    def _hssa_fwd_kernel(
        Q, K, V, Out,
        BlockIdx, NumBlocks,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_ob, stride_oh, stride_om, stride_od,
        stride_ib, stride_ih, stride_it, stride_ik,
        stride_nb, stride_nh, stride_nt,
        L_q, L_k, q_start_pos,
        sm_scale,
        G: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        PACK: tl.constexpr,
        WINDOW: tl.constexpr,
    ):
        pid_m = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64) * PACK
        pid_b = tl.program_id(2).to(tl.int64)
        pid_kv = pid_h // G

        # Each packed head keeps its own softmax and absolute causal position.
        # The program reads K and V once for all rows of the shared tile.
        tile: tl.constexpr = BLOCK_M // PACK
        row = tl.arange(0, BLOCK_M).to(tl.int64)
        offs_m = pid_m * tile + row % tile
        offs_h = pid_h + row // tile
        offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
        mask_m = offs_m < L_q

        q_ptrs = Q + pid_b * stride_qb + offs_h[:, None] * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        n_blks = tl.load(NumBlocks + pid_b * stride_nb + pid_kv * stride_nh + pid_m * stride_nt)
        idx_base = BlockIdx + pid_b * stride_ib + pid_kv * stride_ih + pid_m * stride_it

        q_abs_pos = q_start_pos + offs_m
        offs_n_local = tl.arange(0, BLOCK_N).to(tl.int64)
        qk_scale = sm_scale * 1.4426950408889634  # 1 / ln(2)

        k_base = K + pid_b * stride_kb + pid_kv * stride_kh
        v_base = V + pid_b * stride_vb + pid_kv * stride_vh

        for blk_i in range(0, n_blks):
            kv_blk = tl.load(idx_base + blk_i * stride_ik).to(tl.int64)
            offs_n = kv_blk * BLOCK_N + offs_n_local
            mask_n = offs_n < L_k

            k_ptrs = k_base + offs_n[None, :] * stride_kn + offs_d[:, None] * stride_kd
            k = tl.load(k_ptrs, mask=mask_n[None, :], other=0.0).to(q.dtype)

            qk = tl.dot(q, k) * qk_scale
            causal_mask = (offs_n[None, :] <= q_abs_pos[:, None]) & mask_n[None, :]
            if WINDOW > 0:
                causal_mask &= offs_n[None, :] > q_abs_pos[:, None] - WINDOW
            qk = tl.where(causal_mask, qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            p = tl.where(causal_mask, p, 0.0)

            alpha = tl.math.exp2(m_i - m_ij)
            if WINDOW > 0:
                # A later row in a sliding tile may skip the entire first page.
                alpha = tl.where(m_ij == float("-inf"), 1.0, alpha)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v_ptrs = v_base + offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vd
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0).to(q.dtype)
            acc += tl.dot(p.to(q.dtype), v)
            m_i = m_ij

        acc = acc / tl.maximum(l_i[:, None], 1e-6)
        o_ptrs = Out + pid_b * stride_ob + offs_h[:, None] * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
        tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=mask_m[:, None])


def hssa_block_sparse_triton(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_indices: torch.Tensor,
    num_blocks: torch.Tensor,
    sm_scale: float,
    cfg: HSSAConfig,
    q_start_pos: int = 0,
    window: int = 0,
) -> torch.Tensor:
    """Launch fused Triton block-sparse FlashAttention."""
    assert HAS_TRITON, "Triton is required for hssa_block_sparse_triton"
    B, H_q, L_q, D = q.shape
    H_kv = k.shape[1]
    L_k = k.shape[2]
    G = H_q // H_kv

    q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    if v.stride(-1) != 1:
        v = v.contiguous()
    block_indices = block_indices.contiguous()
    num_blocks = num_blocks.contiguous()
    out = torch.empty_like(q)

    N_q_tiles = (L_q + cfg.q_block_size - 1) // cfg.q_block_size
    pack = cfg.heads_per_program
    if pack not in (1, 2, 4) or G % pack or (pack > 1 and (D > 256 or cfg.q_block_size > 32)):
        raise ValueError("Pack must divide the query group and fit the tile geometry")
    grid = (N_q_tiles, H_q // pack, B)

    _hssa_fwd_kernel[grid](
        q, k, v, out,
        block_indices, num_blocks,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        block_indices.stride(0), block_indices.stride(1), block_indices.stride(2), block_indices.stride(3),
        num_blocks.stride(0), num_blocks.stride(1), num_blocks.stride(2),
        L_q, L_k, q_start_pos,
        sm_scale,
        G=G,
        BLOCK_M=cfg.q_block_size * pack,
        BLOCK_N=cfg.block_size,
        HEAD_DIM=D,
        PACK=pack,
        WINDOW=window,
        num_warps=8 if D == 512 or pack == 4 else 4,
        num_stages=1 if D == 512 else 2,
    )
    return out


if HAS_TRITON:
    @triton.jit
    def _hssa_fwd_staged_kernel(
        Q, KStage, VStage, Out,
        StageIdx, OrigIdx, NumBlocks, PageBias,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_ob, stride_oh, stride_om, stride_od,
        stride_ib, stride_ih, stride_it, stride_ik,
        stride_nb, stride_nh, stride_nt,
        L_q, L_k, q_start_pos,
        sm_scale,
        G: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        TILE: tl.constexpr,
        PACK: tl.constexpr,
        WEIGHTED: tl.constexpr,
    ):
        """Fused block-sparse FlashAttention over a GPU scratchpad staged from CPU RAM.

        StageIdx gives the physical block slot in KStage/VStage; OrigIdx gives the
        logical sequence block index for exact causal masking & L_k bounds.
        """
        pid_m = tl.program_id(0).to(tl.int64)
        pid_h = tl.program_id(1).to(tl.int64) * PACK
        pid_b = tl.program_id(2).to(tl.int64)
        pid_kv = pid_h // G

        # Short suffixes may use one support per row. Pack heads sharing a KV
        # list to fill the matrix multiply, and mask extra rows in the last tile.
        row = tl.arange(0, BLOCK_M).to(tl.int64)
        offs_m = pid_m * TILE + row % TILE
        offs_h = pid_h + row // TILE
        offs_d = tl.arange(0, HEAD_DIM).to(tl.int64)
        mask_m = (offs_m < L_q) & (row < TILE * PACK)

        q_ptrs = Q + pid_b * stride_qb + offs_h[:, None] * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qd
        q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

        m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        n_blks = tl.load(NumBlocks + pid_b * stride_nb + pid_kv * stride_nh + pid_m * stride_nt)
        sidx_base = StageIdx + pid_b * stride_ib + pid_kv * stride_ih + pid_m * stride_it
        oidx_base = OrigIdx + pid_b * stride_ib + pid_kv * stride_ih + pid_m * stride_it

        q_abs_pos = q_start_pos + offs_m
        offs_n_local = tl.arange(0, BLOCK_N).to(tl.int64)
        qk_scale = sm_scale * 1.4426950408889634

        k_base = KStage + pid_b * stride_kb + pid_kv * stride_kh
        v_base = VStage + pid_b * stride_vb + pid_kv * stride_vh

        for blk_i in range(0, n_blks):
            s_blk = tl.load(sidx_base + blk_i * stride_ik).to(tl.int64)
            o_blk = tl.load(oidx_base + blk_i * stride_ik).to(tl.int64)
            offs_stage = s_blk * BLOCK_N + offs_n_local
            offs_orig = o_blk * BLOCK_N + offs_n_local
            mask_n = offs_orig < L_k

            k_ptrs = k_base + offs_stage[None, :] * stride_kn + offs_d[:, None] * stride_kd
            k = tl.load(k_ptrs, mask=mask_n[None, :], other=0.0).to(q.dtype)

            qk = tl.dot(q, k) * qk_scale
            if WEIGHTED:
                offset = pid_b * stride_ib + pid_kv * stride_ih + pid_m * stride_it + blk_i * stride_ik
                qk += tl.load(PageBias + offset) * 1.4426950408889634
            causal_mask = (offs_orig[None, :] <= q_abs_pos[:, None]) & mask_n[None, :]
            qk = tl.where(causal_mask, qk, float("-inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            p = tl.math.exp2(qk - m_ij[:, None])
            p = tl.where(causal_mask, p, 0.0)

            alpha = tl.math.exp2(m_i - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v_ptrs = v_base + offs_stage[:, None] * stride_vn + offs_d[None, :] * stride_vd
            v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0).to(q.dtype)
            acc += tl.dot(p.to(q.dtype), v)
            m_i = m_ij

        acc = acc / tl.maximum(l_i[:, None], 1e-6)
        o_ptrs = Out + pid_b * stride_ob + offs_h[:, None] * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :] * stride_od
        tl.store(o_ptrs, acc.to(Out.dtype.element_ty), mask=mask_m[:, None])


def hssa_block_sparse_triton_staged(
    q: torch.Tensor,
    k_stage: torch.Tensor,
    v_stage: torch.Tensor,
    stage_indices: torch.Tensor,
    orig_indices: torch.Tensor,
    num_blocks: torch.Tensor,
    L_k: int,
    sm_scale: float,
    cfg: HSSAConfig,
    q_start_pos: int = 0,
    *, page_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Launch fused Triton block-sparse FlashAttention over CPU-staged GPU scratchpad."""
    assert HAS_TRITON, "Triton is required for hssa_block_sparse_triton_staged"
    B, H_q, L_q, D = q.shape
    H_kv = k_stage.shape[1]
    G = H_q // H_kv

    q = q.contiguous()
    stage_indices = stage_indices.contiguous()
    orig_indices = orig_indices.contiguous()
    num_blocks = num_blocks.contiguous()
    out = torch.empty_like(q)

    N_q_tiles = (L_q + cfg.q_block_size - 1) // cfg.q_block_size
    pack = cfg.heads_per_program
    if (pack < 1 or G % pack or H_q % H_kv or cfg.q_block_size < 1
            or cfg.q_block_size * pack > 64):
        raise ValueError("Packed rows must fit a tile and share a KV head")
    if page_bias is not None:
        if page_bias.shape != stage_indices.shape or page_bias.device != q.device or page_bias.dtype != torch.float32:
            raise ValueError("Expected a float32 bias per physical stage entry")
        page_bias = page_bias.contiguous()
    grid = (N_q_tiles, H_q // pack, B)

    _hssa_fwd_staged_kernel[grid](
        q, k_stage, v_stage, out,
        stage_indices, orig_indices, num_blocks, page_bias,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k_stage.stride(0), k_stage.stride(1), k_stage.stride(2), k_stage.stride(3),
        v_stage.stride(0), v_stage.stride(1), v_stage.stride(2), v_stage.stride(3),
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        stage_indices.stride(0), stage_indices.stride(1), stage_indices.stride(2), stage_indices.stride(3),
        num_blocks.stride(0), num_blocks.stride(1), num_blocks.stride(2),
        L_q, L_k, q_start_pos,
        sm_scale,
        G=G,
        BLOCK_M=max(16, triton.next_power_of_2(cfg.q_block_size * pack)),
        TILE=cfg.q_block_size,
        PACK=pack,
        WEIGHTED=page_bias is not None,
        BLOCK_N=cfg.block_size,
        HEAD_DIM=D,
        num_warps=8 if D == 512 else 4,
        num_stages=1 if D == 512 else 2,
    )
    return out
# ---------------------------------------------------------------------------

def hssa_block_sparse_pytorch(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_indices: torch.Tensor,
    num_blocks: torch.Tensor,
    sm_scale: float,
    cfg: HSSAConfig,
    q_start_pos: int = 0,
) -> torch.Tensor:
    """Exact differentiable PyTorch block-sparse attention (for unit tests & training)."""
    B, H_q, L_q, D = q.shape
    H_kv, L_k = k.shape[1], k.shape[2]
    G = H_q // H_kv
    B_blk = cfg.block_size
    B_q = cfg.q_block_size
    device = q.device

    num_leaf = (L_k + B_blk - 1) // B_blk
    pad_k = num_leaf * B_blk - L_k
    if pad_k > 0:
        k_pad = F.pad(k, (0, 0, 0, pad_k))
        v_pad = F.pad(v, (0, 0, 0, pad_k))
    else:
        k_pad, v_pad = k, v
    k_blks = k_pad.view(B, H_kv, num_leaf, B_blk, D)
    v_blks = v_pad.view(B, H_kv, num_leaf, B_blk, D)

    N_q_tiles = (L_q + B_q - 1) // B_q
    M_max = block_indices.shape[-1]
    out_chunks = []

    # Bound workspace for one chunk. Inputs, gradients and outputs still scale with length.
    tile_chunk = 32

    def _run_chunk(q_c_in, k_blks_in, v_blks_in, idx_c_in, t0_val: int, t1_val: int, pad_q_c: int):
        cur_tiles = t1_val - t0_val
        q_c = q_c_in
        if pad_q_c > 0:
            q_c = F.pad(q_c, (0, 0, 0, pad_q_c))
        q_c = q_c.view(B, H_kv, G, cur_tiles, B_q, D).permute(0, 1, 3, 2, 4, 5)  # [B, H_kv, T, G, B_q, D]

        valid_blk = idx_c_in >= 0
        idx_safe = idx_c_in.clamp(min=0)

        flat_idx = idx_safe.reshape(B, H_kv, cur_tiles * M_max)
        k_sel = torch.gather(
            k_blks_in, 2, flat_idx[:, :, :, None, None].expand(B, H_kv, cur_tiles * M_max, B_blk, D)
        ).view(B, H_kv, cur_tiles, M_max * B_blk, D)
        v_sel = torch.gather(
            v_blks_in, 2, flat_idx[:, :, :, None, None].expand(B, H_kv, cur_tiles * M_max, B_blk, D)
        ).view(B, H_kv, cur_tiles, M_max * B_blk, D)

        tok_off = torch.arange(B_blk, device=device)[None, None, None, None, :]
        k_pos = (idx_safe.unsqueeze(-1) * B_blk + tok_off).view(B, H_kv, cur_tiles, M_max * B_blk)
        k_valid = valid_blk.unsqueeze(-1).expand(-1, -1, -1, -1, B_blk).reshape(B, H_kv, cur_tiles, M_max * B_blk)
        k_valid = k_valid & (k_pos < L_k)

        q_pos = (
            q_start_pos
            + (torch.arange(t0_val, t1_val, device=device)[:, None] * B_q + torch.arange(B_q, device=device)[None, :])
        )
        causal = (k_pos[:, :, :, None, :] <= q_pos[None, None, :, :, None]) & k_valid[:, :, :, None, :]

        # Use fused SDPA over the gathered blocks (avoids materializing float32 [T, G, B_q, M*B_blk] logits/probs!)
        N_batch = B * H_kv * cur_tiles
        q_sdpa = q_c.reshape(N_batch, G, B_q, D)
        k_sdpa = k_sel.reshape(N_batch, 1, M_max * B_blk, D).expand(N_batch, G, M_max * B_blk, D)
        v_sdpa = v_sel.reshape(N_batch, 1, M_max * B_blk, D).expand(N_batch, G, M_max * B_blk, D)
        mask_sdpa = causal.reshape(N_batch, 1, B_q, M_max * B_blk)

        # Ensure padded query rows have at least one unmasked key so SDPA never produces NaN
        any_valid = mask_sdpa.any(dim=-1, keepdim=True)
        mask_sdpa = torch.where(any_valid, mask_sdpa, torch.cat([torch.ones_like(mask_sdpa[..., :1]), mask_sdpa[..., 1:]], dim=-1))

        out_c = F.scaled_dot_product_attention(q_sdpa, k_sdpa, v_sdpa, attn_mask=mask_sdpa, scale=sm_scale)
        out_c = torch.where(any_valid, out_c, torch.zeros_like(out_c))
        out_c = out_c.view(B, H_kv, cur_tiles, G, B_q, D).permute(0, 1, 3, 2, 4, 5).reshape(B, H_q, cur_tiles * B_q, D)
        if pad_q_c > 0:
            out_c = out_c[:, :, :-pad_q_c, :]
        return out_c

    use_ckpt = torch.is_grad_enabled() and N_q_tiles > tile_chunk
    if use_ckpt:
        from torch.utils.checkpoint import checkpoint
    for t0 in range(0, N_q_tiles, tile_chunk):
        t1 = min(t0 + tile_chunk, N_q_tiles)
        q0 = t0 * B_q
        q1 = min(t1 * B_q, L_q)
        pad_q_chunk = (t1 - t0) * B_q - (q1 - q0)
        q_c_in = q[:, :, q0:q1, :]
        idx_c_in = block_indices[:, :, t0:t1, :]

        if use_ckpt:
            out_c = checkpoint(
                _run_chunk, q_c_in, k_blks, v_blks, idx_c_in, t0, t1, pad_q_chunk, use_reentrant=False
            )
        else:
            out_c = _run_chunk(q_c_in, k_blks, v_blks, idx_c_in, t0, t1, pad_q_chunk)
        out_chunks.append(out_c)

    return torch.cat(out_chunks, dim=2)


# ---------------------------------------------------------------------------
# 4. Unified Entry Point
# ---------------------------------------------------------------------------

def hssa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cfg: HSSAConfig,
    sm_scale: float | None = None,
    q_start_pos: int | None = None,
    use_triton: bool = True,
    precomputed_tree: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
) -> torch.Tensor:
    """Run H-SSA attention.

    Args:
        q: [B, H_q, L_q, D]
        k: [B, H_kv, L_k, D]
        v: [B, H_kv, L_k, D]
    Returns:
        out: [B, H_q, L_q, D]
    """
    B, H_q, L_q, D = q.shape
    L_k = k.shape[2]
    if sm_scale is None:
        sm_scale = D ** -0.5
    if q_start_pos is None:
        q_start_pos = L_k - L_q

    # If sequence is short enough that sparse budget >= L_k, dense SDPA is exact & fastest
    budget_tokens = (cfg.sink_blocks + cfg.top_k_blocks + cfg.local_window_blocks + 2) * cfg.block_size
    if L_k <= max(cfg.dense_fallback_len, budget_tokens):
        H_kv = k.shape[1]
        k_d = k.to(q.dtype) if k.dtype != q.dtype else k
        v_d = v.to(q.dtype) if v.dtype != q.dtype else v
        if H_q != H_kv:
            k_exp = k_d.repeat_interleave(H_q // H_kv, dim=1)
            v_exp = v_d.repeat_interleave(H_q // H_kv, dim=1)
        else:
            k_exp, v_exp = k_d, v_d
        if L_q == 1:
            return F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False, scale=sm_scale)
        if L_q == L_k and q_start_pos == 0:
            return F.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=sm_scale)
        q_pos = torch.arange(q_start_pos, L_k, device=q.device)[:, None]
        k_pos = torch.arange(L_k, device=q.device)[None, :]
        return F.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=(k_pos <= q_pos), scale=sm_scale)

    tree = precomputed_tree if precomputed_tree is not None else build_causal_tree(
        k, block_size=cfg.block_size, branch_factor=cfg.branch_factor, min_root_nodes=cfg.min_root_nodes
    )
    block_indices, num_blocks = route_blocks_hierarchical(q, tree, cfg, q_start_pos=q_start_pos)

    if use_triton and HAS_TRITON and q.is_cuda and not torch.is_grad_enabled():
        return hssa_block_sparse_triton(q, k, v, block_indices, num_blocks, sm_scale, cfg, q_start_pos=q_start_pos)
    return hssa_block_sparse_pytorch(q, k, v, block_indices, num_blocks, sm_scale, cfg, q_start_pos=q_start_pos)
