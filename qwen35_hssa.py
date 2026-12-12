"""Drop-in H-SSA attention surgery for Qwen3.5 models (e.g. Qwen/Qwen3.5-4B).

Replaces all full quadratic Qwen3_5Attention layers (8 of 32 in Qwen3.5-4B)
with Hierarchical Content-Routed Sparse Attention (H-SSA), leaving the 24
already-linear Gated DeltaNet layers untouched. For long streamed prompts,
use strict routing and the incremental index to bound summary maintenance.
The reference cache rebuilds upper levels once per prefill chunk.

Supports an optional pre-allocated FP8 (float8_e4m3fn) KV cache with incremental
BF16 leaf bounding-box maintenance for zero-copy 4M+ token inference.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers.models.qwen3_5.modeling_qwen3_5 import apply_rotary_pos_emb

from hssa_core import (
    HSSAConfig,
    build_causal_tree,
    build_tree_from_minmax,
    hssa_attention,
    hssa_block_sparse_triton_staged,
    route_blocks_hierarchical,
)


class HSSAFp8KVBuffer:
    """Preallocated KV with BF16 leaf bounds. Also supports matched BF16 controls."""

    def __init__(
        self,
        max_len: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int,
        branch_factor: int,
        device: torch.device,
        batch_size: int = 1,
        min_root_nodes: int = 4096,
        dtype: torch.dtype = torch.float8_e4m3fn,
        stream_cfg: HSSAConfig | None = None,
    ):
        self.max_len = max_len
        self.block_size = block_size
        self.branch_factor = branch_factor
        self.min_root_nodes = min_root_nodes
        self.seq_len = 0
        self.index_complete = True

        if dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise ValueError("Use BF16 or E4M3 for resident KV")
        self.k_buf = torch.empty(batch_size, num_kv_heads, max_len, head_dim, dtype=dtype, device=device)
        self.v_buf = torch.empty_like(self.k_buf)

        self.incremental = None
        if stream_cfg is not None:
            from incremental_tree import IncrementalTree
            self.incremental = IncrementalTree(self.k_buf, stream_cfg)
            return
        max_blocks = (max_len + block_size - 1) // block_size
        self.leaf_min = torch.full((batch_size, num_kv_heads, max_blocks, head_dim), float("inf"), dtype=torch.bfloat16, device=device)
        self.leaf_max = torch.full((batch_size, num_kv_heads, max_blocks, head_dim), float("-inf"), dtype=torch.bfloat16, device=device)
        self._cached_tree: tuple[int, list[tuple[torch.Tensor, torch.Tensor]]] | None = None

    def reset(self):
        self.seq_len = 0
        self.index_complete = True
        if self.incremental is not None:
            self.incremental.reset()
            return
        self.leaf_min.fill_(float("inf"))
        self.leaf_max.fill_(float("-inf"))
        self._cached_tree = None

    def append(self, new_k: torch.Tensor, new_v: torch.Tensor, *, index=True):
        """Write the next chunk in place. A dense-only trial never builds the routing tree."""
        if index and not self.index_complete:
            raise ValueError("Reset the cache before routing after an unindexed append")
        if (new_k.ndim != 4 or new_k.shape != new_v.shape or new_k.size(2) == 0
                or new_k.shape[:2] != self.k_buf.shape[:2] or new_k.size(-1) != self.k_buf.size(-1)):
            raise ValueError("Expected compatible nonempty K and V tensors")
        if index and self.incremental is not None and new_k.dtype != torch.bfloat16:
            raise ValueError("The packed index requires BF16 keys")
        L_new = new_k.shape[2]
        start = self.seq_len
        end = start + L_new
        if end > self.max_len:
            raise ValueError(f"KV buffer overflow: {end} > {self.max_len}")

        fp8 = self.k_buf.dtype == torch.float8_e4m3fn
        self.k_buf[:, :, start:end, :] = new_k.clamp(-440., 440.) if fp8 else new_k
        self.v_buf[:, :, start:end, :] = new_v.clamp(-440., 440.) if fp8 else new_v
        self.seq_len = end
        if not index:
            self.index_complete = False
            return self.k_buf[:, :, :end, :], self.v_buf[:, :, :end, :], None

        if self.incremental is not None:
            tree = self.incremental.append(start, new_k)
            return self.k_buf[:, :, :end, :], self.v_buf[:, :, :end, :], tree

        # Update leaf [min, max] incrementally in BF16 for only the touched blocks
        B_blk = self.block_size
        first_blk = start // B_blk
        last_blk = (end - 1) // B_blk

        # Fast path when aligned to block boundaries (normal chunked prefill)
        if start % B_blk == 0 and L_new >= B_blk:
            n_full = L_new // B_blk
            full_len = n_full * B_blk
            k_full = new_k[:, :, :full_len, :].view(new_k.shape[0], new_k.shape[1], n_full, B_blk, new_k.shape[3])
            self.leaf_min[:, :, first_blk : first_blk + n_full, :] = k_full.amin(dim=3)
            self.leaf_max[:, :, first_blk : first_blk + n_full, :] = k_full.amax(dim=3)
            rem = L_new - full_len
            if rem > 0:
                tail = new_k[:, :, full_len:, :]
                tb = first_blk + n_full
                self.leaf_min[:, :, tb, :] = tail.amin(dim=2)
                self.leaf_max[:, :, tb, :] = tail.amax(dim=2)
        else:
            # General path (decode L_new=1 or unaligned chunk)
            for b_idx in range(first_blk, last_blk + 1):
                b_start = max(start, b_idx * B_blk) - start
                b_end = min(end, (b_idx + 1) * B_blk) - start
                seg = new_k[:, :, b_start:b_end, :]
                self.leaf_min[:, :, b_idx, :] = torch.minimum(self.leaf_min[:, :, b_idx, :], seg.amin(dim=2))
                self.leaf_max[:, :, b_idx, :] = torch.maximum(self.leaf_max[:, :, b_idx, :], seg.amax(dim=2))

        num_leaf = (end + B_blk - 1) // B_blk
        # Reuse upper tree during decode until a new block is created
        if L_new == 1 and self._cached_tree is not None and self._cached_tree[0] == num_leaf:
            tree = self._cached_tree[1]
        else:
            tree = build_tree_from_minmax(
                self.leaf_min[:, :, :num_leaf, :],
                self.leaf_max[:, :, :num_leaf, :],
                branch_factor=self.branch_factor,
                min_root_nodes=self.min_root_nodes,
            )
            self._cached_tree = (num_leaf, tree)

        return self.k_buf[:, :, :end, :], self.v_buf[:, :, :end, :], tree


class HSSACpuOffloadKVBuffer:
    """CPU-offloaded FP8 KV cache and GPU-resident bounding-box tree.

    Stores KV in pinned host memory, then stages the union of selected
    blocks on the GPU. Device peak depends on chunk length and page overlap.
    """

    def __init__(
        self,
        max_len: int,
        num_kv_heads: int,
        head_dim: int,
        block_size: int,
        branch_factor: int,
        device: torch.device,
        batch_size: int = 1,
        min_root_nodes: int = 4096,
    ):
        assert batch_size == 1, "HSSACpuOffloadKVBuffer currently supports batch_size=1"
        self.max_len = max_len
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.block_size = block_size
        self.branch_factor = branch_factor
        self.min_root_nodes = min_root_nodes
        self.device = device
        self.seq_len = 0

        self.max_blocks = (max_len + block_size - 1) // block_size
        # Block-major pinned host RAM for fast contiguous per-block DMA
        self.k_cpu = torch.empty(
            (num_kv_heads, self.max_blocks, block_size, head_dim),
            dtype=torch.float8_e4m3fn,
            pin_memory=True,
        )
        self.v_cpu = torch.empty(
            (num_kv_heads, self.max_blocks, block_size, head_dim),
            dtype=torch.float8_e4m3fn,
            pin_memory=True,
        )

        # Tiny GPU-resident leaf bounds (~2.0 GB across all 8 layers at 4M tokens)
        self.leaf_min = torch.full(
            (1, num_kv_heads, self.max_blocks, head_dim), float("inf"), dtype=torch.bfloat16, device=device
        )
        self.leaf_max = torch.full(
            (1, num_kv_heads, self.max_blocks, head_dim), float("-inf"), dtype=torch.bfloat16, device=device
        )
        self._cached_tree: tuple[int, list[tuple[torch.Tensor, torch.Tensor]]] | None = None

    def reset(self):
        self.seq_len = 0
        self.leaf_min.fill_(float("inf"))
        self.leaf_max.fill_(float("-inf"))
        self._cached_tree = None

    def append_and_attend(
        self,
        q: torch.Tensor,
        new_k: torch.Tensor,
        new_v: torch.Tensor,
        cfg: HSSAConfig,
        sm_scale: float,
    ) -> torch.Tensor:
        """Append new BF16 K/V to pinned CPU RAM, update GPU tree, stage selected blocks, run Triton."""
        L_new = new_k.shape[2]
        start = self.seq_len
        end = start + L_new
        assert end <= self.max_len, f"CPU-offload KV overflow: {end} > {self.max_len}"
        B_blk = self.block_size

        # 1. Quantize to FP8 on GPU (halves PCIe transfer) and copy to pinned CPU blocks
        k_fp8_cpu = new_k[0].clamp(-440.0, 440.0).to(torch.float8_e4m3fn).to("cpu")
        v_fp8_cpu = new_v[0].clamp(-440.0, 440.0).to(torch.float8_e4m3fn).to("cpu")

        first_blk = start // B_blk
        last_blk = (end - 1) // B_blk
        if start % B_blk == 0 and L_new >= B_blk:
            n_full = L_new // B_blk
            full_len = n_full * B_blk
            self.k_cpu[:, first_blk : first_blk + n_full] = k_fp8_cpu[:, :full_len].view(
                self.num_kv_heads, n_full, B_blk, self.head_dim
            )
            self.v_cpu[:, first_blk : first_blk + n_full] = v_fp8_cpu[:, :full_len].view(
                self.num_kv_heads, n_full, B_blk, self.head_dim
            )
            # Update GPU leaf bounds for full blocks
            k_full_gpu = new_k[:, :, :full_len, :].view(1, self.num_kv_heads, n_full, B_blk, self.head_dim)
            self.leaf_min[:, :, first_blk : first_blk + n_full, :] = k_full_gpu.amin(dim=3)
            self.leaf_max[:, :, first_blk : first_blk + n_full, :] = k_full_gpu.amax(dim=3)
            rem = L_new - full_len
            if rem > 0:
                tb = first_blk + n_full
                self.k_cpu[:, tb, :rem] = k_fp8_cpu[:, full_len:]
                self.v_cpu[:, tb, :rem] = v_fp8_cpu[:, full_len:]
                tail_gpu = new_k[:, :, full_len:, :]
                self.leaf_min[:, :, tb, :] = tail_gpu.amin(dim=2)
                self.leaf_max[:, :, tb, :] = tail_gpu.amax(dim=2)
        else:
            for b_idx in range(first_blk, last_blk + 1):
                seg_start = max(start, b_idx * B_blk)
                seg_end = min(end, (b_idx + 1) * B_blk)
                src0, src1 = seg_start - start, seg_end - start
                dst0, dst1 = seg_start - b_idx * B_blk, seg_end - b_idx * B_blk
                self.k_cpu[:, b_idx, dst0:dst1] = k_fp8_cpu[:, src0:src1]
                self.v_cpu[:, b_idx, dst0:dst1] = v_fp8_cpu[:, src0:src1]
                seg_gpu = new_k[:, :, src0:src1, :]
                self.leaf_min[:, :, b_idx, :] = torch.minimum(self.leaf_min[:, :, b_idx, :], seg_gpu.amin(dim=2))
                self.leaf_max[:, :, b_idx, :] = torch.maximum(self.leaf_max[:, :, b_idx, :], seg_gpu.amax(dim=2))

        self.seq_len = end
        num_leaf = (end + B_blk - 1) // B_blk
        q_start_pos = end - q.shape[2]

        # 2. Short sequence fast path: stage all blocks (<2 MB) and run dense SDPA
        budget_tokens = (cfg.sink_blocks + cfg.top_k_blocks + cfg.local_window_blocks + 2) * B_blk
        if end <= max(cfg.dense_fallback_len, budget_tokens):
            k_d = self.k_cpu[:, :num_leaf].reshape(1, self.num_kv_heads, num_leaf * B_blk, self.head_dim)[:, :, :end].to(
                self.device, non_blocking=True
            ).to(q.dtype)
            v_d = self.v_cpu[:, :num_leaf].reshape(1, self.num_kv_heads, num_leaf * B_blk, self.head_dim)[:, :, :end].to(
                self.device, non_blocking=True
            ).to(q.dtype)
            G = q.shape[1] // self.num_kv_heads
            k_exp = k_d.repeat_interleave(G, dim=1)
            v_exp = v_d.repeat_interleave(G, dim=1)
            if q.shape[2] == 1:
                return torch.nn.functional.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=False, scale=sm_scale)
            if q.shape[2] == end and q_start_pos == 0:
                return torch.nn.functional.scaled_dot_product_attention(q, k_exp, v_exp, is_causal=True, scale=sm_scale)
            q_pos = torch.arange(q_start_pos, end, device=self.device)[:, None]
            k_pos = torch.arange(end, device=self.device)[None, :]
            return torch.nn.functional.scaled_dot_product_attention(q, k_exp, v_exp, attn_mask=(k_pos <= q_pos), scale=sm_scale)

        # 3. Build / reuse GPU 2-level bounding-box tree and route selected blocks
        if L_new == 1 and self._cached_tree is not None and self._cached_tree[0] == num_leaf:
            tree = self._cached_tree[1]
        else:
            tree = build_tree_from_minmax(
                self.leaf_min[:, :, :num_leaf, :],
                self.leaf_max[:, :, :num_leaf, :],
                branch_factor=self.branch_factor,
                min_root_nodes=self.min_root_nodes,
            )
            self._cached_tree = (num_leaf, tree)

        orig_indices, num_blocks = route_blocks_hierarchical(q, tree, cfg, q_start_pos=q_start_pos)

        # 4. Find unique selected block IDs per KV head, DMA-stage ONLY those blocks to GPU
        uniq_per_head = []
        stage_idx_list = []
        for h in range(self.num_kv_heads):
            oi = orig_indices[0, h]  # [N_q_tiles, M_max]
            valid = oi >= 0
            u_h = torch.unique(oi[valid])
            uniq_per_head.append(u_h)
            si = torch.searchsorted(u_h, oi.clamp(min=0)).to(torch.int32)
            si = torch.where(valid, si, torch.full_like(si, -1))
            stage_idx_list.append(si)

        stage_indices = torch.stack(stage_idx_list, dim=0).unsqueeze(0)  # [1, H_kv, N_q_tiles, M_max]
        U_max = max(int(u.numel()) for u in uniq_per_head)

        k_stage = torch.empty((1, self.num_kv_heads, U_max, B_blk, self.head_dim), dtype=torch.float8_e4m3fn, device=self.device)
        v_stage = torch.empty((1, self.num_kv_heads, U_max, B_blk, self.head_dim), dtype=torch.float8_e4m3fn, device=self.device)
        for h, u_h in enumerate(uniq_per_head):
            u_len = int(u_h.numel())
            u_cpu = u_h.to("cpu", dtype=torch.long)
            k_stage[0, h, :u_len].copy_(self.k_cpu[h, u_cpu], non_blocking=False)
            v_stage[0, h, :u_len].copy_(self.v_cpu[h, u_cpu], non_blocking=False)

        k_stage_flat = k_stage.view(1, self.num_kv_heads, U_max * B_blk, self.head_dim)
        v_stage_flat = v_stage.view(1, self.num_kv_heads, U_max * B_blk, self.head_dim)

        return hssa_block_sparse_triton_staged(
            q,
            k_stage_flat,
            v_stage_flat,
            stage_indices,
            orig_indices,
            num_blocks,
            L_k=end,
            sm_scale=sm_scale,
            cfg=cfg,
            q_start_pos=q_start_pos,
        )


def dense_chunk(q, k, v, scale):
    """Dense GQA on a right-aligned causal chunk, with no rectangular mask allocation on CUDA."""
    from torch.nn.attention.bias import causal_lower_right
    from torch.nn.functional import scaled_dot_product_attention

    rows, keys = q.size(2), k.size(2)
    if not 0 < rows <= keys:
        raise ValueError("Expected a nonempty query suffix")
    k, v = k.to(q.dtype), v.to(q.dtype)
    if q.is_cuda:
        from torch.backends.cuda import SDPAParams, can_use_flash_attention
        from torch.nn.attention import SDPBackend, sdpa_kernel

        # The generic bias fallback materializes [rows, keys]. Require Flash
        # dispatch so a long run cannot silently switch to that fallback.
        if not can_use_flash_attention(SDPAParams(q, k, v, None, 0., False, True)):
            raise RuntimeError("The matched dense baseline requires FlashAttention GQA")
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            return scaled_dot_product_attention(q, k, v, attn_mask=causal_lower_right(rows, keys),
                                                scale=scale, enable_gqa=True)
    return scaled_dot_product_attention(q, k, v, attn_mask=causal_lower_right(rows, keys),
                                        scale=scale, enable_gqa=True)


class Qwen3_5HSSAAttention(nn.Module):
    """Drop-in replacement for Qwen3_5Attention using H-SSA.

    Shares the exact pretrained submodules (q_proj, k_proj, v_proj, o_proj,
    q_norm, k_norm) so checkpoints remain 100% compatible with HuggingFace.
    """

    def __init__(self, orig_attn: nn.Module, hssa_cfg: HSSAConfig):
        super().__init__()
        self.config = orig_attn.config
        self.layer_idx = orig_attn.layer_idx
        self.head_dim = orig_attn.head_dim
        self.num_key_value_groups = orig_attn.num_key_value_groups
        self.scaling = orig_attn.scaling
        self.attention_dropout = orig_attn.attention_dropout
        self.is_causal = True

        self.q_proj = orig_attn.q_proj
        self.k_proj = orig_attn.k_proj
        self.v_proj = orig_attn.v_proj
        self.o_proj = orig_attn.o_proj
        self.q_norm = orig_attn.q_norm
        self.k_norm = orig_attn.k_norm

        self.hssa_cfg = hssa_cfg
        self.use_hssa = True
        self.use_triton = True
        self.dense_only = False
        self.scan_fp8 = False
        self.readout_hints = None

        self._tree_cache: tuple[int, int, list[tuple[torch.Tensor, torch.Tensor]]] | None = None
        self.fp8_kv: HSSAFp8KVBuffer | None = None
        self.cpu_kv: HSSACpuOffloadKVBuffer | None = None

    def reset_tree_cache(self):
        self._tree_cache = None

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        cache=None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if cache is None:
            cache = kwargs.get("past_key_values")
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        query_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(*input_shape, -1, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)

        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)

        if self.cpu_kv is not None and self.use_hssa and not torch.is_grad_enabled():
            # CPU-offloaded FP8 KV path (0 GPU VRAM for cold KV blocks!)
            attn_output = self.cpu_kv.append_and_attend(
                query_states, key_states, value_states, cfg=self.hssa_cfg, sm_scale=self.scaling
            ).transpose(1, 2)
            attn_output = attn_output.reshape(*input_shape, -1).contiguous()
            attn_output = attn_output * torch.sigmoid(gate)
            attn_output = self.o_proj(attn_output)
            return attn_output, None

        tree = None
        if self.fp8_kv is not None and not torch.is_grad_enabled():
            # Zero-copy FP8 KV path (bypasses HF DynamicCache BF16 cat)
            if self.dense_only and self.use_hssa:
                raise ValueError("A dense-only cache cannot support sparse queries")
            key_states, value_states, tree = self.fp8_kv.append(key_states, value_states, index=not self.dense_only)
        elif cache is not None:
            key_states, value_states = cache.update(key_states, value_states, self.layer_idx, kwargs=kwargs)

        L_q = query_states.shape[2]
        L_k = key_states.shape[2]
        q_start_pos = L_k - L_q

        if self.use_hssa:
            if tree is None and cache is not None and L_q == 1 and not torch.is_grad_enabled():
                cid = id(cache)
                blk_count = L_k // self.hssa_cfg.block_size
                if self._tree_cache is not None and self._tree_cache[0] == cid and self._tree_cache[1] == blk_count:
                    tree = self._tree_cache[2]
                else:
                    tree = build_causal_tree(
                        key_states,
                        block_size=self.hssa_cfg.block_size,
                        branch_factor=self.hssa_cfg.branch_factor,
                        min_root_nodes=self.hssa_cfg.min_root_nodes,
                    )
                    self._tree_cache = (cid, blk_count, tree)
            elif tree is None:
                self._tree_cache = None

            attn_output = hssa_attention(
                query_states,
                key_states,
                value_states,
                cfg=self.hssa_cfg,
                sm_scale=self.scaling,
                q_start_pos=q_start_pos,
                use_triton=self.use_triton,
                precomputed_tree=tree,
            )
            attn_output = attn_output.transpose(1, 2)
        elif self.fp8_kv is not None and not torch.is_grad_enabled():
            if self.scan_fp8:
                from qwen_kernels import full_read_fp8
                attn_output = full_read_fp8(query_states, key_states, value_states, self.scaling,
                                            hints=self.readout_hints).transpose(1, 2)
            else:
                attn_output = dense_chunk(query_states, key_states, value_states, self.scaling).transpose(1, 2)
        else:
            k_d = key_states.to(query_states.dtype)
            v_d = value_states.to(query_states.dtype)
            k_exp = k_d.repeat_interleave(self.num_key_value_groups, dim=1)
            v_exp = v_d.repeat_interleave(self.num_key_value_groups, dim=1)
            if L_q == 1:
                attn_output = torch.nn.functional.scaled_dot_product_attention(
                    query_states, k_exp, v_exp, is_causal=False, scale=self.scaling
                ).transpose(1, 2)
            elif L_q == L_k and q_start_pos == 0:
                attn_output = torch.nn.functional.scaled_dot_product_attention(
                    query_states, k_exp, v_exp, is_causal=True, scale=self.scaling
                ).transpose(1, 2)
            else:
                # Exact causal mask for chunked prefill (L_q > 1, q_start_pos > 0)
                q_pos = torch.arange(q_start_pos, L_k, device=query_states.device)[:, None]
                k_pos = torch.arange(L_k, device=query_states.device)[None, :]
                c_mask = k_pos <= q_pos
                attn_output = torch.nn.functional.scaled_dot_product_attention(
                    query_states, k_exp, v_exp, attn_mask=c_mask, scale=self.scaling
                ).transpose(1, 2)

        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        attn_output = self.o_proj(attn_output)
        return attn_output, None


def cached_forward(model):
    """Require an explicit cache argument, including Transformers releases with past_key_values."""
    import inspect

    params = inspect.signature(model.forward).parameters
    key = next((name for name in ("past_key_values", "cache") if name in params), None)
    if key is None:
        raise ValueError("Cannot identify the model's cache argument")

    def forward(input_ids, cache=None, **kwargs):
        output = model(input_ids=input_ids, **{key: cache}, **kwargs)
        if output.past_key_values is None:
            raise RuntimeError("Model failed to return recurrent state")
        return output

    return forward


def get_qwen35_layers(model: nn.Module) -> nn.ModuleList:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model.layers
    if hasattr(model, "language_model") and hasattr(model.language_model, "layers"):
        return model.language_model.layers
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise ValueError(f"Could not locate decoder layers on {type(model).__name__}")


def patch_qwen35_with_hssa(model: nn.Module, hssa_cfg: HSSAConfig | None = None) -> list[int]:
    """Replace all full attention layers in Qwen3.5 with Qwen3_5HSSAAttention."""
    if hssa_cfg is None:
        hssa_cfg = HSSAConfig()
    layers = get_qwen35_layers(model)
    patched = []
    for idx, layer in enumerate(layers):
        if hasattr(layer, "self_attn") and layer.self_attn is not None:
            layer.self_attn = Qwen3_5HSSAAttention(layer.self_attn, hssa_cfg)
            patched.append(idx)
    return patched


def set_hssa_enabled(model: nn.Module, enabled: bool):
    """Toggle H-SSA vs Dense SDPA on all patched layers for A/B testing."""
    for layer in get_qwen35_layers(model):
        if hasattr(layer, "self_attn") and isinstance(layer.self_attn, Qwen3_5HSSAAttention):
            layer.self_attn.use_hssa = enabled
            layer.self_attn.reset_tree_cache()


def enable_fp8_kv_cache(model: nn.Module, max_len: int, device: torch.device | None = None,
                        *, dtype: torch.dtype = torch.float8_e4m3fn, incremental: bool = False):
    """Attach resident E4M3 or BF16 KV buffers, optionally with packed streaming boxes."""
    for layer in get_qwen35_layers(model):
        if hasattr(layer, "self_attn") and isinstance(layer.self_attn, Qwen3_5HSSAAttention):
            attn = layer.self_attn
            dev = device if device is not None else attn.k_proj.weight.device
            attn.cpu_kv = None
            attn.fp8_kv = HSSAFp8KVBuffer(
                max_len=max_len,
                num_kv_heads=attn.config.num_key_value_heads,
                head_dim=attn.head_dim,
                block_size=attn.hssa_cfg.block_size,
                branch_factor=attn.hssa_cfg.branch_factor,
                device=dev,
                min_root_nodes=attn.hssa_cfg.min_root_nodes,
                dtype=dtype,
                stream_cfg=attn.hssa_cfg if incremental else None,
            )


def reset_fp8_kv_cache(model: nn.Module):
    for layer in get_qwen35_layers(model):
        if hasattr(layer, "self_attn") and isinstance(layer.self_attn, Qwen3_5HSSAAttention):
            if layer.self_attn.fp8_kv is not None:
                layer.self_attn.fp8_kv.reset()


def enable_cpu_offload_kv_cache(model: nn.Module, max_len: int, device: torch.device | None = None):
    """Attach CPU-offloaded FP8 KV + GPU-resident 2-level tree buffers to all H-SSA layers."""
    for layer in get_qwen35_layers(model):
        if hasattr(layer, "self_attn") and isinstance(layer.self_attn, Qwen3_5HSSAAttention):
            attn = layer.self_attn
            dev = device if device is not None else attn.k_proj.weight.device
            attn.fp8_kv = None
            attn.cpu_kv = HSSACpuOffloadKVBuffer(
                max_len=max_len,
                num_kv_heads=attn.config.num_key_value_heads,
                head_dim=attn.head_dim,
                block_size=attn.hssa_cfg.block_size,
                branch_factor=attn.hssa_cfg.branch_factor,
                device=dev,
                min_root_nodes=attn.hssa_cfg.min_root_nodes,
            )


def reset_cpu_offload_kv_cache(model: nn.Module):
    for layer in get_qwen35_layers(model):
        if hasattr(layer, "self_attn") and isinstance(layer.self_attn, Qwen3_5HSSAAttention):
            if layer.self_attn.cpu_kv is not None:
                layer.self_attn.cpu_kv.reset()
