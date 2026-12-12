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


class _BoxCache:
    """Maintain identical bounds for the resident and host-backed caches."""

    def _init_index(self, batch, heads, dim, device, stream_cfg):
        self.incremental = None
        self.max_blocks = (self.max_len + self.block_size - 1) // self.block_size
        if stream_cfg is not None:
            from incremental_tree import IncrementalTree

            if (self.block_size, self.branch_factor) != (
                    stream_cfg.block_size, stream_cfg.branch_factor):
                raise ValueError("Index and cache geometry disagree")
            self.min_root_nodes = stream_cfg.min_root_nodes
            # Only shape and device are used. Never allocate a dense GPU cache for offload.
            shape = torch.empty((), device=device).expand(batch, heads, self.max_len, dim)
            self.incremental = IncrementalTree(shape, stream_cfg)
        else:
            self.leaf_min = torch.empty(batch, heads, self.max_blocks, dim, dtype=torch.bfloat16, device=device)
            self.leaf_max = torch.empty_like(self.leaf_min)
        self.reset()

    def reset(self):
        self.seq_len = 0
        self.index_complete = True
        self.owner = None
        if self.incremental is not None:
            self.incremental.reset()
            return
        self.leaf_min.fill_(float("inf"))
        self.leaf_max.fill_(float("-inf"))
        self._cached_tree = None

    def _index(self, start, keys):
        if self.incremental is not None:
            return self.incremental.append(start, keys)
        size = self.block_size
        end = start + keys.size(2)
        # Merge one incomplete page, then reduce all complete pages in one batch.
        if start % size:
            page = start // size
            count = min(size - start % size, keys.size(2))
            part = keys[:, :, :count]
            lo, hi = self.leaf_min[:, :, page], self.leaf_max[:, :, page]
            lo.copy_(torch.minimum(lo, part.amin(2)))
            hi.copy_(torch.maximum(hi, part.amax(2)))
            start += count
        if end > start:
            page, count = start // size, (end-start) // size
            rest = keys[:, :, -(end-start):]
            if count:
                full = rest[:, :, :count*size].unflatten(2, (count, size))
                self.leaf_min[:, :, page:page+count] = full.amin(3)
                self.leaf_max[:, :, page:page+count] = full.amax(3)
            if end % size:
                tail = rest[:, :, count*size:]
                self.leaf_min[:, :, page+count] = tail.amin(2)
                self.leaf_max[:, :, page+count] = tail.amax(2)

        pages = (end+size-1)//size
        # In a one-row append the changing last page is always local.
        if keys.size(2) == 1 and self._cached_tree is not None and self._cached_tree[0] == pages:
            return self._cached_tree[1]
        tree = build_tree_from_minmax(self.leaf_min[:, :, :pages], self.leaf_max[:, :, :pages],
                                     branch_factor=self.branch_factor, min_root_nodes=self.min_root_nodes)
        self._cached_tree = pages, tree
        return tree


class HSSAFp8KVBuffer(_BoxCache):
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

        self._init_index(batch_size, num_kv_heads, head_dim, device, stream_cfg)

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

        tree = self._index(start, new_k)
        return self.k_buf[:, :, :end, :], self.v_buf[:, :, :end, :], tree


class HSSACpuOffloadKVBuffer(_BoxCache):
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
        stream_cfg: HSSAConfig | None = None,
        mapped: bool = False,
    ):
        if batch_size != 1:
            raise ValueError("Host offload requires one sequence")
        self.max_len, self.num_kv_heads, self.head_dim = max_len, num_kv_heads, head_dim
        self.block_size, self.branch_factor, self.min_root_nodes = block_size, branch_factor, min_root_nodes
        self.device = torch.device(device)
        self.read = "sparse"
        self.mapped = mapped
        if mapped and (self.device.type != "cuda" or block_size != 64 or head_dim != 256):
            raise ValueError("Mapped reads require CUDA and 64 x 256 FP8 pages")
        self._init_index(batch_size, num_kv_heads, head_dim, device, stream_cfg)
        self.k_cpu = torch.empty(num_kv_heads, self.max_blocks, block_size, head_dim,
                                 dtype=torch.float8_e4m3fn, pin_memory=self.device.type == "cuda")
        self.v_cpu = torch.empty_like(self.k_cpu, pin_memory=self.device.type == "cuda")

    def _stage(self, blocks):
        # One list across heads. Including the head in the address makes two
        # identical logical pages from different heads physically distinct.
        offsets = torch.arange(self.num_kv_heads, device=blocks.device)[:, None, None] * self.max_blocks
        addresses = offsets + blocks[0].clamp_min(0)
        if blocks.size(2) == 1:
            # No cross-tile duplicates during decode. Skip the dynamic-size sort and sync.
            pages = addresses.flatten()
            inverse = torch.arange(pages.numel(), device=blocks.device).view_as(addresses)
        else:
            pages, inverse = torch.unique(addresses, return_inverse=True)
        slots = inverse[None].int().masked_fill_(blocks < 0, -1)
        k, v = self.k_cpu.flatten(0, 1), self.v_cpu.flatten(0, 1)
        if self.mapped:
            from hssa_core import pull_mapped_pages
            k, v = pull_mapped_pages(pages, k, v)
        else:
            ids = pages.cpu()
            def gather(bank):
                # Index bytes so even CPU builds without FP8 indexing work.
                return bank.view(torch.uint8).index_select(0, ids).view(bank.dtype).to(self.device)
            k, v = gather(k), gather(v)

        def shared(bank):
            # Absolute slot IDs and a zero head stride address one compact bank.
            return bank.view(1, 1, -1, self.head_dim).expand(1, self.num_kv_heads, -1, -1)
        return shared(k), shared(v), slots

    def append(self, new_k, new_v):
        """Add keys and values to host storage and return the current GPU routing index."""
        if (new_k.ndim != 4 or new_k.shape != new_v.shape or new_k.shape[:2] != (1, self.num_kv_heads)
                or new_k.size(-1) != self.head_dim or not new_k.size(2)):
            raise ValueError("Expected matching single-sequence keys and values")
        start = self.seq_len
        end = start + new_k.size(2)
        if end > self.max_len:
            raise ValueError(f"CPU-offload KV overflow: {end} > {self.max_len}")
        tree = self._index(start, new_k)
        for bank, chunk in ((self.k_cpu, new_k), (self.v_cpu, new_v)):
            data = chunk[0].clamp(-440., 440.).to(bank.dtype).contiguous()
            bank.flatten(1, 2)[:, start:end].copy_(data)
        self.seq_len = end
        return tree

    def append_and_attend(self, q, new_k, new_v, cfg, sm_scale):
        """Stage the union of selected pages, retaining logical offsets for masking."""
        if (q.ndim != 4 or q.size(0) != 1 or q.size(1) % self.num_kv_heads
                or q.shape[2:] != new_k.shape[2:] or cfg.block_size != self.block_size):
            raise ValueError("Expected matching single-sequence Q, K, V and page geometry")
        start = self.seq_len
        tree = self.append(new_k, new_v)
        end = self.seq_len
        budget = (cfg.sink_blocks + cfg.top_k_blocks + cfg.local_window_blocks + 2) * self.block_size
        if end <= max(cfg.dense_fallback_len, budget):
            def fetch(bank):
                return bank.flatten(1, 2)[None, :, :end].to(self.device)
            return dense_chunk(q, fetch(self.k_cpu), fetch(self.v_cpu), sm_scale)

        if self.read == "full":
            def stage(bank):
                # Transfer each contiguous head once. Only one layer needs
                # temporary resident KV, even when the entire model is offloaded.
                dest = q.new_empty(1, self.num_kv_heads, end, self.head_dim, dtype=bank.dtype)
                for head, source in enumerate(bank.flatten(1, 2)):
                    dest[0, head].copy_(source[:end], non_blocking=q.is_cuda)
                return dest
            k, v = stage(self.k_cpu), stage(self.v_cpu)
            if q.is_cuda:
                from qwen_kernels import full_read_fp8
                return full_read_fp8(q, k, v, sm_scale)
            return dense_chunk(q, k, v, sm_scale)

        if self.read == "individual":
            from dataclasses import replace
            cfg = replace(cfg, q_block_size=1, heads_per_program=q.size(1)//self.num_kv_heads)
        orig_indices, num_blocks = route_blocks_hierarchical(q, tree, cfg, q_start_pos=start)
        k_stage_flat, v_stage_flat, stage_indices = self._stage(orig_indices)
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
            q_start_pos=start,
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
    key = next((name for name in ("cache", "past_key_values") if name in params), None)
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


def offload_config():
    """The strict Qwen3.5-4B configuration used by the host benchmark and server."""
    return HSSAConfig(routing_mode="nope", top_k_blocks=64, beam_width=64, radius_weight=.10,
                      strict_causal=True, fused_children=True, heads_per_program=2)


def enable_cpu_offload_kv_cache(model: nn.Module, max_len: int, device: torch.device | None = None,
                                *, incremental=False, mapped=False):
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
                stream_cfg=attn.hssa_cfg if incremental else None,
                mapped=mapped,
            )


def reset_cpu_offload_kv_cache(model: nn.Module):
    for layer in get_qwen35_layers(model):
        if hasattr(layer, "self_attn") and isinstance(layer.self_attn, Qwen3_5HSSAAttention):
            if layer.self_attn.cpu_kv is not None:
                layer.self_attn.cpu_kv.reset()


class OffloadedSession:
    """One model owner, optionally sharing an unchanged prefix across independent turns.

    The pinned cache is append-only for each turn. Only small recurrent tensors
    and unfinished index nodes need snapshots. Never share a session across users.
    """

    def __init__(self, model, chunk=16384):
        self.buffers = [layer.self_attn.cpu_kv for layer in get_qwen35_layers(model)
                        if isinstance(getattr(layer, "self_attn", None), Qwen3_5HSSAAttention)]
        if not self.buffers or any(buf is None for buf in self.buffers):
            raise ValueError("Enable host KV on every patched layer before generation")
        if chunk < 1:
            raise ValueError("Expected a positive chunk length")
        self.capacity = min(b.max_len for b in self.buffers)
        self.forward = cached_forward(model)
        self.chunk = chunk
        self.prefix = None
        self.length = 0

    def _check(self, x, reserve):
        if x.ndim != 2 or x.size(0) != 1 or not x.size(1):
            raise ValueError("Expected one nonempty token sequence")
        if x.size(1) + reserve > self.capacity:
            raise ValueError(f"{x.size(1)} prompt + {reserve} reserved tokens exceed capacity {self.capacity}")

    def _step(self, ids, cache, offset, read="sparse"):
        end = offset + ids.size(1)
        # Each layer applies its own mask. Avoid a full quadratic attention mask.
        pos = torch.arange(offset, end, device=ids.device)[None]
        masks = {"linear_attention": None, "full_attention": None}
        for buf in self.buffers:
            buf.read = read
        try:
            result = self.forward(ids, cache=cache, position_ids=pos, attention_mask=masks,
                                  use_cache=True, logits_to_keep=1)
        finally:
            for buf in self.buffers:
                buf.read = "sparse"
        if cache is not None and result.past_key_values is not cache:
            raise RuntimeError("Recurrent state was replaced during generation")
        cache = result.past_key_values
        if any(buf.seq_len != end for buf in self.buffers):
            raise RuntimeError("Recurrent and offloaded attention offsets diverged")
        first = self.buffers[0]
        cache.get_seq_length = lambda *args, **kwargs: first.seq_len
        return result.logits[:, -1], cache, end

    def clear(self):
        self.length = 0
        self.prefix = None
        self._pending = []
        for buf in self.buffers:
            buf.reset()

    @torch.inference_mode()
    def remember(self, prompt):
        """Replace the saved history, leaving room for at least one additional token."""
        self._check(prompt, 1)
        if any(b.incremental is None for b in self.buffers):
            raise ValueError("Prefix reuse needs the strict incremental index")
        self.clear()
        cache, end = None, 0
        for ids in prompt.split(self.chunk, dim=1):
            _, cache, end = self._step(ids, cache, end)
        self.prefix = cache
        self.length = end
        self._pending = [b.incremental.pending.copy() for b in self.buffers]
        self._owner = object()
        for b in self.buffers:
            b.owner = self._owner

    def _restart(self):
        from copy import deepcopy

        if self.prefix is None:
            self.clear()
            return None
        if any(buf.owner is not self._owner for buf in self.buffers):
            raise RuntimeError("Another request has replaced this prefix")
        # Completed pages are immutable. Strict routing ignores stale tail
        # slots until they are overwritten and complete in this branch.
        for buf, pending in zip(self.buffers, self._pending):
            buf.seq_len = buf.incremental.length = self.length
            buf.incremental.pending = pending.copy()
        return deepcopy(self.prefix)

    @torch.inference_mode()
    def generate(self, prompt, *, max_new, stop, read="sparse"):
        """Greedy inference from one new prompt or continuation of the saved prefix."""
        import time

        if type(max_new) is not int or max_new < 1:
            raise ValueError("Expected a positive integer generation length")
        self._check(prompt, self.length + max_new)
        if read not in ("sparse", "individual", "full") or (read != "sparse" and prompt.size(1) > 512):
            raise ValueError("Individual or full readout requires a suffix of at most 512 tokens")
        if prompt.is_cuda:
            torch.cuda.synchronize(prompt.device)
        start = time.perf_counter()
        cache, offset = self._restart(), self.length
        for part in prompt.split(self.chunk, dim=1):
            logits, cache, offset = self._step(part, cache, offset, read)
        token = logits.argmax(-1, keepdim=True)
        tid = token.item()
        first = time.perf_counter()
        output = []
        reason = "length"
        for i in range(max_new):
            if tid in stop:
                reason = "stop"
                break
            output.append(tid)
            if i+1 < max_new:
                logits, cache, offset = self._step(token, cache, offset)
                token = logits.argmax(-1, keepdim=True)
                tid = token.item()
        return output, reason, first-start, time.perf_counter()-start
