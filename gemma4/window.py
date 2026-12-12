"""Fixed sliding attention for Gemma text. The global router is unchanged."""
from functools import lru_cache

import torch


@lru_cache(maxsize=12)
def window_pages(device, heads, queries, keys, window):
    """Generate exactly the pages intersecting each 32-row causal sliding tile."""
    if not 0 < queries <= keys or not 0 < window:
        raise ValueError("Expected a nonempty suffix and window")
    start = keys - queries + torch.arange(0, queries, 32, device=device, dtype=torch.int32)
    first = (start - window + 1).clamp_min(0) // 64
    last = (start + 31).clamp_max(keys - 1) // 64
    slots = torch.arange((window + 31 + 126) // 64, device=device, dtype=torch.int32)
    ids = (first[:, None] + slots).expand(1, heads, -1, -1).contiguous()
    counts = (last - first + 1).expand(1, heads, -1).contiguous()
    return ids, counts


def window_attention(q, k, v, window, scale):
    from hssa_core import HSSAConfig, hssa_block_sparse_triton

    if q.size(0) != 1 or k.shape != v.shape or q.size(-1) > 256 or q.size(1) % k.size(1):
        raise ValueError("Expected a single Gemma sliding attention sequence")
    ids, counts = window_pages(q.device, k.size(1), q.size(2), k.size(2), window)
    pack = 2 if (q.size(1) // k.size(1)) % 2 == 0 else 1
    cfg = HSSAConfig(heads_per_program=pack)
    return hssa_block_sparse_triton(q, k, v, ids, counts, scale, cfg, k.size(2)-q.size(2), window)


class Sliding(torch.nn.Module):
    """Specialize only the unpadded, cache-backed, single-sequence Gemma path."""

    def __init__(self, layer):
        super().__init__()
        if not layer.is_causal or layer.is_kv_shared_layer or layer.store_full_length_kv or layer.v_proj is None:
            raise ValueError("Sliding kernel requires independent causal projections")
        self.layer = layer

    def forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
        from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

        if past_key_values is None or attention_mask is not None or torch.is_grad_enabled():
            raise ValueError("Only the unpadded inference runner may call the window kernel")
        layer = self.layer
        shape = (*hidden_states.shape[:-1], -1, layer.head_dim)
        q = layer.q_norm(layer.q_proj(hidden_states).view(shape))
        k = layer.k_norm(layer.k_proj(hidden_states).view(shape))
        v = layer.v_norm(layer.v_proj(hidden_states).view(shape))
        q = apply_rotary_pos_emb(q, *position_embeddings, unsqueeze_dim=2).transpose(1, 2)
        k = apply_rotary_pos_emb(k, *position_embeddings, unsqueeze_dim=2).transpose(1, 2)
        k, v = past_key_values.update(k, v.transpose(1, 2), layer.layer_idx)
        out = window_attention(q, k, v, layer.sliding_window, layer.scaling)
        return layer.o_proj(out.transpose(1, 2).flatten(2)), None
