"""A bounded full-history read for the final Gemma prompt rows."""
import torch


def full_read(index, query, start, layer, rotary, batch=16384):
    """Read the entire host archive once with an online softmax and one RoPE anchor.

    The prefix remains sparse. Each suffix row uses all causally visible keys. Far
    positions are compressed relative to the start of the suffix, as for one tile.
    """
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    heads = index.archive.size(0)
    hq, length, dim = query.shape
    if hq % heads or not 1 <= length <= 256 or batch < 1:
        raise ValueError("Expected at most 256 suffix rows and equal query groups")
    end = start + length
    archive = index.archive.flatten(1, 2)
    groups = hq // heads
    q = query.reshape(heads, groups*length, dim)
    rows = start + torch.arange(length, device=q.device).repeat(groups)
    knee = layer.config.max_position_embeddings // 2
    acc = torch.zeros_like(q, dtype=torch.float32)
    total = acc.new_zeros((*acc.shape[:2], 1))
    peak = torch.full_like(total, -torch.inf)
    for lo in range(0, end, batch):
        hi = min(end, lo + batch)
        raw = archive[:, lo:hi].to(q.device)
        pos = torch.arange(lo, hi, device=q.device)
        excess = (start - pos - knee).clamp_min(0).float()
        shifted = pos + (excess.square() / (knee + excess)).long()
        key = layer.k_norm(raw)
        cs = rotary(key, shifted[None], "full_attention")
        key = apply_rotary_pos_emb(key[None], *cs, unsqueeze_dim=1)[0]
        score = (q @ key.transpose(1, 2)).float() * layer.scaling
        if hi > start:
            score.masked_fill_(pos[None, :] > rows[:, None], -torch.inf)
        new_peak = torch.maximum(peak, score.amax(-1, keepdim=True))
        keep = (peak-new_peak).exp()
        weights = (score-new_peak).exp()
        total = total * keep + weights.sum(-1, keepdim=True)
        acc = acc * keep + (weights.to(q.dtype) @ layer.v_norm(raw)).float()
        peak = new_peak
    return (acc / total).to(q.dtype).view(hq, length, dim).transpose(0, 1).unsqueeze(0)


def grouped_read(q, k, v, mask, scale):
    """Flatten query groups into rows. The KV head axis stays unexpanded."""
    batch, heads, rows, width = q.shape
    kv = k.size(1)
    if (heads % kv or k.shape != v.shape or k.size(0) != batch or k.size(3) != width
            or rows > k.size(2) or rows < 1):
        raise ValueError("Expected a suffix with evenly grouped query heads")
    groups = heads // kv
    packed = q.reshape(batch, kv, rows*groups, width)
    if mask is None:
        if rows != 1:
            raise ValueError("Multi-row reads require a causal mask")
    else:
        if mask.shape != (1, 1, rows, k.size(2)):
            raise ValueError("Expected one shared suffix mask")
        mask = mask.repeat(1, 1, groups, 1)
    y = torch.nn.functional.scaled_dot_product_attention(packed, k, v, attn_mask=mask, scale=scale)
    return y.reshape_as(q).transpose(1,2)


@torch.inference_mode()
def check_readout():
    """Compare each kernel with explicit full-precision attention, including a partial split."""
    from hssa_core import split_read

    torch.manual_seed(568)
    errors = {}
    for dim, dtype, group in ((256, torch.float8_e4m3fn, 4), (512, torch.bfloat16, 8)):
        k, v = torch.randn(2, 1, 4, 2180, dim, device="cuda").to(dtype)
        k, v = k[:, :, :2051], v[:, :, :2051]
        for rows in (1, 35, 65):
            q = torch.randn(1, 4*group, rows, dim, dtype=torch.bfloat16, device="cuda")
            mask = (torch.arange(2051, device="cuda")[None, :] <=
                    torch.arange(2051-rows, 2051, device="cuda")[:, None])[None,None]
            scale = dim**-.5
            logits = (q.float() @ k.float().repeat_interleave(group,1).transpose(-1,-2))*scale
            expected = logits.masked_fill(~mask,-torch.inf).softmax(-1) @ v.float().repeat_interleave(group,1)
            outputs = {"split": split_read(q,k,v,scale,split=2048)}
            if dim == 512:
                outputs["grouped"] = grouped_read(q,k,v,mask,scale).transpose(1,2)
            for name, output in outputs.items():
                err = float((output.float()-expected).norm()/expected.norm())
                if not err < .008:
                    raise RuntimeError(f"Readout check failed at {dim}d, {name}, {rows} rows: {err}")
                errors[f"{name}_{dim}_{rows}"] = err
    return errors
