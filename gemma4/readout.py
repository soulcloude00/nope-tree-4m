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
