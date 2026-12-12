"""Fixed-budget sampling of the unselected pages of a causal attention tile."""
import torch


def sample_remainder(selected, limit, sinks, count, *, seed=43):
    """Split the complement of selected into disjoint strata and draw one leaf each.

    Only selected remote page IDs and the exclusive per-tile upper bound enter
    the draw. Negative IDs pad the result when every eligible page fits.
    """
    heads, tiles, k = selected.shape
    if count < 1 or limit.shape != (tiles,) or sinks < 0:
        raise ValueError("Expected a positive sample count and a limit per tile")
    available = (limit-sinks).clamp_min(0)[None] - (selected >= 0).sum(-1)
    size = available.clamp(1,count)[...,None]
    j = torch.arange(count, device=selected.device)
    lo = j*available[...,None] // size
    hi = (j+1)*available[...,None] // size
    width = (hi-lo).clamp_min(1)
    # Deterministic jitter keyed by the visible boundary, head and stratum.
    # It is independent of the other tiles and their future tokens.
    head = torch.arange(heads, device=selected.device)[:,None,None]
    h = ((limit[None,:,None]*heads+head)*count+j+seed) & 0x7fffffff
    for _ in range(2):
        h = ((h ^ (h >> 16))*0x45d9f3b) & 0x7fffffff
    rank = lo + ((width*h) >> 31)
    # Removing the i-th sorted selected leaf shifts later ranks by one.
    # Invert that shift without enumerating every leaf in a long prefix.
    removed = selected.masked_fill(selected < 0, 2**50).sort(-1).values
    removed = removed - sinks - torch.arange(k, device=selected.device)
    shift = torch.searchsorted(removed, rank.contiguous(), right=True)
    valid = j < available[...,None].clamp_max(count)
    return (rank+sinks+shift).masked_fill(~valid, -1), width.float().log().masked_fill(~valid, 0.)
