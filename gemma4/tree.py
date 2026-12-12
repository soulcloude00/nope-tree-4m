"""Experimental NoPE-Tree for Gemma 4 global attention. See README.md."""
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class TreeConfig:
    block: int = 64
    tile: int = 32
    local: int = 16
    sinks: int = 1
    retrieve: int = 64
    branch: int = 16
    beam: int = 64
    roots: int = 4096
    radius: float = 0.10
    balance: bool = True
    votes: bool = True
    offload_after: int = 65536
    fused: bool = False
    sliding_kernel: bool = False
    mapped: bool = False
    sample: int = 0
    reweight: bool = True

    def __post_init__(self):
        if min(self.block, self.tile, self.local, self.retrieve, self.roots, self.beam) < 1 or self.branch < 2:
            raise ValueError("Invalid NoPE-Tree geometry")
        if not 0 <= self.sample < self.retrieve:
            raise ValueError("Sampling must leave at least one content slot")
        if self.sinks < 0 or not 0 <= self.radius <= 1:
            raise ValueError("Invalid sink count or radius damping")

    @property
    def dense(self):
        return (self.sinks + self.local + self.retrieve) * self.block


def invariant_dims(inv_freq):
    # Proportional RoPE duplicates frequencies across the two halves of a head.
    dims = torch.where(inv_freq.repeat(2) == 0)[0]
    if not 0 < dims.numel() < 2 * inv_freq.numel():
        raise ValueError("NoPE-Tree requires partial rotary embeddings")
    return dims


class PageIndex:
    """One slot and global layer. Store the shared, pre-normalization projection once."""

    def __init__(self, cfg, max_len, raw, dims, *, resident=False):
        self.cfg, self.dims = cfg, dims
        heads, _, dim = raw.shape
        pages = (max_len + cfg.block - 1) // cfg.block
        device = "cpu" if max_len > cfg.offload_after else raw.device
        if resident and cfg.sample:
            raise ValueError("Remainder sampling requires a raw projection archive")
        if cfg.mapped and (resident or device != "cpu" or not raw.is_cuda or not cfg.fused
                           or raw.dtype != torch.bfloat16 or dim != 512 or cfg.block != 64):
            raise ValueError("Mapped transfer requires a host archive of BF16 64x512 pages and a CUDA model")
        self.archive = None if resident else torch.empty((heads, pages, cfg.block, dim), device=device,
                                                        dtype=raw.dtype, pin_memory=cfg.mapped)
        self.previous = None
        self.calibration = None
        self.levels = []
        while True:
            self.levels.append(raw.new_empty((heads, pages, 2 + int(cfg.votes), dims.numel())))
            if pages <= cfg.roots:
                break
            pages = (pages + cfg.branch - 1) // cfg.branch

    def append(self, start, raw, norm):
        """Only index newly closed pages. Incomplete parents never participate in scoring."""
        cfg = self.cfg
        end = start + raw.size(1)
        if start == 0:
            self.previous = None
        archive = self.archive.flatten(1, 2)
        archive[:, start:end].copy_(raw)
        lo, hi = start // cfg.block, end // cfg.block
        if lo == hi:
            return
        # Re-read at most one split leaf plus the current chunk.
        x = raw[:, :hi * cfg.block - start]
        if start % cfg.block:
            x = torch.cat((archive[:, lo * cfg.block:start].to(raw.device), x), dim=1)
        self.close(lo, hi, norm(x))

    def close(self, lo, hi, keys):
        """Zero-frequency coordinates are identical before and after RoPE."""
        if lo == hi:
            return
        cfg = self.cfg
        x = keys.index_select(-1, self.dims).unflatten(1, (-1, cfg.block))
        self.levels[0][:, lo:hi, 0] = x.amin(2)
        self.levels[0][:, lo:hi, 1] = x.amax(2)
        if cfg.votes:
            self.levels[0][:, lo:hi, 2] = x.sign().mean(2)
        for child, parent in zip(self.levels, self.levels[1:]):
            lo, hi = lo // cfg.branch, hi // cfg.branch
            if lo == hi:
                break
            children = child[:, lo * cfg.branch:hi * cfg.branch].unflatten(1, (-1, cfg.branch))
            parent[:, lo:hi, 0] = children[:, :, :, 0].amin(2)
            parent[:, lo:hi, 1] = children[:, :, :, 1].amax(2)
            if cfg.votes:
                parent[:, lo:hi, 2] = children[:, :, :, 2].mean(2)

    def route(self, query, start, *, tile=None, return_bias=False):
        """Return per-KV-head page IDs [heads, tiles, pages], padded with -1."""
        c = self.cfg if tile is None else replace(self.cfg, tile=tile)
        heads = self.levels[0].size(0)
        groups, length = query.size(0) // heads, query.size(1)
        # Only the first query in a tile is known at every row of the tile.
        q = query[:, ::c.tile].index_select(-1, self.dims)
        q = q.unflatten(0, (heads, groups)).transpose(1, 2)
        tiles = q.size(1)
        sign = q.sign() if c.votes else None
        q = torch.cat((q, q.abs() * c.radius), -1)

        def arange(n):
            return torch.arange(n, device=q.device)

        first = start + arange(tiles) * c.tile
        limit = (first // c.block - c.local).clamp_min(0)
        parents = None
        for depth in reversed(range(len(self.levels))):
            stride = c.branch ** depth
            count = limit // stride
            level = self.levels[depth]
            if parents is None:
                # Score the bounded root set once per tile, without expanding the boxes by tile.
                n = max(1, min(level.size(1), (start + length) // (c.block * stride)))
                ids = arange(n).expand(heads, tiles, -1)
                boxes = level[:, :n].unsqueeze(1)
            else:
                # Explicitly search the complete children of the partial parent at the frontier.
                # Its box may contain future keys and must never influence the beam.
                fringe = (count // c.branch).expand(heads, -1).unsqueeze(-1)
                candidates = torch.cat((parents, fringe), -1)
                ids = (candidates[..., None] * c.branch + arange(c.branch)).flatten(-2)
                safe = ids.clamp(0, level.size(1) - 1)
                boxes = level[arange(heads)[:, None, None], safe]
            valid = (ids >= 0) & (ids < count[None, :, None]) & ((ids + 1) * stride > c.sinks)
            low, high = boxes[..., 0, :], boxes[..., 1, :]
            bounds = torch.cat(((low + high) * 0.5, (high - low) * 0.5), -1)
            # At the root every query uses the same boxes. Flatten the tiles
            # into rows so batched matmul cannot expand the root once per tile.
            if parents is None:
                scores = (q.flatten(1, 2) @ bounds[:, 0].transpose(-1, -2)).unflatten(1, (tiles, groups))
            else:
                scores = q @ bounds.transpose(-1, -2)
            if self.calibration is not None and depth == 0:
                from .routing import page_features, calibrated_scores

                if not c.votes:
                    raise ValueError("Learned leaf scores require the signed mean summary")
                if parents is None:
                    vote = sign.flatten(1, 2) @ boxes[:, 0, :, 2, :].transpose(-1, -2)
                    vote = vote.unflatten(1, (tiles, groups))
                else:
                    vote = sign @ boxes[..., 2, :].transpose(-1, -2)
                feats = page_features(scores, vote, ids, valid, first // c.block)
                rank = calibrated_scores(feats, self.calibration).masked_fill(~valid, -torch.inf)
                chosen = rank.topk(min(c.retrieve-c.sample, ids.size(-1)), dim=-1).indices
                parents = ids.gather(-1, chosen).masked_fill(~valid.gather(-1, chosen), -1)
                continue
            scores.masked_fill_(~valid.unsqueeze(2), -torch.inf)
            if c.balance:
                # A high-magnitude query head should not monopolize a shared GQA budget.
                best = scores.amax(-1, keepdim=True)
                scores = scores - best.masked_fill(~torch.isfinite(best), 0)
            scores = scores.amax(2).masked_fill_(~valid, -torch.inf)
            k = min(c.beam if depth else c.retrieve-c.sample, ids.size(-1))
            if c.votes and k >= 4:
                # Repeated directions may never affect a node's min or max.
                # Reserve a quarter of the same beam for signed mean similarity.
                if parents is None:
                    vote = sign.flatten(1, 2) @ boxes[:, 0, :, 2, :].transpose(-1, -2)
                    vote = vote.unflatten(1, (tiles, groups)).amax(2)
                else:
                    vote = (sign @ boxes[..., 2, :].transpose(-1, -2)).amax(2)
                keep = vote.masked_fill(~valid, -torch.inf).topk(k // 4, dim=-1).indices
                scores.scatter_(-1, keep, torch.inf)
                scores.masked_fill_(~valid, -torch.inf)
            chosen = scores.topk(k, dim=-1).indices
            parents = ids.gather(-1, chosen).masked_fill(~valid.gather(-1, chosen), -1)

        sink = arange(c.sinks).expand(tiles, -1)
        sink = sink.masked_fill(sink >= limit[:, None], -1)
        last = (first + c.tile - 1).clamp_max(start + length - 1) // c.block
        local = limit[:, None] + arange(c.local + 1 + (c.tile + c.block - 2) // c.block)
        local = local.masked_fill(local > last[:, None], -1)
        fixed = torch.cat((sink, local), -1).expand(heads, -1, -1)
        pages = torch.cat((fixed, parents), -1)
        bias = None
        if c.sample:
            from .sampling import sample_remainder
            extra, weight = sample_remainder(parents, limit, c.sinks, c.sample)
            if c.reweight and return_bias:
                bias = torch.cat((torch.zeros_like(pages, dtype=torch.float32), weight), -1)
            pages = torch.cat((pages, extra), -1)
        pages, order = pages.sort(dim=-1)
        if not return_bias:
            return pages
        return pages, None if bias is None else bias.gather(-1, order)

    def stage(self, pages, end):
        """Reuse complete host pages across adjacent calls."""
        ids = pages.clamp_min(0).cpu()
        stride = self.archive.size(1)
        ids += torch.arange(ids.size(0))[:, None, None] * stride
        unique, inverse = torch.unique(ids, sorted=True, return_inverse=True)
        archive = self.archive.flatten(0, 1)

        def read(wanted):
            if self.cfg.mapped:
                from .staged import pull_pages
                if wanted.numel() and (wanted[0] < 0 or wanted[-1] >= archive.size(0)):
                    raise ValueError("Out-of-range host page")
                return pull_pages(archive, wanted.to(pages.device))
            return archive.index_select(0, wanted).to(pages.device)

        if self.previous is None:
            bank = read(unique)
        else:
            prev_ids, prev_pages = self.previous
            loc = torch.searchsorted(prev_ids, unique).clamp_max(prev_ids.numel()-1)
            hit = (unique == prev_ids[loc]).nonzero().flatten()
            miss = (unique != prev_ids[loc]).nonzero().flatten()
            bank = prev_pages.new_empty((unique.numel(), *prev_pages.shape[1:]))
            bank.index_copy_(0, hit.to(pages.device), prev_pages.index_select(0, loc[hit].to(pages.device)))
            incoming = read(unique[miss])
            bank.index_copy_(0, miss.to(pages.device), incoming)
        closed = (unique % stride) < (end // self.cfg.block)
        if unique.numel() > 4096:
            # Bound reuse memory to 256 MiB per global layer on the 31B model.
            # The complete current bank still participates in this attention.
            keep = closed.nonzero().flatten()[-4096:]
            self.previous = (unique[keep], bank.index_select(0, keep.to(pages.device))) if keep.numel() else None
        elif closed.all():
            self.previous = unique, bank
        elif closed.any():
            self.previous = unique[closed], bank.index_select(0, closed.nonzero().flatten().to(pages.device))
        else:
            self.previous = None
        return bank, inverse.to(pages.device)

    def gather(self, pages):
        heads, tiles, width = pages.shape
        ids = pages.clamp_min(0).to(self.archive.device)
        offsets = torch.arange(heads, device=ids.device)[:, None, None] * self.archive.size(1)
        indices = (ids + offsets).flatten()
        archive = self.archive.flatten(0, 1)
        if archive.device != pages.device and tiles > 1:
            # Adjacent tiles share the local window, sink and many retrieved pages.
            # Transfer each (head, page) once, then restore the per-tile order.
            unique, inverse = torch.unique(indices, return_inverse=True)
            staged = archive.index_select(0, unique).to(pages.device)
            flat = staged.index_select(0, inverse.to(pages.device))
        else:
            flat = archive.index_select(0, indices).to(pages.device)
        return flat.view(heads, tiles, width * self.cfg.block, -1)


def fused_attention(q, k, v, pages, start, cfg, scale):
    """Use the resident K/V cache without copying the physical pages."""
    from hssa_core import HSSAConfig, hssa_block_sparse_triton, hssa_block_sparse_triton_staged

    count = (pages >= 0).sum(-1).int()
    ids = pages.masked_fill(pages < 0, k.size(2)).sort(-1).values.int()
    options = HSSAConfig(block_size=cfg.block, q_block_size=cfg.tile)
    if cfg.tile < 16:
        # The short-tile kernel packs query heads and masks spare rows.
        # For resident KV the physical and logical page addresses coincide.
        group = q.size(1)//k.size(1)
        options.heads_per_program = min(group, 32//cfg.tile)
        out = hssa_block_sparse_triton_staged(q, k, v, ids[None], ids[None], count[None],
                                               k.size(2), scale, options, start)
    else:
        out = hssa_block_sparse_triton(q, k, v, ids[None], count[None], scale, options, start)
    return out.transpose(1, 2)


def sparse_attention(index, q, start, layer, rotary, *, tile=None):
    """Stage selected pages. Score all 512 channels, with Gemma's original scale."""
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    cfg = index.cfg if tile is None else replace(index.cfg, tile=tile)
    pages, bias = index.route(q, start, tile=tile, return_bias=True)
    heads, tiles, _ = pages.shape
    length, dim = q.shape[1:]
    groups = q.size(0) // heads
    offsets = torch.arange(cfg.block, device=q.device)
    pos = (pages[..., None] * cfg.block + offsets).flatten(-2)
    # The final physical page may include unwritten data from a previous request.
    valid = (pos >= 0) & (pos < start + length)

    # Keep local relative distances exact. Smoothly compress only far-key distances
    # once they exceed half the original context, without rewriting the archive.
    first = start + torch.arange(tiles, device=q.device) * cfg.tile
    knee = layer.config.max_position_embeddings // 2
    rope_pos = pos
    if start + length > knee:
        excess = (first[:, None] - pos - knee).clamp_min(0).float()
        rope_pos = pos + (excess.square() / (knee + excess)).long()
    if cfg.fused:
        from .staged import staged_attention
        return staged_attention(index, q, pages, start, layer, rotary, rope_pos, valid, cfg.tile, bias=bias)
    raw = index.gather(pages)
    raw.masked_fill_(~valid[..., None], 0)
    k, v = layer.k_norm(raw), layer.v_norm(raw)
    cos, sin = rotary(k, rope_pos.flatten(0, 1), "full_attention")
    k = apply_rotary_pos_emb(k.flatten(0, 1).unsqueeze(1), cos, sin, unsqueeze_dim=1).view_as(k)

    # Treat each KV head and tile as a batch and fold the query group into rows.
    # This avoids materializing eight copies of each gathered key and value.
    width = min(length, cfg.tile)
    q = F.pad(q, (0, 0, 0, tiles * width - length))
    q = q.view(heads, groups, tiles, width, dim).transpose(1, 2).flatten(2, 3)
    row = first[:, None] + torch.arange(width, device=q.device).repeat(groups)
    mask = valid.unsqueeze(-2) & (pos.unsqueeze(-2) <= row[..., None])
    if bias is not None:
        weights = bias.repeat_interleave(cfg.block, dim=-1).unsqueeze(-2)
        mask = weights.expand_as(mask).masked_fill(~mask, -torch.inf).to(q.dtype)
    output = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=layer.scaling)
    output = output.view(heads, tiles, groups, width, dim).transpose(1, 2)
    return output.reshape(heads * groups, -1, dim)[:, :length].transpose(0, 1).unsqueeze(0)


class TreeAttention(torch.nn.Module):
    """Opt-in wrapper only on tied-K/V global layers, with one archive per layer."""

    def __init__(self, layer, rotary, dims, max_len, cfg):
        super().__init__()
        self.layer = layer
        self.rotary = rotary
        self.dims = dims
        self.max_len = max_len
        self.cfg = cfg
        self.index = None
        self.calibration = None

    def forward(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
        from transformers.integrations.sdpa_attention import sdpa_attention_forward
        from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

        layer = self.layer
        if past_key_values is None:
            return layer(hidden_states, position_embeddings, attention_mask, **kwargs)
        start = past_key_values.start
        end = start + hidden_states.size(1)
        c = self.cfg
        resident = c.fused and self.max_len <= min(c.offload_after, layer.config.max_position_embeddings // 2)
        shape = (1, hidden_states.size(1), -1, layer.head_dim)
        raw = layer.k_proj(hidden_states).view(shape)
        x = raw[0].transpose(0, 1)
        if self.index is None:
            self.index = PageIndex(c, self.max_len, x, self.dims, resident=resident)
        self.index.calibration = self.calibration
        if not resident:
            self.index.append(start, x, layer.k_norm)

        q = layer.q_norm(layer.q_proj(hidden_states).view(shape))
        q = apply_rotary_pos_emb(q, *position_embeddings, unsqueeze_dim=2).transpose(1, 2)
        if end <= c.dense or resident:
            k = apply_rotary_pos_emb(layer.k_norm(raw), *position_embeddings, unsqueeze_dim=2)
            k, v = past_key_values.update(k.transpose(1, 2), layer.v_norm(raw).transpose(1, 2), layer.layer_idx)
        readout = getattr(past_key_values, "readout", False)
        kernel = getattr(past_key_values, "read_kernel", "sdpa")
        if readout and kernel != "sdpa" and not resident:
            raise ValueError("A packed full read requires resident keys and values")
        if readout and not resident:
            from .readout import full_read
            out = full_read(self.index, q[0], start, layer, self.rotary)
            return layer.o_proj(out.reshape(1, hidden_states.size(1), -1)), None
        if resident:
            lo, hi = start // c.block, end // c.block
            self.index.close(lo, hi, k[0, :, lo*c.block:hi*c.block])
        if readout and kernel == "grouped":
            from .readout import grouped_read
            out = grouped_read(q, k, v, attention_mask, layer.scaling)
        elif readout and kernel == "split":
            from hssa_core import split_read
            out = split_read(q, k, v, layer.scaling, split=2048).transpose(1, 2)
        elif end <= c.dense or readout:
            out, _ = sdpa_attention_forward(layer, q, k, v, attention_mask, scaling=layer.scaling)
        elif resident:
            tile = past_key_values.route_tile or c.tile
            pages = self.index.route(q[0], start, tile=tile)
            out = fused_attention(q, k, v, pages, start, replace(c, tile=tile), layer.scaling)
        else:
            out = sparse_attention(self.index, q[0], start, layer, self.rotary, tile=past_key_values.route_tile)
        return layer.o_proj(out.reshape(1, hidden_states.size(1), -1)), None
