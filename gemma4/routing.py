"""Fit a lightweight leaf ranker to attention computed by the frozen text model.

The tree topology, global attention, local windows and underlying checkpoint are
unchanged. At inference only the first query of each tile can affect its ranking.
"""
import torch


def page_features(scores, votes, ids, valid, first):
    """Return six features per candidate. Only visible, remote leaves can set the maxima."""
    def margin(values):
        masked = values.masked_fill(~valid.unsqueeze(2), -torch.inf)
        peak = masked.amax(-1, keepdim=True)
        gap = (masked.float()-peak.float()).masked_fill(~valid.unsqueeze(2), 0.)
        return gap.amax(2), gap.mean(2)

    distance = (first[None,:,None]-ids).clamp_min(1).float()
    return torch.stack((*margin(scores), *margin(votes), -distance.log(),
                        -ids.clamp_min(1).float().log()), dim=-1)


def calibrated_scores(features, weights):
    """A different linear score for each layer and KV head, shared across time."""
    if weights.shape != (features.size(0), features.size(-1)):
        raise ValueError("Unexpected calibration shape")
    return (features * weights[:,None,None,:]).sum(-1)


def fit(samples, *, steps=120, lr=.08):
    """Fit conditional page probabilities weighted by teacher remote attention mass."""
    features, valid, target = (torch.cat(parts, dim=1) for parts in zip(*samples))
    if not valid.any(-1).all() or not torch.isfinite(features).all() or steps < 1:
        raise ValueError("Provide finite examples with eligible remote pages")
    if (target < 0).any() or not torch.isfinite(target).all() or target[~valid].count_nonzero():
        raise ValueError("Only eligible pages may receive teacher mass")
    denom = target.sum((1,2)).clamp_min(1e-7)
    count = valid.sum((1,2))[:,None]
    scale = (features.square().sum((1,2)) / count).sqrt().clamp_min(.01)
    features = features / scale[:,None,None,:]
    weights = torch.zeros_like(scale, requires_grad=True)
    opt = torch.optim.Adam([weights], lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        logits = calibrated_scores(features, weights).masked_fill(~valid, -torch.inf)
        logp = logits.log_softmax(-1).masked_fill(~valid, 0.)
        loss = -((target * logp).sum((1,2)) / denom).mean()
        loss.backward()
        opt.step()
    return weights.detach() / scale


def original_topk(raw, votes, valid, budget):
    """Reproduce balanced box scores with one quarter of slots reserved for signs."""
    s = raw.masked_fill(~valid.unsqueeze(2), -torch.inf)
    s = (s - s.amax(-1, keepdim=True)).amax(2)
    keep = votes.amax(2).masked_fill(~valid, -torch.inf).topk(budget//4, dim=-1).indices
    s.scatter_(-1, keep, torch.inf)
    return s.masked_fill(~valid, -torch.inf).topk(budget, dim=-1).indices


def teacher_mass(queries, keys, positions, scaling, block, *, batch=16):
    """Mean causal softmax mass per page over query heads and sampled rows of each tile."""
    heads, length, dim = keys.shape
    tiles, rows = positions.shape
    if length % block or queries.size(1) != positions.numel() or queries.size(0) % heads:
        raise ValueError("Require whole pages and a rectangular sample of query rows")
    q = queries.reshape(heads, -1, tiles, rows, dim)
    col = torch.arange(length, device=q.device)
    pages = []
    for start in range(0, tiles, batch):
        x = q[:,:,start:start+batch]
        cutoff = positions[start:start+batch]
        score = (x.flatten(1,3) @ keys.transpose(-1,-2)).float().mul_(scaling)
        score = score.view(*x.shape[:-1], length)
        score.masked_fill_(col > cutoff[...,None], -torch.inf)
        pages.append(score.softmax(-1).unflatten(-1, (-1,block)).sum(-1).mean((1,3)))
    return torch.cat(pages, dim=1)


def observe(q, keys, positions, dims, cfg, scaling, budgets):
    """Measure leaf retrieval on one dense trajectory, within the flat index regime."""
    heads, length, _ = keys.shape
    n = length//cfg.block
    if n > cfg.roots or n < max(budgets):
        raise ValueError("Distillation probe needs a flat tree with enough complete pages")
    first = positions[:,0] // cfg.block
    ids = torch.arange(n, device=q.device)[None,None].expand(heads, len(first), -1)
    valid = (ids >= cfg.sinks) & (ids < first[None,:,None]-cfg.local)
    if (valid.sum(-1) < max(budgets)).any():
        raise ValueError("Sampled rows must have enough prior remote pages")
    target = teacher_mass(q, keys, positions, scaling, cfg.block).masked_fill(~valid, 0.)
    k = keys.index_select(-1, dims).unflatten(1, (-1, cfg.block))
    lo, hi = k.amin(2), k.amax(2)
    box = torch.cat(((lo+hi)*.5, (hi-lo)*.5), -1)
    x = q[:,::positions.size(1)].index_select(-1, dims)
    x = x.unflatten(0, (heads,-1)).transpose(1,2)
    def score(a, b):
        return (a.flatten(1,2) @ b.transpose(-1,-2)).unflatten(1, x.shape[1:3])

    raw = score(torch.cat((x, x.abs()*cfg.radius), -1), box)
    votes = score(x.sign(), k.sign().mean(2))
    features = page_features(raw, votes, ids, valid, first)
    baselines = {}
    for budget in budgets:
        picks = original_topk(raw, votes, valid, budget)
        baselines[f"original{budget}"] = target.gather(-1, picks).sum().item()
        recent = ids.masked_fill(~valid, -1).topk(budget, dim=-1).indices
        baselines[f"recent{budget}"] = target.gather(-1, recent).sum().item()
        baselines[f"oracle{budget}"] = target.topk(budget, dim=-1).values.sum().item()
    return (features, valid, target), baselines


def evaluate(sample, baselines, weights, budgets):
    features, valid, target = sample
    scores = calibrated_scores(features, weights).masked_fill(~valid, -torch.inf)
    results = dict(baselines)
    for k in budgets:
        ids = scores.topk(k, dim=-1).indices
        results[f"trained{k}"] = target.gather(-1, ids).sum().item()
    return dict(rows=target.size(0)*target.size(1), remote_mass=target.sum().item(), kept=results)


def install(model, weights):
    """Set the per-layer coefficients on a model already wrapped by Context."""
    from .tree import TreeAttention

    layers = {str(i): b.self_attn for i,b in enumerate(model.model.layers)
              if isinstance(b.self_attn, TreeAttention)}
    if not layers or set(weights) != set(layers):
        raise ValueError("Expected calibration for exactly the global layers")
    validated = {}
    for key, attn in layers.items():
        value = torch.as_tensor(weights[key], device=model.device, dtype=torch.float32)
        expected = attn.layer.k_proj.out_features // attn.layer.head_dim
        if value.shape != (expected, 6) or not torch.isfinite(value).all():
            raise ValueError("Invalid calibration")
        validated[key] = value
    for key, attn in layers.items():
        attn.calibration = validated[key]
