"""Test a fixed attention budget with and without sampled background mass."""
import json
from dataclasses import replace

import torch
from .calibrate import trajectory, windows
from .runner import load
from .tree import PageIndex, TreeConfig, invariant_dims, sparse_attention


@torch.inference_mode()
def check_kernel(model):
    """Check weighted staged softmax against explicit PyTorch with identical pages."""
    torch.manual_seed(928)
    attn = next(b.self_attn for b in model.model.layers if not b.self_attn.is_sliding)
    rotary = model.model.rotary_emb
    raw = torch.randn(4, 32779, 512, device=model.device, dtype=model.dtype)
    cfg = TreeConfig(offload_after=0, sample=16)
    idx = PageIndex(cfg, 33000, raw, invariant_dims(rotary.full_attention_inv_freq))
    idx.append(0, raw, attn.k_norm)
    q = torch.randn(32, 37, 512, device=model.device, dtype=model.dtype)*.03
    result = {}
    for tile in (1, 4, 32):
        idx.cfg = cfg
        ref = sparse_attention(idx, q, 32742, attn, rotary, tile=tile).float()
        idx.cfg = replace(cfg, fused=True)
        got = sparse_attention(idx, q, 32742, attn, rotary, tile=tile).float()
        error = ((got-ref).norm()/ref.norm()).item()
        if not error < .025:
            raise ValueError(f"Invalid weighted attention error at tile {tile} {error}")
        result[tile] = error
    return result


def validate_sampling(path, report):
    """Use a separate corpus split with the frozen calibration from the first trial."""
    from array import array
    from datasets import load_dataset
    import hashlib

    model, tok = load(path)
    model.requires_grad_(False)
    base = TreeConfig(fused=True, sliding_kernel=True, offload_after=0, mapped=True)
    data = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    if data._fingerprint in (report["env"]["train"], report["env"]["test"]):
        raise ValueError("Need a separate document split")
    weights = report["weights"]
    env = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, split=data._fingerprint,
               precision="BF16", tile=32, stride=128, skip=8192, seed=43, chunk=2048,
               kernel_relative_l2=check_kernel(model))
    print("SAMPLE_ENV", json.dumps(env), flush=True)
    methods = [
        ("original64", base, None),
        ("trained64", base, weights),
        ("mix_unweighted", replace(base, sample=16, reweight=False), weights),
        ("mix_weighted", replace(base, sample=16), weights),
        ("original_weighted", replace(base, sample=16), None),
        ("half_weighted", replace(base, sample=32), weights),
        ("small_weighted", replace(base, sample=8, retrieve=32), weights),
    ]
    rows = []
    for trial, tokens in enumerate(windows(tok, data, [32768,65536,65536])):
        x = torch.tensor(tokens, device=model.device)
        stats, ref, _ = trajectory(model, x, base, teacher=True, budgets=())
        if not trial:
            for _,cfg,w in methods:
                trajectory(model, x[:12288], cfg, teacher=False, weights=w)
        digest = hashlib.sha256(array("I", tokens)).hexdigest()
        row = dict(length=len(tokens), digest=digest, dense=stats, methods={})
        shift = (3*trial) % len(methods)
        for name,cfg,w in methods[shift:]+methods[:shift]:
            stats, logp, _ = trajectory(model, x, cfg, teacher=False, weights=w)
            stats.update(kl=(ref.exp()*(ref-logp)).sum(-1).mean().item(),
                         agreed=(logp.argmax(-1)==ref.argmax(-1)).sum().item())
            row["methods"][name] = stats
            print("SAMPLED", trial, name, json.dumps(stats), flush=True)
            del logp
        rows.append(row)
        del ref
    return json.dumps(dict(env=env, rows=rows), indent=2, allow_nan=False)+"\n"
