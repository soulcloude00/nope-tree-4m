"""Distill per-head leaf scores on training text and compare on disjoint text."""
import hashlib
import json
import time
from array import array
from dataclasses import replace

import torch

from .routing import evaluate, fit, install, observe
from .runner import Context, load
from .tree import TreeConfig, invariant_dims


def windows(tok, corpus, lengths):
    """Preserve all nonempty text in source order across disjoint windows."""
    buffer = []
    rows = iter(corpus)
    for length in lengths:
        while len(buffer) < length:
            row = next(rows, None)
            if row is None:
                raise ValueError("Corpus split too short for disjoint samples")
            if row["text"].strip():
                buffer.extend(tok.encode(row["text"]+"\n", add_special_tokens=False))
        yield buffer[:length]
        buffer = buffer[length:]


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def trajectory(model, ids, config, *, teacher, weights=None, chunk=2048, skip=8192,
               stride=128, offsets=(0,8,16,24), budgets=(32,64)):
    """Capture sampled logits and, on the full teacher, per-page attention mass."""
    from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

    if skip % chunk or chunk % stride or len(ids) % chunk or max(offsets) >= stride or skip >= len(ids):
        raise ValueError("Use aligned full chunks and sample offsets within each stride")
    ctx = Context(model, len(ids), None if teacher else config)
    if weights is not None:
        if teacher:
            raise ValueError("Calibration only applies to the sparse model")
        install(model, weights)
    indices = torch.tensor(offsets, device=model.device)
    positions = torch.arange(skip, len(ids), stride, device=model.device)[:,None]+indices
    hidden, queries, handles = [], {}, []

    def sample_hidden(module, args, out):
        if ctx.start >= skip:
            hidden.append(out[0,::stride].clone())

    def sample_q(key):
        def collect(module, args, out):
            if ctx.start >= skip:
                queries[key].append(out[0].unflatten(0, (-1,stride)).index_select(1, indices).flatten(0,1))
        return collect

    handles.append(model.model.norm.register_forward_hook(sample_hidden))
    if teacher and budgets:
        for i, b in enumerate(model.model.layers):
            if not b.self_attn.is_sliding:
                queries[i] = []
                handles.append(b.self_attn.q_norm.register_forward_hook(sample_q(i)))
    sync(model.device)
    start = time.perf_counter()
    try:
        for lo in range(0, len(ids), chunk):
            ctx.step(ids[lo:lo+chunk])
    finally:
        for handle in handles:
            handle.remove()
    sync(model.device)
    elapsed = time.perf_counter()-start
    states = torch.cat(hidden)
    if len(states) != len(positions):
        raise RuntimeError("Unexpected sampled hidden state count")
    # Do the vocabulary projection outside the block timer, in small batches.
    logits = []
    for h in states.split(32):
        output = model.lm_head(h)
        cap = model.config.final_logit_softcapping
        if cap is not None:
            output = (output/cap).tanh()*cap
        logits.append(output.float().log_softmax(-1))
    logp = torch.cat(logits)
    nll = -logp.gather(1, ids[positions[:,0]+1,None]).mean()
    stats = dict(seconds=round(elapsed, 5), nll=nll.item(), predictions=len(logp))
    if not torch.isfinite(logp).all():
        raise RuntimeError("Nonfinite vocabulary distribution")
    samples = {}
    if teacher and budgets:
        rotary = model.model.rotary_emb
        dims = invariant_dims(rotary.full_attention_inv_freq)
        for i, values in queries.items():
            q = torch.cat(values)[None]
            cs = rotary(q, positions.flatten()[None], "full_attention")
            q = apply_rotary_pos_emb(q, *cs, unsqueeze_dim=2)[0].transpose(0,1)
            k = ctx.cache[i][0,0]
            samples[str(i)] = observe(q, k, positions, dims, config, model.model.layers[i].self_attn.scaling, budgets)
    return stats, logp, samples


def run(path):
    from datasets import load_dataset

    model, tok = load(path)
    model.requires_grad_(False)
    cfg = TreeConfig(fused=True, sliding_kernel=True, offload_after=0, mapped=True)
    train = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    test = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    budgets = (32,64)
    env = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, train=train._fingerprint,
               test=test._fingerprint, budgets=budgets, offsets=[0,8,16,24], stride=128, skip=8192,
               chunk=2048, frozen=True, steps=120)
    train_rows, rows = [], []
    collected = {}
    for data in windows(tok, train, [32768]*4):
        stats, _, samples = trajectory(model, torch.tensor(data, device=model.device), cfg, teacher=True)
        for i,(sample,_) in samples.items():
            collected.setdefault(i, []).append(sample)
        train_rows.append(dict(digest=hashlib.sha256(array("I", data)).hexdigest(), **stats))
        print("TRAIN_TEACHER", len(train_rows), json.dumps(stats), flush=True)
    start = time.perf_counter()
    weights = {i: fit(batch, steps=env["steps"]).tolist() for i,batch in collected.items()}
    env["fit_s"] = round(time.perf_counter()-start, 5)
    del collected, samples
    print("CALIBRATED", json.dumps(env), flush=True)
    # Warm both ranking paths before timing. All four methods see identical input.
    for w in (None, weights):
        trajectory(model, torch.tensor(data[:12288], device=model.device), cfg, teacher=False, weights=w)
    for trial,data in enumerate(windows(tok, test, [32768,65536,65536])):
        ids = torch.tensor(data, device=model.device)
        stats, dense, samples = trajectory(model, ids, cfg, teacher=True)
        scores = {i: evaluate(s, b, torch.tensor(weights[i], device=model.device), budgets)
                  for i,(s,b) in samples.items()}
        row = dict(digest=hashlib.sha256(array("I", data)).hexdigest(), length=len(data), dense=stats, scores=scores)
        settings = [("original64",64,None), ("trained64",64,weights),
                    ("original32",32,None), ("trained32",32,weights)]
        for name,k,w in settings[trial:]+settings[:trial]:
            timed, sparse, _ = trajectory(model, ids, replace(cfg, retrieve=k), teacher=False, weights=w)
            timed.update(kl=(dense.exp()*(dense-sparse)).sum(-1).mean().item(),
                         agreed=(dense.argmax(-1)==sparse.argmax(-1)).sum().item())
            row[name] = timed
            print("HELDOUT", trial, name, json.dumps(timed), flush=True)
            del sparse
        rows.append(row)
        del dense, samples
    return json.dumps(dict(env=env, train=train_rows, weights=weights, rows=rows), indent=2, allow_nan=False)+"\n"
