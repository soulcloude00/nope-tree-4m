"""Validation-selected inference rules for long streams of prose."""
import time
from statistics import mean

import torch

from .data import wikitext
from .extrapolation import configure, stream_score
from .memory import POLICIES, lookup, rolling
from .model import ByteLM
from .run import fit, sync


@torch.inference_mode()
def score(model, stream, policy, window=2048, chunk=2048):
    """Time a complete split, including constructing the index, logits and loss."""
    device = stream.device
    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    ids, targets = stream[None, :-1].long(), stream[1:].long()
    reads = lookup(ids) if policy == "persistent" else rolling(ids, window, policy)
    result = stream_score(model, ids, targets, reads, chunk, carry=True)
    sync(device)
    result.update(bytes=len(targets), seconds=round(time.perf_counter()-start, 4),
                  peak_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
    if policy in POLICIES:
        remote, weight = reads[2:]
        result["remote"] = {
            width: dict(reads=int((weight == scale).sum()),
                        correct=int(((weight == scale) & (remote == targets)).sum()))
            for width, scale in POLICIES[policy].items()}
    return result


def compare():
    start = time.perf_counter()
    device = torch.device("cuda")
    corpus, digests = wikitext(device)
    seeds = (37, 101, 149)
    selected, rows = {}, []
    env = dict(task="age", device=torch.cuda.get_device_name(), torch=torch.__version__,
               corpus=digests, seeds=seeds, steps=3200, length=256, batch=32, width=96, layers=3,
               window=2048, chunk=2048, policies=POLICIES, selected=selected)
    for kind in ("recurrent_tree", "transformer_tree"):
        if kind == "transformer_tree" and time.perf_counter()-start > 440:
            print("Skipping optional Transformer control due to time limit", flush=True)
            break
        panel = []
        for seed in seeds:
            torch.manual_seed(seed)
            model = ByteLM(kind).to(device)
            gen = torch.Generator(device=device).manual_seed(seed+1000)
            train = fit(model, corpus, gen, 3200, 32, 256)
            model.eval()
            if not model.recurrent:
                configure(model, [b.mix.freq.clone() for b in model.blocks], "window")
            row = dict(model=kind, seed=seed, train=train)
            rows.append(row)
            panel.append((model, row))
        for split in ("validation", "test"):
            candidates = tuple(POLICIES) if split == "validation" else (selected[kind],)
            for model, row in panel:
                row[split] = {p: score(model, corpus[split], p)
                              for p in ("persistent", "rolling", *candidates)}
                print(kind, row["seed"], split, row[split], flush=True)
            if split == "validation":
                selected[kind] = min(candidates, key=lambda p: mean(
                    row["validation"][p]["bpb"] for _, row in panel))
                print("Selected", kind, selected[kind], flush=True)
    return dict(env=env, rows=rows)
