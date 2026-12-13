"""Window and stream controls with a CPU audit of the longest suffix matches."""
from bisect import bisect_left
import json
import math

import torch
import torch.nn.functional as F

from .data import wikitext
from .memory import lookup
from .model import ByteLM
from .run import fit, language, precision


VARIANTS = ("unscaled", "window", "uniform", "graded")


def configure(model, reference, mode, factor=8):
    """Always restore each layer from the original frequencies before rescaling."""
    if model.recurrent or mode not in VARIANTS or factor < 1:
        raise ValueError("Expected an attention model and a supported scaling policy")
    for layer, base in zip(model.blocks, reference, strict=True):
        layer.mix.window = 256 if mode == "window" else None
        if mode == "graded":
            scale = factor**torch.linspace(0., 1., base.numel(), device=base.device)
        else:
            scale = factor if mode == "uniform" else 1.
        layer.mix.freq.copy_(base/scale)


def segments(model, ids, reads, chunk, carry):
    """Yield each prediction once. Recompute the exact local receptive field at boundaries."""
    states = None
    overlap = 0
    stateful = model.recurrent or all(layer.mix.cached for layer in model.blocks)
    if carry and not stateful:
        if any(layer.mix.window is None for layer in model.blocks):
            raise ValueError("The overlap comparison requires local attention")
        overlap = sum(layer.mix.window-1 for layer in model.blocks)
    for start in range(0, ids.size(1), chunk):
        left, end = max(0, start-overlap), start+chunk
        memory = tuple(t[:, left:end] for t in reads)
        logits, new = model.segment(ids[:, left:end], memory, states)
        if carry and stateful:
            states = new
        yield start, logits[:, start-left:]


@torch.inference_mode()
def stream_score(model, ids, targets, reads, chunk, carry):
    totals = torch.zeros(2, device=ids.device, dtype=torch.float64)
    count = 0
    with precision(ids.device):
        for start, logits in segments(model, ids, reads, chunk, carry):
            labels = targets[start:start+chunk]
            loss = F.cross_entropy(logits[0].float(), labels, reduction="sum")
            totals += torch.stack([loss, (logits[0].argmax(-1) == labels).sum()])
            count += len(labels)
    if count != len(targets):
        raise RuntimeError("Continuous scoring missed a target")
    nats, correct = totals.tolist()
    return dict(bpb=round(nats/(count*math.log(2)), 6), correct=int(correct))


@torch.inference_mode()
def continuous(model, stream, chunk=2048):
    """Independently carry or reset tree reads and neural state on the same targets."""
    ids, targets = stream[None, :-1].long(), stream[1:].long()
    local = tuple(torch.cat(z, 1) for z in zip(*(lookup(x) for x in ids.split(chunk, dim=1))))
    result = dict(bytes=len(targets), chunk=chunk)
    for keep_tree, reads in ((False, local), (True, lookup(ids))):
        value, depth = reads
        result["trie_all" if keep_tree else "trie_local"] = dict(
            hits=int((depth > 0).sum()), depth_six=int((depth == 3).sum()),
            copy_correct=int(((value == targets[None]) & (depth > 0)).sum()))
        for keep_state in (False, True):
            key = ("reset", "state", "tree", "both")[2*int(keep_tree)+int(keep_state)]
            result[key] = stream_score(model, ids, targets, reads, chunk, keep_state)
    return result


def compare(kind="transformer_tree"):
    device = torch.device("cuda")
    corpus, digests = wikitext(device)
    seeds = (37, 101, 149)
    env = dict(model=kind, device=torch.cuda.get_device_name(), torch=torch.__version__, corpus=digests,
               seeds=seeds, steps=3200, length=256, test_length=2048, batch=32, width=96, layers=3)
    rows = []
    for seed in seeds:
        torch.manual_seed(seed)
        model = ByteLM(kind).to(device)
        gen = torch.Generator(device=device).manual_seed(seed+1000)
        train = fit(model, corpus, gen, 3200, 32, 256)
        model.eval()
        row = dict(seed=seed, train=train, native=language(model, corpus["test"], 256, "test"))
        if not model.recurrent:
            base = [layer.mix.freq.clone() for layer in model.blocks]
            for mode in VARIANTS:
                configure(model, base, mode)
                row[mode] = language(model, corpus["test"], 2048, "test")
            configure(model, base, "window")
        row["continuous"] = continuous(model, corpus["test"])
        rows.append(row)
        print("EXTRAPOLATION", json.dumps(row, allow_nan=False), flush=True)
        del model
    return dict(env=env, rows=rows)


def audit(stream):
    """Cross-check the six-byte reads against a sequential dictionary by age."""
    raw = bytes(stream.tolist())
    last = {}
    bins = (256, 2048, 32768)
    totals = [[0, 0] for _ in range(4)]
    for j in range(6, len(raw)):
        suffix = raw[j-6:j]
        previous = last.get(suffix)
        if previous is not None:
            group = totals[bisect_left(bins, j-previous)]
            group[0] += 1
            group[1] += int(raw[previous] == raw[j])
        last[suffix] = j
    value, depth = lookup(stream[None, :-1].long())
    count = int((depth == 3).sum())
    correct = int(((depth == 3) & (value == stream[None, 1:])).sum())
    if (sum(n for n, _ in totals), sum(c for _, c in totals)) != (count, correct):
        raise RuntimeError("Batched and sequential match counts differ")
    return {label: dict(matches=n, correct=c) for label, (n, c) in
            zip(("1-256", "257-2048", "2049-32768", "32769+"), totals)}


if __name__ == "__main__":
    corpus, info = wikitext("cpu")
    print(json.dumps(dict(test=info["test"], age=audit(corpus["test"])), indent=2))
