"""Score CPU checkpoints on every next byte, with fixed or adaptive copy evidence."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from .data import wikitext
from .generate import load
from .posterior import Continuation, CopyPosterior
from .stream import PackedReads, mix_successor
from .two_rate import TwoRateLM


def cached_control(model, ids, reads, states):
    """Keep the 256-byte receptive field and avoid a 2,048-square mask on CPU."""
    pieces = []
    for lo in range(0, len(ids), 256):
        sl = slice(lo, lo+256)
        logits, states = model.segment(ids[None,sl], tuple(r[:,sl] for r in reads), states)
        pieces.append(logits)
    return torch.cat(pieces, dim=1), states


@torch.inference_mode()
def measure(model, text, library, *, chunk=2048, continuations=False):
    posterior = CopyPosterior()
    memory = PackedReads(library, horizon=4_000_000)
    raw = text.numpy().tobytes()
    total = len(raw)-1
    predictors = {prefix:Continuation(library) for prefix in ("","adaptive_")} if continuations else {}
    modes = {prefix+key:prefix for prefix in predictors for key in Continuation.MODES}
    methods = ["base","fixed","adaptive",*modes]
    shared_seconds = {k:0. for k in predictors}
    losses = {k:0. for k in methods}
    correct = {k:0 for k in methods}
    seconds = {k:0. for k in methods}
    gains, losses_top = {k:0 for k in modes}, {k:0 for k in modes}
    net_s, boundaries, states = 0., 0, None
    for i in range(0,total,chunk):
        stop = min(total,i+chunk)
        ids = text[i:stop].long()
        labels = text[i+1:stop+1].long()
        start = time.perf_counter()
        reads = memory.read(raw[i:stop])
        if isinstance(model,TwoRateLM):
            x, states, _, count = model._segment(ids[None], reads, states)
            boundaries += int(count)
        elif not model.recurrent:
            x, states = cached_control(model,ids,reads,states)
        else:
            x, states = model.segment(ids[None], reads, states)
        net_s += time.perf_counter()-start
        adaptive = None
        hits, controls = {}, {}
        for name in methods:
            start = time.perf_counter()
            logits = x[0]
            if name == "fixed":
                logits = mix_successor(logits,reads[2][0],reads[3][0])
            elif name == "adaptive":
                adaptive = logits = posterior.apply(logits,ids,tuple(z[0] for z in reads))
            elif name in modes:
                prefix = modes[name]
                reference = "adaptive" if prefix else "base"
                if prefix not in controls:
                    controls[prefix] = predictors[prefix].apply(raw[i:stop], adaptive if prefix else logits, controls=True)
                    shared_seconds[prefix] += time.perf_counter()-start
                logits = controls[prefix][name.removeprefix(prefix)]
            if name not in modes:
                seconds[name] += time.perf_counter()-start
            losses[name] += float(F.cross_entropy(logits, labels, reduction="none").double().sum())
            hits[name] = logits.argmax(1) == labels
            correct[name] += int(hits[name].sum())
            if name in modes:
                gains[name] += int((hits[name] & ~hits[reference]).sum())
                losses_top[name] += int((hits[reference] & ~hits[name]).sum())
    assert memory.end == total
    scores = {k: dict(bpb=round(losses[k]/(math.log(2)*total),8),correct=correct[k],
                      extra_seconds=round(seconds[k],5)) for k in methods}
    result = dict(targets=total, completed=boundaries, network_seconds=round(net_s,4), scores=scores)
    for k, prefix in modes.items():
        del scores[k]["extra_seconds"]
        scores[k].update(gained=gains[k],lost=losses_top[k])
    for prefix, predictor in predictors.items():
        assert predictor.end == total
        result[prefix+"continuations"] = dict(storage=predictor.storage, seconds=round(shared_seconds[prefix],5))
    return result


def evaluate(paths, library, threads=1, *, continuations=False, texts=()):
    torch.set_num_threads(threads)
    if texts:
        corpus = {}
        digests = json.loads(paths[0].with_suffix(".json").read_text())["corpus"]
    else:
        corpus, digests = wikitext(torch.device("cpu"))
    seeds = {json.loads(p.with_suffix(".json").read_text())["seed"] for p in paths}
    if len(seeds)!=1:
        raise ValueError("Score one matched training seed at a time")
    env = dict(task="scaling", seeds=list(seeds), device="cpu", threads=threads, torch=str(torch.__version__),
               chunk=2048, horizon=4_000_000, corpus=digests, reader=sha256(library.read_bytes()).hexdigest(),
               bins=CopyPosterior.BINS, experts=len(CopyPosterior.TILTS)+len(CopyPosterior.MASSES))
    if continuations:
        env.update(continuation_bins=Continuation.BINS, cursor_bins=Continuation.CURSOR_BINS)
    splits = ["validation","test"]
    if texts:
        splits = []
        env["external"] = {}
        for path in texts:
            raw = bytearray(path.read_bytes())
            key = path.name
            if len(raw)<2 or key in corpus or key in ("training","parameters"):
                raise ValueError("Expected nonempty texts with distinct, unused names")
            env["external"][key] = dict(bytes=len(raw), sha256=sha256(raw).hexdigest())
            corpus[key] = torch.frombuffer(raw,dtype=torch.uint8)
            splits.append(key)
    rows = []
    for path in paths:
        training = json.loads(path.with_suffix(".json").read_text())
        model = load(path,kind="transformer_tree" if training["model"]=="transformer_tree" else None)
        if training.pop("corpus") != digests:
            raise ValueError("Mismatched corpus")
        row = dict(training=training, parameters=sum(p.numel() for p in model.parameters()))
        if not model.recurrent:
            row["attention"] = dict(window=256, cached=True, chunk=256)
            for b in model.blocks:
                b.mix.cached, b.mix.window = True, 256
        for key in splits:
            stats = measure(model,corpus[key],library,continuations=continuations)
            print(training["model"],row["parameters"],key,stats,flush=True)
            row[key] = stats
        rows.append(row)
        del model
    return dict(env=env,rows=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoints", type=Path, nargs="+")
    cli.add_argument("--library", type=Path, default=Path("recurrent/local/reader.so"))
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--continuations", action="store_true", help="Compare length and evidence on the same suffixes")
    cli.add_argument("--texts", type=Path, nargs="+", default=(), help="Score independent local byte streams")
    cli.add_argument("--write", type=Path, required=True)
    opts = cli.parse_args()
    result = evaluate(opts.checkpoints,opts.library,opts.threads,continuations=opts.continuations,texts=opts.texts)
    opts.write.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
