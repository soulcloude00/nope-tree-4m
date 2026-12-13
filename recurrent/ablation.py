"""Matched text budgets for the two independent parts of two-rate recurrence."""
from hashlib import sha256
import time

import torch

from .age import score
from .data import wikitext
from .extrapolation import configure
from .model import ByteLM
from .run import fit, language, precision, sync
from .memory import rolling
from .two_rate import TwoRateLM

PLANS = (("adaptive_innovation", True, True), ("recurrent_tree", None, None),
         ("transformer_tree", None, None), ("fixed_raw", False, False),
         ("fixed_innovation", False, True), ("adaptive_raw", True, False))



READOUTS = (("boundary",None,None), ("cached_transformer",None,None), ("signed",None,None))


@torch.inference_mode()
def timings(model, text, length=65536, tail=64, repeats=3):
    """Time only the network on the same causal reads. Feed observed bytes in the tail."""
    device = text.device
    ids = text[:length+tail][None].long()
    reads = rolling(ids, policy="phrase8_16")
    prefix, steps = [], []
    with precision(device):
        for run in range(repeats+1):
            states = None
            sync(device)
            start = time.perf_counter()
            for lo in range(0,length,2048):
                sl = slice(lo,min(length,lo+2048))
                scores, states = model.segment(ids[:,sl],tuple(x[:,sl] for x in reads),states)
            sync(device)
            mid = time.perf_counter()
            for i in range(length,length+tail):
                scores, states = model.segment(ids[:,i:i+1],tuple(x[:,i:i+1] for x in reads),states)
            sync(device)
            end = time.perf_counter()
            if run:
                prefix.append(round(mid-start,6))
                steps.append(round(end-mid,6))
    return dict(prefix=length, tail=tail, prefix_seconds=prefix, tail_seconds=steps)


def compare(device="cuda", *, limit=1040, readouts=False, save=None):
    """No model or rule is selected on the test split. Keep partial runs identifiable."""
    start = time.monotonic()
    device = torch.device(device)
    corpus, digests = wikitext(torch.device("cpu"))
    valid, test = (corpus[k].to(device) for k in ("validation","test"))
    name = torch.cuda.get_device_name() if device.type == "cuda" else "cpu"
    env = dict(task="rate_ablation", device=name, torch=str(torch.__version__), seeds=[37],
               corpus=digests, batch=32, length=256, steps=3200, width=512, fast=128, layers=4,
               lr=.001, auxiliary=.15, policy="phrase8_16", chunk=2048, attention_window=256,
               autocast="bfloat16" if device.type == "cuda" else None)
    if readouts:
        env.update(task="readout_ablation", auxiliary=0.)
        del env["fast"]
        torch.manual_seed(37)
        base = ByteLM("recurrent_tree",512,4).eval().to(device)
        env["untrained_shape_timing"] = timings(base,test)
        del base
    rows = []
    for kind, adaptive, innovation in (READOUTS if readouts else PLANS):
        remaining = limit-(time.monotonic()-start)
        if remaining < 60:
            break
        torch.manual_seed(37)
        gen = torch.Generator().manual_seed(1037)
        if adaptive is None:
            if kind in ("signed","boundary"):
                model = ByteLM("recurrent_tree",512,4,readout=kind).to(device)
            else:
                model = ByteLM("transformer_tree" if kind == "cached_transformer" else kind,512,4).to(device)
            objective = None
        else:
            model = TwoRateLM(512,4,128,adaptive=adaptive,innovation=innovation).to(device)
            objective = model.objective
        print("START",kind,flush=True)
        stats = fit(model, corpus, gen, 3200, 32, 256, lr=.001, objective=objective, max_seconds=remaining)
        if stats["trace"][-1]["step"] != 3200:
            env["partial"] = dict(model=kind, fit=stats)
            break
        model.eval()
        row = dict(model=kind, parameters=sum(p.numel() for p in model.parameters()), fit=stats,
                   generator=sha256(gen.get_state().numpy().tobytes()).hexdigest())
        # Training-length windows use the original network, then constrain
        # the attention comparator to its trained context during streaming.
        short = language(model, test, 256, "test")
        row["reset"] = {k:short[k] for k in ("bytes","correct","bpb","without_memory_bpb")}
        if not model.recurrent:
            configure(model,[b.mix.freq.clone() for b in model.blocks],"window")
        if kind == "cached_transformer":
            for block in model.blocks:
                block.mix.cached = True
        if readouts:
            row["timing"] = timings(model,test)
        for key, stream in (("validation",valid),("test",test)):
            result = score(model, stream, "phrase8_16")
            row[key] = {k:result[k] for k in ("bytes","bpb","correct","seconds","peak_bytes")}
        if kind == "cached_transformer":
            for block in model.blocks:
                block.mix.cached = False
            control = score(model,test,"phrase8_16")
            row["overlap"] = {k:control[k] for k in ("bytes","bpb","correct","seconds","peak_bytes")}
        if save and model.recurrent:
            save(kind,model)
        print("DONE",kind,row["test"],flush=True)
        rows.append(row)
        del model, objective
    env["seconds"] = round(time.monotonic()-start,4)
    return dict(env=env, rows=rows)
