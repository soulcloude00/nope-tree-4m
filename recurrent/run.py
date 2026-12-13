"""Reproducible training and batch-one timing for the byte models."""
import argparse
from contextlib import nullcontext
import hashlib
import json
import math
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from .data import recall, text_batch, wikitext
from .memory import lookup
from .model import ByteLM, MODELS


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def precision(device):
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def digest(ids):
    return hashlib.sha256(bytes(ids.flatten().cpu().tolist())).hexdigest()


def fit(model, corpus, gen, steps, batch, length, *, auxiliary=None, lr=.003, recovery=None, objective=None,
        max_seconds=None):
    device = next(model.parameters()).device
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.05, fused=device.type == "cuda")
    trace = []
    loss_sum = torch.zeros((), device=device)
    sample = None
    completed, elapsed = 0, 0.
    if recovery and recovery[0].exists():
        path, recipe = recovery
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if state["recipe"] != recipe:
            raise ValueError("Recovery file belongs to a different training run")
        model.load_state_dict(state["model"])
        optim.load_state_dict(state["optimizer"])
        gen.set_state(state["generator"])
        sample, trace = state["first_batch"], state["trace"]
        completed, elapsed = trace[-1]["step"], trace[-1]["seconds"]
        loss_sum.copy_(state["loss_sum"])
        del state
    sync(device)
    start = time.perf_counter() - elapsed
    for step in range(completed+1, steps+1):
        if corpus is None:
            ids, pos, labels, extra = recall(gen, batch, length, queries=length//32, pairs=auxiliary is not None)
        else:
            ids, pos, labels, _ = text_batch(corpus["train"], gen, batch, length)
            # A CPU generator can supply identical windows to CPU and GPU runs.
            ids, labels = ids.to(device), labels.to(device)
        if step == 1:
            sample = digest(ids)
        optim.param_groups[0]["lr"] = lr*min(1., 20*step/steps)*(.55+.45*math.cos(math.pi*step/steps))
        optim.zero_grad(set_to_none=True)
        with precision(device):
            if objective is not None:
                loss = objective(ids, labels)
            else:
                logits = model(ids, pos)
                loss = F.cross_entropy(logits[..., :256].flatten(0, 1), labels.flatten())
                if auxiliary:
                    loss = loss+F.cross_entropy(logits[..., 256:].reshape(-1, 16), extra.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optim.step()
        loss_sum += loss.detach()
        stop = max_seconds is not None and time.perf_counter()-start >= max_seconds
        if step % max(1, steps//(16 if recovery else 4)) == 0 or step == steps or stop:
            loss_nats = float(loss_sum)/step
            if not math.isfinite(loss_nats):
                raise RuntimeError("Nonfinite training loss")
            elapsed = time.perf_counter()-start
            trace.append(dict(step=step, mean_nats=round(loss_nats, 6), seconds=round(elapsed, 3)))
            print("FIT", trace[-1], flush=True)
            if recovery and step < steps:
                path, recipe = recovery
                temporary = path.with_suffix(".partial")
                torch.save(dict(recipe=recipe, model=model.state_dict(), optimizer=optim.state_dict(),
                                generator=gen.get_state(), first_batch=sample, trace=trace,
                                loss_sum=loss_sum), temporary)
                temporary.replace(path)
            if stop:
                break
    optim.zero_grad(set_to_none=True)
    return dict(first_batch=sample, trace=trace)


@torch.inference_mode()
def associative(model, gen, length, mode, samples=128):
    count = torch.zeros(8, device=gen.device, dtype=torch.long)
    batch = min(32, 16384//length)
    for lo in range(0, samples, batch):
        x, pos, y, op = recall(gen, min(batch, samples-lo), length, queries=min(8, 2*(length//64)),
                               heldout=True, mode=mode)
        value, depth = lookup(x)
        with precision(gen.device):
            pred = model(x, pos).argmax(-1)
            off = model(x, pos, use_memory=False).argmax(-1) if model.read else pred
        hit = pred == y
        count += torch.stack([(op == 0).sum(), (hit & (op == 0)).sum(), (op == 1).sum(),
                              (hit & (op == 1)).sum(), hit.all(-1).sum(), (off == y).sum(),
                              (value[:, pos] == y).sum(), (depth[:, pos] == 3).sum()])
    stats = dict(zip(("echo", "echo_correct", "mapped", "mapped_correct", "all_correct_seqs",
                      "memory_disabled", "copy_correct", "full_depth"), count.tolist()))
    if stats["full_depth"] != stats["echo"]+stats["mapped"] or stats["copy_correct"] != stats["echo"]:
        raise RuntimeError("Invalid recall data or tree")
    return dict(length=length, mode=mode, sequences=samples, **stats)


@torch.inference_mode()
def language(model, stream, length, split):
    """Score disjoint consecutive windows, resetting state between them."""
    n = ((len(stream)-1)//length)*length
    targets = stream[:n+1].unfold(0, length+1, length)
    totals = torch.zeros(4, device=stream.device, dtype=torch.float64)
    for batch in targets.split(max(1, 16384//length)):
        x, y = batch[:, :-1].long(), batch[:, 1:].long()
        with precision(stream.device):
            pred = model(x)
            off = model(x, use_memory=False) if model.read else pred
        loss = F.cross_entropy(pred.flatten(0, 1).float(), y.flatten(), reduction="none").view_as(y)
        disabled = F.cross_entropy(off.flatten(0, 1).float(), y.flatten(), reduction="sum")
        totals += torch.stack([loss.sum(), disabled, (pred.argmax(-1) == y).sum(), loss[:, length//2:].sum()])
    nats, disabled, correct, late = totals.tolist()
    scale = n*math.log(2)
    return dict(split=split, length=length, bytes=n, bpb=round(nats/scale, 6),
                without_memory_bpb=round(disabled/scale, 6), correct=int(correct),
                second_half_bpb=round(2*late/scale, 6))


@torch.inference_mode()
def speed(model, seed, length, device, repeats=7, *, pairs=False):
    """Include index construction, prefill and greedy one-byte prediction."""
    gen = torch.Generator(device=device).manual_seed(seed)
    x, pos, y, op = recall(gen, 1, length, queries=2 if pairs else 1, heldout=True, mode="early", pairs=pairs)
    # Reserve one byte at the beginning so the input, excluding its target,
    # has exactly the requested length.
    x, pos = F.pad(x, (1, 0)), pos+1
    chunk = 32768 if model.recurrent else None

    def call():
        policy = nullcontext()
        if device.type == "cuda" and not model.recurrent and length > 8192:
            # Never fall back to a quadratic memory allocation on long prompts.
            from torch.nn.attention import sdpa_kernel, SDPBackend
            policy = sdpa_kernel(SDPBackend.FLASH_ATTENTION)
        with policy, precision(device):
            return model(x, pos, chunk=chunk)[..., :256].argmax(-1)

    expected = call()
    sync(device)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    timings = []
    for _ in range(repeats):
        begin = time.perf_counter()
        pred = call()
        sync(device)
        timings.append(round(time.perf_counter()-begin, 7))
        if not torch.equal(pred, expected):
            raise RuntimeError("Inconsistent repeated prediction")
    return dict(tokens=x.size(1), op="xor" if pairs else int(op), label=int(y), prediction=int(pred),
                seconds=timings, peak_bytes=torch.cuda.max_memory_allocated() if cuda else None)


def run(task="recall", seeds="37,101", steps=1600, device="cpu", width=96, layers=3,
        length=256, batch=32, long=0, dense_limit=262144):
    device = torch.device(device)
    if task not in ("recall", "text", "both") or steps < 1 or batch < 1 or not 64 <= length <= 1024 or length % 32:
        raise ValueError("Invalid task, training budget or context")
    if long and (long <= 8192 or long > 4000000 or long % 8):
        raise ValueError("Long probes require complete rows between 8K and 4M bytes")
    seed_list = list(map(int, seeds.split(",")))
    if len(set(seed_list)) != len(seed_list) or min(seed_list) < 0:
        raise ValueError("Expected distinct nonnegative seeds")
    cuda = device.type == "cuda"
    env = dict(torch=torch.__version__, device=torch.cuda.get_device_name() if cuda else "CPU",
               dtype="BF16 autocast" if cuda else "FP32", width=width, layers=layers, steps=steps,
               batch=batch, length=length, seeds=seed_list, long=long, task=task)
    print("ENV", json.dumps(env), flush=True)
    rows = []
    for experiment in (("recall", "text") if task == "both" else (task,)):
        corpus = None
        if experiment == "text":
            corpus, env["corpus"] = wikitext(device)
        for i, seed in enumerate(seed_list):
            sample = None
            for kind in (MODELS if i % 2 == 0 else reversed(MODELS)):
                print("TRAIN", experiment, seed, kind, flush=True)
                torch.manual_seed(seed)
                model = ByteLM(kind, width, layers).to(device)
                params = sum(p.numel() for p in model.parameters())
                gen = torch.Generator(device=device).manual_seed(seed+1000)
                train = fit(model, corpus, gen, steps, batch, length)
                if sample is not None and train["first_batch"] != sample:
                    raise RuntimeError("Training windows differ across variants")
                sample = train["first_batch"]
                row = dict(task=experiment, seed=seed, model=kind, parameters=params, train=train)
                model.eval()
                if experiment == "recall":
                    gen.manual_seed(seed+2000)
                    row["metrics"] = [associative(model, gen, n, mode)
                                      for n in (length, 8*length) for mode in ("random", "near", "update", "early")]
                    sizes = [length, 8*length, 8192]
                    if long:
                        extra = {min(65536, long), long}
                        if dense_limit > 8192:
                            extra.add(min(dense_limit, long))
                        sizes += [n for n in sorted(extra) if model.recurrent or n <= dense_limit]
                    row["speed"] = [speed(model, seed+3000, n, device, 3 if n > 65536 else 7) for n in sizes]
                else:
                    row["metrics"] = [language(model, corpus[split], n, split)
                                      for split, n in (("validation", length), ("test", length), ("test", 8*length))]
                print("ROW", json.dumps(row, allow_nan=False), flush=True)
                rows.append(row)
                del model
    return dict(env=env, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="recall", choices=["recall", "text", "both"])
    parser.add_argument("--seeds", default="37,101")
    parser.add_argument("--device", default="cpu", choices=["cuda", "cpu"])
    parser.add_argument("--write", type=Path)
    for name, default in dict(steps=1600, width=96, layers=3, length=256, batch=32, long=0).items():
        parser.add_argument("--"+name, type=int, default=default)
    args = vars(parser.parse_args())
    write = args.pop("write")
    result = json.dumps(run(**args), indent=2, allow_nan=False)
    if write:
        write.write_text(result+"\n")
    else:
        print(result)
