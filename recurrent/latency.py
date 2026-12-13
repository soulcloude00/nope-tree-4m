"""Paired CPU inference benchmark on supplied WikiText bytes. No generation or sampling."""
import argparse
from contextlib import contextmanager
import ctypes
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import time

import torch
from torch.nn import functional as F

from .data import wikitext
from .generate import load
from .stream import Stream


@contextmanager
def single_thread(library):
    lib = ctypes.CDLL(str(library.resolve(strict=True)))
    previous, setting = torch.get_num_threads(), None
    try:
        torch.set_num_threads(1)
        if hasattr(lib, "byte_threads"):
            lib.byte_threads.argtypes = (ctypes.c_int,)
            lib.byte_threads.restype = ctypes.c_int
            setting = lib.byte_threads(1)
        yield dict(torch=torch.get_num_threads(), accelerate=1 if setting in (0,1) else None,
                   env={k:os.getenv(k) for k in ("OMP_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
                                                  "OPENBLAS_NUM_THREADS","MKL_NUM_THREADS")})
    finally:
        if setting in (0,1):
            lib.byte_threads(setting)
        torch.set_num_threads(previous)


def windows(size, length, count):
    if count < 2 or count % 2 or size < length*(count+1):
        raise ValueError("Expected an even number of disjoint trials and space for a warmup")
    return [i*size//(count+1) for i in range(count+1)]


def run(stream, blocks, tail):
    # Include index updates, allocations in feed, and calls across the language boundary.
    w0 = time.perf_counter_ns()
    c0 = time.thread_time_ns()
    scores = [stream.feed(block, last=False) for block in blocks]
    c1 = time.thread_time_ns()
    w1 = time.perf_counter_ns()
    scores.extend(stream.feed(byte)[None] for byte in tail)
    c2 = time.thread_time_ns()
    w2 = time.perf_counter_ns()
    return dict(prefix_ns=w1-w0, tail_ns=w2-w1, prefix_cpu_ns=c1-c0, tail_cpu_ns=c2-c1), torch.cat(scores)


@torch.inference_mode()
def compare(model, library, raw, *, prefix=8192, steps=128, repeats=8, chunk=2048, horizon=4_000_000):
    if not 1<=chunk<=4096 or min(prefix,steps)<1:
        raise ValueError("Expected positive prefix, tail and chunk sizes within the native limit")
    size = prefix+steps+1
    trials = []
    for i,start in enumerate(windows(len(raw),size,repeats)):
        data = raw[start:start+size]
        trial = dict(start=start, sha256=sha256(data).hexdigest(), native_first=bool(i%2))
        blocks = [data[j:min(j+chunk,prefix)] for j in range(0,prefix,chunk)]
        tail = [bytes([b]) for b in data[prefix:-1]]
        labels = torch.tensor(list(data[1:]), dtype=torch.long)
        scores = {}
        for native in (trial["native_first"], not trial["native_first"]):
            engine = "native" if native else "reference"
            stream = Stream(model,library=library,native=native,horizon=horizon)
            trial[engine],scores[engine] = run(stream,blocks,tail)
            del stream
        ref,fast = scores["reference"],scores["native"]
        if ref.shape!=fast.shape or ref.shape!=(size-1,256):
            raise ValueError("Wrong number of predictions")
        for key,sl in (("prefix",slice(None,prefix)),("tail",slice(prefix,None))):
            a,b = ref[sl],fast[sl]
            losses = [F.cross_entropy(x.double(),labels[sl])/0.6931471805599453 for x in (a,b)]
            trial[key] = dict(disagree=int((a.argmax(1)!=b.argmax(1)).sum()),
                              max_logit_error=float((a-b).abs().max()),
                              bpb=[float(z) for z in losses])
        if i:
            trials.append(trial)
    return trials


def benchmark(paths, library):
    results = []
    with single_thread(library) as threads:
        corpus, digest = wikitext(torch.device("cpu"))
        raw = corpus["test"].numpy().tobytes()
        spec = dict(prefix=8192, steps=128, repeats=8, chunk=2048, horizon=4_000_000)
        env = dict(task="latency", seeds=[37], torch=str(torch.__version__),
                   device="cpu", architecture=platform.machine(), system=platform.system(),
                   threads=threads, corpus=digest["test"], library=sha256(library.read_bytes()).hexdigest(),
                   **spec)
        for path in paths:
            training = json.loads(path.with_suffix(".json").read_text())
            model = load(path)
            if digest!=training["corpus"] or training.get("seed",37)!=37:
                raise ValueError("Unmatched training recipe")
            row = dict(checkpoint=training["sha256"], parameters=sum(p.numel() for p in model.parameters()),
                       readout=training.get("readout","silu"), trials=compare(model,library,raw,**spec))
            print(row["parameters"],row["readout"],"finished",flush=True)
            results.append(row)
            del model
    return dict(env=env,rows=results)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkpoints", type=Path, nargs="+")
    cli.add_argument("--library", type=Path, required=True)
    cli.add_argument("--write", type=Path, required=True)
    args = cli.parse_args()
    results = benchmark(args.checkpoints,args.library)
    args.write.write_text(json.dumps(results,indent=2,allow_nan=False)+"\n")
