"""Opt-in single GPU probes on a local Transformers checkpoint."""
import os
from pathlib import Path

import modal

root = Path(__file__).resolve().parent
app = modal.App("nope-tree-gemma4")
image = (modal.Image.from_registry("pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel")
         .pip_install("transformers==5.23.0", "accelerate", "datasets")
         .add_local_file(root / "history_index.py", "/root/history_index.py")
         .add_local_file(root / "long_probe.py", "/root/long_probe.py")
         .add_local_file(root / "hssa_core.py", "/root/hssa_core.py")
         .add_local_dir(root / "gemma4", "/root/gemma4", ignore=["__pycache__", "*.pyc"]))
volume = modal.Volume.from_name(os.getenv("MODEL_VOLUME", "models"), create_if_missing=False)


@app.function(image=image, volumes={"/weights": volume}, gpu="H100", timeout=10800, cpu=16, memory=229376)
def run(model: str, length: int = 131072, seed: int = 82, individual: int = 32, experiment: str = "long",
        chunk: int = 2048):
    from gemma4 import probes
    from gemma4.runner import load

    path = Path("/weights") / model
    if experiment == "cached":
        from gemma4.chat import cached
        return cached(path, length, seed, chunk)
    if experiment in ("decode", "buckets"):
        from gemma4.chat import compare_decode
        return compare_decode(path, bucketed=experiment == "buckets")
    if experiment in ("lookup", "words"):
        from gemma4.chat import lookup
        return lookup(path, length, words=experiment == "words")
    if experiment == "chat":
        from gemma4.chat import ordinary
        return ordinary(path)
    if experiment == "long":
        probes.run_long(path, length, seed, individual)
    elif experiment == "fast":
        probes.fast_long(path, length, seed, individual, chunk)
    elif experiment in ("fused", "staged", "individual", "tune"):
        probes.paired(path, length, experiment)
    elif experiment == "tail":
        probes.tail_probe(path, length)
    elif experiment == "index":
        tower, _ = load(path)
        for value in (73, 227, 661):
            probes.probe_index(tower, length, value)
    else:
        raise ValueError("Expected chat, lookup, words, decode, buckets, cached, long, fast, fused, staged, individual, tune, tail or index")
