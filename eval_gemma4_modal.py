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


@app.function(image=image, volumes={"/weights": volume}, gpu="H100", max_containers=1,
              timeout=int(os.environ.get("GEMMA_TIMEOUT", "10800")),
              cpu=int(os.environ.get("GEMMA_CPUS", "16")), memory=int(os.environ.get("GEMMA_RAM_MIB", "229376")))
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
    if experiment in ("lookup", "words", "nearby"):
        from gemma4.chat import lookup
        return lookup(path, length, words=experiment == "words", nearby=experiment == "nearby")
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
        raise ValueError("Expected chat, lookup, words, nearby, decode, buckets, cached, long, fast, fused, staged, individual, tune, tail or index")


@app.function(image=image, volumes={"/weights": volume}, cpu=8, memory=16384,
              timeout=int(os.environ.get("EVIDENCE_TIMEOUT", "1800")), max_containers=1)
def evidence(model: str, length: int = 4000000, budgets: str = "8"):
    """Measure evidence recall independently of language-model accuracy. CPU only."""
    import hashlib
    from array import array
    import json
    import time
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from history_index import WordHistory
    from long_probe import conversation_cases

    tok = AutoTokenizer.from_pretrained(Path("/weights") / model, local_files_only=True)
    corpus = iter(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train"))
    rows, histories = [], []
    for trial, seed in enumerate((197, 367, 941, 389, 797, 937)):
        background = []
        while len(background) < length:
            text = next(corpus)["text"]
            if len(text.strip()) > 80:
                background.extend(tok.encode(text+"\n\n", add_special_tokens=False))
        ids, cases, (lo,hi), support = conversation_cases(tok, length, seed, background, alternate=trial>=3, support=True)
        del background
        histories.append(dict(seed=seed, history_digest=hashlib.sha256(array("I", ids)).hexdigest()))
        index = WordHistory(tok.decode(ids[lo:hi-256], skip_special_tokens=False))
        for kind, suffix, _ in cases:
            if not support[kind]:
                continue
            question = tok.decode(suffix, skip_special_tokens=True)
            methods = [("direct", lambda q: index.find(q, hops=0)), ("linked", index.find)]
            for number in map(int, budgets.split(",")):
                methods.append(("nearby" if number == 8 else f"nearby{number}",
                                lambda q, n=number: index.nearby(q, count=n)))
            for name, retrieve in methods:
                start = time.perf_counter()
                spans = retrieve(question)
                elapsed = time.perf_counter()-start
                passages = [index.text[a:b] for a,b in spans]
                if any(text not in index.text for text in support[kind]):
                    raise ValueError("Missing expected evidence in the round-tripped source")
                covered = [any(text in p for p in passages) for text in support[kind]]
                row = dict(seed=seed, task=kind, method=name, covered=covered,
                           search_s=round(elapsed, 6), characters=sum(map(len, passages)))
                print("EVIDENCE", json.dumps(row), flush=True)
                rows.append(row)
        del index, ids
    return json.dumps(dict(length=length, histories=histories, rows=rows), indent=2)+"\n"
