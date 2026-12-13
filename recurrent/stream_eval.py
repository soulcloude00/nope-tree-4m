"""Paired CPU measurements of online memory, next-byte prediction and output interpolation."""
import argparse
import json
import math
from pathlib import Path
import time

import torch

from .data import wikitext
from .generate import load
from .memory import rolling
from .stream import OnlineReads, PackedReads, Stream


@torch.inference_mode()
def score(model, text, library, horizon, *, audit=False, chunk=2048, max_phrases=None):
    """Keep model state between chunks. The reference is used only for comparison."""
    memory = (PackedReads(library, horizon=horizon) if not max_phrases else
              OnlineReads(horizon=horizon, max_phrases=max_phrases))
    data = bytes(text.tolist())
    reference = rolling(text[None, :-1].long(), policy="phrase8_16") if audit else None
    loss = correct = remote = 0
    trials = []
    states = None
    start = time.perf_counter()
    for i in range(0, len(data)-1, chunk):
        end = min(i+chunk, len(data)-1)
        block = data[i:end]
        reads = memory.read(block)
        if audit:
            if any(not torch.equal(a,b[:,i:end]) for a,b in zip(reads, reference)):
                raise RuntimeError("Inconsistent memory at offset "+str(i))
        ids, target = text[i:end].long()[None], text[i+1:end+1].long()
        logits, states = model.segment(ids, reads, states)
        logp = logits[0].log_softmax(-1)
        target_lp = logp.gather(1, target[:,None]).flatten()
        loss -= float(target_lp.double().sum())
        best = logp.argmax(-1)
        correct += int((best == target).sum())
        candidate, weight = reads[2][0], reads[3][0]
        seen = weight > 0
        remote += int(seen.sum())
        # Collect only scalar probabilities and correctness for the proposed candidate.
        trials.append(torch.stack([weight, candidate == target, best == target, target_lp,
            logp.amax(-1), logp.gather(1, candidate[:,None]).flatten(), candidate < best], 1)[seen])
    count = len(text)-1
    assert memory.end == count
    row = dict(horizon=horizon, targets=count, bpb=round(loss/(count*math.log(2)), 7),
               correct=correct, remote=remote, storage=getattr(memory, "storage", None), max_phrases=max_phrases, checked=memory.end if audit else 0,
               elapsed=round(time.perf_counter()-start, 4))
    if max_phrases:
        row["entries"] = sum(len(t) for t in memory.tables.values())
    return row, torch.cat(trials).double()


def calibration(trials, levels):
    """Evaluate convex mixtures of the model and one observed successor."""
    band, hit, correct, lp, best_lp, remote_lp, lower = trials.T
    results = {}
    for width, strength in [(8, .25), (16, .5)]:
        mask = band == strength
        entries = []
        for alpha in levels[width]:
            target = (1-alpha)*lp.exp() + alpha*hit
            a, b = (1-alpha)*remote_lp.exp()+alpha, (1-alpha)*best_lp.exp()
            override = (a>b) | ((a==b) & lower.bool())
            delta = torch.where(override, hit, correct) - correct
            entries.append(dict(alpha=alpha, delta_bits=round(float(((lp/math.log(2))-target.log2())[mask].sum()),5),
                                delta_correct=int(delta[mask].sum())))
        results[width] = dict(count=int(mask.sum()), correct=int(hit[mask].sum()), scores=entries)
    return results


def records(seed, length=4000000):
    """Insert independent codes and eight late revisions into a synthetic log."""
    import random

    rng = random.Random(seed)
    stations = rng.sample(range(100000, 1000000), 24)
    codes = rng.sample(range(1000, 10000), 32)
    log = bytearray()
    while len(log) < length:
        log.extend(f"Entry {rng.randrange(1000000):06d}. The survey team sent a report to the archive.\n".encode())
    del log[length:]
    cases = []
    for i, station in enumerate(stations):
        exact = f"\nThe registry code for station {station} is ".encode()
        paraphrase = f"\nStation {station} has the following registry code ".encode()
        offsets = [(int(length*(.04+.03*i)), codes[i])]
        if i < 8:
            offsets.append((int(length*(.80+.02*i)), codes[i+24]))
        for offset, value in offsets:
            record = exact + f"{value}.\n".encode()
            log[offset:offset+len(record)] = record
        cases.append((station, offsets, exact, paraphrase))
    return bytes(log), cases


@torch.inference_mode()
def probe(model, library, seed, length=4000000):
    """Every question and method starts from an independent copy of the same prefix."""
    from hashlib import sha256

    data, cases = records(seed, length)
    start = time.perf_counter()
    prefix = Stream(model, library=library)
    for offset in range(0, len(data), 2048):
        prefix.feed(data[offset:offset+2048])
    elapsed = time.perf_counter()-start
    rows = []
    for station, offsets, exact, paraphrase in cases:
        for name, question in (("literal", exact), ("paraphrase", paraphrase)):
            address = data.rfind(question[-16:])
            expected = str(offsets[-1][1]).encode()
            copied = None if address < 0 else data[address+16:address+20].hex()
            row = dict(station=station, task=name, records=offsets, expected=expected.hex(),
                       suffix_copy=copied)
            for mode in ("model", "mixed"):
                branch = prefix.fork()
                result = bytearray()
                for _ in range(4):
                    scores = branch.feed(question if not result else bytes(result[-1:]), mix=mode=="mixed")
                    result.append(int(scores.argmax()))
                row[mode] = result.hex()
                del branch
            rows.append(row)
    return dict(seed=seed, length=length, sha256=sha256(data).hexdigest(),
                storage=prefix.memory.storage, seconds=round(elapsed, 5), rows=rows)


def boilerplate(seed, length=4_000_000):
    """Random addresses with an increasingly long identical cue after each address."""
    import random

    rng = random.Random(seed)
    tails = (b" has tag ", b" has received the following catalog entry ",
             b" has received the following catalog entry during the annual equipment inspection "
             b"and the value recorded in the index is ")
    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    names = rng.sample(range(26**7),24)
    log = bytearray()
    while len(log)<length:
        log.extend(b"The inspection office reviewed item "+rng.randbytes(4).hex().encode()+b".\n")
    del log[length:]
    # Jitter breaks alignment between insertions and repeated filler.
    positions = [int(length*(j+.5)/32)+rng.randrange(-1000,1001) for j in range(32)]
    cases = []
    for i,code in enumerate(names):
        key = bytes(ord(alphabet[(code//(26**k))%26]) for k in range(7))
        question = b"\nDevice "+key+tails[i%3]
        value = rng.randbytes(4).hex()
        offsets = [(positions[i],value)]
        if i%3 == (i//3)%3:
            # Every third expression is updated. Revisions can share initial bytes.
            keep = i//3
            v = value[:keep]+rng.randbytes(4).hex()[keep:]
            if v==value:
                v = v[:-1]+("b" if v[-1]=="a" else "a")
            offsets.append((positions[24+i//3],v))
        for offset, token in offsets:
            line = question+token.encode()+b".\n"
            log[offset:offset+len(line)] = line
        cases.append((key.decode(),offsets,question,len(tails[i%3])))
    return bytes(log),cases


def complete(stream, question, method, count=4):
    if method in ("model","mixed"):
        stream.continuation = None
    elif method in ("prompt","extended","local"):
        stream.continuation.mode = "cursor"
        stream.continuation.start_prompt(extend=method!="prompt",adapt=method=="local")
    else:
        stream.continuation.mode = method
    result = bytearray()
    for step in range(count):
        scores = stream.feed(question if step == 0 else bytes(result[-1:]), mix=method=="mixed")
        result.append(int(scores.argmax()))
        if step == 0:
            first = time.perf_counter()
    return result.hex(), first


@torch.inference_mode()
def stress(path, library):
    """Compare cursor limits on held-out long exact queries with repeated tails."""
    from hashlib import sha256

    torch.set_num_threads(1)
    model = load(path)
    seeds = [42409,42533,42611]
    env = dict(task="boilerplate",seeds=seeds,checkpoint=sha256(path.read_bytes()).hexdigest(),
               reader=sha256(library.read_bytes()).hexdigest(),torch=str(torch.__version__),
               horizon=4_000_000,threads=1,chunk=2048,local=True)
    rows = []
    for seed in seeds:
        data,cases = boilerplate(seed)
        stream = Stream(model,library=library,continuation="cursor")
        start = time.perf_counter()
        for i in range(0,len(data),2048):
            stream.feed(data[i:i+2048])
        elapsed = time.perf_counter()-start
        trials = []
        for label,updates,question,tail in cases:
            row = dict(label=label,tail=tail,updates=updates,expected=updates[-1][1].encode().hex())
            for name, suffix in (("last16",question[-16:]),("literal",question)):
                at = data.rfind(suffix)+len(suffix)
                row[name] = data[at:at+8].hex()
            for mode in ("model","mixed","mixture","cursor","prompt","extended","local"):
                with stream.trial(len(question)+7):
                    row[mode],_ = complete(stream,question,mode,8)
            trials.append(row)
        assert len(data) == stream.memory.end == stream.continuation.end == env["horizon"]
        rows.append(dict(seed=seed,sha256=sha256(data).hexdigest(),seconds=round(elapsed,5),trials=trials))
        print("Complete",seed,{k:sum(r[k]==r["expected"] for r in trials)
                               for k in ("last16","literal","mixed","mixture","prompt","extended","local")},flush=True)
        del stream
    return dict(env=env,rows=rows)


@torch.inference_mode()
def prefix_trials(path, library, *, seeds=(3877,4523,6301), length=4_000_000):
    """Compare an independent full copy with an exclusive, reversible follow-up."""
    from hashlib import sha256

    torch.set_num_threads(1)
    model = load(path)
    meta = json.loads(path.with_suffix(".json").read_text())
    env = dict(task="prefix_trials", seeds=list(seeds), device="cpu", threads=1,
               checkpoint=meta["sha256"], torch=str(torch.__version__), chunk=2048,
               reader=sha256(library.read_bytes()).hexdigest(), horizon=length, cursor=True, prompt=True, local=True)
    rows = []
    for seed in seeds:
        text, cases = records(seed, length)
        start = time.perf_counter()
        prefix = Stream(model, library=library, continuation="mixture")
        for offset in range(0,len(text),2048):
            prefix.feed(text[offset:offset+2048])
        elapsed = time.perf_counter()-start
        capacity = max(len(q) for _,_,a,b in cases for q in (a,b))+3
        storage = prefix.memory.storage+prefix.continuation.storage
        trials = []
        # Warm up both paths. Allocation/deallocation of the independent copy
        # is part of the total latency. The scoped journal is reused.
        warm = prefix.fork()
        complete(warm,cases[0][2],"mixture")
        del warm
        with prefix.trial(capacity) as journal:
            complete(prefix,cases[0][2],"mixture")
        for i,(station, offsets, exact, paraphrase) in enumerate(cases):
            for name, question in (("literal", exact), ("paraphrase", paraphrase)):
                row = dict(station=station, task=name, expected=str(offsets[-1][1]).encode().hex(),
                           updated=len(offsets)>1)
                order = ("copy","trial") if (i+(name=="literal"))%2 else ("trial","copy")
                for method in order:
                    start = time.perf_counter()
                    if method=="copy":
                        other = prefix.fork()
                        prediction, first = complete(other,question,"mixture")
                        del other
                    else:
                        with prefix.trial(capacity):
                            prediction, first = complete(prefix,question,"mixture")
                    stop = time.perf_counter()
                    row[method] = dict(first_ms=round((first-start)*1000,5),total_ms=round((stop-start)*1000,5),
                                       prediction=prediction)
                if row["copy"]["prediction"] != row["trial"]["prediction"]:
                    raise RuntimeError("Prefix restoration changed a generated byte")
                for method in ("model","mixed","length","information","cursor","prompt","local"):
                    with prefix.trial(capacity):
                        row[method], _ = complete(prefix,question,method)
                trials.append(row)
        assert prefix.memory.end == prefix.continuation.end == length
        rows.append(dict(seed=seed,sha256=sha256(text).hexdigest(),seconds=round(elapsed,5),
                         capacity=capacity,journal=journal,storage=storage,trials=trials))
        print("Finished prefix",seed,round(elapsed,2),storage,journal,flush=True)
        del prefix
    return dict(env=env,rows=rows)


@torch.inference_mode()
def evaluate(path, library):
    torch.set_num_threads(1)
    model = load(path)
    train = json.loads(path.with_suffix(".json").read_text())
    corpus, digests = wikitext(torch.device("cpu"))
    if digests != train["corpus"]:
        raise ValueError("Corpus differs from the checkpoint training record")
    levels = {w: (0., .02, .05, .10, .20, .35, .50, .70) for w in (8, 16)}
    env = dict(task="stream", model=train["model"], parameters=sum(p.numel() for p in model.parameters()),
               seeds=[train["seed"]], torch=torch.__version__, threads=1, device="CPU",
               train=train, horizon=4000000, window=2048, chunk=2048)
    rows = []
    for split in ("validation", "test"):
        row, trials = score(model, corpus[split], library, env["horizon"], audit=True)
        by_width = calibration(trials, levels)
        if split == "validation":
            levels = {w: [min(info["scores"], key=lambda r: r["delta_bits"])["alpha"]]
                      for w, info in by_width.items()}
            env["selected"] = {w: v[0] for w,v in levels.items()}
        chosen = [r for w,info in by_width.items() for r in info["scores"] if r["alpha"] == levels[w][0]]
        row.update(split=split, calibration=by_width,
                   mixed_bpb=round(row["bpb"] + sum(c["delta_bits"] for c in chosen)/row["targets"], 7),
                   mixed_correct=row["correct"] + sum(c["delta_correct"] for c in chosen))
        print(split, row["bpb"], row["mixed_bpb"], row["correct"], row["mixed_correct"], flush=True)
        rows.append(row)
        limited, _ = score(model, corpus[split], library, env["horizon"], max_phrases=65536)
        limited["split"] = split
        rows.append(limited)
        print(split, "limited", limited, flush=True)
    probes = [probe(model, library, seed) for seed in (3877, 4523, 6301)]
    return dict(env=env, rows=rows, probes=probes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("recurrent/local/wiki37.safetensors"))
    parser.add_argument("--library", type=Path, default=Path("recurrent/local/reader.so"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--trials", action="store_true", help="Compare follow-ups on three 4M histories")
    mode.add_argument("--stress", action="store_true", help="Test exact prompts with shared boilerplate")
    parser.add_argument("--write", type=Path, required=True)
    args = parser.parse_args()
    run = stress if args.stress else prefix_trials if args.trials else evaluate
    report = run(args.checkpoint,args.library)
    args.write.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
