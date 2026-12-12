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
    parser.add_argument("--write", type=Path, required=True)
    args = parser.parse_args()
    report = evaluate(args.checkpoint, args.library)
    args.write.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
