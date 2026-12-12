"""Matched question test at 65,536 tokens and independent search at 4M."""
import hashlib
import json
import random
import time
from array import array
from dataclasses import replace

import torch

from long_probe import render_cases
from .chat import branch, excerpt_prompt
from .decoding import ChatSession
from .routing import install
from .runner import Context, load
from .tree import TreeConfig


def questions(tok, length, seed, background):
    """Fresh tasks. Record order and answer values depend only on seed."""
    rng = random.Random(seed)
    labels = rng.sample(["Gannet", "Curlew", "Sandpiper", "Plover", "Skylark", "Wren"], 3)
    serial = rng.sample(range(100000, 1000000), 4)
    towns = rng.sample(["Boston", "Venice", "Bergen", "Perth", "Bruges", "Delhi", "Lisbon", "Vienna"], 4)
    guest = rng.choice(["Ivo Halden", "Petra Yeo", "Mara Baines"])
    route = rng.choice(["Coral", "Amber", "Indigo"])
    show = rng.choice(["Opaline", "Eider", "Sumac"])
    key = rng.randint(100, 990)
    x, y, z = rng.randint(21, 47), rng.randint(2, 6), rng.randint(4, 14)
    depth = sorted(rng.sample(range(5, 96), 16))
    notes = [
        f"In the inventory, {labels[0]} carries serial number {serial[0]}.",
        f"The {show} show will open in {towns[0]}.",
        f"# crates.py\nCRATE_COUNT = {x}",
        f"{guest} travels on the {route} ferry.",
        f"Issued ticket TK-{key} to passengers of the {route} ferry.",
        f"Inventory serial number for {labels[1]} Mini is {serial[3]}.",
        f"Ticket TK-{key+1} has destination {towns[1]}.",
        f"{labels[1]} was registered under serial number {serial[1]}.",
        f"# dispatch.py\ndef shipped(n):\n    return n * {y} - {z}",
        f"The {show} workshop ends in {towns[1]}.",
        f"New inventory item {labels[2]} has serial number {serial[2]}.",
        f"Ticket TK-{key} has destination {towns[2]}.",
        f"Venue amendment for {show}. The show will now open in {towns[3]} instead of {towns[0]}.",
        "# status.py\ndef shipment_size():\n    return shipped(CRATE_COUNT)",
        f"Repeat performance of {show} booked in {towns[1]}.",
        f"Passengers on the Jade ferry use ticket TK-{key+1}.",
    ]
    prompts = [
        ("bindings", f"Give serial numbers in order for {labels[2]}, {labels[1]} and {labels[0]}. "
         "Exclude Mini. Return just the three numbers separated by spaces.", f"{serial[2]} {serial[1]} {serial[0]}"),
        ("tracking", f"To which city is {guest} travelling according to the ferry ticket? Only the city.", towns[2]),
        ("update", f"Which city will now host the opening of {show}? Give only the city.", towns[3]),
        ("code", "Evaluate shipment_size() using the modules in my notes. Respond with the integer only.", str(x*y-z)),
        ("absent", "What serial number did you record for Redshank VX-775? If absent, reply UNKNOWN.", "UNKNOWN"),
    ]
    records = [(p/100, note) for p,note in zip(depth, notes)]
    groups = ((0,7,10), (3,4,11), (1,12), (2,8,13), ())
    return render_cases(tok, length, background, records, prompts, groups)


def history_digest(ids):
    return hashlib.sha256(array("I", ids)).hexdigest()


def record(rows, seed, length, kind, method, expected, answer, **timed):
    row = dict(seed=seed, length=length, task=kind, method=method, expected=expected,
               exact=answer == expected, normalized=answer.strip(" .!").casefold() == expected.casefold(), **timed)
    rows.append(row)
    print("ANSWER", json.dumps(row), flush=True)


def matched(model, tok, ids, turns, seed, trial, weights, env, rows):
    base = TreeConfig(fused=True, sliding_kernel=True, offload_after=0, mapped=True)
    corrected = replace(base, sample=32)
    methods = [("dense", None, None), ("original", base, None),
               ("weighted", corrected, None), ("learned_weighted", corrected, weights)]
    x = torch.tensor(ids, device=model.device)
    elapsed = {}
    for name, cfg, rank in methods[trial:]+methods[:trial]:
        ctx = Context(model, len(ids)+256, cfg)
        if rank is not None:
            install(model, rank)
        mode = "1" if cfg else "dense"
        torch.cuda.synchronize()
        begin = time.perf_counter()
        for pos in range(0, len(ids), env["chunk"]):
            ctx.step(x[pos:pos+env["chunk"]])
        torch.cuda.synchronize()
        elapsed[name] = round(time.perf_counter()-begin, 5)
        prefix = ctx.cache.copy()
        branch(ctx, tok, len(ids), prefix, turns[0][1][:5], mode, 2)
        for kind, suffix, expected in turns:
            answer, stats = branch(ctx, tok, len(ids), prefix, suffix, mode, env["limit"])
            record(rows, seed, len(ids), kind, name, expected, answer, new=len(suffix), **stats)
        del prefix, ctx
    return elapsed


def archive(session, tok, ids, turns, bounds, support, seed, trial, env, rows):
    from history_index import WordHistory

    lo, hi = bounds
    pos = hi - env["recent"]
    start = time.perf_counter()
    index = WordHistory(tok.decode(ids[lo:pos], skip_special_tokens=False))
    info = dict(index_s=round(time.perf_counter()-start, 5), bytes=index.nbytes)
    stop = {1, 106, tok.eos_token_id}
    for i, (kind, suffix, expected) in enumerate(turns):
        # Annotated evidence is only used after the answer and never passed to search.
        methods = ("recent", "nearby")
        for method in methods[::(-1 if (trial+i)%2 else 1)]:
            torch.cuda.synchronize()
            start = time.perf_counter()
            spans = [] if method == "recent" else index.nearby(
                tok.decode(suffix, skip_special_tokens=True), count=env["passages"], width=env["width"])
            prompt = excerpt_prompt(tok, ids, lo, pos, suffix, index, spans, words=True)
            search = time.perf_counter()-start
            tokens = session.stream(prompt, env["limit"], stop)
            token = next(tokens, None)
            first = time.perf_counter()
            output = [] if token is None else [token, *tokens]
            end = time.perf_counter()
            if session.reused:
                raise ValueError("Unexpected shared turn")
            answer = tok.decode(output, skip_special_tokens=True).strip()
            covered = [any(t in index.text[a:b] for a,b in spans) for t in support[kind]]
            record(rows, seed, len(ids), kind, method, expected, answer, prompt=len(prompt), output=len(output),
                   search_s=round(search, 6), first_s=round(first-start, 5), total_s=round(end-start, 5),
                   covered=covered, answer_digest=hashlib.sha256(answer.encode()).hexdigest())
    return info


@torch.inference_mode()
def evaluate(path, weights):
    from datasets import load_dataset

    model, tok = load(path)
    corpus = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    env = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, history=[],
               dataset_fingerprint=corpus._fingerprint, skip_rows=850000, recent=256, limit=40,
               passages=8, width=44, chunk=2048, matched_length=65536, archive_length=4000000)
    source = iter(corpus.skip(env["skip_rows"]))
    rows, archives = [], []
    for trial, seed in enumerate((509,613,877,1129)):
        background = []
        start = time.perf_counter()
        while len(background) < env["archive_length"]:
            text = next(source)["text"]
            if len(text.strip()) > 80:
                background.extend(tok.encode(text+"\n\n", add_special_tokens=False))
        history = dict(seed=seed, dataset_and_tokenize_s=round(time.perf_counter()-start, 5))
        ids, turns, _, _ = questions(tok, env["matched_length"], seed, background)
        case = questions(tok, env["archive_length"], seed, background)
        if turns != case[1]:
            raise ValueError("Mismatched questions")
        del background
        archives.append(case)
        history.update(matched_digest=history_digest(ids), archive_digest=history_digest(case[0]))
        history["prefill_s"] = matched(model, tok, ids, turns, seed, trial, weights, env, rows)
        print("MATCHED", json.dumps(history), flush=True)
        env["history"].append(history)

    # Reconstruct dense attention before capturing any graphs.
    session = ChatSession(model, 4096)
    for bucket in (512, 1024, 2048, 4096):
        session.prepare(bucket)
    for trial, (history, case) in enumerate(zip(env["history"], archives)):
        history.update(archive(session, tok, *case, history["seed"], trial, env, rows))
    return json.dumps(dict(env=env, rows=rows), indent=2, allow_nan=False)+"\n"
