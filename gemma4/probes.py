"""Synthetic diagnostics for the NoPE-Tree Gemma port. No caller or training data."""
import json
import time
from dataclasses import replace

import torch

from .runner import Context, load
from .tree import PageIndex, TreeConfig, invariant_dims, sparse_attention


@torch.inference_mode()
def probe_index(model, length=4_000_000, seed=73):
    """Single global layer, synthetic projection vectors. No transformer prefill here."""
    torch.manual_seed(seed)
    cfg = TreeConfig()
    layer = next(x.self_attn for x in model.model.layers if not x.self_attn.is_sliding)
    rotary = model.model.rotary_emb
    dims = invariant_dims(rotary.full_attention_inv_freq)
    assert dims.numel() == 384 and layer.head_dim == 512
    prototype = torch.zeros((4, 1, 512), device=model.device, dtype=model.dtype)
    index = PageIndex(cfg, length, prototype, dims)
    targets = [int(length * f) // cfg.block for f in (0.15, 0.50, 0.85)]
    anchors = torch.randn((4, 3, 512), device=model.device, dtype=model.dtype)
    start_time = time.perf_counter()
    singles = []
    single_pages = [p + 64 for p in targets]
    for i in range(0, length, 8192):
        raw = torch.randn((4, min(8192, length-i), 512), device=model.device, dtype=model.dtype)
        for j, page in enumerate(targets):
            offset = page * cfg.block - i
            if 0 <= offset < raw.size(1):
                raw[:, offset:offset+8] = anchors[:, j:j+1]
        for page in single_pages:
            offset = page * cfg.block - i
            if 0 <= offset < raw.size(1):
                singles.append(raw[:, offset].clone())
        index.append(i, raw, layer.k_norm)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start_time
    q = torch.randn((4, 8, 1, 512), device=model.device, dtype=model.dtype)
    q[:, :3, 0] = layer.k_norm(anchors)
    q = q.flatten(0, 1)
    single_q = q.clone().view(4, 8, 1, 512)
    single_q[:, :3, 0] = layer.k_norm(torch.stack(singles, 1))
    hits = {}
    for name, query, target in (("repeat", q, targets), ("single", single_q.flatten(0, 1), single_pages)):
        for vote in (False, True):
            index.cfg = replace(cfg, votes=vote)
            pages = index.route(query, length-1)
            hits[f"{name}_votes_{vote}"] = [int((pages == p).any(-1).sum()) for p in target]
    out = sparse_attention(index, q, length-1, layer, rotary)
    assert out.shape == (1, 1, 32, 512) and torch.isfinite(out).all()
    print("INDEX", json.dumps(dict(positions=length, seed=seed, global_layers=1, synthetic=True,
          archive_bytes=index.archive.nbytes, tree_bytes=sum(t.nbytes for t in index.levels),
          planted_hits_per_depth_out_of_4=hits, build_seconds=round(elapsed, 3))), flush=True)


def cases(tok, length):
    def ids(text):
        return tok.encode(text, add_special_tokens=False)

    filler = ids("The support team reviewed the meeting notes and archived the monthly reports. "
                 "Our project schedule includes a design review on Thursday and a follow-up the next week. ")
    scenarios = [
        ("update", ["Our project Atlas is based in Lima.", "Our project Amber is based in Delhi.",
                    "Correction. We moved project Atlas to Oslo."],
         "Which city is Atlas based in now? Reply with the city only.", "Oslo"),
        ("chain", ["Rowan leads project Larch.", "Casey runs project Birch.", "The Larch team meets in Kyoto."],
         "Which city does Rowan's team meet in? Reply with the city only.", "Kyoto"),
        ("lookup", ["Our cobalt label is Meadow.", "Our crimson label is Falcon.", "Our amber label is Garden."],
         "What is our crimson label? Reply with the label only.", "Falcon"),
    ]
    for name, facts, question, expected in scenarios:
        chat = [{"role": "system", "content": "You are a helpful colleague. Answer briefly using the notes."},
                {"role": "user", "content": "Notes follow.\n[NOTES]\n" + question}]
        prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        before, after = map(ids, prompt.split("[NOTES]"))
        n = length - len(before) - len(after)
        body = (filler * (n // len(filler) + 1))[:n]
        for fact, fraction in zip(facts, (0.15, 0.50, 0.85)):
            words = ids("\n" + fact + "\n")
            pos = int(n * fraction)
            body[pos:pos+len(words)] = words
        yield name, before + body + after, expected


@torch.inference_mode()
def run_long(model_dir, length, seed, individual=32):
    """Run every prompt token through every layer, with a bounded output budget."""
    import random
    if not 8192 <= length <= 4_000_000 or not 1 <= individual <= 256:
        raise ValueError("Invalid length or suffix")
    model, tok = load(model_dir)
    ctx = Context(model, length+64, TreeConfig(fused=True, offload_after=0))
    rng = random.Random(seed)
    values = rng.sample(range(100000, 1000000), 3)
    names = ["Cedar", "Lapwing", "Juniper"]
    question = "Give the six-digit codes for Cedar, Lapwing and Juniper in that order, separated by spaces."
    messages = [{"role": "system", "content": "Reply using only the codes from the record."},
                {"role": "user", "content": "Here is the log.\n[NOTES]\n" + question}]
    template = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    before, after = [tok.encode(x, add_special_tokens=False) for x in template.split("[NOTES]")]
    filler = tok.encode("The support team reviewed the weekly report. Routine maintenance was completed. "
                        "The delivery schedule was confirmed with the regional office. "
                        "QA checks passed. The design team reviewed the notes and updated the documentation. ",
                        add_special_tokens=False)
    n = length - len(before) - len(after)
    tokens = before + (filler * (1 + n // len(filler)))[:n] + after
    for fraction, name, value in zip((0.15, 0.50, 0.85), names, values):
        words = tok.encode(f"\nThe six-digit code for {name} is {value}.\n", add_special_tokens=False)
        pos = int(length * fraction)
        tokens[pos:pos+len(words)] = words
    assert len(tokens) == length
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    for i in range(0, length-individual, 256):
        end = min(i+256, length-individual)
        ctx.step(torch.tensor(tokens[i:end], device=model.device))
        if end in (8192, 32768, 65536, 131072) or end % 262144 == 0 or end == length-individual:
            torch.cuda.synchronize()
            print("PREFILL", end, "seconds", round(time.monotonic()-start, 2),
                  "peak_GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
    result = []
    logits = ctx.finish_prompt(torch.tensor(tokens[-individual:], device=model.device), individual)
    torch.cuda.synchronize()
    elapsed = time.monotonic()-start
    for _ in range(64):
        token = logits.argmax().item()
        if token in (1, 106, tok.eos_token_id):
            break
        result.append(token)
        logits = ctx.step(torch.tensor([token], device=model.device), logits=True)
    answer = tok.decode(result, skip_special_tokens=True).strip()
    expected = " ".join(map(str, values))
    print("LONG", json.dumps(dict(seed=seed, tokens=length, expected=expected, answer=answer,
          individual=individual, prefill_s=round(elapsed, 3), peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 3),
          exact=answer == expected, found=sum(str(x) in answer for x in values))), flush=True)


def record(tag, **row):
    print(tag, json.dumps(row, allow_nan=False), flush=True)


@torch.inference_mode()
def paired(path, length, mode):
    """Six matched trials on one device. Reverse order on the second pass."""
    if not 8192 <= length <= (65504 if mode == "fused" else 131072):
        raise ValueError("Choose a matched prompt length within the dense baseline capacity")
    if mode == "individual" and length % 256:
        raise ValueError("Independent suffix comparison requires full prefill chunks")
    cfg = {"fused": TreeConfig(fused=True), "staged": TreeConfig(fused=True, offload_after=0),
           "individual": TreeConfig(fused=True, offload_after=0)}[mode]
    record("ENV", device=torch.cuda.get_device_name(), torch=torch.__version__, tokens=length, method=mode)
    model, tok = load(path)
    prompts = list(cases(tok, length))
    stops = {1, 106, tok.eos_token_id}
    for r in range(6):
        name, tokens, expected = prompts[r % 3]
        ids = torch.tensor(tokens, device=model.device)
        row, probs = {}, {}
        for opt in (("dense", mode) if r % 2 == 0 else (mode, "dense")):
            ctx = Context(model, length+32, cfg if opt == mode else None)
            for i in range(0, 5632, 256):
                ctx.step(ids[i:i+256])
            ctx.step(ids[5632:5633], logits=True)
            ctx.offset = 0
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for i in range(0, length, 256):
                if opt == "individual" and i+256 == length:
                    logits = ctx.finish_prompt(ids[i:i+256])
                else:
                    logits = ctx.step(ids[i:i+256], logits=i+256 >= length)
            torch.cuda.synchronize()
            mid = time.perf_counter()
            probs[opt] = logits.log_softmax(-1)
            # Fixed work even after EOS, scored only up to the first terminator.
            generated = [logits.argmax().reshape(1)]
            for _ in range(8):
                generated.append(ctx.step(generated[-1], logits=True).argmax().reshape(1))
            torch.cuda.synchronize()
            finish = time.perf_counter()
            answer = []
            for token in torch.cat(generated).tolist():
                if token in stops:
                    break
                answer.append(token)
            text = tok.decode(answer, skip_special_tokens=True).strip()
            row[opt] = dict(prefill_s=round(mid-start, 5), decode_ms=round(1000*(finish-mid)/8, 4),
                            peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 3),
                            answer=text, correct=text.strip(" .!").casefold() == expected.casefold())
            del ctx
        dense = probs["dense"]
        kl = (dense.exp() * (dense - probs[mode])).sum().item()
        record("PAIR", trial=r, prompt=name, expected=expected, tokens=length, first_kl=kl,
               first_match=bool(dense.argmax() == probs[mode].argmax()), **row)


@torch.inference_mode()
def tail_probe(path, length):
    """Replay the same final prompt chunk at two routing granularities."""
    from .tree import TreeAttention

    if length < 8192 or length % 256:
        raise ValueError("Use a multiple of 256 starting at 8192")
    model, tok = load(path)
    cfg = TreeConfig(fused=True, offload_after=0)
    for name, tokens, expected in cases(tok, length):
        ctx = Context(model, length+16, cfg)
        ids = torch.tensor(tokens, device=model.device)
        for i in range(0, length-256, 256):
            ctx.step(ids[i:i+256])
        # Rewind on a page boundary. Local updates concatenate new tensors,
        # so a shallow snapshot retains the previous sliding tail.
        prefix = ctx.cache.copy()
        for tile in (32, 1):
            ctx.offset, ctx.cache = length-256, prefix.copy()
            for block in model.model.layers:
                if isinstance(block.self_attn, TreeAttention):
                    block.self_attn.index.previous = None
            torch.cuda.synchronize()
            start = time.perf_counter()
            if tile == 32:
                pred = ctx.step(ids[-256:], logits=True)
            else:
                pred = ctx.finish_prompt(ids[-256:])
            torch.cuda.synchronize()
            seconds = time.perf_counter()-start
            answer = []
            for _ in range(9):
                token = pred.argmax().item()
                if token in (1, 106, tok.eos_token_id):
                    break
                answer.append(token)
                pred = ctx.step(torch.tensor([token], device=model.device), logits=True)
            text = tok.decode(answer, skip_special_tokens=True).strip()
            record("TAIL", case=name, length=length, tile=tile, last_256_s=round(seconds, 4),
                   expected=expected, answer=text, correct=text.strip(" .!").casefold() == expected.casefold())
