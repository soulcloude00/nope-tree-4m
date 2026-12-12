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
    from long_probe import codes
    if not 8192 <= length <= 4_000_000 or not 1 <= individual <= 256:
        raise ValueError("Invalid length or suffix")
    model, tok = load(model_dir)
    ctx = Context(model, length+64, TreeConfig(fused=True, offload_after=0))
    tokens, values = codes(tok, length, seed)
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
def compare_transfer(model_dir, length, seed, chunk):
    """Use the same positions and weights to isolate archive placement and transport."""
    from array import array
    import hashlib
    from datasets import load_dataset
    from long_probe import conversation_cases

    if not 32768 <= length <= 262144 or chunk != 2048 or length % chunk:
        raise ValueError("Use 2048-token chunks and an aligned 32K to 256K document")
    model, tok = load(model_dir)
    data = iter(load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train"))
    env = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, length=length, chunk=chunk)
    rows = []
    for trial in range(2):
        text = []
        while len(text) < length:
            value = next(data)["text"]
            if len(value.strip()) > 80:
                text.extend(tok.encode(value+"\n\n", add_special_tokens=False))
        tokens, _ = conversation_cases(tok, length, seed+trial, text)
        x = torch.tensor(tokens, device=model.device)
        row = dict(seed=seed+trial, digest=hashlib.sha256(array("I", tokens)).hexdigest())
        ref = None
        for mapped in (bool(trial), not trial):
            cfg = TreeConfig(fused=True, offload_after=0, sliding_kernel=True, mapped=mapped)
            ctx = Context(model, length+64, cfg)
            for pos in range(0, 8192, chunk):
                ctx.step(x[pos:pos+chunk])
            ctx.offset = 0
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            logits = []
            for pos in range(0, length, chunk):
                probe = (pos+chunk) % 32768 == 0 or pos+chunk == length
                output = ctx.step(x[pos:pos+chunk], logits=probe)
                if probe:
                    logits.append(output)
            torch.cuda.synchronize()
            row["mapped" if mapped else "regular"] = dict(seconds=round(time.perf_counter()-start, 5),
                peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 3))
            scores = torch.stack(logits)
            if not torch.isfinite(scores).all():
                raise RuntimeError("Nonfinite transfer probe logits")
            if ref is None:
                ref = scores
            else:
                row.update(checks=len(logits), equal=torch.equal(ref, scores),
                           max_abs=(ref-scores).abs().max().item(), first_match=(ref.argmax(-1)==scores.argmax(-1)).tolist())
            del ctx
        rows.append(row)
        record("MATCHED_TRANSFER", **row)
    return json.dumps(dict(env=env, rows=rows), indent=2, allow_nan=False)+"\n"


@torch.inference_mode()
def paired(path, length, mode):
    """Six matched trials on one device. Reverse order on the second pass."""
    if not 8192 <= length <= (65504 if mode == "fused" else 131072):
        raise ValueError("Choose a matched prompt length within the dense baseline capacity")
    if (mode == "individual" and length % 256) or (mode == "tune" and (length % 2048 or length < 10240)):
        raise ValueError("Independent suffix comparison requires full prefill chunks")
    cfg = {"fused": TreeConfig(fused=True), "staged": TreeConfig(fused=True, offload_after=0),
           "individual": TreeConfig(fused=True, offload_after=0),
           "tune": TreeConfig(fused=True, offload_after=0)}[mode]
    record("ENV", device=torch.cuda.get_device_name(), torch=torch.__version__, tokens=length, method=mode)
    model, tok = load(path)
    prompts = list(cases(tok, length))
    stops = {1, 106, tok.eos_token_id}
    if mode == "tune":
        check_window(model)
    for r in range(3 if mode == "tune" else 6):
        name, tokens, expected = prompts[r % 3]
        ids = torch.tensor(tokens, device=model.device)
        row, probs = {}, {}
        order = [("dense", 256, False), (mode, 256, False)]
        if r % 2:
            order.reverse()
        if mode == "tune":
            settings = [("base", 256, False), ("batch", 1024, False), ("local", 1024, True), ("large", 2048, True)]
            order = settings[r:] + settings[:r]
        for opt, chunk, local in order:
            context_cfg = None if opt == "dense" else replace(cfg, sliding_kernel=local)
            ctx = Context(model, length+32, context_cfg)
            warm = 8192 if mode == "tune" else 5632
            for i in range(0, warm, chunk):
                ctx.step(ids[i:i+chunk])
            ctx.step(ids[warm:warm+1], logits=True)
            ctx.offset = 0
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for i in range(0, length, chunk):
                if (opt == "individual" or mode == "tune") and i+chunk == length:
                    logits = ctx.finish_prompt(ids[i:i+chunk])
                else:
                    logits = ctx.step(ids[i:i+chunk], logits=i+chunk >= length)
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
        if mode == "tune":
            record("TUNE", prompt=name, expected=expected, tokens=length, **row)
            continue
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


@torch.inference_mode()
def check_window(model):
    from .window import window_attention

    layer = next(block.self_attn for block in model.model.layers if block.self_attn.is_sliding)
    w, d = layer.sliding_window, layer.head_dim
    g = layer.num_key_value_groups
    torch.manual_seed(17)
    for n, past in ((1, w-1), (127, w-2), (256, 0), (1024, w-1)):
        q = torch.randn(1, g*2, n, d, device=model.device, dtype=model.dtype)
        k, v = torch.randn(2, 1, 2, past+n, d, device=model.device, dtype=model.dtype)
        delta = torch.arange(past, past+n, device=q.device)[:, None] - torch.arange(past+n, device=q.device)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float().repeat_interleave(g, 1), v.float().repeat_interleave(g, 1),
            attn_mask=(delta >= 0) & (delta < w), scale=layer.scaling)
        actual = window_attention(q, k, v, w, layer.scaling).float()
        rel = (actual-expected).norm()/expected.norm()
        if not rel < 0.01:
            raise RuntimeError(f"Local kernel discrepancy: {rel.item()}")
        record("WINDOW", past=past, rows=n, dim=d, groups=g, relative_l2=rel.item(),
               max_abs=(actual-expected).abs().max().item())


@torch.inference_mode()
def fast_long(model_dir, length, seed, individual=32, chunk=2048):
    """Share a single prefix between two final-query strategies. Use one GPU."""
    from long_probe import codes
    from .tree import TreeAttention

    if not 8192 <= length <= 4_000_000 or not 1 <= individual <= 256 or chunk not in (256, 512, 1024, 2048):
        raise ValueError("Check prompt, suffix and chunk sizes")
    model, tok = load(model_dir)
    check_window(model)
    cfg = TreeConfig(fused=True, offload_after=0, sliding_kernel=True)
    ctx = Context(model, length+64, cfg)
    tokens, values = codes(tok, length, seed)
    expected = " ".join(map(str, values))
    x = torch.tensor(tokens, device=model.device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for pos in range(0, length-individual, chunk):
        end = min(pos+chunk, length-individual)
        ctx.step(x[pos:end])
        if end % 262144 == 0 or end == length-individual:
            torch.cuda.synchronize()
            print("PREFILL", end, "seconds", round(time.perf_counter()-start, 2),
                  "peak_GiB", round(torch.cuda.max_memory_allocated()/2**30, 2), flush=True)
    torch.cuda.synchronize()
    body_s = time.perf_counter()-start
    body_peak = torch.cuda.max_memory_allocated()
    # A sliding update replaces its tail. The archive overwrites the suffix in
    # place and its completed pages are reindexed before they become visible.
    prefix = ctx.cache.copy()
    for mode in ("individual", "full_read"):
        ctx.offset, ctx.cache = length-individual, prefix.copy()
        for block in model.model.layers:
            attn = block.self_attn
            if isinstance(attn, TreeAttention):
                attn.index.previous = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        before = time.perf_counter()
        if mode == "full_read":
            ctx.readout = True
            logits = ctx.step(x[-individual:], logits=True)
            ctx.readout = False
        else:
            logits = ctx.finish_prompt(x[-individual:], individual)
        torch.cuda.synchronize()
        middle = time.perf_counter()
        generated = []
        for _ in range(64):
            token = logits.argmax().item()
            if token in (1, 106, tok.eos_token_id):
                break
            generated.append(token)
            logits = ctx.step(x.new_tensor([token]), logits=True)
        torch.cuda.synchronize()
        finish = time.perf_counter()
        answer = tok.decode(generated, skip_special_tokens=True).strip()
        record("FAST_LONG", tokens=length, seed=seed, chunk=chunk, suffix=individual, mode=mode,
               body_s=round(body_s, 4), suffix_s=round(middle-before, 4), prefill_s=round(body_s+middle-before, 4),
               total_s=round(body_s+finish-before, 4), output_tokens=len(generated), expected=expected, answer=answer,
               exact=answer == expected, matches=sum(a == b for a,b in zip(answer.split(), expected.split())),
               peak_gib=round(max(body_peak, torch.cuda.max_memory_allocated())/2**30, 3))
