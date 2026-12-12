"""Time a short chat turn on the loaded Persona text model, with and without a resident prefix."""
import json
import time

import torch

from .runner import Context, load


def conversation(tok, pairs):
    """Return a token-exact reusable prefix and the new question."""
    history = []
    for i in range(pairs):
        if i == 0:
            user, assistant = "My next trip is to Kyoto.", "That sounds fun. I can help plan the trip."
        else:
            user = f"For day {i}, could we leave the morning free and have lunch near a park?"
            assistant = f"Sure. I will keep the morning of day {i} free and find a place near a park for lunch."
        history.extend([dict(role="user", content=user), dict(role="assistant", content=assistant)])
    question = ("For my next trip, " if pairs else "For a trip to Kyoto, ") + (
        "start with the city name and suggest two places to visit. Give one reason for each suggestion.")

    def encode(messages, generate):
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=generate,
                                       enable_thinking=False)
        return tok.encode(text, add_special_tokens=False)

    ids = encode(history+[dict(role="user", content=question)], True)
    prefix = encode(history, False) if history else []
    # Tokenization of the last separator can change when another message is appended.
    overlap = next((i for i, (a,b) in enumerate(zip(ids, prefix)) if a != b), min(len(prefix), len(ids)))
    return ids[:overlap], ids[overlap:]


@torch.inference_mode()
def ordinary(model_dir):
    import transformers

    begin = time.perf_counter()
    model, tok = load(model_dir)
    torch.cuda.synchronize()
    checkpoint = time.perf_counter()-begin
    env = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, transformers=transformers.__version__,
               checkpoint_s=round(checkpoint, 4), limit=24, chunk=2048)
    print("CHAT_ENV", json.dumps(env), flush=True)
    rows = []
    for i in (-1, 0, 1, 2):
        for pairs in ([0, 8] if i == -1 else ([0, 8, 32, 128] if i % 2 == 0 else [128, 32, 8, 0])):
            history, prompt = conversation(tok, pairs)
            x = torch.tensor(history + prompt, device=model.device)
            ctx = Context(model, x.numel() + env["limit"])
            torch.cuda.synchronize()
            start = time.perf_counter()
            for lo in range(0, len(history), env["chunk"]):
                ctx.step(x[lo:min(lo+env["chunk"], len(history))])
            torch.cuda.synchronize()
            ready = time.perf_counter() if history else start
            token = ctx.step(x[len(history):], logits=True).argmax().item()
            first = time.perf_counter()
            output = []
            for j in range(env["limit"]):
                if token in (1, 106, tok.eos_token_id):
                    break
                output.append(token)
                if j + 1 < env["limit"]:
                    token = ctx.step(x.new_tensor([token]), logits=True).argmax().item()
            end = time.perf_counter()
            row = dict(trial=i, pairs=pairs, history=len(history), new=len(prompt), output=len(output),
                       history_s=round(ready-start, 5), cached_first_s=round(first-ready, 5),
                       rebuild_first_s=round(first-start, 5), decode_s=round(end-first, 5),
                       decode_steps=min(len(output), env["limit"]-1),
                       recalls_city="kyoto" in tok.decode(output, skip_special_tokens=True).casefold())
            if i != -1:
                print("CHAT", json.dumps(row), flush=True)
                rows.append(row)
            del ctx
    return json.dumps(dict(env=env, rows=rows), indent=2, allow_nan=False)+"\n"


@torch.inference_mode()
def check_tiles(model):
    """Compare staged, head-packed kernels with explicit per-row SDPA."""
    from dataclasses import replace
    from .tree import PageIndex, TreeConfig, invariant_dims, sparse_attention
    layer = next(block.self_attn for block in model.model.layers if not block.self_attn.is_sliding)
    rotary = model.model.rotary_emb
    cfg = TreeConfig(offload_after=0)
    torch.manual_seed(781)
    raw = torch.randn(4, 8511, 512, dtype=model.dtype, device=model.device)
    idx = PageIndex(cfg, 9000, raw, invariant_dims(rotary.full_attention_inv_freq))
    idx.append(0, raw, layer.k_norm)
    query = torch.randn(32, 13, 512, dtype=raw.dtype, device=raw.device) * .05
    errors = {}
    for tile in (1, 4, 32):
        idx.cfg = cfg
        ref = sparse_attention(idx, query, 8498, layer, rotary, tile=tile).float()
        idx.cfg = replace(cfg, fused=True)
        got = sparse_attention(idx, query, 8498, layer, rotary, tile=tile).float()
        err = ((got-ref).norm()/ref.norm()).item()
        if not err < .025:
            raise RuntimeError(f"Independent staged kernel mismatch {tile} {err}")
        errors[tile] = err
    return errors


@torch.inference_mode()
def branch(ctx, tok, length, prefix, suffix, mode, limit):
    """Restart from the same read-only prefix, discarding any previous answer."""
    import hashlib
    from .tree import TreeAttention

    model = ctx.model
    ctx.offset, ctx.cache = length, prefix.copy()
    for block in model.model.layers:
        attn = block.self_attn
        if isinstance(attn, TreeAttention):
            attn.index.previous = None
    x = torch.tensor(suffix, device=model.device)
    if model.device.type == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    begin = time.perf_counter()
    previous = ctx.readout
    try:
        ctx.readout = mode in ("full", "through")
        if mode == "serial":
            logits = ctx.finish_prompt(x, x.numel())
        elif mode in ("dense", "full", "through"):
            logits = ctx.step(x, logits=True)
        else:
            logits = ctx.step(x, route_tile=int(mode), logits=True)
        token = logits.argmax().item()
        first = time.perf_counter()
        ctx.readout = mode == "through"
        output = []
        for j in range(limit):
            if token in (1, 106, tok.eos_token_id):
                break
            output.append(token)
            if j+1 < limit:
                token = ctx.step(x.new_tensor([token]), logits=True).argmax().item()
    finally:
        ctx.readout = previous
    end = time.perf_counter()
    answer = tok.decode(output, skip_special_tokens=True).strip()
    return answer, dict(first_s=round(first-begin, 5), total_s=round(end-begin, 5),
                        output=len(output), peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 3) if x.is_cuda else None,
                        answer_digest=hashlib.sha256(answer.encode()).hexdigest())


@torch.inference_mode()
def cached(model_dir, length, seed, chunk, *, mapped=False):
    """Build one history, then branch multiple independent turns from its immutable prefix."""
    from array import array
    import hashlib
    from datasets import load_dataset
    from long_probe import conversation_cases
    from .tree import TreeAttention, TreeConfig

    if not 16384 <= length <= 4000000 or chunk not in (256, 512, 1024, 2048):
        raise ValueError("Invalid context or chunk")
    model, tok = load(model_dir)
    env = dict(tokens=length, device=torch.cuda.get_device_name(), torch=torch.__version__,
               seed=seed, chunk=chunk, tile_relative_l2=check_tiles(model))
    print("CACHE_CHECK", json.dumps(env), flush=True)
    corpus = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    env["dataset_fingerprint"] = corpus._fingerprint
    background = []
    for row in corpus:
        if len(row["text"].strip()) > 80:
            background.extend(tok.encode(row["text"]+"\n\n", add_special_tokens=False))
        if len(background) >= length:
            break
    ids, turns = conversation_cases(tok, length, seed, background)
    del background
    env["history_digest"] = hashlib.sha256(array("I", ids)).hexdigest()
    cfg = TreeConfig(fused=True, offload_after=0, sliding_kernel=True, mapped=mapped)
    env["mapped"] = mapped
    ctx = Context(model, length+2048, cfg)
    tokens = torch.tensor(ids, device=model.device)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    for pos in range(0, length, chunk):
        end = min(pos+chunk, length)
        ctx.step(tokens[pos:end])
        if end % 262144 == 0 or end == length:
            torch.cuda.synchronize()
            print("HISTORY", end, round(time.perf_counter()-start, 3), flush=True)
    env["history_s"] = round(time.perf_counter()-start, 4)
    env["history_peak_gib"] = round(torch.cuda.max_memory_allocated()/2**30, 3)
    env["archive_bytes"] = sum(b.self_attn.index.archive.nbytes for b in model.model.layers
                               if isinstance(b.self_attn, TreeAttention))
    # Each branch has its own rolling windows. A branch can only append beyond the
    # history. Reset the page reuse list so no branch reuses another branch's writes.
    prefix = ctx.cache.copy()
    rows = []

    methods = ["serial", "1", "4", "32", "full"]
    for method in methods[:-1]:
        branch(ctx, tok, length, prefix, turns[0][1][:5], method, 2)
    for i, (kind, suffix, expected) in enumerate(turns):
        for mode in methods[i:]+methods[:i]:
            answer, timed = branch(ctx, tok, length, prefix, suffix, mode, 40)
            row = dict(task=kind, method=mode, new=len(suffix), expected=expected,
                       exact=answer == expected, normalized=answer.strip(" .!").casefold() == expected.casefold(), **timed)
            rows.append(row)
            print("CACHED", json.dumps(row), flush=True)
    return json.dumps(dict(env=env, rows=rows), indent=2, allow_nan=False)+"\n"


@torch.inference_mode()
def compare_decode(model_dir, limit=48, *, bucketed=False):
    """Rotate order between eager and captured dense decoding with identical prompt state."""
    import hashlib
    from array import array
    from .decoding import StaticDecoder

    model, tok = load(model_dir)
    capacity = 8192
    env = dict(device=torch.cuda.get_device_name(), torch=torch.__version__, capacity=capacity, limit=limit)
    rows = []
    decoders = {}
    stop = {1, 106, tok.eos_token_id}
    for trial in (-1, 0, 1, 2, 3):
        for index, pairs in enumerate([0] if trial < 0 else [0, 8, 32, 128]):
            history, prompt = conversation(tok, pairs)
            x = torch.tensor(history + prompt, device=model.device)
            if len(x)+limit > capacity:
                raise ValueError("Prompt exceeds the native decode bucket")
            ctx = Context(model, capacity)
            for lo in range(0, len(history), 2048):
                ctx.step(x[lo:min(lo+2048, len(history))])
            torch.cuda.synchronize()
            begin = time.perf_counter()
            first = ctx.step(x[len(history):], logits=True).argmax().item()
            first_s = time.perf_counter()-begin
            bucket = 1 << (len(x)+limit-1).bit_length() if bucketed else capacity
            if bucket not in decoders:
                start = time.perf_counter()
                decoder = StaticDecoder(ctx, bucket)
                decoder.reset(ctx, first)
                decoder.capture()
                torch.cuda.synchronize()
                env.setdefault("captures_s", {})[bucket] = round(time.perf_counter()-start, 5)
                decoders[bucket] = decoder
            decoder = decoders[bucket]
            # Copy once before either branch can extend the eager cache. Charge
            # this import to the graph path in the complete-answer comparison.
            start = time.perf_counter()
            decoder.reset(ctx, first)
            torch.cuda.synchronize()
            import_s = time.perf_counter()-start
            row = dict(trial=trial, pairs=pairs, history=len(history), new=len(prompt),
                       first_s=round(first_s, 5), import_s=round(import_s, 5))
            row["capacity"] = bucket
            if trial == 0:
                row["verification"] = verify_decode(ctx, decoder, x, first, limit)
                decoder.reset(ctx, first)
            methods = ["eager", "graph"]
            if (index+trial)%2:
                methods.reverse()
            for method in methods:
                output = []
                token = first
                start = time.perf_counter()
                for j in range(limit):
                    if token in stop:
                        break
                    output.append(token)
                    if j+1 < limit:
                        token = decoder.next_token() if method == "graph" else ctx.step(
                            x.new_tensor([token]), logits=True).argmax().item()
                elapsed = time.perf_counter()-start
                row[method] = dict(steps=min(len(output), limit-1), decode_s=round(elapsed, 5),
                                   city="kyoto" in tok.decode(output, skip_special_tokens=True).casefold(),
                                   digest=hashlib.sha256(array("I", output)).hexdigest())
            if trial >= 0:
                rows.append(row)
                print("DECODE", json.dumps(row), flush=True)
            del ctx
    return json.dumps(dict(env=env, rows=rows), indent=2, allow_nan=False)+"\n"


def excerpt_prompt(tok, ids, lo, pos, suffix, index, spans, *, words):
    """Compose a short native prompt in source order without changing the archive."""
    sep = tok.encode("\n...\n", add_special_tokens=False)
    marker = tok.encode("\nEarlier excerpts in source order.\n", add_special_tokens=False)
    prompt = ids[:lo]
    if spans:
        prompt.extend(marker)
    for a,b in spans:
        snippet = tok.encode(index.text[a:b], add_special_tokens=False) if words else ids[lo+a:lo+b]
        prompt.extend(snippet)
        prompt.extend(sep)
    prompt.extend(ids[pos:])
    prompt.extend(suffix)
    return prompt


@torch.inference_mode()
def lookup(model_dir, length, *, words=False, nearby=False):
    """Time a cold session using a host search index and a short dense prompt."""
    from array import array
    import hashlib
    from datasets import load_dataset
    from long_probe import conversation_cases
    from history_index import HistoryIndex, WordHistory
    from .decoding import ChatSession

    if not 16384 <= length <= 4000000:
        raise ValueError("Use 16384 through 4000000 history tokens")
    words = words or nearby
    model, tok = load(model_dir)
    corpus = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    source = iter(corpus)
    env = dict(length=length, device=torch.cuda.get_device_name(), torch=torch.__version__, history=[],
               dataset_fingerprint=corpus._fingerprint, recent=256, width=44 if nearby else (56 if words else 80),
               coordinate="characters" if words else "tokens", passages=8, limit=40)
    rows = []
    # Warm the same dense text path for all conditions, including single-token decode.
    demo = Context(model, 40)
    warm = torch.ones(16, dtype=torch.long, device=model.device)
    demo.step(warm, logits=True)
    demo.step(warm[:1], logits=True)
    del demo
    stop = {1, 106, tok.eos_token_id}
    if nearby:
        session = ChatSession(model, 4096)
        torch.cuda.synchronize()
        start = time.perf_counter()
        for bucket in (512, 1024, 2048, 4096):
            session.prepare(bucket)
        torch.cuda.synchronize()
        env["prepare_s"] = round(time.perf_counter()-start, 5)
    seeds = (197, 367, 941, 389, 797, 937) if words else (197, 367, 941)
    for trial, seed in enumerate(seeds):
        start = time.perf_counter()
        background = []
        while len(background) < length:
            text = next(source)["text"]
            if len(text.strip()) > 80:
                background.extend(tok.encode(text+"\n\n", add_special_tokens=False))
        ids, cases, (lo, hi) = conversation_cases(tok, length, seed, background, bounds=True, alternate=trial>=3)
        del background
        pos = hi-env["recent"]
        ready = time.perf_counter()
        index = (WordHistory(tok.decode(ids[lo:pos], skip_special_tokens=False)) if words
                 else HistoryIndex(ids[lo:pos]))
        index_s = time.perf_counter()-ready
        env["history"].append(dict(seed=seed, alternate=trial>=3, dataset_and_tokenize_s=round(ready-start, 4),
                                   history_digest=hashlib.sha256(array("I", ids)).hexdigest(),
                                   index_s=round(index_s, 5), bytes=index.nbytes))
        print("INDEXED", json.dumps(env["history"][-1]), flush=True)
        methods = ["nearby", "stream"] if nearby else ["recent", "direct", "linked"]
        for i, (kind, suffix, expected) in enumerate(cases):
            j = (trial+i) % len(methods)
            for mode in methods[j:]+methods[:j]:
                torch.cuda.synchronize()
                start = time.perf_counter()
                if nearby:
                    spans = index.nearby(tok.decode(suffix, skip_special_tokens=True), count=env["passages"],
                                         width=env["width"])
                else:
                    spans = [] if mode == "recent" else index.find(
                        tok.decode(suffix, skip_special_tokens=True) if words else suffix, count=env["passages"],
                        width=env["width"], hops=0 if mode == "direct" else 2)
                prompt = excerpt_prompt(tok, ids, lo, pos, suffix, index, spans, words=words)
                search_s = time.perf_counter()-start
                if mode == "stream":
                    tokens = session.stream(prompt, env["limit"], stop)
                    token = next(tokens, None)
                    first = time.perf_counter()
                    output = [] if token is None else [token, *tokens]
                    if session.reused:
                        raise ValueError("Independent archive tests must start without a shared prefix")
                else:
                    x = torch.tensor(prompt, device=model.device)
                    ctx = Context(model, len(prompt)+env["limit"])
                    token = ctx.step(x, logits=True).argmax().item()
                    first = time.perf_counter()
                    output = []
                    for k in range(env["limit"]):
                        if token in stop:
                            break
                        output.append(token)
                        if k+1 < env["limit"]:
                            token = ctx.step(x.new_tensor([token]), logits=True).argmax().item()
                    del ctx
                end = time.perf_counter()
                answer = tok.decode(output, skip_special_tokens=True).strip()
                record = dict(seed=seed, task=kind, mode=mode, prompt=len(prompt), output=len(output),
                              search_s=round(search_s, 6), first_s=round(first-start, 5), total_s=round(end-start, 5),
                              spans=spans if words else [[a+lo,b+lo] for a,b in spans], expected=expected, exact=answer == expected,
                              normalized=answer.strip(" .!").casefold() == expected.casefold(),
                              answer_digest=hashlib.sha256(answer.encode()).hexdigest())
                rows.append(record)
                print("LOOKUP", json.dumps(record), flush=True)
        del index
    return json.dumps(dict(env=env, rows=rows), indent=2, allow_nan=False)+"\n"


@torch.inference_mode()
def verify_decode(ctx, decoder, ids, first, limit):
    """Force the same answer tokens through three execution modes and compare logits."""
    source = Context(ctx.model, ctx.capacity)
    source.cache, source.offset = ctx.cache.copy(), ctx.offset
    # The dense cache has preallocated global storage. All writes below are
    # beyond the original prefix and will be overwritten on the timed branch.
    ref, tokens = [], [first]
    for _ in range(limit-1):
        logits = source.step(ids.new_tensor([tokens[-1]]), logits=True)
        ref.append(logits)
        tokens.append(logits.argmax().item())
    dec = decoder
    dec.reset(ctx, first)
    eager = []
    for token in tokens[:-1]:
        dec.current.fill_(token)
        eager.append(dec.forward().clone())
    dec.reset(ctx, first)
    captured = []
    for token in tokens[:-1]:
        dec.current.fill_(token)
        dec.next_token()
        captured.append(dec.logits.clone())
    ref, eager, captured = [torch.stack(x).float() for x in (ref, eager, captured)]
    if not torch.isfinite(captured).all():
        raise RuntimeError("Nonfinite graph scores")
    different = ref.argmax(-1) != captured.argmax(-1)
    top = ref.topk(2, dim=-1).values
    result = dict(steps=len(eager), eager_static_vs_graph_max_abs=(eager-captured).abs().max().item(),
                  static_vs_dynamic_relative_l2=((ref-captured).norm()/ref.norm()).item(),
                  mismatches=different.nonzero().flatten().tolist(),
                  original_margins=(top[:, 0]-top[:, 1])[different].tolist())
    if not torch.equal(eager, captured):
        raise RuntimeError(f"CUDA replay changed fixed-shape logits {result}")
    return result
