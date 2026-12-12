"""Matched dense, sparse and full-history readout comparisons for batch-one Qwen3.5."""
import hashlib
import json
import runpy
import subprocess
import time
from pathlib import Path

import torch

from qwen35_hssa import (cached_forward, enable_fp8_kv_cache, get_qwen35_layers,
                         reset_fp8_kv_cache, set_hssa_enabled)


def make_runner(model, tok, patched, seq_len, *, fp8=False, incremental=False):
    """Create a greedy single-sequence runner with a preallocated BF16 or E4M3 cache."""
    layers = get_qwen35_layers(model)
    attns = [layers[i].self_attn for i in patched]
    for a in attns:
        a.scan_fp8 = fp8
        cfg = a.hssa_cfg
        cfg.strict_causal, cfg.fused_children, cfg.heads_per_program = True, True, 2
        cfg.min_root_nodes, cfg.radius_weight = 4096, 0.10
    forward = cached_forward(model)
    enable_fp8_kv_cache(model, max_len=seq_len+4096, dtype=torch.float8_e4m3fn if fp8 else torch.bfloat16,
                        incremental=incremental)
    mask = {"linear_attention": None, "full_attention": None}
    stop = {tok.eos_token_id, tok.pad_token_id}

    def run(x, method, limit, *, lexical=0., choice_ids=None):
        if method not in ("dense", "final65", "readout512", "individual32") or (fp8 and method == "dense"):
            raise ValueError(f"Unknown readout method {method}")
        if choice_ids is not None and (choice_ids.ndim != 1 or choice_ids.numel() != 4 or limit != 1):
            raise ValueError("Constrained readout requires four choice IDs and exactly one step")
        reset_fp8_kv_cache(model)
        dense = method == "dense"
        set_hssa_enabled(model, not dense)
        for a in attns:
            a.dense_only = dense
        cache = None
        pos = 0

        def step(ids):
            nonlocal cache, pos
            end = pos + ids.size(1)
            out = forward(ids, cache=cache, logits_to_keep=1, position_ids=torch.arange(pos, end, device=x.device)[None],
                          attention_mask=mask, use_cache=True)
            if cache is not None and out.past_key_values is not cache:
                raise RuntimeError("Recurrent cache replaced")
            cache = out.past_key_values
            pos = end
            cache.get_seq_length = lambda *args, **kwargs: attns[0].fp8_kv.seq_len
            if any(a.fp8_kv.seq_len != pos for a in attns):
                raise RuntimeError("Attention offset mismatch")
            logits = out.logits[:, -1]
            if choice_ids is not None:
                return choice_ids[logits.index_select(-1, choice_ids).argmax(-1, keepdim=True)]
            return logits.argmax(-1, keepdim=True)

        # Use the same 512-token split on the all-dense control and readout.
        suffix = {"final65": 65, "individual32": 32}.get(method, 512)
        start = x.size(1) - suffix
        if start <= 0:
            raise ValueError("Expected a long prompt")
        torch.cuda.synchronize()
        begin = time.perf_counter()
        hints = None
        if lexical:
            if method != "readout512" or not fp8:
                raise ValueError("Page hints require the FP8 full-history readout")
            from lexical_pages import page_activation
            hints = (page_activation(x[0].cpu().numpy(), reserve=limit).to(x.device), lexical)
        for a in attns:
            a.readout_hints = hints
        for i in range(0, start, 32768):
            step(x[:, i:min(start, i+32768)])
        if method == "individual32":
            for i in range(start, x.size(1)):
                guess = step(x[:, i:i+1])
        else:
            set_hssa_enabled(model, False)
            for a in attns:
                a.dense_only = method != "final65"
            guess = step(x[:, start:])
            if method == "final65":
                set_hssa_enabled(model, True)
        torch.cuda.synchronize()
        mid = time.perf_counter()
        output = []
        for i in range(limit):
            token = guess.item()
            if token in stop:
                break
            output.append(token)
            if i+1 < limit:
                guess = step(guess)
        torch.cuda.synchronize()
        end = time.perf_counter()
        return tok.decode(output, skip_special_tokens=True).strip(), mid-begin, end-begin, len(output)

    return run


def benchmark_readout(model, tok, tasks, patched, all_match, part_match, seed, seq_len, prefixed=False,
                      variants=("dense", "final65", "readout512")):
    """Rotate method order within tasks. Pre-tokenize once and time only the model."""
    import yaml
    from qwen_kernels import check_kernels, fused_pointwise

    ruler = Path("/opt/RULER/scripts")
    version = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ruler, text=True).strip()
    limits = runpy.run_path(str(ruler / "data/synthetic/constants.py"))["TASKS"]
    mapping = yaml.safe_load((ruler / "synthetic.yaml").read_text())
    run = make_runner(model, tok, patched, seq_len)
    config = get_qwen35_layers(model)[patched[0]].self_attn.hssa_cfg

    def evaluate(x, method, budget):
        # Matched page ceilings. Compare extra semantic, local and evenly
        # spaced pages while keeping the readout and generation identical.
        config.top_k_blocks = config.beam_width = 128 if method == "wide" else 64
        config.coverage_blocks = 64 if method == "uniform" else 0
        config.local_window_blocks = 80 if method == "local" else 16
        return run(x, method if method in ("dense", "final65") else "readout512", budget)
    torch.manual_seed(11)
    report = {"env": dict(ruler=version, seed=seed, length=seq_len, device=torch.cuda.get_device_name(),
                          samples=len(next(iter(tasks.values()))), torch=torch.__version__, kernels=check_kernels(model),
                          answer_prefix=prefixed, methods=variants), "rows": []}
    print("READOUT_ENV", json.dumps(report["env"]), flush=True)

    with torch.inference_mode(), fused_pointwise(model):
        for i, (name, rows) in enumerate(tasks.items()):
            budget = int(limits[mapping[name]["task"]]["tokens_to_generate"])
            matcher = part_match if name.startswith("qa") else all_match
            inputs, refs = [], []
            digest, original = hashlib.sha256(), hashlib.sha256()
            for row in rows:
                prompt = tok.apply_chat_template([{"role": "user", "content": row["input"]}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False)
                ids = tok.encode(prompt, add_special_tokens=False)
                original.update(json.dumps([ids, row["outputs"]], separators=(",", ":")).encode())
                if prefixed:
                    # RULER adds this continuation after the formatted task.
                    # Re-encode the concatenation because the boundary can merge.
                    ids = tok.encode(prompt + row.get("answer_prefix", ""), add_special_tokens=False)
                inputs.append(torch.tensor([ids], device="cuda"))
                refs.append(row["outputs"])
                digest.update(json.dumps([ids, row["outputs"]], separators=(",", ":")).encode())
            if i == 0:
                for method in variants:
                    evaluate(inputs[0], method, 2)
            shift = i % len(variants)
            for method in variants[shift:] + variants[:shift]:
                torch.cuda.reset_peak_memory_stats()
                outputs, prefill, total, counts = zip(*(evaluate(x, method, budget) for x in inputs))
                scores = [float(matcher([out], [ref])) for out, ref in zip(outputs, refs)]
                result = dict(task=name, method=method, digest=digest.hexdigest(), limit=budget,
                              base_digest=original.hexdigest(),
                              lengths=[x.size(1) for x in inputs], score=float(matcher(list(outputs), refs)),
                              per_sample=scores, prefill_s=[round(x, 4) for x in prefill],
                              total_s=[round(x, 4) for x in total], generated=list(counts),
                              peak_gb=round(torch.cuda.max_memory_allocated()/1e9, 3))
                report["rows"].append(result)
                print("READOUT", json.dumps(result, allow_nan=False), flush=True)
    return json.dumps(report, indent=2, allow_nan=False) + "\n"
