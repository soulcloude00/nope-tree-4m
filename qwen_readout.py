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


def benchmark_readout(model, tok, tasks, patched, all_match, part_match, seed, seq_len):
    """Rotate method order within tasks. Pre-tokenize once and time only the model."""
    import yaml
    from qwen_kernels import check_kernels, fused_pointwise

    ruler = Path("/opt/RULER/scripts")
    version = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ruler, text=True).strip()
    limits = runpy.run_path(str(ruler / "data/synthetic/constants.py"))["TASKS"]
    mapping = yaml.safe_load((ruler / "synthetic.yaml").read_text())
    layers = get_qwen35_layers(model)
    attns = [layers[i].self_attn for i in patched]
    for a in attns:
        cfg = a.hssa_cfg
        cfg.strict_causal, cfg.fused_children, cfg.heads_per_program = True, True, 2
        cfg.min_root_nodes, cfg.radius_weight = 4096, 0.10
    forward = cached_forward(model)
    enable_fp8_kv_cache(model, max_len=seq_len+4096, dtype=torch.bfloat16)
    mask = {"linear_attention": None, "full_attention": None}
    variants = ("dense", "final65", "readout512")
    stop = {tok.eos_token_id, tok.pad_token_id}
    torch.manual_seed(11)
    print("READOUT_ENV", json.dumps(dict(ruler=version, seed=seed, length=seq_len, device=torch.cuda.get_device_name(),
          samples=len(next(iter(tasks.values()))), torch=torch.__version__, kernels=check_kernels(model))), flush=True)

    def run(x, method, limit):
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
            return out.logits[:, -1].argmax(-1, keepdim=True)

        # Use the same 512-token split on the all-dense control and readout.
        suffix = 65 if method == "final65" else 512
        start = x.size(1) - suffix
        if start <= 0:
            raise ValueError("Expected a long prompt")
        torch.cuda.synchronize()
        begin = time.perf_counter()
        for i in range(0, start, 32768):
            step(x[:, i:min(start, i+32768)])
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

    with torch.inference_mode(), fused_pointwise(model):
        for i, (name, rows) in enumerate(tasks.items()):
            budget = int(limits[mapping[name]["task"]]["tokens_to_generate"])
            matcher = part_match if name.startswith("qa") else all_match
            inputs, refs = [], []
            digest = hashlib.sha256()
            for row in rows:
                prompt = tok.apply_chat_template([{"role": "user", "content": row["input"]}], tokenize=False,
                                                 add_generation_prompt=True, enable_thinking=False)
                ids = tok.encode(prompt, add_special_tokens=False)
                inputs.append(torch.tensor([ids], device="cuda"))
                refs.append(row["outputs"])
                digest.update(json.dumps([ids, row["outputs"]], separators=(",", ":")).encode())
            if i == 0:
                for method in variants:
                    run(inputs[0], method, 2)
            for method in variants[i % 3:] + variants[:i % 3]:
                torch.cuda.reset_peak_memory_stats()
                outputs, prefill, total, counts = zip(*(run(x, method, budget) for x in inputs))
                scores = [float(matcher([out], [ref])) for out, ref in zip(outputs, refs)]
                result = dict(task=name, method=method, digest=digest.hexdigest(), limit=budget,
                              lengths=[x.size(1) for x in inputs], score=float(matcher(list(outputs), refs)),
                              per_sample=scores, prefill_s=[round(x, 4) for x in prefill],
                              total_s=[round(x, 4) for x in total], generated=list(counts),
                              peak_gb=round(torch.cuda.max_memory_allocated()/1e9, 3))
                print("READOUT", json.dumps(result, allow_nan=False), flush=True)
