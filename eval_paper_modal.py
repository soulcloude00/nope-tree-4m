"""Paper-grade evaluation suite for trained Qwen3.5-4B + H-SSA (4M) on Modal H200.

Loads the trained H-SSA attention checkpoint from Modal Volume `hssa-checkpoints`
and benchmarks:
  1. Perplexity parity (Dense vs Trained H-SSA at 16K)
  2. Multi-Needle NIAH (3 needles @ 15%, 50%, 85%) across 256K -> 1M -> 2M -> 4M
  3. Multi-Hop Variable Tracking (RULER VT, 3-hop chain) across 256K -> 1M -> 2M -> 4M
  4. Cross-File Codebase Reasoning across 1M -> 4M

Saves eval_results_bindings.json alongside the selected checkpoint.

Run:
  modal run eval_paper_modal.py
"""
from pathlib import Path

import modal

root = Path(__file__).resolve().parent

BASE_ID = "Qwen/Qwen3.5-4B"

app = modal.App("hssa-eval-paper")
hf_cache = modal.Volume.from_name("hssa-hf-cache", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("hssa-checkpoints", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "transformers==5.26.0",
        "torch==2.15.0",
        "accelerate==1.16.0",
        "huggingface_hub",
    )
    .env({"HF_HOME": "/cache", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file(root / "incremental_tree.py", "/root/incremental_tree.py")
    .add_local_file(root / "qwen_training.py", "/root/qwen_training.py")
    .add_local_file(root / "score_probes.py", "/root/score_probes.py")
    .add_local_file(root / "hssa_core.py", "/root/hssa_core.py")
    .add_local_file(root / "qwen35_hssa.py", "/root/qwen35_hssa.py")
)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/cache": hf_cache, "/checkpoints": ckpt_vol},
    timeout=3600,
)
def run_paper_eval(ckpt_name: str = "qwen35-4b-hssa-4m/hssa_attn.pt"):
    import json
    import math
    import os
    import time
    import torch
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from hssa_core import HSSAConfig
    from qwen35_hssa import (
        enable_fp8_kv_cache,
        get_qwen35_layers,
        patch_qwen35_with_hssa,
        reset_fp8_kv_cache,
        set_hssa_enabled,
    )

    device = torch.device("cuda")
    dtype = torch.bfloat16
    print(f"GPU: {torch.cuda.get_device_name(0)}, VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    ckpt_path = f"/checkpoints/{ckpt_name}"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    yarn_factor = ckpt.get("yarn_factor", 16.0)
    print(f"Loaded checkpoint: {ckpt_path} (global_step={ckpt.get('global_step')}, yarn={yarn_factor}x)")

    cfg = AutoConfig.from_pretrained(BASE_ID)
    text_cfg = getattr(cfg, "text_config", cfg)
    if hasattr(text_cfg, "rope_parameters") and isinstance(text_cfg.rope_parameters, dict):
        text_cfg.rope_parameters["rope_type"] = "yarn"
        text_cfg.rope_parameters["factor"] = yarn_factor
        text_cfg.rope_parameters["original_max_position_embeddings"] = 262144
    text_cfg.max_position_embeddings = int(262144 * yarn_factor)

    tok = AutoTokenizer.from_pretrained(BASE_ID)
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, config=cfg, dtype=dtype, device_map={"": 0})
    model.eval()
    from qwen35_hssa import cached_forward
    forward = cached_forward(model)

    # Older checkpoints used pooled routing. New weights record the causal setting.
    saved = ckpt.get("hssa_cfg", {})
    hssa_cfg = HSSAConfig(
        strict_causal=saved.get("strict_causal", False),
        radius_weight=saved.get("radius_weight", 1.0),
        block_size=64,
        q_block_size=32,
        branch_factor=16,
        top_k_blocks=64,
        beam_width=64,
        min_root_nodes=4096,
        local_window_blocks=16,
        sink_blocks=1,
        routing_mode="nope",
        nope_start_dim=64,
        dense_fallback_len=2048,
    )
    patched = patch_qwen35_with_hssa(model, hssa_cfg)
    layers = get_qwen35_layers(model)
    for idx, sd in ckpt["state_dict"].items():
        layers[int(idx)].self_attn.load_state_dict(sd)
    print(f"Applied trained H-SSA weights to {len(patched)} layers")

    results = {"checkpoint": ckpt_path, "global_step": ckpt.get("global_step"), "benchmarks": []}

    # 1. Perplexity Parity at 16K
    print("\n=== 1. Perplexity Parity (16K Code) ===")
    sample_code = (
        "def binary_search(arr, target):\n"
        "    lo, hi = 0, len(arr) - 1\n"
        "    while lo <= hi:\n"
        "        mid = (lo + hi) // 2\n"
        "        if arr[mid] == target: return mid\n"
        "        elif arr[mid] < target: lo = mid + 1\n"
        "        else: hi = mid - 1\n"
        "    return -1\n"
    )
    ppl_text = "\n".join(f"# Service {i}: latency_ms={i*3+7}\n{sample_code}" for i in range(250))
    ppl_ids = tok.encode(ppl_text, return_tensors="pt")[:, :16384].to(device)
    for mode_name, flag in [("Dense", False), ("H-SSA (trained)", True)]:
        set_hssa_enabled(model, flag)
        with torch.inference_mode():
            logits = model(ppl_ids, use_cache=False).logits
            loss = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.size(-1)), ppl_ids[:, 1:].reshape(-1))
            ppl = math.exp(loss.item())
        print(f"  [{mode_name:15s}] 16K | NLL={loss.item():.4f} | PPL={ppl:.4f}")
        results["benchmarks"].append({"task": "ppl_16k", "mode": mode_name, "nll": loss.item(), "ppl": ppl})
        del logits
        torch.cuda.empty_cache()

    # Enable zero-copy 4M FP8 KV cache for long-context suite
    set_hssa_enabled(model, True)
    enable_fp8_kv_cache(model, max_len=4000256, device=device)
    first_fp8_buf = layers[patched[0]].self_attn.fp8_kv

    filler_variants = [
        "The regional telemetry archive recorded nominal throughput across cluster nodes during scheduled maintenance windows. ",
        "Quarterly supply audits confirmed balanced inventory across eastern and western depots with minor seasonal variance. ",
        "Infrastructure logs indicated stable network latency and routine checkpoint verification across all storage shards. ",
        "Environmental monitoring stations reported steady barometric readings and normal precipitation levels throughout the week. ",
    ]
    filler_unit = sum([tok.encode(s, add_special_tokens=False) for s in filler_variants], [])
    prefix = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    suffix = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)

    def run_prompt(target_len: int, inserts: list[tuple[float, str]], q_text: str, expected: list[str], task_name: str):
        reset_fp8_kv_cache(model)
        q_ids = tok.encode(q_text, add_special_tokens=False)
        ins_toks = [(d, tok.encode(txt, add_special_tokens=False)) for d, txt in inserts]
        n_fill = target_len - len(prefix) - len(q_ids) - len(suffix) - sum(len(t) for _, t in ins_toks)
        haystack = (filler_unit * ((n_fill // len(filler_unit)) + 1))[:n_fill]
        for d, it in sorted(ins_toks, key=lambda x: x[0], reverse=True):
            pos = int(len(haystack) * d)
            haystack[pos:pos] = it
        input_ids = torch.tensor([prefix + haystack + q_ids + suffix], dtype=torch.long, device=device)
        L = input_ids.shape[1]

        cache = None
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        chunk_size = 32768
        with torch.inference_mode():
            for start in range(0, L - 1, chunk_size):
                end = min(start + chunk_size, L - 1)
                cache_pos = torch.arange(start, end, device=device, dtype=torch.long)
                out = forward(input_ids=input_ids[:, start:end], cache_position=cache_pos, cache=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                cache.get_seq_length = lambda *args, **kwargs: first_fp8_buf.seq_len
                del out
            t_prefill = time.perf_counter() - t0
            next_tok = input_ids[:, -1:]
            cur_pos = L - 1
            gen = []
            for _ in range(64):
                cache_pos = torch.tensor([cur_pos], device=device, dtype=torch.long)
                out = forward(input_ids=next_tok, cache_position=cache_pos, cache=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                tid = next_tok.item()
                cur_pos += 1
                if tid == tok.eos_token_id:
                    break
                gen.append(tid)
                del out
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        del cache, input_ids
        torch.cuda.empty_cache()

        ans = tok.decode(gen, skip_special_tokens=True).strip()
        from score_probes import score as score_answer
        hits = score_answer(task_name, ans, expected)
        legacy_hits = [e in ans for e in expected]
        score = sum(hits) / len(expected)
        print(
            f"  [{task_name:14s}] ctx={L:9,d} | prefill={t_prefill:6.2f}s | peak={peak_gb:5.1f}GB | "
            f"score={sum(hits)}/{len(expected)} ({100*score:5.1f}%) | ans={ans!r}",
            flush=True,
        )
        results["benchmarks"].append(
            {"task": task_name, "ctx": L, "prefill_s": round(t_prefill, 2), "total_s": round(dt, 2), "peak_gb": round(peak_gb, 1), "score": score, "hits": hits, "legacy_substring_hits": legacy_hits, "ans": ans}
        )

    # 2. Multi-Needle NIAH across 256K -> 1M -> 2M -> 4M
    print("\n=== 2. Multi-Needle NIAH (3 needles @ 15%, 50%, 85%) ===")
    for ctx_len in [262_144, 1_000_000, 2_000_000, 4_000_000]:
        run_prompt(
            ctx_len,
            [
                (0.15, "\n[VAULT RECORD] KEY_ALPHA = ORBIT-4821\n"),
                (0.50, "\n[VAULT RECORD] KEY_BETA = QUARTZ-9104\n"),
                (0.85, "\n[VAULT RECORD] KEY_GAMMA = COBALT-3379\n"),
            ],
            "\n\nRetrieve the exact values for KEY_ALPHA, KEY_BETA, and KEY_GAMMA from the log above.",
            ["ORBIT-4821", "QUARTZ-9104", "COBALT-3379"],
            "MK-NIAH-3",
        )

    # 3. Multi-Hop Variable Tracking (RULER VT) across 256K -> 1M -> 2M -> 4M
    print("\n=== 3. Multi-Hop Variable Tracking (RULER VT, 3-hop chain) ===")
    for ctx_len in [262_144, 1_000_000, 2_000_000, 4_000_000]:
        run_prompt(
            ctx_len,
            [
                (0.12, "\n[ASSIGN] VAR_107 = PRISM-6529\n"),
                (0.48, "\n[ASSIGN] VAR_442 = VAR_107\n"),
                (0.82, "\n[ASSIGN] VAR_889 = VAR_442\n"),
            ],
            "\n\nTrace the chain of assignments above. What is the resolved value of VAR_889?",
            ["PRISM-6529"],
            "RULER-VT-3hop",
        )

    # 4. Cross-File Codebase Reasoning at 1M and 4M
    print("\n=== 4. Cross-File Codebase Reasoning (1M & 4M) ===")
    for ctx_len in [1_000_000, 4_000_000]:
        run_prompt(
            ctx_len,
            [
                (0.18, "\n# file: config_billing.py\nBASE_RATE_BILLING = 37\n"),
                (0.52, "\n# file: calc_billing.py\ndef compute_billing(x):\n    return x * 4 + 19\n"),
                (0.84, "\n# file: endpoint_billing.py\ndef run_billing():\n    return compute_billing(BASE_RATE_BILLING)\n"),
            ],
            "\n\nAcross the files above, what integer value does run_billing() return?",
            ["167"],
            "Code-Trace",
        )

    out_json = os.path.join(os.path.dirname(ckpt_path), "eval_results_bindings.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    ckpt_vol.commit()
    print(f"\nSaved full paper evaluation results to {out_json}")


@app.local_entrypoint()
def main(ckpt_name: str = "qwen35-4b-hssa-4m/hssa_attn.pt"):
    run_paper_eval.remote(ckpt_name=ckpt_name)


@app.function(image=image, gpu="L40S", cpu=2, memory=20480,
              volumes={"/cache": hf_cache, "/checkpoints": ckpt_vol}, timeout=510)
def order_audit():
    """Compare the original attention checkpoints on identical prefixes and query permutations."""
    import hashlib
    import json
    import time
    from array import array

    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from qwen_training import order_panel
    from qwen35_hssa import (OffloadedSession, enable_cpu_offload_kv_cache, get_qwen35_layers,
                             offload_config, patch_qwen35_with_hssa)
    from score_probes import assignment_score

    def digest(tokens):
        return hashlib.sha256(array("I", tokens)).hexdigest()

    torch.manual_seed(47)
    cfg = AutoConfig.from_pretrained(BASE_ID)
    text = getattr(cfg, "text_config", cfg)
    text.rope_parameters.update(rope_type="yarn", factor=16., original_max_position_embeddings=262144)
    text.max_position_embeddings = 4194304
    tok = AutoTokenizer.from_pretrained(BASE_ID)
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, config=cfg, dtype=torch.bfloat16,
                                                device_map={"":0}).eval()
    routing = offload_config()
    patched = patch_qwen35_with_hssa(model, routing)
    enable_cpu_offload_kv_cache(model, 34816, incremental=True, mapped=True)
    session = OffloadedSession(model)
    layers = get_qwen35_layers(model)
    env = dict(model=BASE_ID, torch=torch.__version__, transformers=transformers.__version__,
               device=torch.cuda.get_device_name(), yarn=16, config=vars(routing).copy(),
               length=32768, chunk=session.chunk, limit=48, kv="E4M3", weights="BF16", metadata={})
    root = Path("/checkpoints/qwen35-4b-hssa-4m")
    def load(name):
        src = root / (name + ".pt")
        state = torch.load(src, map_location="cpu", weights_only=True)
        if set(map(int, state["state_dict"])) != set(patched):
            raise ValueError("Incomplete attention weights")
        with src.open("rb") as f:
            env["metadata"][name] = dict(sha256=hashlib.file_digest(f,"sha256").hexdigest(),
                step=state.get("global_step"), polish=state.get("polish_steps"),
                recorded_steps=len(state.get("history", [])), yarn=state.get("yarn_factor"))
        return {int(i):sd for i,sd in state["state_dict"].items()}

    load("hssa_cpt_64k")
    last, final = load("hssa_cpt_128k"), load("hssa_attn")
    env["same_final"] = all(last[i].keys()==final[i].keys() and
                            all(torch.equal(x,final[i][k]) for k,x in last[i].items()) for i in patched)
    del last, final
    print("CHECK", json.dumps(env), flush=True)
    rows = []
    start = time.perf_counter()
    with torch.inference_mode():
        for method in ("base_dense","base_sparse","hssa_cpt_32k","hssa_attn","nope_tree_final"):
            # Dense control keeps the same quantization and reads the entire cache on every row.
            routing.dense_fallback_len = 34816 if method == "base_dense" else 2048
            if not method.startswith("base"):
                for idx, state in load(method).items():
                    layers[idx].self_attn.load_state_dict(state)
            for seed in (3317,5119):
                for placement in ((0,1,2), (2,0,1)):
                    prefix, truth, questions = order_panel(tok, seed, placement)
                    session.remember(torch.tensor([prefix], device="cuda"))
                    history = digest(prefix)
                    for order, suffix in questions:
                        ids, reason, _, _ = session.generate(torch.tensor([suffix],device="cuda"),
                            stop={tok.eos_token_id, tok.pad_token_id}, max_new=env["limit"])
                        answer = tok.decode(ids, skip_special_tokens=True).strip()
                        rows.append(dict(method=method, seed=seed, placement=placement, order=order,
                            truth=truth, answer=answer, finish=reason, output=len(ids),
                            prefix_digest=history, query_digest=digest(suffix),
                            **assignment_score(answer,truth,order)))
                    session.clear()
                    print("PANEL", method, seed, placement, len(rows), round(time.perf_counter()-start,2),
                          sum(r["ordered"] for r in rows[-6:]), flush=True)
    return json.dumps(dict(env=env, rows=rows), indent=2, allow_nan=False)+"\n"
