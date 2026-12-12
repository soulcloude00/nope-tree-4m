"""End-to-end 256K -> 512K -> 1M token evaluation for Qwen3.5-4B + H-SSA on Modal H100.

Tests:
  1. Perplexity parity: Dense vs H-SSA on 32K real text/code
  2. Chunked-prefill multi-needle NIAH at 256K, 512K, and 1M tokens (using YaRN)
"""
from pathlib import Path

import modal

root = Path(__file__).resolve().parent

BASE_ID = "Qwen/Qwen3.5-4B"

app = modal.App("hssa-eval-1m")
hf_cache = modal.Volume.from_name("hssa-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "transformers==5.26.0",
        "torch==2.15.0",
        "accelerate==1.16.0",
        "huggingface_hub",
    )
    .env({"HF_HOME": "/cache", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file(root / "hssa_core.py", "/root/hssa_core.py")
    .add_local_file(root / "qwen35_hssa.py", "/root/qwen35_hssa.py")
)


@app.function(image=image, gpu="H100", volumes={"/cache": hf_cache}, timeout=1800)
def eval_1m():
    import math
    import time
    import torch
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from hssa_core import HSSAConfig
    from qwen35_hssa import patch_qwen35_with_hssa, set_hssa_enabled

    device = torch.device("cuda")
    dtype = torch.bfloat16
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Enable YaRN scaling (factor=4.0 -> 262,144 * 4 = 1,048,576 tokens)
    cfg = AutoConfig.from_pretrained(BASE_ID)
    text_cfg = getattr(cfg, "text_config", cfg)
    if hasattr(text_cfg, "rope_parameters") and isinstance(text_cfg.rope_parameters, dict):
        text_cfg.rope_parameters["rope_type"] = "yarn"
        text_cfg.rope_parameters["factor"] = 4.0
        text_cfg.rope_parameters["original_max_position_embeddings"] = 262144
    text_cfg.max_position_embeddings = 1048576

    tok = AutoTokenizer.from_pretrained(BASE_ID)
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, config=cfg, dtype=dtype, device_map={"": 0})
    model.eval()
    from qwen35_hssa import cached_forward
    forward = cached_forward(model)

    hssa_cfg = HSSAConfig(
        strict_causal=False,  # preserve the historical control
        block_size=64,
        q_block_size=32,
        branch_factor=16,
        top_k_blocks=64,
        beam_width=32,
        local_window_blocks=16,
        sink_blocks=1,
        dense_fallback_len=2048,
    )
    patched = patch_qwen35_with_hssa(model, hssa_cfg)
    print(f"Patched {len(patched)} full-attention layers with H-SSA (YaRN 1M enabled)")

    # -------------------------------------------------------------------------
    # 1. Perplexity Parity Check (Dense vs H-SSA at 16K tokens)
    # -------------------------------------------------------------------------
    print("\n=== 1. Perplexity Parity (Dense vs H-SSA at 16K tokens) ===")
    sample_code = """
def merge_sort(arr):
    if len(arr) <= 1:
        return arr
    mid = len(arr) // 2
    left = merge_sort(arr[:mid])
    right = merge_sort(arr[mid:])
    res, i, j = [], 0, 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            res.append(left[i]); i += 1
        else:
            res.append(right[j]); j += 1
    return res + left[i:] + right[j:]
"""
    # Build varied pseudo-document (different numbered functions/paragraphs so it's not trivial repetition)
    blocks = []
    for i in range(200):
        blocks.append(f"# Module {i}: service_{i} handles batch_size={i*7+3} with timeout={i%17+5}s\n{sample_code}")
    ppl_ids = tok.encode("\n".join(blocks), return_tensors="pt")[:, :16384].to(device)

    for name, flag in [("Dense", False), ("H-SSA", True)]:
        set_hssa_enabled(model, flag)
        with torch.inference_mode():
            logits = model(ppl_ids, use_cache=False).logits
            shift_logits = logits[:, :-1, :].float()
            shift_labels = ppl_ids[:, 1:]
            loss = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1))
            ppl = math.exp(loss.item())
        print(f"  [{name:5s}] 16K tokens | NLL={loss.item():.4f} | PPL={ppl:.4f}")
        del logits
        torch.cuda.empty_cache()

    # -------------------------------------------------------------------------
    # 2. Chunked-Prefill Multi-Needle NIAH at 256K, 512K, and 1,000,000 tokens
    # -------------------------------------------------------------------------
    print("\n=== 2. Chunked-Prefill Multi-Needle NIAH (256K -> 512K -> 1M tokens) ===")
    set_hssa_enabled(model, True)

    filler_variants = [
        "The regional telemetry archive recorded nominal throughput across cluster nodes during scheduled maintenance windows. ",
        "Quarterly supply audits confirmed balanced inventory across eastern and western depots with minor seasonal variance. ",
        "Infrastructure logs indicated stable network latency and routine checkpoint verification across all storage shards. ",
        "Environmental monitoring stations reported steady barometric readings and normal precipitation levels throughout the week. ",
    ]
    filler_ids = [tok.encode(s, add_special_tokens=False) for s in filler_variants]

    needles = [
        (0.15, "KEY_ALPHA", "ORBIT-4821"),
        (0.50, "KEY_BETA", "QUARTZ-9104"),
        (0.85, "KEY_GAMMA", "COBALT-3379"),
    ]
    question = (
        "\n\nRetrieve the exact values for KEY_ALPHA, KEY_BETA, and KEY_GAMMA from the log above. "
        "Format: KEY_ALPHA=..., KEY_BETA=..., KEY_GAMMA=..."
    )

    def chunked_prefill_and_generate(input_ids: torch.Tensor, chunk_size: int = 16384, max_new_tokens: int = 64):
        B, L = input_ids.shape
        cache = None
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.inference_mode():
            # Prefill all tokens except the last one in chunks, skipping full lm_head via logits_to_keep=1
            for start in range(0, L - 1, chunk_size):
                end = min(start + chunk_size, L - 1)
                chunk = input_ids[:, start:end]
                out = forward(input_ids=chunk, cache=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                del out

            # Feed final prompt token
            next_tok = input_ids[:, -1:]
            generated = []
            for _ in range(max_new_tokens):
                out = forward(input_ids=next_tok, cache=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                tok_id = next_tok.item()
                if tok_id == tok.eos_token_id:
                    break
                generated.append(tok_id)
                del out

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        del cache
        torch.cuda.empty_cache()
        return tok.decode(generated, skip_special_tokens=True).strip(), dt, peak_gb

    for target_len in [262144, 524288, 1000000]:
        # Build token sequence directly (fast!)
        q_ids = tok.encode(question, add_special_tokens=False)
        prefix = tok.encode("<|im_start|>user\n", add_special_tokens=False)
        suffix = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
        needle_toks = [
            (depth, tok.encode(f"\n[VAULT RECORD] {k} = {v}\n", add_special_tokens=False))
            for depth, k, v in needles
        ]
        n_needle_total = sum(len(t) for _, t in needle_toks)
        n_fill = target_len - len(prefix) - len(q_ids) - len(suffix) - n_needle_total

        # Interleave varied filler sentences
        unit = filler_ids[0] + filler_ids[1] + filler_ids[2] + filler_ids[3]
        haystack = (unit * ((n_fill // len(unit)) + 1))[:n_fill]

        # Insert needles from back to front so earlier indices don't shift
        for depth, ntok in sorted(needle_toks, key=lambda x: x[0], reverse=True):
            pos = int(len(haystack) * depth)
            haystack[pos:pos] = ntok

        full_ids = prefix + haystack + q_ids + suffix
        input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)

        ans, dt, peak_gb = chunked_prefill_and_generate(input_ids, chunk_size=16384, max_new_tokens=64)
        hits = [v in ans for _, _, v in needles]
        print(
            f"  [H-SSA] ctx={input_ids.shape[1]:9,d} | {dt:6.2f}s | peak={peak_gb:5.1f} GB | "
            f"hits={sum(hits)}/3 {hits} | ans={ans!r}"
        )


@app.local_entrypoint()
def main():
    eval_1m.remote()
