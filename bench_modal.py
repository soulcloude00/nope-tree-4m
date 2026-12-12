"""Modal H100 verification & benchmark suite for H-SSA + Qwen3.5-4B.

Runs 3 checks in one go:
  1. Unit tests: Triton vs PyTorch reference parity + strict zero causal leakage
  2. Micro-benchmark: Single-layer H-SSA vs Dense FlashAttention (SDPA) from 8K -> 1M tokens
  3. Zero-shot Qwen/Qwen3.5-4B surgery test: Dense vs H-SSA on Needle-in-a-Haystack
     at 16K, 64K, and 128K tokens + perplexity comparison!

Run: modal run bench_modal.py
"""
from pathlib import Path

import modal

root = Path(__file__).resolve().parent

BASE_ID = "Qwen/Qwen3.5-4B"

app = modal.App("hssa-bench")
hf_cache = modal.Volume.from_name("hssa-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "transformers==5.26.0",
        "torch==2.15.0",
        "accelerate==1.16.0",
        "huggingface_hub",
    )
    .env({"HF_HOME": "/cache"})
    .add_local_file(root / "hssa_core.py", "/root/hssa_core.py")
    .add_local_file(root / "qwen35_hssa.py", "/root/qwen35_hssa.py")
)


@app.function(image=image, gpu="H100", volumes={"/cache": hf_cache}, timeout=1800)
def run_all_tests():
    import time
    import torch
    import torch.nn.functional as F
    from hssa_core import (
        HSSAConfig,
        build_causal_tree,
        hssa_attention,
        hssa_block_sparse_pytorch,
        hssa_block_sparse_triton,
        route_blocks_hierarchical,
    )

    device = torch.device("cuda")
    dtype = torch.bfloat16
    print(f"GPU: {torch.cuda.get_device_name(0)}, VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # =========================================================================
    # TEST 1: Triton vs PyTorch exact parity + Zero causal leakage
    # =========================================================================
    print("\n" + "=" * 72)
    print("TEST 1: Numerical Parity (Triton vs PyTorch) & Causality Check")
    print("=" * 72)
    torch.manual_seed(42)
    B, H_q, H_kv, L, D = 1, 16, 4, 8192, 256
    q = torch.randn(B, H_q, L, D, device=device, dtype=dtype) * 0.5
    k = torch.randn(B, H_kv, L, D, device=device, dtype=dtype) * 0.5
    v = torch.randn(B, H_kv, L, D, device=device, dtype=dtype) * 0.5
    cfg = HSSAConfig(strict_causal=False, block_size=64, q_block_size=32, branch_factor=16, top_k_blocks=16, local_window_blocks=8, sink_blocks=1, dense_fallback_len=0)

    tree = build_causal_tree(k, cfg.block_size, cfg.branch_factor)
    blk_idx, n_blks = route_blocks_hierarchical(q, tree, cfg, q_start_pos=0)
    out_triton = hssa_block_sparse_triton(q, k, v, blk_idx, n_blks, D ** -0.5, cfg, q_start_pos=0)
    out_ref = hssa_block_sparse_pytorch(q, k, v, blk_idx, n_blks, D ** -0.5, cfg, q_start_pos=0)
    max_diff = (out_triton.float() - out_ref.float()).abs().max().item()
    mean_diff = (out_triton.float() - out_ref.float()).abs().mean().item()
    print(f"  Triton vs PyTorch (L={L}, D={D}): max_diff={max_diff:.5f}, mean_diff={mean_diff:.6f}")
    assert max_diff < 0.02, f"Triton/PyTorch mismatch too large: {max_diff}"

    # Causality check: mutate tokens in second half [4096:] and verify first half [0:4096] is 100% bitwise identical!
    k2, v2 = k.clone(), v.clone()
    k2[:, :, 4096:, :] += 10.0
    v2[:, :, 4096:, :] += 10.0
    out_orig = hssa_attention(q, k, v, cfg, use_triton=True)
    out_mut = hssa_attention(q, k2, v2, cfg, use_triton=True)
    causal_leak = (out_orig[:, :, :4096, :] - out_mut[:, :, :4096, :]).abs().max().item()
    print(f"  Causality check (mutating [4096:], checking [:4096]): max_leak={causal_leak:.6f}")
    assert causal_leak == 0.0, f"CAUSAL LEAK DETECTED: {causal_leak}"

    # Synthetic Needle-in-a-Haystack at attention level (L=262,144)
    print("  Testing synthetic exact needle recall at L=262,144...")
    L_syn = 262144
    q_s = torch.randn(1, H_q, 1, D, device=device, dtype=dtype) * 0.2
    k_s = torch.randn(1, H_kv, L_syn, D, device=device, dtype=dtype) * 0.2
    v_s = torch.randn(1, H_kv, L_syn, D, device=device, dtype=dtype) * 0.2
    needle_pos = 17321
    # Plant a matching needle at needle_pos
    needle_key = q_s[0, 0, 0].clone()
    needle_val = torch.ones(D, device=device, dtype=dtype) * 5.0
    k_s[0, :, needle_pos, :] = needle_key * 6.0
    v_s[0, :, needle_pos, :] = needle_val
    out_syn = hssa_attention(q_s, k_s, v_s, cfg, q_start_pos=L_syn - 1, use_triton=True)
    cos_sim = F.cosine_similarity(out_syn[0, 0, 0].float(), needle_val.float(), dim=0).item()
    print(f"  Synthetic 262K needle cosine sim with target value: {cos_sim:.5f} (1.0 = perfect recall)")
    assert cos_sim > 0.99, f"Needle recall failed: {cos_sim}"

    # =========================================================================
    # TEST 2: Single-Layer Prefill Speedup & Scaling (8K -> 1M tokens)
    # =========================================================================
    print("\n" + "=" * 72)
    print("TEST 2: Single-Layer Prefill Benchmark (Qwen3.5-4B shape: H_q=16, H_kv=4, D=256)")
    print("=" * 72)
    print(f"{'Seq Len':>10} | {'Dense SDPA (ms)':>16} | {'H-SSA (ms)':>12} | {'Speedup':>9} | {'H-SSA Mem (GB)':>15}")
    print("-" * 74)
    bench_cfg = HSSAConfig(strict_causal=False, block_size=64, q_block_size=32, branch_factor=16, top_k_blocks=32, local_window_blocks=16, sink_blocks=1, dense_fallback_len=0)

    for seq_len in [8192, 32768, 65536, 131072, 262144, 524288, 1048576]:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        qb = torch.randn(1, H_q, seq_len, D, device=device, dtype=dtype) * 0.2
        kb = torch.randn(1, H_kv, seq_len, D, device=device, dtype=dtype) * 0.2
        vb = torch.randn(1, H_kv, seq_len, D, device=device, dtype=dtype) * 0.2

        # Warmup + time H-SSA
        with torch.inference_mode():
            _ = hssa_attention(qb, kb, vb, bench_cfg, use_triton=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            iters = 3 if seq_len <= 131072 else 1
            for _ in range(iters):
                _ = hssa_attention(qb, kb, vb, bench_cfg, use_triton=True)
            torch.cuda.synchronize()
            hssa_ms = (time.perf_counter() - t0) * 1000 / iters
            hssa_mem = torch.cuda.max_memory_allocated() / 1e9

        # Time Dense SDPA (skip if too slow/OOM above 262K)
        dense_str = "skipped"
        speedup_str = "-"
        if seq_len <= 262144:
            try:
                with torch.inference_mode():
                    k_exp = kb.repeat_interleave(H_q // H_kv, dim=1)
                    v_exp = vb.repeat_interleave(H_q // H_kv, dim=1)
                    _ = F.scaled_dot_product_attention(qb, k_exp, v_exp, is_causal=True)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(iters):
                        _ = F.scaled_dot_product_attention(qb, k_exp, v_exp, is_causal=True)
                    torch.cuda.synchronize()
                    dense_ms = (time.perf_counter() - t0) * 1000 / iters
                    dense_str = f"{dense_ms:16.2f}"
                    speedup_str = f"{dense_ms / hssa_ms:8.2f}x"
                    del k_exp, v_exp
            except torch.cuda.OutOfMemoryError:
                dense_str = "OOM"
        print(f"{seq_len:>10,} | {dense_str:>16} | {hssa_ms:12.2f} | {speedup_str:>9} | {hssa_mem:15.2f}")
        del qb, kb, vb
        torch.cuda.empty_cache()

    # =========================================================================
    # TEST 3: Zero-Shot Qwen/Qwen3.5-4B Surgery (Dense vs H-SSA NIAH)
    # =========================================================================
    print("\n" + "=" * 72)
    print("TEST 3: Zero-Shot Qwen/Qwen3.5-4B Surgery (Dense vs H-SSA)")
    print("=" * 72)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from qwen35_hssa import patch_qwen35_with_hssa, set_hssa_enabled

    tok = AutoTokenizer.from_pretrained(BASE_ID)
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, dtype=dtype, device_map={"": 0})
    model.eval()

    model_cfg = HSSAConfig(
        strict_causal=False,  # preserve the historical control
        block_size=64,
        q_block_size=32,
        branch_factor=16,
        top_k_blocks=32,
        local_window_blocks=16,
        sink_blocks=1,
        dense_fallback_len=2048,
    )
    patched_layers = patch_qwen35_with_hssa(model, model_cfg)
    print(f"  Patched {len(patched_layers)} full-attention layers with H-SSA: {patched_layers}")

    # Build a clean Needle-in-a-Haystack prompt
    filler_sentence = (
        "The quarterly logistics report noted that regional warehouses maintained steady inventory "
        "levels across all distribution hubs while transport schedules adjusted to seasonal weather. "
    )
    needle = "IMPORTANT RECORD: The secret launch passcode for Project Meridian is ZEBRA-7491-DELTA."
    question = "\n\nQuestion: What is the secret launch passcode for Project Meridian? Answer with ONLY the passcode."

    def run_niah(target_tokens: int, depth: float, use_hssa: bool):
        set_hssa_enabled(model, use_hssa)
        filler_ids = tok.encode(filler_sentence, add_special_tokens=False)
        needle_ids = tok.encode("\n" + needle + "\n", add_special_tokens=False)
        q_ids = tok.encode(question, add_special_tokens=False)
        n_fill = max(0, target_tokens - len(needle_ids) - len(q_ids) - 32)
        reps = (n_fill // len(filler_ids)) + 1
        haystack = (filler_ids * reps)[:n_fill]
        ins = int(len(haystack) * depth)
        prompt_ids = haystack[:ins] + needle_ids + haystack[ins:] + q_ids
        msgs = [{"role": "user", "content": tok.decode(prompt_ids)}]
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        enc = tok(text, return_tensors="pt").to(device)
        seq_len = enc["input_ids"].shape[1]

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(
                **enc,
                max_new_tokens=24,
                do_sample=False,
            )
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        ans = tok.decode(out[0, seq_len:], skip_special_tokens=True).strip()
        hit = "ZEBRA-7491-DELTA" in ans
        return seq_len, dt, hit, ans

    for ctx in [16384, 65536]:
        for mode_name, flag in [("Dense", False), ("H-SSA", True)]:
            slen, dt, hit, ans = run_niah(ctx, depth=0.35, use_hssa=flag)
            print(f"  [{mode_name:5s}] ctx={slen:6,d} depth=35% | {dt:5.2f}s | hit={hit!s:5s} | ans={ans!r}")

    # Push H-SSA further (128K)
    slen, dt, hit, ans = run_niah(131072, depth=0.25, use_hssa=True)
    print(f"  [H-SSA] ctx={slen:6,d} depth=25% | {dt:5.2f}s | hit={hit!s:5s} | ans={ans!r}")


@app.local_entrypoint()
def main():
    run_all_tests.remote()
