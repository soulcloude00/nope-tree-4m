"""4,000,000-token end-to-end test for Qwen3.5-4B + H-SSA + FP8 KV on Modal H200.

Tests 1M -> 2M -> 4,000,000 tokens with zero-copy FP8 KV cache, incremental
bounding-box tree, and 3-needle multi-depth NIAH (15%, 50%, 85% depth).

Run: modal run /Users/hareshk/dev/myllm/hssa/eval_4m_modal.py
"""
from pathlib import Path

import modal

root = Path(__file__).resolve().parent

BASE_ID = "Qwen/Qwen3.5-4B"

app = modal.App("hssa-eval-4m")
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
    .add_local_file(root / "score_probes.py", "/root/score_probes.py")
    .add_local_file(root / "hssa_core.py", "/root/hssa_core.py")
    .add_local_file(root / "qwen35_hssa.py", "/root/qwen35_hssa.py")
)


@app.function(image=image, gpu="H200", volumes={"/cache": hf_cache}, timeout=1800)
def eval_4m():
    import time
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from hssa_core import HSSAConfig
    from qwen35_hssa import enable_fp8_kv_cache, get_qwen35_layers, patch_qwen35_with_hssa, reset_fp8_kv_cache

    device = torch.device("cuda")
    dtype = torch.bfloat16
    print(f"GPU: {torch.cuda.get_device_name(0)}, VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Configure YaRN factor=16.0 -> 262,144 * 16 = 4,194,304 tokens!
    cfg = AutoConfig.from_pretrained(BASE_ID)
    text_cfg = getattr(cfg, "text_config", cfg)
    if hasattr(text_cfg, "rope_parameters") and isinstance(text_cfg.rope_parameters, dict):
        text_cfg.rope_parameters["rope_type"] = "yarn"
        text_cfg.rope_parameters["factor"] = 16.0
        text_cfg.rope_parameters["original_max_position_embeddings"] = 262144
    text_cfg.max_position_embeddings = 4194304

    tok = AutoTokenizer.from_pretrained(BASE_ID)
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, config=cfg, dtype=dtype, device_map={"": 0})
    model.eval()

    hssa_cfg = HSSAConfig(
        block_size=64,
        q_block_size=32,
        branch_factor=16,
        top_k_blocks=64,          # 4,096 retrieved tokens (0.10% of 4M!)
        beam_width=64,
        local_window_blocks=16,   # 1,024 local tokens
        sink_blocks=1,
        routing_mode="nope",      # Position-invariant routing on Qwen3.5's 192 NoPE dims!
        nope_start_dim=64,
        dense_fallback_len=2048,
    )
    patched = patch_qwen35_with_hssa(model, hssa_cfg)
    # Pre-allocate FP8 KV + incremental tree for 4,000,256 tokens once (~67.7 GB total)
    enable_fp8_kv_cache(model, max_len=4000256, device=device)
    first_fp8_buf = get_qwen35_layers(model)[patched[0]].self_attn.fp8_kv
    print(
        f"Patched {len(patched)} layers with H-SSA + FP8 KV (4M pre-allocated) | "
        f"mem after alloc: {torch.cuda.memory_allocated() / 1e9:.1f} GB"
    )

    filler_variants = [
        "The regional telemetry archive recorded nominal throughput across cluster nodes during scheduled maintenance windows. ",
        "Quarterly supply audits confirmed balanced inventory across eastern and western depots with minor seasonal variance. ",
        "Infrastructure logs indicated stable network latency and routine checkpoint verification across all storage shards. ",
        "Environmental monitoring stations reported steady barometric readings and normal precipitation levels throughout the week. ",
    ]
    filler_unit = sum([tok.encode(s, add_special_tokens=False) for s in filler_variants], [])

    needles = [
        (0.15, "KEY_ALPHA", "ORBIT-4821"),
        (0.50, "KEY_BETA", "QUARTZ-9104"),
        (0.85, "KEY_GAMMA", "COBALT-3379"),
    ]
    question = (
        "\n\nRetrieve the exact values for KEY_ALPHA, KEY_BETA, and KEY_GAMMA from the log above. "
        "Format: KEY_ALPHA=..., KEY_BETA=..., KEY_GAMMA=..."
    )
    q_ids = tok.encode(question, add_special_tokens=False)
    prefix = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    suffix = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    needle_toks = [
        (depth, tok.encode(f"\n[VAULT RECORD] {k} = {v}\n", add_special_tokens=False))
        for depth, k, v in needles
    ]
    n_needle_total = sum(len(t) for _, t in needle_toks)

    def run_ctx(target_len: int, chunk_size: int = 32768, max_new_tokens: int = 64):
        reset_fp8_kv_cache(model)
        n_fill = target_len - len(prefix) - len(q_ids) - len(suffix) - n_needle_total
        haystack = (filler_unit * ((n_fill // len(filler_unit)) + 1))[:n_fill]
        for depth, ntok in sorted(needle_toks, key=lambda x: x[0], reverse=True):
            pos = int(len(haystack) * depth)
            haystack[pos:pos] = ntok
        full_ids = prefix + haystack + q_ids + suffix
        input_ids = torch.tensor([full_ids], dtype=torch.long, device=device)
        L = input_ids.shape[1]

        cache = None
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.inference_mode():
            for start in range(0, L - 1, chunk_size):
                end = min(start + chunk_size, L - 1)
                chunk = input_ids[:, start:end]
                cache_pos = torch.arange(start, end, device=device, dtype=torch.long)
                out = model(
                    input_ids=chunk,
                    cache_position=cache_pos,
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = out.past_key_values
                # Keep HF's cache.get_seq_length() in sync with our zero-copy FP8 KV buffer
                cache.get_seq_length = lambda layer_idx=None: first_fp8_buf.seq_len
                del out

            t_prefill = time.perf_counter() - t0
            next_tok = input_ids[:, -1:]
            cur_pos = L - 1
            generated = []
            for _ in range(max_new_tokens):
                cache_pos = torch.tensor([cur_pos], device=device, dtype=torch.long)
                out = model(
                    input_ids=next_tok,
                    cache_position=cache_pos,
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = out.past_key_values
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                tok_id = next_tok.item()
                cur_pos += 1
                if tok_id == tok.eos_token_id:
                    break
                generated.append(tok_id)
                del out

        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        del cache, input_ids
        torch.cuda.empty_cache()

        ans = tok.decode(generated, skip_special_tokens=True).strip()
        from score_probes import bindings
        hits = bindings(ans, {key: value for _, key, value in needles})
        print(
            f"  [H-SSA FP8] ctx={L:9,d} | prefill={t_prefill:6.2f}s | total={dt:6.2f}s | "
            f"peak={peak_gb:5.1f} GB | hits={sum(hits)}/3 {hits} | ans={ans!r}",
            flush=True,
        )

    print("\n=== 2M -> 4,000,000 Token Multi-Needle NIAH (H-SSA + FP8 KV + NoPE Routing) ===")
    for ctx_len in [2_000_000, 4_000_000]:
        run_ctx(ctx_len)


@app.local_entrypoint()
def main():
    eval_4m.remote()
