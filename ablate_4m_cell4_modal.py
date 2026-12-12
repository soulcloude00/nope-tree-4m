"""Run the missing 4th cell of the 2x2 4M-token router ablation on Modal H200:
  2-level tree (min_root_nodes=4096) + Full RoPE+NoPE dims (routing_mode="full")
to isolate NoPE-only vs Full RoPE+NoPE at fixed tree depth!
"""
from pathlib import Path

import modal

root = Path(__file__).resolve().parent

BASE_ID = "Qwen/Qwen3.5-4B"
app = modal.App("nope-tree-4m-cell4")
hf_cache = modal.Volume.from_name("hssa-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("transformers==5.26.0", "torch==2.15.0", "accelerate==1.16.0", "huggingface_hub")
    .env({"HF_HOME": "/cache", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file(root / "hssa_core.py", "/root/hssa_core.py")
    .add_local_file(root / "qwen35_hssa.py", "/root/qwen35_hssa.py")
)


@app.function(image=image, gpu="H200", volumes={"/cache": hf_cache}, timeout=1200)
def run_cell4():
    import time
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from hssa_core import HSSAConfig
    from qwen35_hssa import enable_fp8_kv_cache, get_qwen35_layers, patch_qwen35_with_hssa, reset_fp8_kv_cache

    device = torch.device("cuda")
    cfg = AutoConfig.from_pretrained(BASE_ID)
    text_cfg = getattr(cfg, "text_config", cfg)
    if hasattr(text_cfg, "rope_parameters") and isinstance(text_cfg.rope_parameters, dict):
        text_cfg.rope_parameters["rope_type"] = "yarn"
        text_cfg.rope_parameters["factor"] = 16.0
        text_cfg.rope_parameters["original_max_position_embeddings"] = 262144
    text_cfg.max_position_embeddings = 4194304

    tok = AutoTokenizer.from_pretrained(BASE_ID)
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, config=cfg, dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    from qwen35_hssa import cached_forward
    forward = cached_forward(model)

    # Exact 4th cell: 2-level tree (min_root_nodes=4096) + Full RoPE+NoPE dims (routing_mode="full")
    hssa_cfg = HSSAConfig(
        strict_causal=False,  # preserve the historical control
        block_size=64,
        q_block_size=32,
        branch_factor=16,
        top_k_blocks=64,
        beam_width=64,
        min_root_nodes=4096,
        radius_weight=1.0,
        local_window_blocks=16,
        sink_blocks=1,
        routing_mode="full",  # <-- Full RoPE+NoPE dims!
        nope_start_dim=64,
        dense_fallback_len=2048,
    )
    patched = patch_qwen35_with_hssa(model, hssa_cfg)
    enable_fp8_kv_cache(model, max_len=4000256, device=device)
    first_buf = get_qwen35_layers(model)[patched[0]].self_attn.fp8_kv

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
    q_ids = tok.encode(
        "\n\nRetrieve the exact values for KEY_ALPHA, KEY_BETA, and KEY_GAMMA from the log above. "
        "Format: KEY_ALPHA=..., KEY_BETA=..., KEY_GAMMA=...",
        add_special_tokens=False,
    )
    prefix = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    suffix = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    needle_toks = [(d, tok.encode(f"\n[VAULT RECORD] {k} = {v}\n", add_special_tokens=False)) for d, k, v in needles]

    reset_fp8_kv_cache(model)
    n_fill = 4_000_000 - len(prefix) - len(q_ids) - len(suffix) - sum(len(t) for _, t in needle_toks)
    hay = (filler_unit * ((n_fill // len(filler_unit)) + 1))[:n_fill]
    for d, nt in sorted(needle_toks, key=lambda x: x[0], reverse=True):
        pos = int(len(hay) * d)
        hay[pos:pos] = nt
    x = torch.tensor([prefix + hay + q_ids + suffix], dtype=torch.long, device=device)
    L = x.shape[1]

    cache = None
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for s0 in range(0, L - 1, 32768):
            s1 = min(s0 + 32768, L - 1)
            cpos = torch.arange(s0, s1, device=device, dtype=torch.long)
            out = forward(input_ids=x[:, s0:s1], cache_position=cpos, cache=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            cache.get_seq_length = lambda *args, **kwargs: first_buf.seq_len
            del out
        t_prefill = time.perf_counter() - t0
        nt = x[:, -1:]
        cp = L - 1
        gen = []
        for _ in range(64):
            out = forward(input_ids=nt, cache_position=torch.tensor([cp], device=device), cache=cache, use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
            nt = out.logits[:, -1:, :].argmax(dim=-1)
            tid = nt.item()
            cp += 1
            if tid == tok.eos_token_id:
                break
            gen.append(tid)
            del out
    torch.cuda.synchronize()
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    ans = tok.decode(gen, skip_special_tokens=True).strip()
    hits = [v in ans for _, _, v in needles]
    print(
        f"[2-level + FULL RoPE+NoPE] ctx={L:,d} | prefill={t_prefill:.2f}s | peak={peak_gb:.1f} GB | "
        f"hits={sum(hits)}/3 {hits} | ans={ans!r}",
        flush=True,
    )


@app.local_entrypoint()
def main():
    run_cell4.remote()
