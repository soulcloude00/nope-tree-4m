"""4,000,000-token end-to-end test for Qwen3.5-4B + H-SSA + FP8 KV on Modal H200.

Tests 1M -> 2M -> 4,000,000 tokens with zero-copy FP8 KV cache, incremental
bounding-box tree, and 3-needle multi-depth NIAH (15%, 50%, 85% depth).

Run: modal run eval_4m_modal.py::strict_codes
"""
import os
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
    .add_local_file(root / "long_probe.py", "/root/long_probe.py")
    .add_local_file(root / "qwen_pipeline.py", "/root/qwen_pipeline.py")
    .add_local_file(root / "qwen_kernels.py", "/root/qwen_kernels.py")
    .add_local_file(root / "score_probes.py", "/root/score_probes.py")
    .add_local_file(root / "incremental_tree.py", "/root/incremental_tree.py")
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
    from qwen35_hssa import cached_forward
    forward = cached_forward(model)

    hssa_cfg = HSSAConfig(
        strict_causal=False,  # preserve the historical control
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
                out = forward(
                    input_ids=chunk,
                    cache_position=cache_pos,
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = out.past_key_values
                # Keep HF's cache.get_seq_length() in sync with our zero-copy FP8 KV buffer
                cache.get_seq_length = lambda *args, **kwargs: first_fp8_buf.seq_len
                del out

            t_prefill = time.perf_counter() - t0
            next_tok = input_ids[:, -1:]
            cur_pos = L - 1
            generated = []
            for _ in range(max_new_tokens):
                cache_pos = torch.tensor([cur_pos], device=device, dtype=torch.long)
                out = forward(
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


@app.function(image=image, gpu=os.getenv("QWEN_GPU", "H200"), volumes={"/cache": hf_cache}, timeout=7200)
def strict_codes(length: int = 4000000, seeds: str = "82,311", individual: int = 32, budget: int = 64,
                 profile: bool = False, cuts: str = "", fused: bool = False, paired: bool = False,
                 compare_dense: bool = False, dense_suffix: bool = False,
                 scan_fp8: bool = False, chunk: int = 32768, reverse: bool = False, incremental: bool = False,
                 index_pair: bool = False):
    """End-to-end zero-shot probe with a held-out code set and synchronized timing."""
    import json
    import time
    from contextlib import nullcontext

    import torch
    import transformers
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from hssa_core import HSSAConfig
    from long_probe import codes
    from qwen35_hssa import (cached_forward, dense_chunk, enable_fp8_kv_cache, get_qwen35_layers,
                             patch_qwen35_with_hssa, reset_fp8_kv_cache, set_hssa_enabled)

    if not 8192 <= length <= 4_000_000 or not 1 <= individual <= 256 or not 1 <= budget <= 256:
        raise ValueError("Invalid context, suffix or remote-page budget")
    boundaries = [int(s) for s in cuts.split(",")] if cuts else []
    devices = [torch.device("cuda", i) for i in range(torch.cuda.device_count())]
    if len(devices) != len(boundaries) + 1 or (profile and cuts):
        raise ValueError("Use one stage per GPU, and profile on a single GPU")
    if chunk not in (8192, 16384, 32768) or (profile and chunk != 32768):
        raise ValueError("Choose a supported chunk length")
    if scan_fp8 and (compare_dense or not dense_suffix):
        raise ValueError("The FP8 scan is for sparse prefill followed by a dense suffix")
    if sum((compare_dense, paired, index_pair)) > 1 or (index_pair and incremental):
        raise ValueError("Vary a single method at a time")
    kv_dtype = torch.bfloat16 if compare_dense else torch.float8_e4m3fn
    torch.manual_seed(11)
    transformers.logging.disable_progress_bar()
    cfg = AutoConfig.from_pretrained(BASE_ID)
    text = getattr(cfg, "text_config", cfg)
    text.rope_parameters.update(rope_type="yarn", factor=16.0, original_max_position_embeddings=262144)
    text.max_position_embeddings = 4194304
    tok = AutoTokenizer.from_pretrained(BASE_ID)
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, config=cfg, dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    forward = cached_forward(model)
    config = HSSAConfig(strict_causal=True, fused_children=True, heads_per_program=2, top_k_blocks=budget,
                        beam_width=budget, routing_mode="nope", radius_weight=.1)
    patched = patch_qwen35_with_hssa(model, config)
    print("ENV", torch.cuda.get_device_name(), len(devices), torch.__version__, transformers.__version__, flush=True)
    if dense_suffix or compare_dense:
        # Check rectangular FlashAttention alignment on the actual CUDA stack.
        q = torch.randn(1, 16, 65, 256, device="cuda", dtype=torch.bfloat16)
        k, v = torch.randn(2, 1, 4, 2051, 256, device="cuda", dtype=torch.bfloat16)
        valid = torch.arange(2051, device=q.device)[None] <= torch.arange(1986, 2051, device=q.device)[:, None]
        ref = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float().repeat_interleave(4, 1), v.float().repeat_interleave(4, 1), attn_mask=valid)
        err = (dense_chunk(q, k, v, 1/16).float() - ref).abs().max().item()
        if not err < .005:
            raise RuntimeError(f"Flash alignment check failed: {err}")
        print("DENSE_CHECK", json.dumps(dict(rows=65, keys=2051, max_abs=err)), flush=True)
        if scan_fp8:
            from qwen_kernels import full_read_fp8
            a, b = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)
            # The final split has only three keys. Earlier queries cannot see it.
            for rows in (1, 32, 65):
                query = q[:, :, -rows:]
                expected = dense_chunk(query, a, b, 1/16).float()
                actual = full_read_fp8(query, a, b, 1/16, split=512).float()
                rel = (actual - expected).norm() / expected.norm()
                if not rel < .008:
                    raise RuntimeError(f"FP8 scan relative error too high: {rel.item()}")
                print("SCAN", json.dumps(dict(rows=rows, keys=2051, relative_l2=rel.item(),
                                             max_abs=(actual-expected).abs().max().item())), flush=True)
            for idx in patched:
                get_qwen35_layers(model)[idx].self_attn.scan_fp8 = True
            del a, b, actual, expected, query
        del q, k, v, valid, ref
    pipeline = None
    mask = {"linear_attention": None, "full_attention": None}
    if cuts:
        from qwen_pipeline import Pipeline
        # Compare an uneven sequence of prefill and decode chunks against the
        # intact model before benchmarking. The FP8 cache bypasses HF's full layers.
        with torch.inference_mode():
            x = torch.tensor([codes(tok, 65536, 94)[0]], device=devices[0])
            enable_fp8_kv_cache(model, max_len=x.size(1), dtype=kv_dtype)
            ref, cache = [], None
            spans = [(0, 32768), (32768, 65535), (65535, 65536)]
            for lo, hi in spans:
                out = forward(x[:, lo:hi], cache=cache, use_cache=True, logits_to_keep=1,
                              position_ids=torch.arange(lo, hi, device=x.device)[None], attention_mask=mask)
                cache = out.past_key_values
                ref.append(out.logits[:, -1])
            del cache, out
            for i in patched:
                get_qwen35_layers(model)[i].self_attn.fp8_kv = None
            pipeline = Pipeline(model, boundaries, devices)
    enable_fp8_kv_cache(model, max_len=max(65536, length+256), dtype=kv_dtype, incremental=incremental)
    buffers = [get_qwen35_layers(model)[i].self_attn.fp8_kv for i in patched]
    assert len(buffers) == 8
    if cuts:
        errors = []
        for (lo, hi), target in zip(spans, ref):
            y = pipeline.forward(x[:, lo:hi])
            torch.testing.assert_close(y, target, rtol=0, atol=0)
            errors.append((y-target).abs().max().item())
        print("PARITY", json.dumps(dict(cuts=boundaries, endpoints=[b for _, b in spans],
                                        max_abs_logits=errors)), flush=True)

    def sync():
        for device in devices:
            torch.cuda.synchronize(device)

    def select_index(enabled):
        if (buffers[0].incremental is not None) == enabled:
            return
        sync()
        buffers.clear()
        for i in patched:
            get_qwen35_layers(model)[i].self_attn.fp8_kv = None
        torch.cuda.empty_cache()
        enable_fp8_kv_cache(model, max_len=max(65536, length+256), dtype=kv_dtype, incremental=enabled)
        buffers.extend(get_qwen35_layers(model)[i].self_attn.fp8_kv for i in patched)

    def trace_chunk():
        pairs, handles = [], []

        def register(module, name):
            begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            pairs.append((name, begin, end))
            handles.append(module.register_forward_pre_hook(lambda *_: begin.record()))
            handles.append(module.register_forward_hook(lambda *_: end.record()))

        for layer in get_qwen35_layers(model):
            for name in ("self_attn", "linear_attn", "mlp"):
                module = getattr(layer, name, None)
                if module is not None:
                    register(module, name)
        return pairs, handles

    @torch.inference_mode()
    def trial(size, seed, warmup, optimize, dense):
        tokens, values = codes(tok, size, seed)
        ids = torch.tensor([tokens], device="cuda")
        set_hssa_enabled(model, not dense)
        for i in patched:
            get_qwen35_layers(model)[i].self_attn.dense_only = dense
        if pipeline is None:
            reset_fp8_kv_cache(model)
        else:
            pipeline.reset()
        cache = None
        offset = 0

        def step(x):
            nonlocal cache, offset
            positions = torch.arange(offset, offset+x.size(1), device=ids.device)
            output = forward(x, cache=cache, use_cache=True, logits_to_keep=1,
                             position_ids=positions[None], attention_mask=mask)
            if cache is not None and cache is not output.past_key_values:
                raise RuntimeError("Recurrent cache was replaced between chunks")
            cache = output.past_key_values
            cache.get_seq_length = lambda *args, **kwargs: buffers[0].seq_len
            offset += x.size(1)
            assert all(x.seq_len == offset for x in buffers)
            return output.logits[:, -1].argmax(-1, keepdim=True)

        sync()
        for device in devices:
            torch.cuda.reset_peak_memory_stats(device)
        start = time.perf_counter()
        samples = []
        if pipeline is not None:
            pipeline.forward(ids[:, :size-individual], chunk=chunk, progress=compare_dense)
        for i in range(0, size-individual if pipeline is None else 0, chunk):
            trace = profile and not warmup and i % 524288 == 0 and size-individual-i >= 32768
            if trace:
                pairs, handles = trace_chunk()
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                begin.record()
            step(ids[:, i:min(i+chunk, size-individual)])
            if trace:
                end.record()
                for handle in handles:
                    handle.remove()
                samples.append((i, begin, end, pairs))
        if profile:
            torch.cuda.synchronize()
            bulk = time.perf_counter() - start
        if dense_suffix and not dense:
            set_hssa_enabled(model, False)
        if pipeline is not None:
            tail_chunk = individual if dense or dense_suffix else 1
            prediction = pipeline.forward(ids[:, -individual:], chunk=tail_chunk).argmax(-1, keepdim=True)
        elif dense_suffix or dense:
            prediction = step(ids[:, -individual:])
        else:
            for i in range(size-individual, size):
                prediction = step(ids[:, i:i+1])
        if dense_suffix and not dense:
            set_hssa_enabled(model, True)
        sync()
        prefill = time.perf_counter()-start
        answer = []
        for _ in range(64):
            token = prediction.item()
            if token in (tok.eos_token_id, tok.pad_token_id):
                break
            answer.append(token)
            prediction = (step(prediction) if pipeline is None else
                          pipeline.forward(prediction).argmax(-1, keepdim=True))
        sync()
        elapsed = time.perf_counter()-start
        if profile and not warmup:
            rows = []
            for pos, begin, end, pairs in samples:
                timings = {part: round(sum(a.elapsed_time(b) for k, a, b in pairs if k == part), 3)
                           for part in ("self_attn", "linear_attn", "mlp")}
                rows.append(dict(start=pos, chunk_ms=round(begin.elapsed_time(end), 3), **timings))
            print("PROFILE", json.dumps(dict(seed=seed, length=size, chunk=32768, budget=budget, individual=individual,
                  bulk_s=round(bulk, 3), suffix_s=round(prefill-bulk, 3), samples_ms=rows)), flush=True)
        decoded = tok.decode(answer, skip_special_tokens=True).strip()
        expected = " ".join(map(str, values))
        peaks = [round(torch.cuda.max_memory_allocated(d)/1e9, 3) for d in devices]
        print("WARMUP" if warmup else "QWEN", json.dumps(dict(length=size, seed=seed, budget=budget,
              individual=individual, expected=expected, answer=decoded, exact=decoded == expected,
              matches=sum(a == b for a,b in zip(decoded.split(), expected.split())),
              prefill_s=round(prefill, 3), total_s=round(elapsed, 3), output_tokens=len(answer),
              gpu=torch.cuda.get_device_name(), cuts=boundaries, gpu_seconds=round(prefill*len(devices), 3),
              fused_pointwise=optimize, chunk=chunk, scan_fp8=scan_fp8, incremental=buffers[0].incremental is not None, dense=dense, dense_suffix=dense or dense_suffix, kv=str(kv_dtype),
              peak_gb=max(peaks), per_device_gb=peaks)), flush=True)

    with torch.inference_mode():
        if fused or paired:
            from qwen_kernels import check_kernels, fused_pointwise
            print("KERNELS", json.dumps(check_kernels(model)), flush=True)
        modes = [(fused, False, incremental)]
        if paired:
            modes = [(False, False, incremental), (True, False, incremental)]
        if compare_dense:
            modes.append((fused, True, incremental))
        if index_pair:
            modes.append((fused, False, True))
        for pos, value in enumerate([94] + [int(s) for s in seeds.split(",")]):
            for optimize, dense, use_index in (modes[::-1] if (pos % 2 == 0) != reverse else modes):
                select_index(use_index)
                with fused_pointwise(model) if optimize else nullcontext():
                    trial(min(length, 65536) if pos == 0 else length, value, pos == 0, optimize, dense)
