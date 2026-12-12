"""Rerun the single-layer benchmark without a hard-coded dense cutoff."""
from pathlib import Path

import modal

app = modal.App("nope-tree-verify-scaling")
image = (modal.Image.from_registry("pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel")
         .add_local_file(Path(__file__).resolve().with_name("hssa_core.py"), "/root/hssa_core.py"))


@app.function(gpu="H100", image=image, timeout=1500)
def run(repeats: int = 3):
    import json
    import statistics
    import time

    import torch
    import torch.nn.functional as F
    import triton
    from hssa_core import HSSAConfig, hssa_attention

    torch.manual_seed(31)

    @torch.inference_mode()
    def measure(fn):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            y = fn()
            assert y.shape == q.shape and torch.isfinite(y[..., -8:, :]).all()
            del y
            torch.cuda.synchronize()
            times = []
            for _ in range(repeats):
                start = time.perf_counter()
                fn()
                torch.cuda.synchronize()
                times.append(round(1000*(time.perf_counter()-start), 3))
            return dict(ms=times, median_ms=statistics.median(times),
                        peak_gb=round(torch.cuda.max_memory_allocated()/1e9, 3))
        except torch.cuda.OutOfMemoryError:
            return dict(oom=True)

    for n in (262144, 524288, 1048576):
        q, k, v = [torch.randn(1, h, n, 256, dtype=torch.bfloat16, device="cuda").mul_(.2)
                   for h in (16, 4, 4)]
        for name, cfg in [
            ("legacy_full_32", HSSAConfig()),
            ("strict_nope_64", HSSAConfig(routing_mode="nope", top_k_blocks=64, beam_width=64,
                                          radius_weight=.10, strict_causal=True)),
        ]:
            row = measure(lambda: hssa_attention(q, k, v, cfg, use_triton=True))
            print("TIMING", json.dumps(dict(length=n, mode=name, **row)), flush=True)
        row = measure(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True))
        print("TIMING", json.dumps(dict(length=n, mode="dense_native_gqa", **row)), flush=True)
        # Match the original code's expanded KV baseline. Expansion is untimed.
        try:
            ke, ve = k.repeat_interleave(4, dim=1), v.repeat_interleave(4, dim=1)
            row = measure(lambda: F.scaled_dot_product_attention(q, ke, ve, is_causal=True))
        except torch.cuda.OutOfMemoryError:
            row = dict(oom=True)
        print("TIMING", json.dumps(dict(length=n, mode="dense_expanded", **row)), flush=True)
        ke = ve = q = k = v = None
    print("ENV", torch.cuda.get_device_name(), torch.__version__, triton.__version__, flush=True)
