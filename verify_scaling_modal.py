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
            ("legacy_full_32", HSSAConfig(strict_causal=False)),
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


@app.function(gpu="H100", image=image, timeout=1500)
def compare(length: int = 1048576, pack: int = 1):
    """Check routing, full attention output, speed and peak memory on identical inputs."""
    import json
    import statistics
    import time
    from dataclasses import replace

    import torch
    import torch.nn.functional as F
    import triton
    from hssa_core import (HSSAConfig, build_causal_tree, hssa_attention,
                           route_blocks_hierarchical, score_children)

    torch.manual_seed(731)
    print("ENV", torch.cuda.get_device_name(), torch.__version__, triton.__version__, flush=True)

    def normal(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16).mul_(.2)

    with torch.inference_mode():
        # Different groups, noncontiguous query slice and ragged last child tile.
        for g, d in ((4, 384), (4, 512), (8, 768), (8, 1024)):
            query = normal(2, 3, 11, g, d)[:, :, 1:8]
            boxes = normal(2, 3, 1000, d)
            ids = torch.randint(1000, (2, 3, 7, 241), device="cuda")
            a = score_children(query, boxes, ids, False)
            b = score_children(query, boxes, ids, True)
            print("BOX", g, d, "equal", (a == b).float().mean().item(), "max_error",
                  (a-b).abs().max().item(), flush=True)
        del a, b, query, boxes, ids
        # Chunked serving uses noncontiguous FP8 slices and absolute query offsets.
        from hssa_core import hssa_block_sparse_triton
        for size in (1, 57, 129):
            q = normal(1, 16, size, 256)
            k, v = [normal(1, 4, 1536, 256).to(torch.float8_e4m3fn)[:, :, :1024+size] for _ in range(2)]
            ids = torch.tensor([0, 5, 16, 17, 18], device="cuda", dtype=torch.int32)
            ids = ids.expand(1, 4, (size+31)//32, -1).contiguous()
            cnt = ((ids * 64) < k.size(2)).sum(-1).int()
            outputs = [hssa_block_sparse_triton(q, k, v, ids, cnt, 0.0625,
                       HSSAConfig(heads_per_program=p), 1024) for p in (1, pack)]
            torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=.002)
        print("FP8 chunk parity passed", flush=True)
        q, k, v = [normal(1, h, length, 256) for h in (16, 4, 4)]
        ref = HSSAConfig(strict_causal=True, routing_mode="nope", top_k_blocks=64,
                         beam_width=64, radius_weight=.1)
        fused = replace(ref, fused_children=True, heads_per_program=pack)
        tree = build_causal_tree(k, ref.block_size, ref.branch_factor, ref.min_root_nodes)
        idx, cnt = route_blocks_hierarchical(q, tree, ref)
        pages, n = route_blocks_hierarchical(q, tree, fused)
        same = ((idx == pages).all(-1) & (cnt == n)).sum().item()
        print("ROUTES", same, cnt.numel(), flush=True)
        routes = cnt.numel()
        del tree, idx, cnt, pages, n
        a = hssa_attention(q, k, v, ref)
        b = hssa_attention(q, k, v, fused)
        # Compare in small chunks to avoid a second full-size FP32 tensor.
        err = max((x-y).abs().max().item() for x,y in zip(a.split(8192, 2), b.split(8192, 2)))
        print("OUTPUT", err, flush=True)
        del a, b
        names = ("reference", "fused")
        times, peaks = {x: [] for x in names}, {x: [] for x in names}
        for r in range(6):
            for name in (names if r % 2 == 0 else names[::-1]):
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                start = time.perf_counter()
                hssa_attention(q, k, v, ref if name == "reference" else fused)
                torch.cuda.synchronize()
                times[name].append(round(1000*(time.perf_counter()-start), 3))
                peaks[name].append(round(torch.cuda.max_memory_allocated()/1e9, 3))
        print("SPARSE", times, peaks, flush=True)
        # Same device and tensors for the expanded KV baseline.
        ke, ve = k.repeat_interleave(4, dim=1), v.repeat_interleave(4, dim=1)
        F.scaled_dot_product_attention(q, ke, ve, is_causal=True)
        times["dense"] = []
        for _ in range(3):
            torch.cuda.synchronize()
            start = time.perf_counter()
            F.scaled_dot_product_attention(q, ke, ve, is_causal=True)
            torch.cuda.synchronize()
            times["dense"].append(round(1000*(time.perf_counter()-start), 3))
        print("COMPARE", json.dumps(dict(length=length, pack=pack, timings_ms=times, peak_gb=peaks,
              routes=routes, identical=same, output_max_error=err,
              ratio=statistics.median(times["dense"])/statistics.median(times["fused"]))), flush=True)
