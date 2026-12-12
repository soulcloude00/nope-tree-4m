"""Check strict Qwen FP8 host offload against a GPU cache on one L4.

Run from the repository root with
modal run --write-result /tmp/offload.json diag_cpu_kv.py
"""
from pathlib import Path

import modal

root = Path(__file__).resolve().parent
app = modal.App("nope-tree-offload")
img = (modal.Image.from_registry("pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel")
       .pip_install("transformers==5.23.0", "accelerate")
       .add_local_file(root / "hssa_core.py", "/root/hssa_core.py")
       .add_local_file(root / "incremental_tree.py", "/root/incremental_tree.py")
       .add_local_file(root / "qwen35_hssa.py", "/root/qwen35_hssa.py"))


@app.function(image=img, gpu="L4", cpu=2, memory=12288, timeout=300)
def diag():
    import json
    import time
    import torch
    from hssa_core import hssa_attention
    from qwen35_hssa import HSSAFp8KVBuffer, HSSACpuOffloadKVBuffer, offload_config

    device = torch.device("cuda")
    torch.manual_seed(73)
    cfg = offload_config()
    length, chunk, steps, capacity = 131072, 16384, 16, 4000128
    env = dict(torch=torch.__version__, device=torch.cuda.get_device_name(), seed=73, length=length,
               chunk=chunk, capacity=capacity, config=vars(cfg), decode=steps, layers=1, q_heads=16,
               kv_heads=4, head_dim=256, cpu_threads=torch.get_num_threads())
    rows = []

    def make(heads, n):
        return torch.randn(1, heads, n, 256, dtype=torch.bfloat16, device=device).mul_(.5)

    def tick():
        torch.cuda.synchronize()
        return time.perf_counter()

    def step(buf, q, k, v):
        if isinstance(buf, HSSACpuOffloadKVBuffer):
            return buf.append_and_attend(q, k, v, cfg, 1/16)
        start = buf.seq_len
        ks, vs, tree = buf.append(k, v)
        return hssa_attention(q, ks, vs, cfg, 1/16, start, precomputed_tree=tree)

    def diff(a, b):
        return max(float((x-y).abs().amax()) for x, y in zip(a, b, strict=True))

    def record(kind, trial, method, seconds, outputs, expected):
        error = diff(outputs, expected)
        row = dict(kind=kind, trial=trial, method=method, seconds=round(seconds, 7), max_diff=error)
        if not error <= .002:
            raise ValueError(row)
        rows.append(row)
        print(row, flush=True)

    with torch.inference_mode():
        # Keep only one host copy. Toggle the physical gather between paired passes.
        args = (capacity, 4, 256, 64, 16, device)
        resident = HSSAFp8KVBuffer(*args, stream_cfg=cfg)
        host = HSSACpuOffloadKVBuffer(*args, stream_cfg=cfg)
        env["host_bytes"] = host.k_cpu.nbytes + host.v_cpu.nbytes
        env["box_bytes"] = sum(level.nbytes for level in host.incremental.levels)
        q, k, v = [make(h, length+steps) for h in (16,4,4)]

        def run(buf):
            buf.reset()
            before = tick()
            prefill = [step(buf, *(x[:, :, i:i+chunk] for x in (q,k,v))) for i in range(0,length,chunk)]
            split = tick()
            decode = [step(buf, *(x[:, :, i:i+1] for x in (q,k,v))) for i in range(length,length+steps)]
            end = tick()
            return split-before, end-split, prefill, decode

        _, _, ref_p, ref_d = run(resident)
        cases = {"resident":resident, "staged":host, "mapped":host}
        names = list(cases)
        for trial in range(-1, 6):
            order = names[trial%3:]+names[:trial%3]
            for name in order[::-1] if trial >= 3 else order:
                host.mapped = name == "mapped"
                pt, dt, pref, dec = run(cases[name])
                if trial >= 0:
                    record("prefill", trial, name, pt, pref, ref_p)
                    record("decode", trial, name, dt, dec, ref_d)
                del pref, dec
        del q, k, v, ref_p, ref_d
        # Populate real KV at every position. The 4M portion does not compute
        # prefix attention. It tests sparse reads past 32-bit address offsets.
        host.reset()
        resident.reset()
        for start in range(0, 4000000, 65536):
            n = min(65536, 4000000-start)
            keys, values = make(4,n), make(4,n)
            resident.append(keys, values)
            host.append(keys, values)
        print("4M KV populated", flush=True)
        assert host.seq_len == resident.seq_len == 4000000
        for trial in range(-1, 6):
            data = [make(h, steps) for h in (16,4,4)]
            begin = host.seq_len
            ref = [step(resident, *(x[:,:,i:i+1] for x in data)) for i in range(steps)]
            pending = list(host.incremental.pending)
            for name in ("mapped", "staged")[::(-1 if trial%2 else 1)]:
                host.mapped = name == "mapped"
                # Replay the same 16 writes. Strict routing never reads an
                # incomplete box. Newly closed boxes overwrite identical data.
                host.seq_len = host.incremental.length = begin
                host.incremental.pending = pending.copy()
                before = tick()
                result = [step(host, *(x[:,:,i:i+1] for x in data)) for i in range(steps)]
                seconds = tick()-before
                if trial >= 0:
                    record("decode_4m", trial, name, seconds, result, ref)
            assert host.seq_len == resident.seq_len == begin+steps
    return json.dumps(dict(env=env, rows=rows), indent=2, allow_nan=False)+"\n"


@app.local_entrypoint()
def main():
    return diag.remote()
