"""Verify exact numerical parity between HSSAFp8KVBuffer and HSSACpuOffloadKVBuffer on L40S."""
import modal

app = modal.App("hssa-l40s-diag")
img = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("transformers==5.26.0", "torch==2.15.0", "accelerate==1.16.0")
    .add_local_file("/Users/hareshk/dev/myllm/hssa/hssa_core.py", "/root/hssa_core.py")
    .add_local_file("/Users/hareshk/dev/myllm/hssa/qwen35_hssa.py", "/root/qwen35_hssa.py")
)


@app.function(image=img, gpu="L40S", timeout=300)
def diag():
    import torch
    from hssa_core import HSSAConfig, hssa_attention
    from qwen35_hssa import HSSAFp8KVBuffer, HSSACpuOffloadKVBuffer

    device = torch.device("cuda")
    torch.manual_seed(0)
    B, H_q, H_kv, L, D = 1, 16, 4, 32768, 256
    q = torch.randn(B, H_q, L, D, device=device, dtype=torch.bfloat16) * 0.5
    k = torch.randn(B, H_kv, L, D, device=device, dtype=torch.bfloat16) * 0.5
    v = torch.randn(B, H_kv, L, D, device=device, dtype=torch.bfloat16) * 0.5
    cfg = HSSAConfig(
        block_size=64, q_block_size=32, branch_factor=16, top_k_blocks=64, beam_width=64,
        min_root_nodes=4096, local_window_blocks=16, sink_blocks=1, routing_mode="nope",
        nope_start_dim=64, dense_fallback_len=2048,
    )

    gpu_buf = HSSAFp8KVBuffer(L + 64, H_kv, D, 64, 16, device, min_root_nodes=4096)
    cpu_buf = HSSACpuOffloadKVBuffer(L + 64, H_kv, D, 64, 16, device, min_root_nodes=4096)

    with torch.inference_mode():
        for s in [0, 16384]:
            ks, vs, tree = gpu_buf.append(k[:, :, s : s + 16384], v[:, :, s : s + 16384])
            o_gpu = hssa_attention(q[:, :, s : s + 16384], ks, vs, cfg, sm_scale=D**-0.5, q_start_pos=s, use_triton=True, precomputed_tree=tree)
            o_cpu = cpu_buf.append_and_attend(q[:, :, s : s + 16384], k[:, :, s : s + 16384], v[:, :, s : s + 16384], cfg, sm_scale=D**-0.5)
            diff = (o_gpu.float() - o_cpu.float()).abs().max().item()
            print(f"Chunk {s}: max_diff(gpu_fp8 vs cpu_offload) = {diff:.6f}")

        qd = torch.randn(1, H_q, 1, D, device=device, dtype=torch.bfloat16) * 0.5
        kd = torch.randn(1, H_kv, 1, D, device=device, dtype=torch.bfloat16) * 0.5
        vd = torch.randn(1, H_kv, 1, D, device=device, dtype=torch.bfloat16) * 0.5
        ks, vs, tree = gpu_buf.append(kd, vd)
        o_gpu = hssa_attention(qd, ks, vs, cfg, sm_scale=D**-0.5, q_start_pos=L, use_triton=True, precomputed_tree=tree)
        o_cpu = cpu_buf.append_and_attend(qd, kd, vd, cfg, sm_scale=D**-0.5)
        print(f"Decode: max_diff(gpu_fp8 vs cpu_offload) = {(o_gpu.float() - o_cpu.float()).abs().max().item():.6f}")


@app.local_entrypoint()
def main():
    diag.remote()
