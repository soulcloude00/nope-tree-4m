"""Optional BF16 inference kernels for Qwen3.5. Keep the projections and cache unchanged."""
from contextlib import contextmanager

import torch
import triton
import triton.language as tl

from qwen35_hssa import get_qwen35_layers


@triton.jit
def _rms(X, W, Out, n, eps, D: tl.constexpr, B: tl.constexpr, R: tl.constexpr):
    rows = tl.program_id(0) * R + tl.arange(0, R)
    col = tl.arange(0, B)
    i = rows[:, None] * D + col[None, :]
    valid = (rows[:, None] < n) & (col[None, :] < D)
    x = tl.load(X + i, mask=valid, other=0.).to(tl.float32)
    w = tl.load(W + col, mask=col < D, other=0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) / D + eps)
    y = (x * inv[:, None]) * (1.0 + w[None, :])
    tl.store(Out + i, y, mask=valid)


@triton.jit
def _swiglu(Gate, Up, Out, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    gate = tl.load(Gate + i, mask=i < n, other=0.).to(tl.float32)
    up = tl.load(Up + i, mask=i < n, other=0.)
    # Retain the intermediate rounding of the unfused BF16 implementation.
    tl.store(Out + i, (gate * tl.sigmoid(gate)).to(tl.bfloat16) * up, mask=i < n)


def rms(module, x):
    x = x.contiguous()
    d = x.size(-1)
    n = x.numel() // d
    block = triton.next_power_of_2(d)
    rows = max(1, 2048 // block)
    out = torch.empty_like(x)
    _rms[(triton.cdiv(n, rows),)](x, module.weight, out, n, module.eps, d, block, rows, num_warps=4)
    return out


def mlp(module, x):
    gate, up = module.gate_proj(x), module.up_proj(x)
    out = torch.empty_like(gate)
    _swiglu[(triton.cdiv(gate.numel(), 1024),)](gate, up, out, gate.numel(), 1024)
    return module.down_proj(out)


@contextmanager
def fused_pointwise(model):
    """Only for the original, unquantized BF16 Qwen3.5 text decoder in inference mode."""
    if model.training or not torch.is_inference_mode_enabled():
        raise ValueError("Fused kernels require inference_mode and an eval model")
    originals = []

    def install(module, fn):
        originals.append((module, module.forward))
        module.forward = fn.__get__(module)

    try:
        for layer in get_qwen35_layers(model):
            if layer.mlp.config.hidden_act != "silu" or layer.mlp.up_proj.weight.dtype != torch.bfloat16:
                raise ValueError("Requires Qwen3.5 with BF16 SiLU projections")
            install(layer.mlp, mlp)
            install(layer.input_layernorm, rms)
            install(layer.post_attention_layernorm, rms)
        yield
    finally:
        for module, original in originals:
            module.forward = original


@torch.inference_mode()
def check_kernels(model):
    """Measure numerical changes on both full and partial tiles before timing a trial."""
    layer = get_qwen35_layers(model)[0]
    result = {}
    for name, module, fn in (("mlp", layer.mlp, mlp), ("rms", layer.input_layernorm, rms)):
        weight = module.up_proj.weight if name == "mlp" else module.weight
        opts = dict(device=weight.device, dtype=weight.dtype)
        x = torch.randn(513, weight.size(-1), **opts)
        with torch.cuda.device(x.device):
            ref = module(x).float()
            actual = fn(module, x).float()
        rel = (ref - actual).norm() / ref.norm().clamp_min(1.e-12)
        if not rel < 0.002:
            raise RuntimeError(f"{name} relative L2 change exceeded tolerance: {rel.item()}")
        result[name] = dict(relative_l2=rel.item(), max_abs=(ref-actual).abs().max().item())
    return result


def full_read_fp8(q, k, v, scale, split=16384, hints=None):
    """Use the same split softmax reduction as the BF16 resident readout."""
    from hssa_core import split_read
    return split_read(q, k, v, scale, split, hints)


@torch.inference_mode()
def check_hints():
    """Check page activation boundaries, including a split invisible to early queries."""
    q = torch.randn(1, 16, 65, 256, dtype=torch.bfloat16, device="cuda")
    k, v = torch.randn(2, 1, 4, 2051, 256, device="cuda").to(torch.float8_e4m3fn)
    rows = torch.arange(1986, 2051, device=q.device)[:, None]
    pos = torch.arange(2051, device=q.device)[None]
    hint = (1998 + torch.arange(33, device=q.device, dtype=torch.int32))
    additive = torch.where(rows >= hint[pos//64], 4., 0.).masked_fill(pos > rows, -torch.inf)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q.float(), k.float().repeat_interleave(4, 1), v.float().repeat_interleave(4, 1), attn_mask=additive)
    observed = full_read_fp8(q, k, v, 1/16, split=512, hints=(hint, 4.)).float()
    err = ((observed-ref).norm()/ref.norm()).item()
    if not err < .008:
        raise RuntimeError(f"Page hint scan error {err}")
    return err
