"""Reconstruct normalized K,V and partial RoPE directly from deduplicated CPU pages."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pull_pages(Archive, Page, Dest, WIDTH: tl.constexpr, CHUNK: tl.constexpr):
    task = tl.program_id(0)
    i = task // (WIDTH // CHUNK)
    j = (task % (WIDTH // CHUNK)) * CHUNK + tl.arange(0, CHUNK)
    src = tl.load(Page + i).to(tl.int64)
    x = tl.load(Archive + src * WIDTH + j)
    tl.store(Dest + i.to(tl.int64) * WIDTH + j, x)


def pull_pages(archive, ids):
    """Copy whole BF16 pages using coalesced reads from mapped pinned memory.

    ids are validated, unique physical page offsets produced by PageIndex. A
    synchronization keeps the pinned storage alive until the last read finishes.
    """
    if (not archive.is_pinned() or archive.dtype != torch.bfloat16 or not archive.is_contiguous()
            or archive.shape[1:] != (64,512) or not ids.is_cuda or not ids.is_contiguous()
            or ids.ndim != 1 or ids.dtype != torch.long):
        raise ValueError("Expected a pinned BF16 archive and CUDA page IDs")
    dest = archive.new_empty((ids.numel(), 64, 512), device=ids.device)
    if ids.numel():
        with torch.cuda.device(ids.device):
            _pull_pages[(ids.numel()*16,)](archive, ids, dest, 32768, 2048)
            torch.cuda.current_stream().synchronize()
    return dest


@triton.jit
def _restore(Bank, Source, Valid, Position, Freq, Weight, K, V, EPS: tl.constexpr):
    r = tl.program_id(0)
    ix = tl.arange(0, 256)
    valid = tl.load(Valid + r)
    row = tl.load(Source + r // 64).to(tl.int64) * 64 + r % 64
    lo = tl.load(Bank + row * 512 + ix, mask=valid, other=0.).to(tl.float32)
    hi = tl.load(Bank + row * 512 + 256 + ix, mask=valid, other=0.).to(tl.float32)
    inv = tl.rsqrt(tl.sum(lo * lo + hi * hi, axis=0) / 512.0 + EPS)
    a = lo * inv
    b = hi * inv
    tl.store(V + r * 512 + ix, a)
    tl.store(V + r * 512 + 256 + ix, b)
    ka = (a * tl.load(Weight + ix).to(tl.float32)).to(tl.bfloat16)
    kb = (b * tl.load(Weight + 256 + ix).to(tl.float32)).to(tl.bfloat16)
    phase = tl.load(Position + r).to(tl.float32) * tl.load(Freq + ix).to(tl.float32)
    c = tl.cos(phase).to(tl.bfloat16)
    s = tl.sin(phase).to(tl.bfloat16)
    tl.store(K + r * 512 + ix, ka * c - kb * s)
    tl.store(K + r * 512 + 256 + ix, kb * c + ka * s)


def staged_attention(index, q, pages, start, layer, rotary, positions, valid, tile, *, bias=None):
    from hssa_core import HSSAConfig, hssa_block_sparse_triton_staged

    end = start + q.size(1)
    heads, tiles, width = pages.shape
    c = index.cfg
    freq = rotary.full_attention_inv_freq
    if (q.dtype != torch.bfloat16 or q.size(-1) != 512 or c.block != 64 or tile not in (1, 2, 4, 8, 16, 32)
            or not freq.is_contiguous() or freq.numel() != 256
            or rotary.full_attention_attention_scaling != 1.0 or layer.k_norm.eps != layer.v_norm.eps):
        raise ValueError("Staging kernel requires the BF16 Gemma 4 31B global layout")
    bank, inverse = index.stage(pages, end)
    k = q.new_empty(1, heads, tiles * width * c.block, 512)
    v = torch.empty_like(k)
    _restore[(valid.numel(),)](bank, inverse, valid, positions, freq, layer.k_norm.weight, k, v,
                                layer.k_norm.eps, num_warps=1)
    ids, order = pages.masked_fill(pages < 0, end).sort(-1)
    staged = order + torch.arange(tiles, device=q.device)[None, :, None] * width
    count = (pages >= 0).sum(-1).int()
    pack = min(q.size(0)//heads, 32//tile)
    cfg = HSSAConfig(block_size=c.block, q_block_size=tile, heads_per_program=pack)
    bias = None if bias is None else bias.gather(-1, order)[None]
    out = hssa_block_sparse_triton_staged(q[None], k, v, staged[None].int(), ids[None].int(),
                                          count[None], end, layer.scaling, cfg, start, page_bias=bias)
    return out.transpose(1, 2)
