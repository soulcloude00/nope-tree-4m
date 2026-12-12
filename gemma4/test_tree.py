"""CPU tests using the real Gemma attention code on tiny random weights."""
from dataclasses import replace

import pytest
import torch
from transformers import Gemma4ForCausalLM, Gemma4TextConfig
from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

from .tree import PageIndex, TreeConfig, invariant_dims, sparse_attention

CFG = TreeConfig(block=4, tile=3, local=2, retrieve=2, beam=2, roots=3, branch=3)


def model():
    torch.manual_seed(14)
    config = Gemma4TextConfig(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                              num_attention_heads=4, num_key_value_heads=2, num_global_key_value_heads=2,
                              head_dim=16, global_head_dim=32, attention_k_eq_v=True, sliding_window=8,
                              layer_types=["sliding_attention", "full_attention"], hidden_size_per_layer_input=0)
    return Gemma4ForCausalLM(config).eval()


def test_nope_excludes_both_rotated_bands():
    freq = torch.cat((torch.ones(64), torch.zeros(192)))
    assert invariant_dims(freq).tolist() == list(range(64, 256)) + list(range(320, 512))
    with pytest.raises(ValueError):
        invariant_dims(torch.ones(128))


def test_incremental_boxes_and_unfinished_parent():
    torch.manual_seed(12)
    raw = torch.randn(2, 217, 32)
    dims = torch.arange(7, 31)
    idx = PageIndex(CFG, 300, raw, dims)
    for start, end in [(0, 1), (1, 29), (29, 35), (35, 72), (72, 217)]:
        idx.append(start, raw[:, start:end], torch.nn.Identity())
    for depth, level in enumerate(idx.levels):
        span = CFG.block * CFG.branch**depth
        n = raw.size(1) // span
        if n:
            keys = raw[:, :n*span, dims].unflatten(1, (n, span))
            torch.testing.assert_close(level[:, :n, 0], keys.amin(2))
            torch.testing.assert_close(level[:, :n, 1], keys.amax(2))
    # The last distant leaf (49) is in an incomplete parent. It must stay reachable.
    raw[:, 196:200] = 1000
    idx.append(0, raw, torch.nn.Identity())
    selected = idx.route(torch.ones(4, 1, 32), 210)
    for row in selected[:, 0]:
        pages = row[row >= 0].tolist()
        assert {0, 49, 50, 51, 52} <= set(pages)
        assert len(pages) == len(set(pages))


@torch.inference_mode()
def test_sparse_matches_explicit_selected_softmax_and_is_causal():
    m = model()
    layer = m.model.layers[1].self_attn
    rope = m.model.rotary_emb
    raw = torch.randn(2, 207, 32)
    q = torch.randn(4, 14, 32)
    idx = PageIndex(CFG, 300, raw, invariant_dims(rope.full_attention_inv_freq))
    idx.append(0, raw, layer.k_norm)
    pages = idx.route(q, 193)
    result = sparse_attention(idx, q, 193, layer, rope)
    positions = torch.arange(207)
    cs = rope(raw, positions[None], "full_attention")
    k = apply_rotary_pos_emb(layer.k_norm(raw)[None], *cs)[0]
    v = layer.v_norm(raw)
    for t in range(q.size(1)):
        for h in range(4):
            selected = pages[h//2, t//CFG.tile]
            valid = (positions <= 193+t) & torch.isin(positions//CFG.block, selected)
            scores = k[h//2, valid] @ q[h, t]
            ref = (scores * layer.scaling).softmax(0) @ v[h//2, valid]
            torch.testing.assert_close(result[0, t, h], ref, atol=1e-5, rtol=1e-5)
    # Perturb every key and query after the first row in the second tile.
    raw[:, 197:] = 100 * torch.randn_like(raw[:, 197:])
    q[:, 4:] *= -100
    idx.append(0, raw, layer.k_norm)
    changed = sparse_attention(idx, q, 193, layer, rope)
    torch.testing.assert_close(changed[:, :4], result[:, :4], atol=0, rtol=0)


def test_group_balance_preserves_weaker_head():
    # The first query head would otherwise take both slots, losing the second head's best page.
    raw = torch.zeros(1, 36, 2)
    raw[:, 4:8, 0], raw[:, 8:12, 0], raw[:, 12:16, 1] = 9, 7, 2
    q = torch.eye(2)[:, None]
    for balance in [False, True]:
        idx = PageIndex(replace(CFG, balance=balance, roots=32), 36, raw, torch.arange(2))
        idx.append(0, raw, torch.nn.Identity())
        ids = idx.route(q, 35).flatten().tolist()
        assert 1 in ids and (3 in ids) == balance


def test_sign_summary_protects_repetition_at_fixed_budget():
    cfg = replace(CFG, block=8, retrieve=4, beam=4, roots=64)
    raw = torch.ones(1, 96, 4)
    # Four positive midpoints with mostly negative observations.
    for i in range(1, 5):
        raw[:, i*8:i*8+7] = -2
        raw[:, i*8+7] = 5
    # One repeated direction with an outlier that spoils its bounding box.
    raw[:, 40] = -20
    raw[:, 48:] = -1
    query = torch.ones(1, 1, 4)
    for votes in (False, True):
        idx = PageIndex(replace(cfg, votes=votes), 96, raw, torch.arange(4))
        idx.append(0, raw, torch.nn.Identity())
        pages = idx.route(query, 95).flatten()
        remote = pages[(pages > 0) & (pages < 9)]
        assert len(remote) == 4
        assert (5 in remote) == votes


@torch.inference_mode()
def test_prefill_decode_reset_and_replacement():
    from .runner import Context

    m = model()
    ids = torch.randint(3, 90, (113,))
    ref = m(ids[:20][None], use_cache=False).logits[0, -1]
    for opt in (None, CFG, None):
        ctx = Context(m, 120, opt)
        ctx.step(ids[:11])
        actual = ctx.step(ids[11:20], logits=True)
        torch.testing.assert_close(actual, ref, rtol=1e-5, atol=1e-5)
    m.config.max_position_embeddings = 48
    ctx = Context(m, 256, replace(CFG, offload_after=0))
    for i in range(0, len(ids), 7):
        assert torch.isfinite(ctx.step(ids[i:i+7], logits=True)).all()
    assert ctx.cache[0][0].size(2) == 7
    assert ctx.cache[1].size(3) == CFG.dense
    ctx.offset = 0
    actual = ctx.finish_prompt(ids[1:35], 5)
    fresh = Context(m, 256, replace(CFG, offload_after=0))
    fresh.step(ids[1:30])
    for t in range(30, 35):
        result = fresh.step(ids[t:t+1], logits=True)
    torch.testing.assert_close(actual, result, atol=0, rtol=0)
    with pytest.raises(ValueError):
        fresh.step(ids[:0])


def test_staged_reuse_excludes_partial_and_stale_pages():
    idx = PageIndex(CFG, 32, torch.zeros(2, 1, 3), torch.arange(3))
    pages = torch.tensor([[[0, 2, 3], [0, 1, 3]], [[1, 2, 3], [0, 1, 3]]])
    norm = torch.nn.Identity()
    for start, end in [(0, 13), (13, 14), (14, 16), (16, 19), (0, 15)]:
        idx.append(start, torch.randn(2, end-start, 3), norm)
        bank, inverse = idx.stage(pages, end)
        actual = bank[inverse].flatten(2, 3)
        expected = idx.gather(pages)
        keep = (pages[..., None] * 4 + torch.arange(4)).flatten(2) < end
        torch.testing.assert_close(actual[keep], expected[keep], atol=0, rtol=0)


def test_mapped_archive_rejects_unsupported_layouts():
    with pytest.raises(ValueError, match="Mapped"):
        PageIndex(replace(CFG, mapped=True), 32, torch.zeros(2, 1, 3), torch.arange(3))


@pytest.mark.parametrize("queries,keys,window", [(1, 1024, 1024), (70, 126, 37), (2048, 3071, 1024),
                                                (200, 200, 1024), (127, 255, 1), (32, 158, 64)])
def test_local_page_union(queries, keys, window):
    from .window import window_pages

    ids, counts = window_pages(torch.device("cpu"), 2, queries, keys, window)
    for i in range(counts.size(-1)):
        lo = max(0, keys - queries + i*32 + 1 - window)
        hi = min(keys, keys - queries + (i+1)*32)
        ref = list(range(lo//64, (hi-1)//64+1))
        for h in (0, 1):
            assert counts[0, h, i].item() == len(ref)
            assert ids[0, h, i, :len(ref)].tolist() == ref


@pytest.mark.parametrize("max_pos", [32, 1024])
@torch.inference_mode()
def test_streamed_readout_matches_all_causal_keys(max_pos):
    from .readout import full_read

    m = model()
    attention = m.model.layers[1].self_attn
    attention.config.max_position_embeddings = max_pos
    rotary = m.model.rotary_emb
    raw = torch.randn(2, 189, 32)
    q = torch.randn(4, 23, 32)
    start = raw.size(1) - q.size(1)
    idx = PageIndex(CFG, 205, raw, invariant_dims(rotary.full_attention_inv_freq))
    idx.append(0, raw, attention.k_norm)
    pos = torch.arange(raw.size(1))
    excess = (start-pos-max_pos//2).clamp_min(0).float()
    shifted = pos + (excess.square()/(max_pos//2+excess)).long()
    cs = rotary(raw, shifted[None], "full_attention")
    k = apply_rotary_pos_emb(attention.k_norm(raw)[None], *cs)[0]
    v = attention.v_norm(raw)
    ref = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(2, 0), v.repeat_interleave(2, 0),
        attn_mask=pos[None, :] <= pos[start:, None], scale=attention.scaling)
    for batch in (12, 73, 500):
        got = full_read(idx, q, start, attention, rotary, batch=batch)
        torch.testing.assert_close(got[0].transpose(0, 1), ref, rtol=1e-5, atol=1e-5)


@torch.inference_mode()
def test_suffix_can_read_entire_archive_then_resume_sparse():
    from .runner import Context

    m = model()
    ids = torch.randint(3, 90, (71,))
    ref = m(ids[None], use_cache=False).logits[0, -1]
    # A single final global layer makes its archived inputs identical to
    # dense keys even if earlier output positions used a restricted support.
    ctx = Context(m, 80, replace(CFG, offload_after=0))
    for lo in range(0, 64, 8):
        ctx.step(ids[lo:lo+8])
    ctx.readout = True
    actual = ctx.step(ids[64:], logits=True)
    torch.testing.assert_close(actual, ref, atol=1e-5, rtol=1e-5)
    ctx.readout = False
    assert torch.isfinite(ctx.step(ids[:1], logits=True)).all()


@torch.inference_mode()
def test_parallel_per_query_support_matches_sequential_and_restores_tile():
    from .runner import Context
    m = model()
    m.config.max_position_embeddings = 48
    ids = torch.randint(3, 90, (128,))
    cfg = replace(CFG, offload_after=0)
    context = Context(m, 160, cfg)
    context.step(ids[:93])
    batched = context.step(ids[93:126], logits=True, route_tile=1)
    assert context.offset == 126
    context.step(ids[126:127])
    assert context.route_tile is None
    with pytest.raises(ValueError):
        context.step(ids[127:], route_tile=3)
    separate = Context(m, 160, cfg)
    separate.step(ids[:93])
    expected = separate.finish_prompt(ids[93:126], individual=33)
    torch.testing.assert_close(batched, expected, rtol=1.e-4, atol=1.e-5)


@torch.inference_mode()
def test_short_tile_future_keys_and_queries_cannot_affect_first_answer():
    m = model()
    attn = m.model.layers[1].self_attn
    rotary = m.model.rotary_emb
    raw = torch.randn(2, 221, 32)
    q = torch.randn(4, 31, 32)
    index = PageIndex(CFG, 300, raw, invariant_dims(rotary.full_attention_inv_freq))
    index.append(0, raw, attn.k_norm)
    ref = sparse_attention(index, q, 190, attn, rotary, tile=1)
    raw[:, 203:] *= -100
    q[:, 13:] *= 30
    index.append(0, raw, attn.k_norm)
    changed = sparse_attention(index, q, 190, attn, rotary, tile=1)
    torch.testing.assert_close(ref[:, :13], changed[:, :13], rtol=0, atol=0)


@torch.inference_mode()
def test_static_decode_matches_dense_and_masks_old_slots_after_reset():
    from .runner import Context
    from .decoding import StaticDecoder

    m = model()
    ids = torch.randint(3, 96, (44,))
    cache = None
    for length in (30, 2, 7, 8, 9, 29):
        ctx = Context(m, 48)
        first = ctx.step(ids[:length], logits=True).argmax().item()
        if cache is None:
            cache = StaticDecoder(ctx, 48)
            with pytest.raises(ValueError):
                cache.next_token()
        cache.reset(ctx, first)
        token = first
        for _ in range(12):
            ref = ctx.step(ids.new_tensor([token]), logits=True)
            logits = cache.forward().float()
            torch.testing.assert_close(logits, ref, rtol=1.e-4, atol=1.e-5)
            token = ref.argmax().item()
            assert cache.current.item() == token
    short = Context(m, 48)
    short.step(ids)
    cache.reset(short, 3)
    for _ in range(4):
        cache.next_token()
    with pytest.raises(ValueError):
        cache.next_token()


@torch.inference_mode()
def test_stream_reuses_only_the_exact_prefix_and_handles_edits_and_cancellation():
    from .decoding import ChatSession

    m = model()
    session = ChatSession(m, capacity=48, chunk=5)
    session.prepare(15)
    assert set(session.decoders) == {16}
    original = list(range(4, 15))
    for request, reused in [(original, 0), (original, 11), (original + [87, 88, 89], 11),
                            ([54]+original, 0), (original[:3], 0), (original, 3)]:
        actual = list(session.stream(request, 5))
        assert session.reused == reused
        ref = request.copy()
        for _ in range(5):
            logits = m(torch.tensor([ref]), use_cache=False).logits
            ref.append(logits[0,-1].argmax().item())
        assert actual == ref[-5:]
    it = session.stream(original, 5)
    first = next(it)
    with pytest.raises(RuntimeError):
        next(session.stream(original, 1))
    with pytest.raises(RuntimeError):
        session.clear()
    it.close()
    assert list(session.stream(original, 2, stop={first})) == []
    assert list(session.stream(original, 1)) == [first]
    before = list(session.stream(original, 4))
    captured = session.decoders.copy()
    session.clear(keep_graphs=True)
    assert session.decoders == captured and not session.prefix
    assert list(session.stream(original, 4)) == before and session.reused == 0
    session.clear()
    assert not session.decoders and not session.ctx.cache and not session.prefix
    assert list(session.stream(original, 1)) == [first] and session.reused == 0
    for request, limit in [([], 1), (original, 0), (original*4, 5)]:
        with pytest.raises(ValueError):
            list(session.stream(request, limit))
    with pytest.raises(ValueError):
        session.prepare(49)


@pytest.mark.parametrize("kernel", ["sdpa", "grouped"])
@torch.inference_mode()
def test_resident_readout_after_sparse_history_and_during_generation(monkeypatch, kernel):
    from .runner import Context
    from . import tree

    def selected(q, k, v, pages, start, cfg, scale):
        pos = torch.arange(k.size(2))
        masks = []
        for h in range(k.size(1)):
            masks.append(torch.stack([(pos <= start+i) & torch.isin(pos//cfg.block, pages[h,i//cfg.tile])
                                      for i in range(q.size(2))]))
        return torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=torch.stack(masks).repeat_interleave(2, 0)[None],
            scale=scale, enable_gqa=True).transpose(1,2)

    monkeypatch.setattr(tree, "fused_attention", selected)
    m = model()
    ids = torch.randint(3, 90, (103,))
    logits = m(ids[None], use_cache=False).logits[0]
    ctx = Context(m, 120, replace(CFG, fused=True))
    ctx.read_kernel = kernel
    ctx.step(ids[:52])
    ctx.step(ids[52:70], route_tile=1)
    ctx.readout = True
    with pytest.raises(ValueError):
        ctx.step(ids[70:71],route_tile=1)
    # The last global layer receives identical keys from the sliding layer.
    for a,b in ((70,87),(87,88),(88,89),(89,97)):
        result = ctx.step(ids[a:b], logits=True)
        torch.testing.assert_close(result, logits[b-1], atol=1e-5, rtol=1e-5)
    ctx.readout = False
    assert torch.isfinite(ctx.step(ids[97:], logits=True, route_tile=1)).all()


@pytest.mark.parametrize("group,rows", [(1,1), (4,1), (8,35), (2,65)])
def test_grouped_query_read_preserves_per_head_masks(group, rows):
    from .readout import grouped_read

    torch.manual_seed(810)
    q = torch.randn(2,rows,2*group,32).transpose(1,2)
    k,v = torch.randn(2,2,2,101,32)[:,:,:,:87]
    mask = (torch.arange(87)[None] <= torch.arange(87-rows,87)[:,None])[None,None]
    expected = torch.nn.functional.scaled_dot_product_attention(
        q,k.repeat_interleave(group,1),v.repeat_interleave(group,1),attn_mask=mask,scale=.15)
    actual = grouped_read(q, k, v, mask, .15).transpose(1,2)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    if rows > 1:
        with pytest.raises(ValueError):
            grouped_read(q, k, v, None, .15)


def test_readout_validates_placement_before_writing_any_layer():
    from .runner import Context

    ids = torch.tensor([12, 23, 34, 45])
    for kernel, cfg in (("bad", CFG), ("grouped", CFG), ("grouped", None),
                        ("split", replace(CFG, fused=True))):
        ctx = Context(model(), 120, cfg)
        ctx.readout, ctx.read_kernel = True, kernel
        with pytest.raises(ValueError):
            ctx.step(ids)
        assert ctx.offset == 0 and not ctx.cache
    m = model()
    expected = m(ids[None], use_cache=False).logits[0, -1]
    ctx = Context(m, 120, replace(CFG, fused=True))
    ctx.readout, ctx.read_kernel = True, "grouped"
    torch.testing.assert_close(ctx.step(ids, logits=True), expected, atol=1e-5, rtol=1e-5)
