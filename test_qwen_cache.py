"""A real small Qwen decoder must carry both recurrent and attention state across calls."""
import pytest
import torch
from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

from hssa_core import HSSAConfig
from qwen35_hssa import HSSAFp8KVBuffer, cached_forward, dense_chunk, patch_qwen35_with_hssa
from qwen_pipeline import Pipeline, schedule


def tiny_model(pairs=1):
    torch.manual_seed(8)
    cfg = Qwen3_5TextConfig(
        vocab_size=97, hidden_size=64, intermediate_size=96, num_hidden_layers=2*pairs,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        linear_key_head_dim=16, linear_value_head_dim=16, linear_num_key_heads=2,
        linear_num_value_heads=2, layer_types=["linear_attention", "full_attention"]*pairs,
        rope_parameters={"rope_type": "default", "rope_theta": 10000., "partial_rotary_factor": .25})
    return Qwen3_5ForCausalLM(cfg).eval()


@torch.inference_mode()
def test_incremental_matches_single_call():
    m = tiny_model()
    tokens = torch.randint(0, 97, (1, 35))
    ref = m(tokens, use_cache=False).logits
    assert patch_qwen35_with_hssa(m, HSSAConfig(strict_causal=True)) == [1]
    forward = cached_forward(m)
    cache = None
    for lo, hi in [(0, 18), (18, 32), (32, 33), (33, 35)]:
        out = forward(tokens[:, lo:hi], cache=cache, use_cache=True)
        cache = out.past_key_values
        assert cache.get_seq_length() == hi
        torch.testing.assert_close(out.logits, ref[:, lo:hi], rtol=.001, atol=1e-4)


def test_schedule_preserves_dependencies():
    for chunks in (1, 2, 5, 123):
        for stages in (1, 2, 3, 5):
            next_id = [0] * stages
            for rank, idx in schedule(chunks, stages):
                assert next_id[rank] == idx
                if rank:
                    assert next_id[rank-1] == idx + 1
                next_id[rank] += 1
            assert next_id == [chunks] * stages


@pytest.mark.parametrize("rows", [1, 7, 71])
def test_dense_chunk_is_lower_right(rows):
    q = torch.randn(1, 4, rows, 16)
    k, v = torch.randn(2, 1, 2, 71, 16)
    mask = torch.arange(71)[None] <= torch.arange(71-rows, 71)[:, None]
    ref = torch.nn.functional.scaled_dot_product_attention(
        q, k.repeat_interleave(2, 1), v.repeat_interleave(2, 1), attn_mask=mask)
    torch.testing.assert_close(dense_chunk(q, k, v, 0.25), ref)


def test_bf16_dense_cache_skips_index_and_does_not_clip():
    buf = HSSAFp8KVBuffer(90, 2, 16, 8, 4, torch.device("cpu"), dtype=torch.bfloat16)
    k, v = (torch.randn(2, 1, 2, 75, 16)*500).bfloat16()
    for start, end in [(0, 20), (20, 75)]:
        keys, vals, tree = buf.append(k[:, :, start:end], v[:, :, start:end], index=False)
        assert tree is None and buf.seq_len == end
        torch.testing.assert_close(keys, k[:, :, :end], atol=0, rtol=0)
        torch.testing.assert_close(vals, v[:, :, :end], atol=0, rtol=0)
    buf.reset()
    assert buf.append(k, v)[2] is not None


@pytest.mark.parametrize("cuts", [[], [3], [1, 4]])
@torch.inference_mode()
def test_pipeline_matches_decoder_and_resets(cuts):
    m = tiny_model(pairs=3)
    tokens = torch.randint(0, 97, (1, 43))
    ref = m(tokens, use_cache=False).logits
    patch_qwen35_with_hssa(m, HSSAConfig(strict_causal=True))
    stream = Pipeline(m, cuts, ["cpu"] * (len(cuts)+1))
    for lo, hi, chunk in [(0, 37, 13), (37, 42, 1), (42, 43, 1)]:
        logits = stream.forward(tokens[:, lo:hi], chunk=chunk)
        torch.testing.assert_close(logits, ref[:, hi-1], rtol=.001, atol=1e-4)
        assert stream.offsets == [hi] * (len(cuts)+1)
    stream.reset()
    torch.testing.assert_close(stream.forward(tokens[:, :5]), ref[:, 4], rtol=.001, atol=1e-4)
