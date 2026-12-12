"""Cross-check host page addresses and the Qwen recurrent state on CPU."""
import pytest
import torch

from hssa_core import HSSAConfig, build_causal_tree
from qwen35_hssa import HSSACpuOffloadKVBuffer, HSSAFp8KVBuffer, dense_chunk


@pytest.mark.parametrize("incremental", [False, True])
def test_offload_irregular_writes_clipping_reuse_and_overflow(incremental):
    torch.manual_seed(74)
    cfg = HSSAConfig(strict_causal=True, block_size=4, branch_factor=3, min_root_nodes=4)
    buf = HSSACpuOffloadKVBuffer(63, 2, 16, 4, 3, "cpu", min_root_nodes=4,
                                 stream_cfg=cfg if incremental else None)
    if incremental:
        assert not hasattr(buf, "leaf_min")
    for _ in range(2):
        buf.reset()
        q, k, v = (torch.randn(1, 63, h, 16).bfloat16().transpose(1, 2) for h in (4, 2, 2))
        k[..., 22, 1] = 1000
        v[..., 22, 1] = -999
        lo = 0
        for hi in (2, 3, 4, 5, 37, 62, 63):
            part = q[:, :, lo:hi]
            got = buf.append_and_attend(part, k[:, :, lo:hi], v[:, :, lo:hi], cfg, .25)
            saved = []
            for data, host in ((k, buf.k_cpu), (v, buf.v_cpu)):
                target = data[:, :, :hi].clamp(-440, 440).to(torch.float8_e4m3fn)
                assert torch.equal(host.flatten(1, 2)[:, :hi].view(torch.uint8), target[0].view(torch.uint8))
                saved.append(target)
            torch.testing.assert_close(got, dense_chunk(part, *saved, .25), rtol=0, atol=0)
            lo = hi
        with pytest.raises(ValueError, match="overflow"):
            buf.append_and_attend(q, k, v, cfg, .25)
        assert buf.seq_len == 63


def test_compact_slots_never_alias_across_heads():
    buf = HSSACpuOffloadKVBuffer(101, 3, 16, 4, 2, "cpu")
    for bank in (buf.k_cpu, buf.v_cpu):
        bank.view(torch.uint8).random_(256)
    blocks = torch.tensor([[[[3, 23, -1], [0, 3, -1]],
                            [[0, 3, 23], [3, 23, 25]],
                            [[0, -1, -1], [0, -1, -1]]]], dtype=torch.int32)
    key, value, slots = buf._stage(blocks)
    assert torch.equal(slots < 0, blocks < 0)
    assert slots[0, 0, 0, 0] == slots[0, 0, 1, 1] != slots[0, 1, 0, 1]
    assert key.shape == (1, 3, 8*4, 16) and key.stride(1) == 0
    for source, packed in ((buf.k_cpu, key), (buf.v_cpu, value)):
        for _, h, tile, j in (blocks >= 0).nonzero().tolist():
            slot, page = slots[0, h, tile, j], blocks[0, h, tile, j]
            got = packed[0, h, slot*4:slot*4+4]
            assert torch.equal(got.view(torch.uint8), source[h, page].view(torch.uint8))
    with pytest.raises(ValueError, match="CUDA"):
        HSSACpuOffloadKVBuffer(101, 3, 16, 4, 2, "cpu", mapped=True)


def test_reference_tree_matches_rebuild_after_straddling_many_blocks():
    keys = torch.randn(1, 2, 220, 16).bfloat16()
    buf = HSSAFp8KVBuffer(220, 2, 16, 4, 3, "cpu", min_root_nodes=4)
    for lo, hi in ((0, 3), (3, 61), (61, 85), (85, 88), (88, 217), (217, 220)):
        _, _, tree = buf.append(keys[:, :, lo:hi], keys[:, :, lo:hi])
        expected = build_causal_tree(keys[:, :, :hi], 4, 3, 4)
        torch.testing.assert_close(tree, expected, atol=0, rtol=0)


def test_real_tiny_decoder_carries_both_caches_and_restarts_cleanly():
    from qwen35_hssa import (enable_cpu_offload_kv_cache, OffloadedSession,
                             patch_qwen35_with_hssa)
    from test_qwen_cache import tiny_model

    model = tiny_model(pairs=2).bfloat16()
    cfg = HSSAConfig(strict_causal=True, routing_mode="nope", nope_start_dim=4, block_size=4)
    patch_qwen35_with_hssa(model, cfg)
    enable_cpu_offload_kv_cache(model, max_len=42, incremental=True)
    prompt = torch.randint(0, 97, (1, 35))

    def run(x, chunk=12, limit=7, stop=()):
        ids, reason, first, total = OffloadedSession(model, chunk).generate(x, max_new=limit, stop=stop)
        assert 0 < first <= total
        return ids, reason

    expected, reason = run(prompt, 40)
    assert len(expected) == 7 and reason == "length"
    assert run(prompt) == (expected, "length")
    assert run(prompt, stop={expected[0]}) == ([], "stop")
    assert run(prompt[:, :1], limit=1)[1] == "length"
    assert run(prompt, 17) == (expected, "length")
    for bad in (0, -1, False, 1.5, 8):
        with pytest.raises(ValueError):
            run(prompt, limit=bad)
    with pytest.raises(ValueError):
        run(prompt[:, :0])

    session = OffloadedSession(model, chunk=12)
    session.remember(prompt[:, :23])
    first = session.generate(prompt[:, 23:], max_new=7, stop=())
    assert first[:2] == (expected, "length")
    session.generate(prompt[:, :14].flip(1), max_new=5, stop=())
    second = session.generate(prompt[:, 23:], max_new=7, stop=(), read="full")
    assert second[:2] == first[:2]
    with pytest.raises(ValueError):
        session.generate(prompt[:, 23:], max_new=8, stop=())
    run(prompt, 10)
    with pytest.raises(RuntimeError, match="replaced"):
        session.generate(prompt[:, 23:], max_new=7, stop=())
    session.clear()
    assert session.prefix is None and session.length == 0


def test_l4_paired_cache_measurements():
    import json
    from pathlib import Path
    from qwen35_hssa import offload_config
    result = json.loads((Path(__file__).parent / "results/qwen_offload_l4.json").read_text())
    env, rows = result["env"], result["rows"]
    assert env["config"] == vars(offload_config())
    assert env["host_bytes"] == 2 * env["capacity"] * 4 * 256
    leaves = (env["capacity"]+63)//64
    assert env["box_bytes"] == (leaves+(leaves+15)//16) * 4 * 192 * 2 * 2
    expected = {(kind, method, trial) for trial in range(6)
                for kind in ("prefill", "decode", "decode_4m")
                for method in ("resident", "staged", "mapped")
                if (kind, method) != ("decode_4m", "resident")}
    assert len(rows) == len(expected)
    assert {(r["kind"],r["method"],r["trial"]) for r in rows} == expected
    assert all(r["max_diff"] == 0 and r["seconds"] > 0 for r in rows)


def test_full_chat_uses_one_prefix_and_reproduces_answer_scores():
    import json
    from hashlib import sha256
    from pathlib import Path
    from qwen35_hssa import offload_config

    result = json.loads((Path(__file__).parent / "results/qwen_offloaded_chat.json").read_text())
    env, pairs, rows = (result[k] for k in ("env","pairs","rows"))
    assert env["history"] == 4000000 and env["layers"] == 32 and len(env["patched"]) == 8
    assert env["config"] == vars(offload_config())
    assert env["scan_relative_l2"] < .008
    assert env["host_bytes"] == 8 * 2 * (env["history"] + 2048) * 4 * 256
    assert len(pairs) == 4 and len(rows) == 25
    for seed in (82,311):
        a,b = [row for row in pairs if row["seed"] == seed]
        assert a["mapped"] != b["mapped"]
        assert a["new"] == b["new"] == 131072
        assert a["prompt_digest"] == b["prompt_digest"] and a["answer_digest"] == b["answer_digest"]
    for r in rows+pairs:
        assert r["exact"] == (r["answer_digest"] == sha256(r["expected"].encode()).hexdigest())
        assert 0 < r["first_s"] <= r["total_s"] and r["output"] <= env["limit"]
    for kind in ("bindings", "tracking", "update", "code", "absent"):
        group = {r["method"]:r for r in rows if r["task"] == kind}
        assert set(group) == {"sparse","full","individual","replay","archive"}
        assert len({g["expected"] for g in group.values()}) == 1
        assert len({group[m]["prompt_digest"] for m in ("sparse","individual","full")}) == 1
        assert group["replay"]["new"] > group["sparse"]["new"]
        assert len(env["evidence"][kind]["covered"]) == {"absent":0,"update":2}.get(kind,3)
        if kind == "bindings":
            assert group["sparse"]["answer_digest"] == env["repeat_digest"]
