"""KL-anchored multi-format polish for NoPE-Tree (eliminates MK-NIAH format overfitting).

Starts from a 50/50 WiSE-FT blend of base Qwen3.5-4B + hssa_attn.pt and runs
30 steps @ 32K on Modal H200 with:
  - Continuous KL-distillation anchor (0.5 * KL(dense_teacher || nope_tree))
  - Diverse prompt templates across MK-NIAH, RULER-VT, Code-Trace, and real WikiText prose
Saves `/checkpoints/qwen35-4b-hssa-4m/nope_tree_final.pt`.
"""
import modal

BASE_ID = "Qwen/Qwen3.5-4B"

app = modal.App("nope-tree-polish")
hf_cache = modal.Volume.from_name("hssa-hf-cache", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("hssa-checkpoints", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "transformers==5.26.0",
        "torch==2.15.0",
        "accelerate==1.16.0",
        "huggingface_hub",
        "datasets",
    )
    .env({"HF_HOME": "/cache", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file("/Users/hareshk/dev/myllm/hssa/hssa_core.py", "/root/hssa_core.py")
    .add_local_file("/Users/hareshk/dev/myllm/hssa/qwen35_hssa.py", "/root/qwen35_hssa.py")
)

_WORDS = [
    "ORBIT", "QUARTZ", "COBALT", "PRISM", "NOVA", "VORTEX", "PULSE", "ZENITH",
    "AMBER", "CIPHER", "SOLAR", "VECTOR", "APEX", "TITAN", "FLUENT", "KINETIC",
]
_KEY_STYLES = [
    ("KEY_ALPHA", "KEY_BETA", "KEY_GAMMA"),
    ("TOKEN_ONE", "TOKEN_TWO", "TOKEN_THREE"),
    ("CODE_NORTH", "CODE_SOUTH", "CODE_EAST"),
    ("PASS_A", "PASS_B", "PASS_C"),
]


@app.function(
    image=image,
    gpu="H200",
    volumes={"/cache": hf_cache, "/checkpoints": ckpt_vol},
    timeout=3600,
)
def polish(steps: int = 30, seq_len: int = 32768, lr: float = 8e-6):
    import os
    import random
    import time
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from hssa_core import HSSAConfig
    from qwen35_hssa import get_qwen35_layers, patch_qwen35_with_hssa, set_hssa_enabled

    device = torch.device("cuda")
    dtype = torch.bfloat16
    rng = random.Random(777)

    # Load real WikiText-103 paragraphs as natural-language haystack filler
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:4000]")
    real_paras = [r["text"].strip() for r in ds if len(r["text"].strip()) > 120]
    print(f"Loaded {len(real_paras)} real WikiText-103 paragraphs for natural-prose haystacks", flush=True)

    cfg = AutoConfig.from_pretrained(BASE_ID)
    text_cfg = getattr(cfg, "text_config", cfg)
    if hasattr(text_cfg, "rope_parameters") and isinstance(text_cfg.rope_parameters, dict):
        text_cfg.rope_parameters["rope_type"] = "yarn"
        text_cfg.rope_parameters["factor"] = 16.0
        text_cfg.rope_parameters["original_max_position_embeddings"] = 262144
    text_cfg.max_position_embeddings = 4194304

    tok = AutoTokenizer.from_pretrained(BASE_ID)
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, config=cfg, dtype=dtype, device_map={"": 0})
    model.gradient_checkpointing_enable()

    hssa_cfg = HSSAConfig(
        block_size=64,
        q_block_size=32,
        branch_factor=16,
        top_k_blocks=48,
        beam_width=48,
        min_root_nodes=4096,
        local_window_blocks=16,
        sink_blocks=1,
        routing_mode="nope",
        nope_start_dim=64,
        dense_fallback_len=2048,
    )
    patched = patch_qwen35_with_hssa(model, hssa_cfg)
    layers = get_qwen35_layers(model)

    # Snapshot pure base attention weights on CPU as frozen dense teacher
    teacher_sd = {
        idx: {k: v.detach().cpu().clone() for k, v in layers[idx].self_attn.state_dict().items()}
        for idx in patched
    }

    # Initialize student from 50/50 WiSE-FT blend of base + trained hssa_attn.pt
    prev_ckpt = torch.load("/checkpoints/qwen35-4b-hssa-4m/hssa_attn.pt", map_location="cpu", weights_only=False)
    with torch.no_grad():
        for idx, sd in prev_ckpt["state_dict"].items():
            idx = int(idx)
            cur = layers[idx].self_attn.state_dict()
            blended = {k: 0.5 * cur[k] + 0.5 * v.to(cur[k].device, dtype=cur[k].dtype) for k, v in sd.items()}
            layers[idx].self_attn.load_state_dict(blended)
    print("Initialized from 50/50 WiSE-FT blend (base + hssa_attn.pt)", flush=True)

    for p in model.parameters():
        p.requires_grad = False
    trainable = []
    for idx in patched:
        for p in layers[idx].self_attn.parameters():
            p.requires_grad = True
            trainable.append(p)

    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    prefix = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    mid = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)

    def make_real_haystack(n_tokens: int) -> list[int]:
        buf = []
        while len(buf) < n_tokens:
            p = rng.choice(real_paras)
            buf.extend(tok.encode(p + "\n\n", add_special_tokens=False))
        return buf[:n_tokens]

    def make_sample():
        kind = rng.choice(["mk_niah", "mk_niah", "multihop_vt", "code_trace"])
        if kind == "mk_niah":
            knames = list(rng.choice(_KEY_STYLES))
            vals = [f"{rng.choice(_WORDS)}-{rng.randint(1000, 9999)}" for _ in knames]
            depths = sorted([rng.uniform(0.08, 0.28), rng.uniform(0.40, 0.62), rng.uniform(0.74, 0.92)])
            inserts = [(d, tok.encode(f"\n[VAULT RECORD] {k} = {v}\n", add_special_tokens=False)) for d, k, v in zip(depths, knames, vals)]
            q_txt = f"\n\nRetrieve the exact values for {knames[0]}, {knames[1]}, and {knames[2]} from the document above."
            a_txt = f"{knames[0]}={vals[0]}, {knames[1]}={vals[1]}, {knames[2]}={vals[2]}"
        elif kind == "multihop_vt":
            code = f"{rng.choice(_WORDS)}-{rng.randint(1000, 9999)}"
            v1, v2, v3 = f"VAR_{rng.randint(100,399)}", f"VAR_{rng.randint(400,699)}", f"VAR_{rng.randint(700,999)}"
            depths = [rng.uniform(0.08, 0.28), rng.uniform(0.40, 0.62), rng.uniform(0.74, 0.92)]
            inserts = [
                (depths[0], tok.encode(f"\n[ASSIGN] {v1} = {code}\n", add_special_tokens=False)),
                (depths[1], tok.encode(f"\n[ASSIGN] {v2} = {v1}\n", add_special_tokens=False)),
                (depths[2], tok.encode(f"\n[ASSIGN] {v3} = {v2}\n", add_special_tokens=False)),
            ]
            q_txt = f"\n\nTrace the chain of assignments above. What is the resolved value of {v3}?"
            a_txt = f"{v3} = {v2} = {v1} = {code}"
        else:
            b, m, o = rng.randint(12, 88), rng.randint(2, 9), rng.randint(3, 45)
            svc = f"svc_{rng.randint(10, 99)}"
            depths = [rng.uniform(0.10, 0.28), rng.uniform(0.42, 0.62), rng.uniform(0.74, 0.90)]
            inserts = [
                (depths[0], tok.encode(f"\n# file: config_{svc}.py\nBASE_RATE_{svc.upper()} = {b}\n", add_special_tokens=False)),
                (depths[1], tok.encode(f"\n# file: calc_{svc}.py\ndef compute_{svc}(x):\n    return x * {m} + {o}\n", add_special_tokens=False)),
                (depths[2], tok.encode(f"\n# file: endpoint_{svc}.py\ndef run_{svc}():\n    return compute_{svc}(BASE_RATE_{svc.upper()})\n", add_special_tokens=False)),
            ]
            q_txt = f"\n\nAcross the files above, what integer value does run_{svc}() return?"
            a_txt = f"run_{svc}() calls compute_{svc}({b}), which returns {b} * {m} + {o} = {b*m+o}."

        q_ids = tok.encode(q_txt, add_special_tokens=False)
        a_ids = tok.encode(a_txt + "<|im_end|>", add_special_tokens=False)
        n_fill = seq_len - len(prefix) - len(q_ids) - len(mid) - len(a_ids) - sum(len(t) for _, t in inserts)
        hay = make_real_haystack(max(256, n_fill))
        for d, it in sorted(inserts, key=lambda x: x[0], reverse=True):
            pos = int(len(hay) * d)
            hay[pos:pos] = it
        prompt = prefix + hay + q_ids + mid
        full = (prompt + a_ids)[:seq_len]
        return kind, full, min(len(prompt), len(full) - 1)

    model.train()
    print(f"\n=== KL-Anchored Multi-Format Polish ({steps} steps @ {seq_len:,d} real-prose tokens) ===", flush=True)
    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        kind, ids, prompt_len = make_sample()
        x = torch.tensor([ids], dtype=torch.long, device=device)
        ans_len = len(ids) - prompt_len
        keep_k = min(len(ids), max(ans_len + 96, 160))

        # 1. Dense teacher logits on final keep_k tokens
        stud_sd = {idx: {k: v.detach().clone() for k, v in layers[idx].self_attn.state_dict().items()} for idx in patched}
        for idx in patched:
            layers[idx].self_attn.load_state_dict(teacher_sd[idx])
        set_hssa_enabled(model, False)
        with torch.no_grad():
            t_logits = model(x, use_cache=False, logits_to_keep=keep_k).logits.float()

        # 2. Restore student weights & run NoPE-Tree
        for idx in patched:
            layers[idx].self_attn.load_state_dict(stud_sd[idx])
        del stud_sd
        set_hssa_enabled(model, True)

        opt.zero_grad(set_to_none=True)
        s_logits = model(x, use_cache=False, logits_to_keep=keep_k).logits.float()

        # Answer CE + KL anchor against dense teacher
        shift_logits = s_logits[:, :-1, :]
        shift_labels = x[:, -keep_k + 1 :].clone()
        n_prompt_slice = max(0, (keep_k - 1) - ans_len)
        if n_prompt_slice > 0:
            shift_labels[:, :n_prompt_slice] = -100
        ce = F.cross_entropy(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1), ignore_index=-100)
        kl = F.kl_div(F.log_softmax(s_logits, dim=-1), F.softmax(t_logits, dim=-1), reduction="batchmean") / s_logits.shape[1]
        loss = ce + 0.5 * kl

        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()
        opt.step()
        dt = time.perf_counter() - t0
        if step % 5 == 0 or step == 1 or step == steps:
            print(f"  [Polish {step:2d}/{steps}] task={kind:11s} ce={ce.item():.4f} kl={kl.item():.4f} gn={gn:.2f} {dt:.2f}s", flush=True)
        del x, s_logits, t_logits
        torch.cuda.empty_cache()

    out_path = "/checkpoints/qwen35-4b-hssa-4m/nope_tree_final.pt"
    torch.save(
        {
            "base_model": BASE_ID,
            "patched_layers": patched,
            "hssa_cfg": hssa_cfg.__dict__,
            "yarn_factor": 16.0,
            "polish_steps": steps,
            "state_dict": {idx: layers[idx].self_attn.state_dict() for idx in patched},
        },
        out_path,
    )
    ckpt_vol.commit()
    print(f"\nSaved polished checkpoint: {out_path}", flush=True)


@app.local_entrypoint()
def main():
    polish.remote()
