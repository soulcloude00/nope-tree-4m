"""Staged Long-Context Uptraining Pipeline for Qwen3.5-4B + H-SSA (4M YaRN) on Modal H200.

Trains the 8 H-SSA attention layers (293.6M params = 6.98% of model) while keeping
the 24 linear Gated DeltaNet layers and all MLPs frozen to preserve base reasoning quality.

Curriculum (SubQ-inspired):
  - Stage 1 (KL Alignment, 16K): Anchor H-SSA logits to dense teacher.
  - Stage 2 (Long-Context CPT, 32K): 4-task mix (Multi-Needle, Multi-Hop VT,
    Cross-File Code Reasoning, Log Aggregation) with YaRN factor=16.0 & NoPE routing.
  - Stage 3 (Extended CPT, 64K -> 128K): Push retrieval & reasoning across ultra-long
    distances so position-invariant NoPE routing generalizes out to 2M-4M tokens.

Saves checkpoint + JSON training log to Modal Volume `hssa-checkpoints`.

Run:
  modal run /Users/hareshk/dev/myllm/hssa/train_modal.py
"""
import modal

BASE_ID = "Qwen/Qwen3.5-4B"

app = modal.App("hssa-train-4m")
hf_cache = modal.Volume.from_name("hssa-hf-cache", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("hssa-checkpoints", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "transformers==5.26.0",
        "torch==2.15.0",
        "accelerate==1.16.0",
        "huggingface_hub",
    )
    .env({"HF_HOME": "/cache", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file("/Users/hareshk/dev/myllm/hssa/hssa_core.py", "/root/hssa_core.py")
    .add_local_file("/Users/hareshk/dev/myllm/hssa/qwen35_hssa.py", "/root/qwen35_hssa.py")
)


# ---------------------------------------------------------------------------
# 4-Task Long-Context Curriculum Generators (RULER + Code + Multi-Needle)
# ---------------------------------------------------------------------------

_FILLERS = [
    "Distributed worker node synced checkpoint metadata across regional replicas without error. ",
    "Background compaction job verified shard checksums and updated catalog timestamps. ",
    "Telemetry aggregator flushed metric buffers to cold storage during the maintenance window. ",
    "Routing daemon refreshed peer health probes and balanced ingress traffic across zones. ",
    "Quarterly supply audits confirmed balanced inventory across eastern and western depots. ",
    "Environmental monitoring stations reported steady barometric readings throughout the week. ",
    "Storage controller completed background scrubbing on volume blocks with zero parity faults. ",
    "Scheduler dispatched batch analytics jobs across idle compute pools under nominal load. ",
]

_WORDS = [
    "ORBIT", "QUARTZ", "COBALT", "PRISM", "NOVA", "VORTEX", "PULSE", "ZENITH",
    "AMBER", "CIPHER", "SOLAR", "VECTOR", "APEX", "TITAN", "FLUENT", "KINETIC",
]


def _build_haystack_with_inserts(tok, target_len: int, prefix_ids: list[int], q_ids: list[int], mid_ids: list[int], a_ids: list[int], inserts: list[tuple[float, list[int]]], rng):
    shuffled = list(_FILLERS)
    rng.shuffle(shuffled)
    unit = tok.encode("".join(shuffled), add_special_tokens=False)
    n_ins = sum(len(t) for _, t in inserts)
    n_fill = max(64, target_len - len(prefix_ids) - len(q_ids) - len(mid_ids) - len(a_ids) - n_ins)
    haystack = (unit * ((n_fill // len(unit)) + 1))[:n_fill]
    for depth, itoks in sorted(inserts, key=lambda x: x[0], reverse=True):
        pos = int(len(haystack) * depth)
        haystack[pos:pos] = itoks
    prompt = prefix_ids + haystack + q_ids + mid_ids
    full = (prompt + a_ids)[:target_len]
    return full, min(len(prompt), len(full) - 1)


def sample_task(tok, seq_len: int, rng) -> tuple[str, list[int], int]:
    prefix = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    mid = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    task_kind = rng.choice(["mk_niah", "multihop_vt", "code_trace", "agg_audit"])

    if task_kind == "mk_niah":
        n_keys = rng.randint(3, 4)
        names = [f"KEY_{chr(65 + i)}_{rng.randint(10, 99)}" for i in range(n_keys)]
        vals = [f"{rng.choice(_WORDS)}-{rng.randint(1000, 9999)}" for _ in range(n_keys)]
        depths = sorted([rng.uniform(0.05, 0.92) for _ in range(n_keys)])
        inserts = [
            (d, tok.encode(f"\n[VAULT RECORD] {k} = {v}\n", add_special_tokens=False))
            for d, k, v in zip(depths, names, vals)
        ]
        q_text = "\n\nRetrieve the exact values for " + ", ".join(names) + " from the log above."
        a_text = ", ".join(f"{k}={v}" for k, v in zip(names, vals))

    elif task_kind == "multihop_vt":
        hops = rng.randint(3, 4)
        code = f"{rng.choice(_WORDS)}-{rng.randint(1000, 9999)}"
        vnames = [f"VAR_{rng.randint(100, 999)}" for _ in range(hops)]
        facts = [f"\n[ASSIGN] {vnames[0]} = {code}\n"] + [
            f"\n[ASSIGN] {vnames[i]} = {vnames[i-1]}\n" for i in range(1, hops)
        ]
        depths = sorted([rng.uniform(0.05, 0.92) for _ in range(hops)])
        rng.shuffle(depths)  # arbitrary order!
        inserts = [(d, tok.encode(f, add_special_tokens=False)) for d, f in zip(depths, facts)]
        q_text = f"\n\nTrace the chain of assignments above. What is the resolved value of {vnames[-1]}?"
        chain = " = ".join(reversed(vnames)) + f" = {code}"
        a_text = chain

    elif task_kind == "code_trace":
        base_val = rng.randint(10, 95)
        mult = rng.randint(2, 9)
        offset = rng.randint(1, 40)
        res = base_val * mult + offset
        svc = f"svc_{rng.randint(10, 99)}"
        snippets = [
            f"\n# file: config_{svc}.py\nBASE_RATE_{svc.upper()} = {base_val}\n",
            f"\n# file: calc_{svc}.py\ndef compute_{svc}(x):\n    return x * {mult} + {offset}\n",
            f"\n# file: endpoint_{svc}.py\ndef run_{svc}():\n    return compute_{svc}(BASE_RATE_{svc.upper()})\n",
        ]
        depths = sorted([rng.uniform(0.06, 0.30), rng.uniform(0.38, 0.65), rng.uniform(0.72, 0.93)])
        inserts = [(d, tok.encode(s, add_special_tokens=False)) for d, s in zip(depths, snippets)]
        q_text = f"\n\nAcross the files above, what integer value does run_{svc}() return?"
        a_text = f"run_{svc}() calls compute_{svc}({base_val}) = {base_val} * {mult} + {offset} = {res}."

    else:  # agg_audit
        tag = f"ERR_{rng.choice(_WORDS)}_{rng.randint(10, 99)}"
        n_occ = rng.randint(3, 5)
        depths = sorted([rng.uniform(0.05, 0.92) for _ in range(n_occ)])
        node_ids = [f"node-{rng.randint(10, 99)}" for _ in range(n_occ)]
        inserts = [
            (d, tok.encode(f"\n[CRITICAL ALERT] code={tag} host={nid}\n", add_special_tokens=False))
            for d, nid in zip(depths, node_ids)
        ]
        q_text = f"\n\nHow many times did critical alert {tag} occur, and on which hosts?"
        a_text = f"{tag} occurred {n_occ} times on hosts: " + ", ".join(node_ids) + "."

    q_ids = tok.encode(q_text, add_special_tokens=False)
    a_ids = tok.encode(a_text + "<|im_end|>", add_special_tokens=False)
    full, prompt_len = _build_haystack_with_inserts(tok, seq_len, prefix, q_ids, mid, a_ids, inserts, rng)
    return task_kind, full, prompt_len


@app.function(
    image=image,
    gpu="H200",
    volumes={"/cache": hf_cache, "/checkpoints": ckpt_vol},
    timeout=7200,
)
def run_staged_training(
    kl_steps: int = 20,
    s32k_steps: int = 60,
    s64k_steps: int = 40,
    s128k_steps: int = 30,
    grad_accum: int = 2,
    lr: float = 2e-5,
    yarn_factor: float = 16.0,
    save_name: str = "qwen35-4b-hssa-4m",
    resume_from: str = "",
):
    import json
    import math
    import os
    import random
    import time
    import torch
    import torch.nn.functional as F
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from hssa_core import HSSAConfig
    from qwen35_hssa import get_qwen35_layers, patch_qwen35_with_hssa, set_hssa_enabled

    device = torch.device("cuda")
    dtype = torch.bfloat16
    rng = random.Random(2026)
    print(f"GPU: {torch.cuda.get_device_name(0)}, VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # Configure 4M YaRN (262,144 * 16 = 4,194,304)
    cfg = AutoConfig.from_pretrained(BASE_ID)
    text_cfg = getattr(cfg, "text_config", cfg)
    if hasattr(text_cfg, "rope_parameters") and isinstance(text_cfg.rope_parameters, dict):
        text_cfg.rope_parameters["rope_type"] = "yarn"
        text_cfg.rope_parameters["factor"] = yarn_factor
        text_cfg.rope_parameters["original_max_position_embeddings"] = 262144
    text_cfg.max_position_embeddings = int(262144 * yarn_factor)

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

    for p in model.parameters():
        p.requires_grad = False
    trainable_params = []
    layers = get_qwen35_layers(model)
    for idx in patched:
        for p in layers[idx].self_attn.parameters():
            p.requires_grad = True
            trainable_params.append(p)
    if resume_from:
        rpath = f"/checkpoints/{resume_from}"
        rckpt = torch.load(rpath, map_location="cpu", weights_only=False)
        for idx, sd in rckpt["state_dict"].items():
            layers[int(idx)].self_attn.load_state_dict(sd)
        print(f"Resumed H-SSA attention weights from {rpath} (step={rckpt.get('global_step')})")
    n_train = sum(p.numel() for p in trainable_params)
    print(f"Patched {len(patched)} layers | Trainable: {n_train / 1e6:.2f}M params | YaRN={yarn_factor}x (4M)")

    total_opt_steps = kl_steps + s32k_steps + s64k_steps + s128k_steps
    optimizer = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=0.01, betas=(0.9, 0.95))

    def get_lr(step_idx: int) -> float:
        warmup = min(10, max(1, total_opt_steps // 10))
        if step_idx < warmup:
            return lr * (step_idx + 1) / warmup
        prog = (step_idx - warmup) / max(1, total_opt_steps - warmup)
        return lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog)))

    history = []
    global_step = 0

    # Snapshot initial attention weights on CPU for zero-VRAM dense teacher in Stage 1
    teacher_attn_sd = {
        idx: {k: v.detach().cpu().clone() for k, v in layers[idx].self_attn.state_dict().items()}
        for idx in patched
    }

    def save_ckpt(tag: str):
        save_dir = f"/checkpoints/{save_name}"
        os.makedirs(save_dir, exist_ok=True)
        ckpt_path = os.path.join(save_dir, f"{tag}.pt")
        torch.save(
            {
                "base_model": BASE_ID,
                "patched_layers": patched,
                "hssa_cfg": hssa_cfg.__dict__,
                "yarn_factor": yarn_factor,
                "global_step": global_step,
                "state_dict": {idx: layers[idx].self_attn.state_dict() for idx in patched},
            },
            ckpt_path,
        )
        with open(os.path.join(save_dir, "train_metrics.json"), "w") as f:
            json.dump(history, f, indent=2)
        ckpt_vol.commit()
        print(f"  [CKPT] Saved {ckpt_path} (step={global_step})", flush=True)

    # -------------------------------------------------------------------------
    # Stage 1: KL-Distillation Alignment (16K)
    # -------------------------------------------------------------------------
    if kl_steps > 0:
        print(f"\n=== Stage 1: KL Alignment ({kl_steps} steps @ 16K) ===", flush=True)
        model.train()
        for s in range(1, kl_steps + 1):
            global_step += 1
            cur_lr = get_lr(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr
            t0 = time.perf_counter()
            kind, ids, _ = sample_task(tok, 16384, rng)
            x = torch.tensor([ids], dtype=torch.long, device=device)

            student_sd = {idx: {k: v.detach().clone() for k, v in layers[idx].self_attn.state_dict().items()} for idx in patched}
            for idx in patched:
                layers[idx].self_attn.load_state_dict(teacher_attn_sd[idx])
            set_hssa_enabled(model, False)
            with torch.no_grad():
                t_logits = model(x, use_cache=False, logits_to_keep=256).logits.float()

            for idx in patched:
                layers[idx].self_attn.load_state_dict(student_sd[idx])
            del student_sd
            set_hssa_enabled(model, True)

            optimizer.zero_grad(set_to_none=True)
            s_logits = model(x, use_cache=False, logits_to_keep=256).logits.float()
            kl = F.kl_div(F.log_softmax(s_logits, dim=-1), F.softmax(t_logits, dim=-1), reduction="batchmean") / s_logits.shape[1]
            kl.backward()
            gn = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item()
            optimizer.step()
            dt = time.perf_counter() - t0
            history.append({"stage": "kl_16k", "step": global_step, "task": kind, "loss": kl.item(), "lr": cur_lr, "dt": dt})
            if s % 5 == 0 or s == 1:
                print(f"  [KL 16K {s:3d}/{kl_steps}] task={kind:11s} kl={kl.item():.5f} gn={gn:.2f} lr={cur_lr:.2e} {dt:.2f}s", flush=True)
        del teacher_attn_sd

    # -------------------------------------------------------------------------
    # Stages 2-4: Staged Long-Context CPT (32K -> 64K -> 128K)
    # -------------------------------------------------------------------------
    set_hssa_enabled(model, True)
    model.train()

    stages = [
        ("cpt_32k", 32768, s32k_steps),
        ("cpt_64k", 65536, s64k_steps),
        ("cpt_128k", 131072, s128k_steps),
    ]
    for stage_name, cur_len, n_steps in stages:
        if n_steps <= 0:
            continue
        print(f"\n=== Stage {stage_name} ({n_steps} steps x accum={grad_accum} @ {cur_len:,d} tokens) ===", flush=True)
        running_loss = 0.0
        for s in range(1, n_steps + 1):
            global_step += 1
            cur_lr = get_lr(global_step)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            t0 = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            tasks_used = []
            for _ in range(grad_accum):
                kind, ids, prompt_len = sample_task(tok, cur_len, rng)
                tasks_used.append(kind)
                x = torch.tensor([ids], dtype=torch.long, device=device)
                ans_len = len(ids) - prompt_len
                # Keep answer + 64 prompt tokens so model preserves fluency + nails retrieval
                keep_k = min(len(ids), max(ans_len + 64, 128))

                logits = model(x, use_cache=False, logits_to_keep=keep_k).logits.float()
                shift_logits = logits[:, :-1, :]
                shift_labels = x[:, -keep_k + 1 :].clone()
                n_prompt_in_slice = max(0, (keep_k - 1) - ans_len)
                # Weight answer tokens 1.0, and keep 0.1 weight on trailing prompt tokens for fluency
                ce_all = F.cross_entropy(
                    shift_logits.reshape(-1, shift_logits.size(-1)),
                    shift_labels.reshape(-1),
                    reduction="none",
                )
                weights = torch.ones_like(ce_all)
                if n_prompt_in_slice > 0:
                    weights[:n_prompt_in_slice] = 0.05
                loss = (ce_all * weights).sum() / weights.sum()
                (loss / grad_accum).backward()
                step_loss += loss.item() / grad_accum
                del logits, shift_logits, ce_all, x

            gn = torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item()
            optimizer.step()
            dt = time.perf_counter() - t0
            running_loss += step_loss
            history.append({"stage": stage_name, "step": global_step, "seq_len": cur_len, "tasks": tasks_used, "loss": step_loss, "lr": cur_lr, "dt": dt})
            if s % 5 == 0 or s == 1 or s == n_steps:
                avg = running_loss / (s if s < 5 else 5)
                if s >= 5:
                    running_loss = 0.0
                print(f"  [{stage_name:8s} {s:3d}/{n_steps}] loss={step_loss:.4f} gn={gn:.2f} lr={cur_lr:.2e} {dt:.2f}s ({','.join(tasks_used)})", flush=True)
            torch.cuda.empty_cache()

        save_ckpt(f"hssa_{stage_name}")

    save_ckpt("hssa_attn")
    print(f"\nDONE! Total steps={global_step}. Final checkpoint: /checkpoints/{save_name}/hssa_attn.pt")


@app.local_entrypoint()
def main(
    kl_steps: int = 20,
    s32k_steps: int = 60,
    s64k_steps: int = 40,
    s128k_steps: int = 30,
    lr: float = 2e-5,
    resume_from: str = "",
):
    run_staged_training.remote(
        kl_steps=kl_steps,
        s32k_steps=s32k_steps,
        s64k_steps=s64k_steps,
        s128k_steps=s128k_steps,
        lr=lr,
        resume_from=resume_from,
    )
