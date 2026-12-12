"""Staged training of the eight Qwen3.5-4B global attention layers on one H200.

The 16K stage matches logits to a frozen dense teacher. The 32K, 64K and
128K stages supervise answers on four synthetic tasks. YaRN changes the
position scale. Generalization to longer inputs needs separate tests.

New runs save in qwen35-4b-hssa-strict on the hssa-checkpoints volume.
A warm start restores weights, recorded metrics and the sample generator
when available. AdamW and the learning-rate schedule restart.
"""
from pathlib import Path

import modal

root = Path(__file__).resolve().parent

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
    .add_local_file(root / "qwen_training.py", "/root/qwen_training.py")
    .add_local_file(root / "hssa_core.py", "/root/hssa_core.py")
    .add_local_file(root / "qwen35_hssa.py", "/root/qwen35_hssa.py")
)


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
    save_name: str = "qwen35-4b-hssa-strict",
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
    from qwen_training import inherited_steps, sample_task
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
        strict_causal=True,
        radius_weight=0.10,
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
    # The teacher must keep base attention even when initializing a trained student.
    teacher_attn_sd = {
        idx: {k: v.detach().cpu().clone() for k, v in layers[idx].self_attn.state_dict().items()}
        for idx in patched
    } if kl_steps else {}
    start_step, history = 0, []
    if resume_from:
        rpath = f"/checkpoints/{resume_from}"
        rckpt = torch.load(rpath, map_location="cpu", weights_only=True)
        if rckpt.get("base_model") != BASE_ID or set(map(int, rckpt["state_dict"])) != set(patched):
            raise ValueError("Unexpected base model or attention layers")
        start_step, history = inherited_steps(rckpt)
        if "sample_state" in rckpt:
            rng.setstate(rckpt["sample_state"])
        for idx, sd in rckpt["state_dict"].items():
            layers[int(idx)].self_attn.load_state_dict(sd)
        print(f"Warm start at step {start_step} with {len(history)} saved metrics. Optimizer and LR restart.")
        del rckpt
    global_step = start_step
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
                "history": history,
                "sample_state": rng.getstate(),
                "warm_start": resume_from,
                "optimizer_start_step": start_step,
                "curriculum": "permuted_bindings_v1",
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
            cur_lr = get_lr(global_step-start_step)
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
        save_ckpt("hssa_kl_16k")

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
        for s in range(1, n_steps + 1):
            global_step += 1
            cur_lr = get_lr(global_step-start_step)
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
                # Weight answer tokens 1.0, and keep 0.05 weight on trailing prompt tokens for fluency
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
            history.append({"stage": stage_name, "step": global_step, "seq_len": cur_len, "tasks": tasks_used, "loss": step_loss, "lr": cur_lr, "dt": dt})
            if s % 5 == 0 or s == 1 or s == n_steps:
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
    save_name: str = "qwen35-4b-hssa-strict",
    resume_from: str = "",
):
    run_staged_training.remote(
        kl_steps=kl_steps,
        s32k_steps=s32k_steps,
        s64k_steps=s64k_steps,
        s128k_steps=s128k_steps,
        lr=lr,
        resume_from=resume_from,
        save_name=save_name,
    )
