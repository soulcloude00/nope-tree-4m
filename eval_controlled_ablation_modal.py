"""Controlled 5-Way Head-to-Head Official NVIDIA/RULER @ 128K Comparison on Modal H200.

Tests all 5 methods on Qwen/Qwen3.5-4B (zero-shot, native 262K RoPE) with matched
sparse budgets (64 retrieved + 16 previous local + 1 sink, plus the current block),
with both the chunked-prefill causal-mask bug and decode min_root_nodes bug FIXED:

  1. Dense (fixed causal mask)
  2. Quest-Full        (full 256 RoPE+NoPE dims, flat 64-tok boxes, λ=1.0)
  3. NoPE-Quest        (192 NoPE dims only, flat 64-tok boxes, λ=1.0)
  4. NoPE-Tree (λ=0.1) (192 NoPE dims only, 2-level tree, λ=0.10)
  5. NoPE-Centroid     (192 NoPE dims only, flat 64-tok centroids, λ=0.0)

Saves JSON to `/checkpoints/qwen35-4b-hssa-4m/controlled_ruler_128k.json`.
"""
import modal

BASE_ID = "Qwen/Qwen3.5-4B"

app = modal.App("nope-tree-controlled-ruler-128k")
hf_cache = modal.Volume.from_name("hssa-hf-cache", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("hssa-checkpoints", create_if_missing=True)

# Reuse exact same image spec as eval_official_ruler_modal.py so it starts instantly from cache
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "wget", "curl")
    .pip_install(
        "transformers==5.26.0",
        "torch==2.15.0",
        "accelerate==1.16.0",
        "huggingface_hub",
        "nltk",
        "wonderwords",
        "scipy",
        "pyyaml",
        "tqdm",
        "html2text",
        "beautifulsoup4",
        "tiktoken",
        "sentencepiece",
        "tenacity",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/NVIDIA/RULER.git /opt/RULER",
        "python -c \"import nltk; nltk.download('punkt'); nltk.download('punkt_tab')\"",
        "cd /opt/RULER/scripts/data/synthetic/json && python download_paulgraham_essay.py && bash download_qa_dataset.sh",
    )
    .env({"HF_HOME": "/cache", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file("/Users/hareshk/dev/myllm/hssa/hssa_core.py", "/root/hssa_core.py")
    .add_local_file("/Users/hareshk/dev/myllm/hssa/qwen35_hssa.py", "/root/qwen35_hssa.py")
)

RULER_TASKS = [
    "niah_single_1", "niah_single_2", "niah_single_3",
    "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
    "niah_multivalue", "niah_multiquery",
    "vt", "fwe", "qa_1", "qa_2",
]


@app.function(
    image=image,
    gpu="H200",
    volumes={"/cache": hf_cache, "/checkpoints": ckpt_vol},
    timeout=7200,
)
def run_controlled_128k(seq_len: int = 131072, num_samples: int = 10):
    import json
    import os
    import subprocess
    import sys
    import time
    from pathlib import Path
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from hssa_core import HSSAConfig
    from qwen35_hssa import get_qwen35_layers, patch_qwen35_with_hssa, set_hssa_enabled

    sys.path.insert(0, "/opt/RULER/scripts/eval/synthetic")
    from constants import string_match_all, string_match_part

    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)} | Controlled 5-Way Official NVIDIA/RULER @ {seq_len:,d}", flush=True)

    # 1. Prepare official RULER 128K tasks once
    save_dir = f"/tmp/ruler_{seq_len}"
    os.makedirs(save_dir, exist_ok=True)
    for task in RULER_TASKS:
        tdir = os.path.join(save_dir, task)
        os.makedirs(tdir, exist_ok=True)
        cmd = [
            "python", "/opt/RULER/scripts/data/prepare.py",
            "--save_dir", tdir,
            "--benchmark", "synthetic",
            "--task", task,
            "--subset", "validation",
            "--tokenizer_path", BASE_ID,
            "--tokenizer_type", "hf",
            "--max_seq_length", str(seq_len),
            "--model_template_type", "base",
            "--num_samples", str(num_samples),
            "--random_seed", "42",
        ]
        subprocess.run(cmd, cwd="/opt/RULER/scripts/data", capture_output=True, text=True)

    task_files = {}
    for task in RULER_TASKS:
        cands = list(Path(save_dir, task).rglob("*.jsonl"))
        if cands:
            with open(cands[0]) as f:
                task_files[task] = [json.loads(line) for line in f]
    print(f"Prepared {len(task_files)} official RULER tasks @ {seq_len:,d} ({num_samples} samples each)", flush=True)

    cfg = AutoConfig.from_pretrained(BASE_ID)
    tok = AutoTokenizer.from_pretrained(BASE_ID)
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, config=cfg, dtype=torch.bfloat16, device_map={"": 0})
    model.eval()

    hssa_cfg = HSSAConfig(
        block_size=64, q_block_size=32, branch_factor=16, top_k_blocks=64, beam_width=64,
        min_root_nodes=65536, radius_weight=1.0, local_window_blocks=16, sink_blocks=1,
        routing_mode="nope", nope_start_dim=64, dense_fallback_len=2048,
    )
    patched = patch_qwen35_with_hssa(model, hssa_cfg)
    layers = get_qwen35_layers(model)

    def configure(use_hssa: bool, rmode: str = "nope", mroot: int = 65536, lam: float = 1.0):
        set_hssa_enabled(model, use_hssa)
        for idx in patched:
            attn = layers[idx].self_attn
            attn.hssa_cfg.routing_mode = rmode
            attn.hssa_cfg.min_root_nodes = mroot
            attn.hssa_cfg.radius_weight = lam
            attn.reset_tree_cache()

    def generate_one(prompt: str, max_new: int = 64) -> str:
        chat_txt = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        ids = tok.encode(chat_txt, add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        L = x.shape[1]
        with torch.inference_mode():
            cache = None
            for s0 in range(0, L - 1, 16384):
                s1 = min(s0 + 16384, L - 1)
                out = model(input_ids=x[:, s0:s1], cache=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                del out
            out = model(input_ids=x[:, -1:], cache=cache, use_cache=True, logits_to_keep=1)
            gen = [out.logits[:, -1, :].argmax(dim=-1).item()]
            cache = out.past_key_values
            for _ in range(max_new - 1):
                if gen[-1] == tok.eos_token_id:
                    break
                out = model(input_ids=torch.tensor([[gen[-1]]], device=device), cache=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                gen.append(out.logits[:, -1, :].argmax(dim=-1).item())
            del cache, out
        torch.cuda.empty_cache()
        return tok.decode(gen, skip_special_tokens=True).strip()

    methods = [
        ("Dense (fixed causal)", False, "full", 65536, 1.0),
        ("Quest-Full (RoPE+NoPE, λ=1.0)", True, "full", 65536, 1.0),
        ("NoPE-Quest (NoPE only, λ=1.0)", True, "nope", 65536, 1.0),
        ("NoPE-Tree (NoPE 2-lvl, λ=0.1)", True, "nope", 4096, 0.10),
        ("NoPE-Centroid (NoPE, λ=0.0)", True, "nope", 65536, 0.0),
    ]

    results = {}
    for mname, use_hssa, rmode, mroot, lam in methods:
        configure(use_hssa, rmode, mroot, lam)
        t0 = time.perf_counter()
        tscores = {}
        print(f"\n--- {mname} @ {seq_len:,d} ---", flush=True)
        for task, rows in task_files.items():
            max_new = 128 if task in ("fwe", "vt") else 64
            preds = [generate_one(r["input"], max_new=max_new) for r in rows]
            refs = [r["outputs"] for r in rows]
            fn = string_match_part if task.startswith("qa") else string_match_all
            sc = round(float(fn(preds, refs)), 2)
            tscores[task] = sc
            print(f"  {task:16s}: {sc:6.2f}%", flush=True)
        avg = round(sum(tscores.values()) / max(1, len(tscores)), 2)
        dt = round(time.perf_counter() - t0, 1)
        print(f">>> {mname:32s} | 12-Task AVG = {avg:6.2f}% | time = {dt}s", flush=True)
        results[mname] = {"avg": avg, "time_s": dt, "tasks": tscores}

    out_path = "/checkpoints/qwen35-4b-hssa-4m/controlled_ruler_128k.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    ckpt_vol.commit()
    print(f"\nSaved controlled 5-way comparison to {out_path}", flush=True)


@app.local_entrypoint()
def main():
    run_controlled_128k.remote()
