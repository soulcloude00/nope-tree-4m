"""NVIDIA RULER experiments on Modal H200.

Use --readout --prefixed for 13 tasks with the upstream answer continuation.
The original five-way evaluation and three-way pilot omit this continuation.

Tests all 5 methods on Qwen/Qwen3.5-4B (zero-shot, native 262K RoPE) with matched
sparse budgets (64 retrieved + 16 previous local + 1 sink, plus the current block),
with both the chunked-prefill causal-mask bug and decode min_root_nodes bug FIXED:

  1. Dense (fixed causal mask)
  2. Quest-Full        (full 256 RoPE+NoPE dims, flat 64-tok boxes, λ=1.0)
  3. NoPE-Quest        (192 NoPE dims only, flat 64-tok boxes, λ=1.0)
  4. NoPE-Tree (λ=0.1) (192 NoPE dims only, flat at 128K, λ=0.10)
  5. NoPE-Centroid     (192 NoPE dims only, flat 64-tok centroids, λ=0.0)

Saves JSON to `/checkpoints/qwen35-4b-hssa-4m/controlled_ruler_128k.json`.
"""
from pathlib import Path

import modal

root = Path(__file__).resolve().parent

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
    .add_local_file(root / "incremental_tree.py", "/root/incremental_tree.py")
    .add_local_file(root / "hssa_core.py", "/root/hssa_core.py")
    .add_local_file(root / "qwen_readout.py", "/root/qwen_readout.py")
    .add_local_file(root / "qwen_kernels.py", "/root/qwen_kernels.py")
    .add_local_file(root / "qwen35_hssa.py", "/root/qwen35_hssa.py")
)

RULER_TASKS = [
    "niah_single_1", "niah_single_2", "niah_single_3",
    "niah_multikey_1", "niah_multikey_2", "niah_multikey_3",
    "niah_multivalue", "niah_multiquery",
    "vt", "fwe", "qa_1", "qa_2",
]


def resolve_words():
    """A shallow checkout without git-lfs can contain the pointer instead of the vocabulary."""
    import hashlib
    import json
    import subprocess
    from urllib.request import urlopen

    repo = Path("/opt/RULER")
    name = "scripts/data/synthetic/json/english_words.json"
    path = repo / name
    data = path.read_bytes()
    if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip()
        oid = next(line.split(":")[1] for line in data.decode().splitlines() if line.startswith("oid sha256:"))
        with urlopen(f"https://media.githubusercontent.com/media/NVIDIA/RULER/{sha}/{name}", timeout=90) as source:
            data = source.read(32*1024*1024)
        if hashlib.sha256(data).hexdigest() != oid:
            raise ValueError("Word list checksum mismatch")
        path.write_bytes(data)
    if not data.lstrip().startswith(b"{") or not isinstance(json.loads(data), dict):
        raise ValueError(f"Missing upstream word data ({len(data)} bytes, header {data[:42]!r})")


def prepare_tasks(selected, seq_len, num_samples, seed):
    import json
    import os
    import subprocess

    if "cwe" in selected:
        resolve_words()
    save_dir = f"/tmp/ruler_{seq_len}_{seed}_{num_samples}"
    os.makedirs(save_dir, exist_ok=True)
    task_files = {}
    for task in selected:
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
            "--random_seed", str(seed),
        ]
        process = subprocess.run(cmd, cwd="/opt/RULER/scripts/data", capture_output=True, text=True)
        if process.returncode or "Error output:" in process.stdout:
            raise RuntimeError(f"{task} generation failed: {process.stdout[-950:]} {process.stderr[-450:]}")
        cands = list(Path(save_dir, task).rglob("*.jsonl"))
        if len(cands) != 1:
            raise ValueError(f"Expected one validation set for {task}, got {len(cands)}")
        with open(cands[0]) as f:
            task_files[task] = [json.loads(line) for line in f]
        if len(task_files[task]) != num_samples:
            raise ValueError(f"Wrong sample count for {task}")
    print(f"Prepared {len(task_files)} official RULER tasks @ {seq_len:,d} ({num_samples} samples each)", flush=True)

    return task_files


@app.function(image=image, volumes={"/cache": hf_cache}, timeout=900)
def check_task(task: str = "cwe", seq_len: int = 131072, num_samples: int = 10, seed: int = 97):
    """Check upstream task generation without reserving a GPU."""
    import subprocess

    if task not in RULER_TASKS + ["cwe"]:
        raise ValueError("Unknown task")
    print(subprocess.check_output(["git", "rev-parse", "HEAD"], cwd="/opt/RULER", text=True))
    prepare_tasks([task], seq_len, num_samples, seed)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/cache": hf_cache, "/checkpoints": ckpt_vol},
    timeout=7200,
)
def run_controlled_128k(seq_len: int = 131072, num_samples: int = 10, audit: bool = False,
                        readout: bool = False, seed: int = 42, prefixed: bool = False, coverage: str = ""):
    import json
    import sys
    import time
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from hssa_core import HSSAConfig
    from qwen35_hssa import get_qwen35_layers, patch_qwen35_with_hssa, set_hssa_enabled

    sys.path.insert(0, "/opt/RULER/scripts/eval/synthetic")
    from constants import string_match_all, string_match_part

    device = torch.device("cuda")
    if prefixed and not readout:
        raise ValueError("Use --readout for the prefixed protocol")
    if audit and readout:
        raise ValueError("Select one experiment")
    if readout and (not 8192 <= seq_len <= 262144 or not 1 <= num_samples <= 100):
        raise ValueError("Use a native context length and 1 to 100 samples")
    label = "Readout" if readout else "Three-way audit" if audit else "Controlled five-way"
    selected = RULER_TASKS + (["cwe"] if readout else [])
    variants = ("dense", "final65", "readout512")
    if coverage:
        if not readout or not prefixed or coverage not in ("screen", "wide", "uniform", "local"):
            raise ValueError("Coverage experiments require --readout --prefixed and a known variant")
        if coverage == "screen":
            selected = ["niah_multikey_2", "niah_multivalue", "qa_1", "cwe"]
            variants = ("readout512", "wide", "uniform", "local")
        else:
            variants = ("dense", "readout512", coverage)
    print(f"GPU: {torch.cuda.get_device_name(0)} | {label} NVIDIA/RULER @ {seq_len:,d}", flush=True)

    task_files = prepare_tasks(selected, seq_len, num_samples, seed)

    cfg = AutoConfig.from_pretrained(BASE_ID)
    tok = AutoTokenizer.from_pretrained(BASE_ID)
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, config=cfg, dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    from qwen35_hssa import cached_forward
    forward = cached_forward(model)

    hssa_cfg = HSSAConfig(
        strict_causal=False,  # preserve the historical control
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

    def generate_one(prompt: str, max_new: int = 64, exact_suffix: int = 0) -> str:
        chat_txt = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False, add_generation_prompt=True, enable_thinking=False,
        )
        ids = tok.encode(chat_txt, add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        L = x.shape[1]
        with torch.inference_mode():
            cache = None
            prefix_end = L - 1 - exact_suffix
            for s0 in range(0, prefix_end, 16384):
                s1 = min(s0 + 16384, prefix_end)
                out = forward(input_ids=x[:, s0:s1], cache=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                del out
            if exact_suffix:
                # The last question tokens can attend to any past state. This
                # dense read is bounded to a fixed number of prefill rows.
                set_hssa_enabled(model, False)
            out = forward(input_ids=x[:, prefix_end:], cache=cache, use_cache=True, logits_to_keep=1)
            if exact_suffix:
                set_hssa_enabled(model, True)
            gen = [out.logits[:, -1, :].argmax(dim=-1).item()]
            cache = out.past_key_values
            for _ in range(max_new - 1):
                if gen[-1] == tok.eos_token_id:
                    break
                out = forward(input_ids=torch.tensor([[gen[-1]]], device=device), cache=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                gen.append(out.logits[:, -1, :].argmax(dim=-1).item())
            del cache, out
        torch.cuda.empty_cache()
        return tok.decode(gen, skip_special_tokens=True).strip()

    methods = [
        ("Dense (fixed causal)", False, "full", 65536, 1.0),
        ("Quest-Full (RoPE+NoPE, λ=1.0)", True, "full", 65536, 1.0),
        ("NoPE-Quest (NoPE only, λ=1.0)", True, "nope", 65536, 1.0),
        ("NoPE-Tree (flat NoPE at 128K, λ=0.1)", True, "nope", 4096, 0.10),
        ("NoPE-Centroid (NoPE, λ=0.0)", True, "nope", 65536, 0.0),
    ]

    if readout:
        from qwen_readout import benchmark_readout
        return benchmark_readout(model, tok, task_files, patched, string_match_all, string_match_part,
                                 seed, seq_len, prefixed=prefixed, variants=variants)

    if audit:
        # Fresh paired data. Never overwrite the original five-way results.
        for idx in patched:
            attn = layers[idx].self_attn
            attn.hssa_cfg.strict_causal = True
            attn.hssa_cfg.fused_children = True
            attn.hssa_cfg.heads_per_program = 2
        candidates = ("dense", "strict", "strict_final64")
        results = {name: {} for name in candidates}
        for t, (task, rows) in enumerate(task_files.items()):
            max_new = 128 if task in ("fwe", "vt") else 64
            fn = string_match_part if task.startswith("qa") else string_match_all
            for name in candidates[t % 3:] + candidates[:t % 3]:
                configure(name != "dense", "nope", 4096, 0.10)
                torch.cuda.synchronize()
                start = time.perf_counter()
                pred = [generate_one(r["input"], max_new, 64 if name == "strict_final64" else 0) for r in rows]
                torch.cuda.synchronize()
                results[name][task] = dict(score=float(fn(pred, [r["outputs"] for r in rows])),
                                           seconds=round(time.perf_counter()-start, 3))
                print("TASK", name, task, results[name][task], flush=True)
        print("AUDIT", json.dumps(dict(seq_len=seq_len, samples=num_samples, seed=seed, results=results)), flush=True)
        return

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
