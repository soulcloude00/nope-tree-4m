"""Official NVIDIA/RULER 13-Task Benchmark (Dense vs NoPE-Tree) on Modal H200.

Clones https://github.com/NVIDIA/RULER, downloads its official Paul Graham essay
and QA datasets, generates official RULER tasks using NVIDIA's own `prepare.py`,
and evaluates Dense Qwen3.5-4B vs NoPE-Tree (λ=0.10) with NVIDIA's official
scoring functions.

Saves results to `/checkpoints/qwen35-4b-hssa-4m/official_ruler.json`.
"""
from pathlib import Path

import modal

root = Path(__file__).resolve().parent

BASE_ID = "Qwen/Qwen3.5-4B"

app = modal.App("nope-tree-official-ruler")
hf_cache = modal.Volume.from_name("hssa-hf-cache", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("hssa-checkpoints", create_if_missing=True)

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
    .add_local_file(root / "hssa_core.py", "/root/hssa_core.py")
    .add_local_file(root / "qwen35_hssa.py", "/root/qwen35_hssa.py")
)

RULER_13_TASKS = [
    "niah_single_1",
    "niah_single_2",
    "niah_single_3",
    "niah_multikey_1",
    "niah_multikey_2",
    "niah_multikey_3",
    "niah_multivalue",
    "niah_multiquery",
    "vt",
    "cwe",
    "fwe",
    "qa_1",
    "qa_2",
]


@app.function(
    image=image,
    gpu="H200",
    volumes={"/cache": hf_cache, "/checkpoints": ckpt_vol},
    timeout=5400,
)
def run_official_ruler(lengths: list[int] = [32768, 131072], num_samples: int = 10):
    import json
    import os
    import subprocess
    import sys
    import time
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from hssa_core import HSSAConfig
    from qwen35_hssa import patch_qwen35_with_hssa, set_hssa_enabled

    sys.path.insert(0, "/opt/RULER/scripts/eval/synthetic")
    from constants import string_match_all, string_match_part

    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # 1. Generate official RULER JSONL data for each length & task
    data_root = "/tmp/ruler_data"
    os.makedirs(data_root, exist_ok=True)
    for seq_len in lengths:
        save_dir = os.path.join(data_root, str(seq_len))
        os.makedirs(save_dir, exist_ok=True)
        for task in RULER_13_TASKS:
            task_dir = os.path.join(save_dir, task)
            os.makedirs(task_dir, exist_ok=True)
            cmd = [
                "python", "/opt/RULER/scripts/data/prepare.py",
                "--save_dir", task_dir,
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
            r = subprocess.run(cmd, cwd="/opt/RULER/scripts/data", capture_output=True, text=True)
            if r.returncode != 0 or "Error output:" in r.stdout:
                print(f"WARN prepare {task}@{seq_len}:\n{r.stdout[-600:]}\n{r.stderr[-300:]}", flush=True)
        found = list(os.walk(save_dir))
        n_jsonl = sum(1 for _, _, fs in found for fn in fs if fn.endswith(".jsonl"))
        print(f"Generated official RULER 13 tasks @ {seq_len:,d} ({n_jsonl} jsonl files)", flush=True)

    # 2. Load Qwen3.5-4B (native 262K RoPE — no YaRN distortion needed for 32K/128K!)
    cfg = AutoConfig.from_pretrained(BASE_ID)
    tok = AutoTokenizer.from_pretrained(BASE_ID)
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, config=cfg, dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    from qwen35_hssa import cached_forward
    forward = cached_forward(model)

    hssa_cfg = HSSAConfig(
        strict_causal=False,  # preserve the historical control
        block_size=64,
        q_block_size=32,
        branch_factor=16,
        top_k_blocks=64,
        beam_width=64,
        min_root_nodes=65536,
        radius_weight=0.10,
        local_window_blocks=16,
        sink_blocks=1,
        routing_mode="nope",
        nope_start_dim=64,
        dense_fallback_len=2048,
    )
    patch_qwen35_with_hssa(model, hssa_cfg)

    def generate_one(prompt: str, max_new: int = 64) -> str:
        # Apply Qwen3.5 chat template (with thinking off) so Qwen3.5-4B answers directly
        chat_txt = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ids = tok.encode(chat_txt, add_special_tokens=False)
        x = torch.tensor([ids], dtype=torch.long, device=device)
        L = x.shape[1]
        with torch.inference_mode():
            cache = None
            for s0 in range(0, L - 1, 16384):
                s1 = min(s0 + 16384, L - 1)
                out = forward(input_ids=x[:, s0:s1], cache=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                del out
            out = forward(input_ids=x[:, -1:], cache=cache, use_cache=True, logits_to_keep=1)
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

    def score_task(task: str, preds: list[str], refs: list[list[str]]) -> float:
        # Official NVIDIA/RULER evaluators: string_match_part for qa_*, string_match_all for all others
        fn = string_match_part if task.startswith("qa") else string_match_all
        return float(fn(preds, refs))

    results = {}
    for seq_len in lengths:
        results[str(seq_len)] = {}
        print(f"\n================ OFFICIAL NVIDIA/RULER @ {seq_len:,d} TOKENS ================", flush=True)
        for mode_name, use_hssa in [("Dense", False), ("NoPE-Tree", True)]:
            set_hssa_enabled(model, use_hssa)
            task_scores = {}
            t0 = time.perf_counter()
            for task in RULER_13_TASKS:
                from pathlib import Path
                cands = list(Path(data_root, str(seq_len), task).rglob("*.jsonl"))
                if not cands:
                    continue
                fpath = str(cands[0])
                with open(fpath) as f:
                    rows = [json.loads(line) for line in f]
                max_new = 128 if task in ("cwe", "fwe", "vt") else 64
                preds, refs = [], []
                for row in rows:
                    preds.append(generate_one(row["input"], max_new=max_new))
                    refs.append(row["outputs"])
                sc = score_task(task, preds, refs)
                task_scores[task] = round(sc, 2)
                print(f"  [{mode_name:9s} @ {seq_len:6,d}] {task:16s}: {sc:6.2f}%", flush=True)
            avg = round(sum(task_scores.values()) / max(1, len(task_scores)), 2)
            dt = round(time.perf_counter() - t0, 1)
            print(f"  >>> [{mode_name:9s} @ {seq_len:6,d}] OFFICIAL 13-TASK AVG = {avg:6.2f}%  ({dt}s)", flush=True)
            results[str(seq_len)][mode_name] = {"avg": avg, "time_s": dt, "tasks": task_scores}

    out_path = "/checkpoints/qwen35-4b-hssa-4m/official_ruler.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)
    ckpt_vol.commit()
    print(f"\nSaved official NVIDIA/RULER results to {out_path}", flush=True)


@app.local_entrypoint()
def main():
    run_official_ruler.remote()
