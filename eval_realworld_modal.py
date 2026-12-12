"""Final Publication-Grade Real-World Benchmark Suite on Modal H200.

Evaluates zero-shot Qwen3.5-4B + NoPE-Box/NoPE-Tree (routing_mode='nope', lambda=0.10, 64-tok leaves):
  1. Real WikiText-103 Test Perplexity (16K & 32K): Dense vs NoPE-Tree (λ=0.10)
  2. Real-World LongBench v2 (THUDM/LongBench-v2, 24 real docs): Dense vs NoPE-Tree (λ=0.10)
  3. Head-to-Head 1M-Token Real WikiText-103 Prose Baselines (n=3 seeds):
     - Quest-Style RoPE Box (full dims, λ=1.0)
     - 4-Level Deep Tree (min_root_nodes=64, full dims, λ=1.0)
     - NoPE-Tree (Ours: NoPE dims, λ=0.10, 64-tok leaves)
  4. Multi-Seed Real WikiText-103 Prose @ 262K & 1M (n=3 seeds each):
     - MK-NIAH-3, RULER-VT-3hop, Cross-File Code Reasoning

Saves JSON to `/checkpoints/qwen35-4b-hssa-4m/realworld_final.json`.
"""
from pathlib import Path

import modal

root = Path(__file__).resolve().parent

BASE_ID = "Qwen/Qwen3.5-4B"

app = modal.App("nope-tree-final-bench")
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
    .add_local_file(root / "history_index.py", "/root/history_index.py")
    .add_local_file(root / "lexical_pages.py", "/root/lexical_pages.py")
    .add_local_file(root / "long_probe.py", "/root/long_probe.py")
    .add_local_file(root / "qwen_readout.py", "/root/qwen_readout.py")
    .add_local_file(root / "qwen_kernels.py", "/root/qwen_kernels.py")
    .add_local_file(root / "incremental_tree.py", "/root/incremental_tree.py")
    .add_local_file(root / "hssa_core.py", "/root/hssa_core.py")
    .add_local_file(root / "qwen35_hssa.py", "/root/qwen35_hssa.py")
)


@app.function(
    image=image,
    gpu="H200",
    volumes={"/cache": hf_cache, "/checkpoints": ckpt_vol},
    timeout=3600,
)
def run_final_bench():
    import json
    import math
    import random
    import re
    import time
    import torch
    import torch.nn.functional as F
    from datasets import load_dataset
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from hssa_core import HSSAConfig
    from qwen35_hssa import (
        enable_fp8_kv_cache,
        get_qwen35_layers,
        patch_qwen35_with_hssa,
        reset_fp8_kv_cache,
        set_hssa_enabled,
    )

    device = torch.device("cuda")
    dtype = torch.bfloat16
    rng = random.Random(2026)
    print(f"GPU: {torch.cuda.get_device_name(0)}, VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    cfg = AutoConfig.from_pretrained(BASE_ID)
    text_cfg = getattr(cfg, "text_config", cfg)
    if hasattr(text_cfg, "rope_parameters") and isinstance(text_cfg.rope_parameters, dict):
        text_cfg.rope_parameters["rope_type"] = "yarn"
        text_cfg.rope_parameters["factor"] = 4.0
        text_cfg.rope_parameters["original_max_position_embeddings"] = 262144
    text_cfg.max_position_embeddings = 1048576

    tok = AutoTokenizer.from_pretrained(BASE_ID)
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, config=cfg, dtype=dtype, device_map={"": 0})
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
        min_root_nodes=65536,  # Direct 64-token NoPE leaf scoring (no 1024-tok dilution on diverse prose!)
        radius_weight=0.10,    # Damped bounding-box score: q·k_mid + 0.10 * |q|·k_rad
        local_window_blocks=16,
        sink_blocks=1,
        routing_mode="nope",
        nope_start_dim=64,
        dense_fallback_len=2048,
    )
    patched = patch_qwen35_with_hssa(model, hssa_cfg)
    layers = get_qwen35_layers(model)

    report = {"wikitext_ppl": [], "longbench_v2": {}, "baselines_1m": [], "real_prose_multiseed": []}

    # =========================================================================
    # 1. Real WikiText-103 Test Perplexity (16K & 32K)
    # =========================================================================
    print("\n=== 1. Real WikiText-103 Test Perplexity (Dense vs NoPE-Tree λ=0.10) ===", flush=True)
    wt_test = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    wt_ids = tok.encode("\n\n".join(r["text"] for r in wt_test if r["text"].strip()), add_special_tokens=False)
    for plen in [16384, 32768]:
        inp = torch.tensor([wt_ids[:plen]], dtype=torch.long, device=device)
        for mname, flag in [("Dense", False), ("NoPE-Tree (λ=0.10)", True)]:
            set_hssa_enabled(model, flag)
            with torch.inference_mode():
                logits = model(inp, use_cache=False).logits
                loss = F.cross_entropy(logits[:, :-1, :].float().reshape(-1, logits.size(-1)), inp[:, 1:].reshape(-1))
                ppl = math.exp(loss.item())
            print(f"  [WikiText-103 {plen:5d}] {mname:18s} | NLL={loss.item():.4f} | PPL={ppl:.3f}", flush=True)
            report["wikitext_ppl"].append({"seq_len": plen, "mode": mname, "nll": round(loss.item(), 4), "ppl": round(ppl, 3)})
            del logits
            torch.cuda.empty_cache()

    # =========================================================================
    # 2. Real-World LongBench v2 (24 real documents, Dense vs NoPE-Tree λ=0.10)
    # =========================================================================
    print("\n=== 2. Real-World LongBench v2 (24 Real Documents) ===", flush=True)
    lb = load_dataset("THUDM/LongBench-v2", split="train")
    lb_items = [x for x in lb if 20_000 <= len(x["context"]) <= 350_000][:24]

    def eval_longbench(use_hssa: bool):
        set_hssa_enabled(model, use_hssa)
        ok = 0
        lens = []
        t0 = time.perf_counter()
        for item in lb_items:
            prompt = (
                f"{item['context']}\n\nQuestion: {item['question']}\n"
                f"A. {item['choice_A']}\nB. {item['choice_B']}\nC. {item['choice_C']}\nD. {item['choice_D']}\n\n"
                f"Answer with ONLY the single letter (A, B, C, or D)."
            )
            txt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tok.encode(txt, add_special_tokens=False)[:131072]
            lens.append(len(ids))
            x = torch.tensor([ids], dtype=torch.long, device=device)
            with torch.inference_mode():
                cache = None
                L = x.shape[1]
                for s0 in range(0, L - 1, 16384):
                    s1 = min(s0 + 16384, L - 1)
                    out = forward(input_ids=x[:, s0:s1], cache=cache, use_cache=True, logits_to_keep=1)
                    cache = out.past_key_values
                    del out
                out = forward(input_ids=x[:, -1:], cache=cache, use_cache=True, logits_to_keep=1)
                gen = [out.logits[:, -1, :].argmax(dim=-1).item()]
                cache = out.past_key_values
                for _ in range(5):
                    out = forward(input_ids=torch.tensor([[gen[-1]]], device=device), cache=cache, use_cache=True, logits_to_keep=1)
                    cache = out.past_key_values
                    tid = out.logits[:, -1, :].argmax(dim=-1).item()
                    if tid == tok.eos_token_id:
                        break
                    gen.append(tid)
                del cache, out
            ans = tok.decode(gen, skip_special_tokens=True).strip()
            m = re.search(r"\b([ABCD])\b", ans.upper())
            pred = m.group(1) if m else (ans[:1].upper() if ans else "?")
            if pred == item["answer"].strip().upper():
                ok += 1
            torch.cuda.empty_cache()
        dt = time.perf_counter() - t0
        return {"correct": ok, "total": len(lb_items), "acc_pct": round(100.0 * ok / len(lb_items), 1), "avg_tokens": int(sum(lens) / len(lens)), "time_s": round(dt, 1)}

    lb_d = eval_longbench(False)
    print(f"  [LongBench-v2] Dense            | {lb_d['correct']}/{lb_d['total']} ({lb_d['acc_pct']}%) | avg_toks={lb_d['avg_tokens']:,} | {lb_d['time_s']}s", flush=True)
    lb_s = eval_longbench(True)
    print(f"  [LongBench-v2] NoPE-Tree (0.10) | {lb_s['correct']}/{lb_s['total']} ({lb_s['acc_pct']}%) | avg_toks={lb_s['avg_tokens']:,} | {lb_s['time_s']}s", flush=True)
    report["longbench_v2"] = {"dense": lb_d, "nope_tree": lb_s}

    # =========================================================================
    # 3. Real WikiText-103 1M-Token Head-to-Head Baselines + Multi-Seed 262K/1M
    # =========================================================================
    set_hssa_enabled(model, True)
    enable_fp8_kv_cache(model, max_len=1048576, device=device)
    first_buf = layers[patched[0]].self_attn.fp8_kv

    wt_train = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:20000]")
    real_prose = tok.encode("\n\n".join(r["text"] for r in wt_train if len(r["text"].strip()) > 80), add_special_tokens=False)
    prefix = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    suffix = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    words = ["ORBIT", "QUARTZ", "COBALT", "PRISM", "NOVA", "VORTEX", "PULSE", "ZENITH", "AMBER", "CIPHER"]

    def set_cfg(rmode: str, mroot: int, lam: float):
        for idx in patched:
            attn = layers[idx].self_attn
            attn.hssa_cfg.routing_mode = rmode
            attn.hssa_cfg.min_root_nodes = mroot
            attn.hssa_cfg.radius_weight = lam
            attn.fp8_kv.min_root_nodes = mroot

    def run_prose_query(target_len: int, inserts: list[tuple[float, str]], q_txt: str):
        reset_fp8_kv_cache(model)
        q_ids = tok.encode(q_txt, add_special_tokens=False)
        ins_toks = [(d, tok.encode(t, add_special_tokens=False)) for d, t in inserts]
        n_fill = target_len - len(prefix) - len(q_ids) - len(suffix) - sum(len(t) for _, t in ins_toks)
        off = rng.randint(0, max(0, len(real_prose) - 10000))
        rolled = real_prose[off:] + real_prose[:off]
        hay = (rolled * ((n_fill // len(rolled)) + 1))[:n_fill]
        for d, it in sorted(ins_toks, key=lambda x: x[0], reverse=True):
            pos = int(len(hay) * d)
            hay[pos:pos] = it
        x = torch.tensor([prefix + hay + q_ids + suffix], dtype=torch.long, device=device)
        L = x.shape[1]
        cache = None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            for s0 in range(0, L - 1, 32768):
                s1 = min(s0 + 32768, L - 1)
                cpos = torch.arange(s0, s1, device=device, dtype=torch.long)
                out = forward(input_ids=x[:, s0:s1], cache_position=cpos, cache=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                cache.get_seq_length = lambda *args, **kwargs: first_buf.seq_len
                del out
            tp = time.perf_counter() - t0
            nt = x[:, -1:]
            cp = L - 1
            gen = []
            for _ in range(56):
                out = forward(input_ids=nt, cache_position=torch.tensor([cp], device=device), cache=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                nt = out.logits[:, -1:, :].argmax(dim=-1)
                tid = nt.item()
                cp += 1
                if tid == tok.eos_token_id:
                    break
                gen.append(tid)
                del out
        torch.cuda.synchronize()
        del cache, x
        torch.cuda.empty_cache()
        return tok.decode(gen, skip_special_tokens=True).strip(), round(tp, 2)

    print("\n=== 3. Head-to-Head 1,000,000-Token Real WikiText-103 Prose Baselines (n=3) ===", flush=True)
    for bname, rmode, mroot, lam in [
        ("Quest-Style Flat RoPE Box (λ=1.0)", "full", 65536, 1.0),
        ("4-Level Deep RoPE Tree (λ=1.0)", "full", 64, 1.0),
        ("NoPE-Tree Leaf (Ours, NoPE λ=0.10)", "nope", 65536, 0.10),
    ]:
        set_cfg(rmode, mroot, lam)
        scs, ts = [], []
        for _ in range(3):
            v1, v2, v3 = [f"{rng.choice(words)}-{rng.randint(1000,9999)}" for _ in range(3)]
            ds = sorted([rng.uniform(0.10, 0.25), rng.uniform(0.42, 0.58), rng.uniform(0.75, 0.90)])
            ans, tp = run_prose_query(
                1_000_000,
                [
                    (ds[0], f"\n[VAULT RECORD] KEY_ALPHA = {v1}\n"),
                    (ds[1], f"\n[VAULT RECORD] KEY_BETA = {v2}\n"),
                    (ds[2], f"\n[VAULT RECORD] KEY_GAMMA = {v3}\n"),
                ],
                "\n\nRetrieve the exact values for KEY_ALPHA, KEY_BETA, and KEY_GAMMA from the document above.",
            )
            scs.append(sum(v in ans for v in (v1, v2, v3)) / 3.0)
            ts.append(tp)
        acc = 100.0 * sum(scs) / len(scs)
        print(f"  [{bname:36s}] 1M Real-Prose MK-NIAH-3 | acc={acc:5.1f}% | avg_prefill={sum(ts)/len(ts):5.2f}s", flush=True)
        report["baselines_1m"].append({"method": bname, "acc_pct": round(acc, 1), "avg_prefill_s": round(sum(ts)/len(ts), 2), "trials": scs})

    # 4. Multi-seed 262K & 1M on Real WikiText-103 Prose (MK-NIAH-3, RULER-VT-3hop, Code-Trace)
    print("\n=== 4. Multi-Seed Real WikiText-103 Prose @ 262K & 1M (NoPE-Tree λ=0.10, n=3) ===", flush=True)
    set_cfg("nope", 65536, 0.10)
    for ctx_len in [262_144, 1_000_000]:
        mk_s, vt_s, cd_s, ts = [], [], [], []
        for _ in range(3):
            v1, v2, v3 = [f"{rng.choice(words)}-{rng.randint(1000,9999)}" for _ in range(3)]
            ds = sorted([rng.uniform(0.10, 0.25), rng.uniform(0.42, 0.58), rng.uniform(0.75, 0.90)])
            ans, tp = run_prose_query(ctx_len, [(ds[0], f"\n[VAULT RECORD] KEY_ALPHA = {v1}\n"), (ds[1], f"\n[VAULT RECORD] KEY_BETA = {v2}\n"), (ds[2], f"\n[VAULT RECORD] KEY_GAMMA = {v3}\n")], "\n\nRetrieve the exact values for KEY_ALPHA, KEY_BETA, and KEY_GAMMA from the document above.")
            mk_s.append(sum(v in ans for v in (v1, v2, v3)) / 3.0); ts.append(tp)

            code = f"{rng.choice(words)}-{rng.randint(1000,9999)}"
            n1, n2, n3 = f"VAR_{rng.randint(100,399)}", f"VAR_{rng.randint(400,699)}", f"VAR_{rng.randint(700,999)}"
            ans, tp = run_prose_query(ctx_len, [(ds[0], f"\n[ASSIGN] {n1} = {code}\n"), (ds[1], f"\n[ASSIGN] {n2} = {n1}\n"), (ds[2], f"\n[ASSIGN] {n3} = {n2}\n")], f"\n\nTrace the chain of assignments above. What is the resolved value of {n3}?")
            vt_s.append(1.0 if code in ans else 0.0); ts.append(tp)

            b, m, o = rng.randint(12, 85), rng.randint(2, 9), rng.randint(5, 40)
            ans, tp = run_prose_query(ctx_len, [(ds[0], f"\n# file: config_billing.py\nBASE_RATE_BILLING = {b}\n"), (ds[1], f"\n# file: calc_billing.py\ndef compute_billing(x):\n    return x * {m} + {o}\n"), (ds[2], "\n# file: endpoint_billing.py\ndef run_billing():\n    return compute_billing(BASE_RATE_BILLING)\n")], "\n\nAcross the files above, what integer value does run_billing() return?")
            cd_s.append(1.0 if str(b * m + o) in ans else 0.0); ts.append(tp)

        row = {
            "ctx": ctx_len, "n_trials": 3,
            "mk_niah_pct": round(100 * sum(mk_s) / 3, 1),
            "ruler_vt_pct": round(100 * sum(vt_s) / 3, 1),
            "code_trace_pct": round(100 * sum(cd_s) / 3, 1),
            "avg_prefill_s": round(sum(ts) / len(ts), 2),
        }
        print(f"  [ctx={ctx_len:9,d}] MK-NIAH-3={row['mk_niah_pct']:5.1f}% | RULER-VT={row['ruler_vt_pct']:5.1f}% | Code-Trace={row['code_trace_pct']:5.1f}% | avg_prefill={row['avg_prefill_s']}s", flush=True)
        report["real_prose_multiseed"].append(row)

    out_json = "/checkpoints/qwen35-4b-hssa-4m/realworld_final.json"
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)
    ckpt_vol.commit()
    print(f"\nSaved {out_json}", flush=True)


@app.local_entrypoint()
def main():
    run_final_bench.remote()


@app.function(image=image, gpu="H200", volumes={"/cache": hf_cache}, timeout=14400, memory=32768)
def longbench(length: int = 131072, start: int = 0, count: int = 503, forced: bool = False):
    """Evaluate all rows in order with a declared head-tail cap. Save no document content."""
    import json
    from urllib.request import urlopen
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from hssa_core import HSSAConfig
    from long_probe import direct_answer, direct_ids, letter_ids
    from qwen35_hssa import patch_qwen35_with_hssa
    from qwen_kernels import check_kernels, fused_pointwise
    from qwen_readout import make_runner

    if not 8192 <= length <= 262144 or start < 0 or count < 1:
        raise ValueError("Invalid length or row range")
    revision = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
    with urlopen(f"https://raw.githubusercontent.com/THUDM/LongBench/{revision}/prompts/0shot.txt", timeout=40) as f:
        template = f.read().decode()
    dataset = load_dataset("THUDM/LongBench-v2", split="train")
    if start + count > len(dataset):
        raise ValueError(f"Requested rows outside dataset of size {len(dataset)}")
    torch.manual_seed(11)
    tok = AutoTokenizer.from_pretrained(BASE_ID)
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, dtype=torch.bfloat16, device_map={"": 0}).eval()
    config = HSSAConfig(routing_mode="nope", top_k_blocks=64, beam_width=64)
    patched = patch_qwen35_with_hssa(model, config)
    run = make_runner(model, tok, patched, length)
    continuation = "The correct answer is (" if forced else ""
    choice_ids = torch.tensor(letter_ids(tok, continuation), device="cuda") if forced else None
    report = {"env": dict(dataset_size=len(dataset), fingerprint=dataset._fingerprint, cap=length,
              forced=forced, continuation=continuation,
              template_revision=revision, torch=torch.__version__, gpu=torch.cuda.get_device_name(),
              start=start, count=count, kernels=check_kernels(model)), "rows": []}
    print("LB_ENV", json.dumps(report["env"]), flush=True)
    with torch.inference_mode(), fused_pointwise(model):
        for i in range(start, start+count):
            row = dataset[i]
            ids, full = direct_ids(tok, template, row, length, continuation=continuation)
            x = torch.tensor([ids], device="cuda")
            result = dict(index=i, id=row["_id"], domain=row["domain"], difficulty=row["difficulty"],
                          length=row["length"], full=full, used=len(ids), expected=row["answer"].strip().upper())
            order = ["dense", "readout512"]
            if i == start:
                for method in order:
                    run(x, method, 1 if forced else 2, choice_ids=choice_ids)
            if i % 2:
                order.reverse()
            for method in order:
                text, prefill, total, n = run(x, method, 1 if forced else 128, choice_ids=choice_ids)
                answer = text if forced else direct_answer(text)
                if forced and (n != 1 or answer not in ("A","B","C","D")):
                    raise RuntimeError("Constrained answer escaped the allowed choices")
                result[method] = dict(answer=answer, correct=answer == result["expected"], generated=n,
                                      prefill_s=round(prefill, 4), total_s=round(total, 4))
            report["rows"].append(result)
            print("LB", json.dumps(result, allow_nan=False), flush=True)
    return json.dumps(report, allow_nan=False, indent=2) + "\n"


@app.function(image=image, gpu="H200", volumes={"/cache": hf_cache}, timeout=7200, memory=32768)
def prose(length: int = 1000000, seeds: str = "149,503,881", variants: str = "individual32,readout512",
          incremental: bool = False, skip_rows: int = 0):
    """Zero-shot tests over sequential WikiText-103 prose without repeating a short filler."""
    import hashlib
    import json
    import math
    import time
    from array import array

    import torch
    from datasets import load_dataset
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from hssa_core import HSSAConfig
    from long_probe import wiki_cases
    from qwen35_hssa import patch_qwen35_with_hssa
    from qwen_kernels import check_kernels, fused_pointwise
    from qwen_readout import make_runner

    choices = variants.split(",")
    if not choices or len(set(choices)) != len(choices) or set(choices) - {"individual32", "readout512", "reduced16", "focus4", "focus8", "replay", "linked"}:
        raise ValueError("Specify distinct sparse prefix methods")
    if not 262144 <= length <= 4000000:
        raise ValueError("Use 262144 to 4000000 tokens")
    tok = AutoTokenizer.from_pretrained(BASE_ID)
    corpus = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
    if not 0 <= skip_rows < len(corpus):
        raise ValueError("Invalid corpus offset")
    rows = iter(corpus.skip(skip_rows)) if skip_rows else iter(corpus)
    torch.manual_seed(11)
    cfg = AutoConfig.from_pretrained(BASE_ID)
    text = getattr(cfg, "text_config", cfg)
    factor = float(2**math.ceil(math.log2(length / 262144)))
    text.rope_parameters.update(rope_type="yarn", factor=factor, original_max_position_embeddings=262144)
    text.max_position_embeddings = max(length+256, int(262144*factor))
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, config=cfg, dtype=torch.bfloat16, device_map={"": 0}).eval()
    config = HSSAConfig(routing_mode="nope", top_k_blocks=64, beam_width=64)
    patched = patch_qwen35_with_hssa(model, config)
    run = make_runner(model, tok, patched, length, fp8=True, incremental=incremental)
    result = dict(env=dict(model=BASE_ID, gpu=torch.cuda.get_device_name(), torch=torch.__version__,
                           factor=factor, length=length, choices=choices, incremental=incremental,
                           skip_rows=skip_rows, fingerprint=corpus._fingerprint,
                           kernels=check_kernels(model)), rows=[])
    if any(x.startswith("focus") for x in choices):
        from qwen_kernels import check_hints
        result["env"]["hint_relative_l2"] = check_hints()
    with torch.inference_mode(), fused_pointwise(model):
        for r, seed in enumerate(map(int, seeds.split(","))):
            background = []
            while len(background) < length:
                s = next(rows)["text"]
                if len(s.strip()) > 80:
                    background.extend(tok.encode(s+"\n\n", add_special_tokens=False))
            for j, (kind, ids, expected, depths, question_length) in enumerate(wiki_cases(tok, length, seed, background)):
                x = torch.tensor([ids], device="cuda")
                item = dict(seed=seed, task=kind, depths=depths, expected=expected,
                            digest=hashlib.sha256(array("I", ids)).hexdigest())
                shift = (3*r+j) % len(choices)
                for method in choices[shift:] + choices[:shift]:
                    config.top_k_blocks = config.beam_width = 16 if method == "reduced16" else 64
                    bias = {"focus4": 4., "focus8": 8.}.get(method, 0.)
                    path = "readout512" if method in ("reduced16", "replay", "linked") or bias else method
                    if r == 0 and j == 0:
                        run(x[:, :65536], path, 2, lexical=bias)
                    torch.cuda.reset_peak_memory_stats()
                    prompt = x
                    extra = {}
                    if method in ("replay", "linked"):
                        from lexical_pages import replay
                        torch.cuda.synchronize()
                        before = time.perf_counter()
                        augmented, spans = replay(ids, question_length, tok, linked=method=="linked")
                        prompt = torch.tensor([augmented], device="cuda")
                        torch.cuda.synchronize()
                        extra = dict(added=len(augmented)-length, spans=spans,
                                     retrieval_s=round(time.perf_counter()-before, 4),
                                     augmented_digest=hashlib.sha256(array("I", augmented)).hexdigest())
                    answer, prefill, total, n = run(prompt, path, 56, lexical=bias)
                    item[method] = dict(exact=answer == expected, generated=n, **extra,
                                        matched=sum(a == b for a,b in zip(answer.split(), expected.split())),
                                        answer_hash=hashlib.sha256(answer.encode()).hexdigest(),
                                        prefill_s=round(prefill, 4), total_s=round(total, 4),
                                        peak_gb=round(torch.cuda.max_memory_allocated()/1e9, 3))
                print("PROSE", json.dumps(item), flush=True)
                result["rows"].append(item)
    return json.dumps(result, indent=2, allow_nan=False) + "\n"


@app.function(image=image, gpu="L40S", cpu=4, memory=98304, volumes={"/cache": hf_cache}, timeout=840)
def offloaded_chat(length: int = 4000000, seed: int = 1723):
    """Time one saved Qwen conversation. All methods share the same records and questions."""
    import hashlib
    import json
    import time
    from array import array

    import torch
    import transformers
    from datasets import load_dataset
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from history_index import WordHistory, excerpt_prompt
    from long_probe import codes, conversation_cases
    from qwen35_hssa import (OffloadedSession, dense_chunk, enable_cpu_offload_kv_cache,
                             offload_config, patch_qwen35_with_hssa)
    from qwen_kernels import full_read_fp8

    if not 131072 <= length <= 4000000:
        raise ValueError("Use 131072 to 4000000 tokens")
    torch.manual_seed(73)
    cfg = AutoConfig.from_pretrained(BASE_ID)
    text = getattr(cfg, "text_config", cfg)
    text.rope_parameters.update(rope_type="yarn", factor=16.0, original_max_position_embeddings=262144)
    text.max_position_embeddings = 4194304
    tok = AutoTokenizer.from_pretrained(BASE_ID)
    stop = {tok.eos_token_id, tok.pad_token_id}
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, config=cfg, dtype=torch.bfloat16,
                                                device_map={"": 0}).eval()
    config = offload_config()
    patched = patch_qwen35_with_hssa(model, config)
    enable_cpu_offload_kv_cache(model, length+2048, incremental=True, mapped=True)
    session = OffloadedSession(model)
    env = dict(device=torch.cuda.get_device_name(), model=BASE_ID, sha=getattr(cfg,"_commit_hash",None),
               torch=torch.__version__, transformers=transformers.__version__, layers=text.num_hidden_layers,
               patched=patched, seed=seed, history=length, chunk=session.chunk, config=vars(config),
               yarn=16, skip_rows=650000, limit=40, recent=256, width=44, passages=8,
               host_bytes=sum(b.k_cpu.nbytes+b.v_cpu.nbytes for b in session.buffers),
               index_bytes=sum(t.nbytes for b in session.buffers for t in b.incremental.levels))
    print("ENV", json.dumps(env), flush=True)
    pairs, rows = [], []

    def tensor(tokens):
        return torch.tensor([tokens], device="cuda")

    def tick():
        torch.cuda.synchronize()
        return time.perf_counter()

    def digest(tokens):
        return hashlib.sha256(array("I", tokens)).hexdigest()

    def answer(tokens, read="sparse"):
        x = tensor(tokens)
        torch.cuda.reset_peak_memory_stats()
        out, reason, first, total = session.generate(x, max_new=env["limit"], stop=stop, read=read)
        result = tok.decode(out, skip_special_tokens=True).strip()
        return result, dict(new=len(tokens), output=len(out), finish=reason, first_s=round(first,6),
                            total_s=round(total,6), peak_gb=round(torch.cuda.max_memory_allocated()/1e9,4),
                            prompt_digest=digest(tokens), answer_digest=hashlib.sha256(result.encode()).hexdigest())

    with torch.inference_mode():
        # Check alignment and FP8 scan numerics before running the long prompt.
        q = torch.randn(1, 16, 65, 256, device="cuda", dtype=torch.bfloat16)
        k, v = torch.randn(2, 1, 4, 2051, 256, device="cuda").to(torch.float8_e4m3fn)
        ref = dense_chunk(q, k, v, 1/16).float()
        scan = full_read_fp8(q, k, v, 1/16, split=512).float()
        env["scan_relative_l2"] = float((ref-scan).norm()/ref.norm())
        if not env["scan_relative_l2"] < .008:
            raise RuntimeError("FP8 scan differs from the aligned dense control")
        warm, _ = codes(tok, 32768, 11)
        session.remember(tensor(warm[:-50]))
        for read in ("sparse", "individual", "full"):
            session.generate(tensor(warm[-50:]), max_new=2, stop=stop, read=read)
        session.clear()
        for trial, code_seed in enumerate((82,311)):
            tokens, values = codes(tok, 131072, code_seed)
            expected = " ".join(map(str, values))
            for mapped in (bool(trial), not trial):
                for b in session.buffers:
                    b.mapped = mapped
                result, stats = answer(tokens)
                row = dict(seed=code_seed, mapped=mapped, exact=result == expected, expected=expected, **stats)
                pairs.append(row)
                print("PAIR", json.dumps(row), flush=True)
        for b in session.buffers:
            b.mapped = True

        source = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train")
        env["corpus"] = source._fingerprint
        it = iter(source.skip(env["skip_rows"]))
        background = []
        begin = tick()
        while len(background) < length:
            raw = next(it)["text"]
            if len(raw.strip()) > 80:
                background.extend(tok.encode(raw+"\n\n", add_special_tokens=False))
        ids, turns, (lo,hi), support = conversation_cases(
            tok, length, seed, background, alternate=True, support=True)
        del background
        env.update(tokenize_s=round(tick()-begin,5), history_digest=digest(ids))
        pos = hi-env["recent"]
        begin = tick()
        index = WordHistory(tok.decode(ids[lo:pos], skip_special_tokens=False)).prepare_symbols()
        env.update(search_index_s=round(tick()-begin,5), search_bytes=index.nbytes)
        short, replay, details = {}, {}, {}
        for task, suffix, _ in turns:
            begin = time.perf_counter()
            spans = index.nearby(tok.decode(suffix, skip_special_tokens=True), width=env["width"],
                                 count=env["passages"], references=True)
            short[task] = excerpt_prompt(tok, ids, lo, pos, suffix, index, spans, words=True)
            # Insert the exact same excerpts inside the newest user message.
            prefix = tok.encode("<|im_start|>user\n", add_special_tokens=False)
            start = next(i for i in range(len(suffix)) if suffix[i:i+len(prefix)] == prefix) + len(prefix)
            excerpts = short[task][lo:len(short[task])-len(suffix)-(len(ids)-pos)]
            replay[task] = suffix[:start]+excerpts+suffix[start:]
            details[task] = dict(search_s=round(time.perf_counter()-begin,6),
                                 covered=[any(note in index.text[a:b] for a,b in spans) for note in support[task]])
        def probe(task, suffix, expected, method):
            prompt = {"archive":short[task], "replay":replay[task]}.get(method, suffix)
            read = method if method in ("individual","full") else "sparse"
            result, stats = answer(prompt, read)
            row = dict(task=task, method=method, expected=expected, exact=result==expected,
                       normalized=result.casefold().strip(" .!")==expected.casefold(), **stats)
            rows.append(row)
            print("TURN", json.dumps(row), flush=True)

        for question in turns:
            probe(*question, "archive")
        env["evidence"] = details
        x = tensor(ids)
        torch.cuda.reset_peak_memory_stats()
        begin = tick()
        def progress(_model, _args, _output):
            seen = session.buffers[0].seq_len
            if seen % (session.chunk * 32) == 0:
                print("PREFIX", seen, round(tick()-begin,3), flush=True)
        hook = model.register_forward_hook(progress)
        try:
            session.remember(x)
        finally:
            hook.remove()
        env.update(prefill_s=round(tick()-begin,5), peak_gb=round(torch.cuda.max_memory_allocated()/1e9,4))
        print("HISTORY", json.dumps(env), flush=True)
        methods = ["sparse","individual","full","replay"]
        for i, question in enumerate(turns):
            for method in methods[i%4:]+methods[:i%4]:
                probe(*question, method)
        again = answer(turns[0][1])[1]
        if again["answer_digest"] != next(r["answer_digest"] for r in rows if r["method"]=="sparse"):
            raise RuntimeError("Shared prefix changed across answers")
        env["repeat_digest"] = again["answer_digest"]
    return json.dumps(dict(env=env, pairs=pairs, rows=rows), indent=2, allow_nan=False)+"\n"
