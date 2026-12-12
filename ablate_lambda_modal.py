"""Fast ablation of radius_weight lambda in q·k_mid + lambda*|q|·k_rad on real WikiText-103 prose (1M) and LongBench-v2."""
from pathlib import Path

import modal

root = Path(__file__).resolve().parent

BASE_ID = "Qwen/Qwen3.5-4B"
app = modal.App("nope-tree-lambda-ablation")
hf_cache = modal.Volume.from_name("hssa-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("transformers==5.26.0", "torch==2.15.0", "accelerate==1.16.0", "huggingface_hub", "datasets")
    .env({"HF_HOME": "/cache", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file(root / "hssa_core.py", "/root/hssa_core.py")
    .add_local_file(root / "qwen35_hssa.py", "/root/qwen35_hssa.py")
)


@app.function(image=image, gpu="H200", volumes={"/cache": hf_cache}, timeout=1200)
def run_ablation():
    import re
    import torch
    from datasets import load_dataset
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
    from hssa_core import HSSAConfig
    from qwen35_hssa import enable_fp8_kv_cache, get_qwen35_layers, patch_qwen35_with_hssa, reset_fp8_kv_cache, set_hssa_enabled

    device = torch.device("cuda")
    cfg = AutoConfig.from_pretrained(BASE_ID)
    text_cfg = getattr(cfg, "text_config", cfg)
    if hasattr(text_cfg, "rope_parameters") and isinstance(text_cfg.rope_parameters, dict):
        text_cfg.rope_parameters["rope_type"] = "yarn"
        text_cfg.rope_parameters["factor"] = 4.0
        text_cfg.rope_parameters["original_max_position_embeddings"] = 262144
    text_cfg.max_position_embeddings = 1048576

    tok = AutoTokenizer.from_pretrained(BASE_ID)
    model = AutoModelForCausalLM.from_pretrained(BASE_ID, config=cfg, dtype=torch.bfloat16, device_map={"": 0})
    model.eval()
    from qwen35_hssa import cached_forward
    forward = cached_forward(model)

    hssa_cfg = HSSAConfig(
        strict_causal=False,  # preserve the historical control
        block_size=64, q_block_size=32, branch_factor=16, top_k_blocks=64, beam_width=64,
        min_root_nodes=4096, radius_weight=0.15, local_window_blocks=16, sink_blocks=1,
        routing_mode="nope", nope_start_dim=64, dense_fallback_len=2048,
    )
    patched = patch_qwen35_with_hssa(model, hssa_cfg)
    layers = get_qwen35_layers(model)

    lb = load_dataset("THUDM/LongBench-v2", split="train")
    lb_items = [x for x in lb if 20_000 <= len(x["context"]) <= 250_000][:12]

    def eval_lb(use_hssa: bool, lam: float):
        set_hssa_enabled(model, use_hssa)
        for idx in patched:
            layers[idx].self_attn.hssa_cfg.radius_weight = lam
        ok = 0
        for item in lb_items:
            prompt = (
                f"{item['context']}\n\nQuestion: {item['question']}\n"
                f"A. {item['choice_A']}\nB. {item['choice_B']}\nC. {item['choice_C']}\nD. {item['choice_D']}\n\n"
                f"Answer with ONLY the single letter (A, B, C, or D)."
            )
            txt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = tok.encode(txt, add_special_tokens=False)[:131072]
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
            pred = m.group(1) if m else ans[:1].upper()
            if pred == item["answer"].strip().upper():
                ok += 1
            torch.cuda.empty_cache()
        return ok, len(lb_items)

    print("=== LongBench-v2 (12 real docs) vs radius_weight lambda ===", flush=True)
    ok_d, tot = eval_lb(False, 1.0)
    print(f"  Dense         : {ok_d}/{tot} ({100*ok_d/tot:.1f}%)", flush=True)
    for lam in [1.0, 0.25, 0.10, 0.0]:
        ok_s, tot = eval_lb(True, lam)
        print(f"  NoPE-Tree λ={lam:<4}: {ok_s}/{tot} ({100*ok_s/tot:.1f}%)", flush=True)

    set_hssa_enabled(model, True)
    enable_fp8_kv_cache(model, max_len=1048576, device=device)
    first_buf = layers[patched[0]].self_attn.fp8_kv

    wt = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:15000]")
    prose = tok.encode("\n\n".join(r["text"] for r in wt if len(r["text"].strip()) > 80), add_special_tokens=False)
    prefix = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    suffix = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    q_ids = tok.encode("\n\nRetrieve the exact values for KEY_ALPHA, KEY_BETA, and KEY_GAMMA from the document above.", add_special_tokens=False)
    ins = [
        (0.15, tok.encode("\n[VAULT RECORD] KEY_ALPHA = ORBIT-4821\n", add_special_tokens=False)),
        (0.50, tok.encode("\n[VAULT RECORD] KEY_BETA = QUARTZ-9104\n", add_special_tokens=False)),
        (0.85, tok.encode("\n[VAULT RECORD] KEY_GAMMA = COBALT-3379\n", add_special_tokens=False)),
    ]

    print("\n=== Real WikiText-103 1,000,000-Token MK-NIAH-3 vs radius_weight lambda ===", flush=True)
    for lam in [1.0, 0.25, 0.10, 0.0]:
        for idx in patched:
            layers[idx].self_attn.hssa_cfg.radius_weight = lam
        reset_fp8_kv_cache(model)
        n_fill = 1_000_000 - len(prefix) - len(q_ids) - len(suffix) - sum(len(t) for _, t in ins)
        hay = (prose * ((n_fill // len(prose)) + 1))[:n_fill]
        for d, it in sorted(ins, key=lambda x: x[0], reverse=True):
            pos = int(len(hay) * d)
            hay[pos:pos] = it
        x = torch.tensor([prefix + hay + q_ids + suffix], dtype=torch.long, device=device)
        L = x.shape[1]
        cache = None
        with torch.inference_mode():
            for s0 in range(0, L - 1, 32768):
                s1 = min(s0 + 32768, L - 1)
                cpos = torch.arange(s0, s1, device=device, dtype=torch.long)
                out = forward(input_ids=x[:, s0:s1], cache_position=cpos, cache=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                cache.get_seq_length = lambda *args, **kwargs: first_buf.seq_len
                del out
            nt = x[:, -1:]
            cp = L - 1
            gen = []
            for _ in range(48):
                out = forward(input_ids=nt, cache_position=torch.tensor([cp], device=device), cache=cache, use_cache=True, logits_to_keep=1)
                cache = out.past_key_values
                nt = out.logits[:, -1:, :].argmax(dim=-1)
                tid = nt.item()
                cp += 1
                if tid == tok.eos_token_id:
                    break
                gen.append(tid)
                del out
        ans = tok.decode(gen, skip_special_tokens=True).strip()
        hits = [v in ans for v in ("ORBIT-4821", "QUARTZ-9104", "COBALT-3379")]
        print(f"  1M Real-Prose λ={lam:<4} | hits={sum(hits)}/3 {hits} | ans={ans!r}", flush=True)
        del cache, x
        torch.cuda.empty_cache()


@app.local_entrypoint()
def main():
    run_ablation.remote()
