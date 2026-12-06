"""Inspect Qwen/Qwen3.5-4B exact architecture and attention modules on Modal."""
import modal

BASE_ID = "Qwen/Qwen3.5-4B"

app = modal.App("hssa-inspect")
hf_cache = modal.Volume.from_name("hssa-hf-cache", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "transformers==5.26.0",
        "torch==2.15.0",
        "accelerate==1.16.0",
        "huggingface_hub",
    )
    .env({"HF_HOME": "/cache"})
)


@app.function(image=image, volumes={"/cache": hf_cache}, timeout=1800)
def inspect_model():
    import inspect
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    cfg = AutoConfig.from_pretrained(BASE_ID)
    print("=== CONFIG TYPE ===")
    print(type(cfg))
    text_cfg = getattr(cfg, "text_config", cfg)
    print("=== TEXT CONFIG ===")
    print(text_cfg)

    from huggingface_hub import snapshot_download
    path = snapshot_download(BASE_ID)
    hf_cache.commit()
    print(f"Cached model at: {path}")

    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg)

    print("\n=== LAYER TYPES ===")
    lm = getattr(model, "language_model", None) or getattr(model, "model", model)
    if hasattr(lm, "model"):
        lm = lm.model
    layers = getattr(lm, "layers", None)
    if layers is None and hasattr(model, "model") and hasattr(model.model, "language_model"):
        layers = model.model.language_model.layers
    print(f"Found {len(layers)} layers")
    seen_attn = set()
    for i, layer in enumerate(layers):
        attn_name = "self_attn" if hasattr(layer, "self_attn") else "linear_attn"
        attn = getattr(layer, attn_name, None)
        t = type(attn)
        print(f"  layer {i:2d}: {type(layer).__name__} | {attn_name}={t.__name__}")
        if t not in seen_attn and attn is not None:
            seen_attn.add(t)

    print("\n=== ATTENTION CLASS SOURCES ===")
    for t in seen_attn:
        if "Linear" not in t.__name__ and "Delta" not in t.__name__:
            print(f"\n--- {t.__module__}.{t.__name__} ---")
            print(inspect.getsource(t))

    tok = AutoTokenizer.from_pretrained(BASE_ID)
    print(f"\nTokenizer: {type(tok).__name__}, vocab_size={len(tok)}")


@app.local_entrypoint()
def main():
    inspect_model.remote()
