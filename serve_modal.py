"""Live 4M-Context H-SSA Server on Modal L40S (48 GB GPU + 96 GB Host RAM).

Uses CPU-offloaded FP8 KV cache + GPU-resident 2-level NoPE bounding-box tree
so a full 4,000,000-token context runs in ~13-16 GB GPU VRAM on a single L40S!

Includes:
  - Built-in Web Playground UI at GET /
  - OpenAI-compatible POST /v1/chat/completions
  - GET /health, GET /v1/models

Deploy:
  modal deploy /Users/hareshk/dev/myllm/hssa/serve_modal.py
"""
import modal

BASE_ID = "Qwen/Qwen3.5-4B"
CKPT_PATH = "/checkpoints/qwen35-4b-hssa-4m/hssa_attn.pt"
MAX_CONTEXT = 4_000_256
WISE_FT_ALPHA = 1.0  # Use full trained H-SSA 4M checkpoint

app = modal.App("hssa-4m-server")
hf_cache = modal.Volume.from_name("hssa-hf-cache", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("hssa-checkpoints", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "transformers==5.26.0",
        "torch==2.15.0",
        "accelerate==1.16.0",
        "huggingface_hub",
        "fastapi[standard]",
    )
    .env({"HF_HOME": "/cache", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_file("/Users/hareshk/dev/myllm/hssa/hssa_core.py", "/root/hssa_core.py")
    .add_local_file("/Users/hareshk/dev/myllm/hssa/qwen35_hssa.py", "/root/qwen35_hssa.py")
)

PLAYGROUND_HTML = """<!doctype html>
<html>
<head>
<meta charset="utf-8"/>
<title>H-SSA 4M Context Playground (Qwen3.5-4B)</title>
<style>
  body { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; background: #0d1117; color: #e6edf3; max-width: 980px; margin: 24px auto; padding: 0 16px; }
  h1 { font-size: 20px; margin-bottom: 4px; }
  .sub { color: #8b949e; font-size: 13px; margin-bottom: 18px; }
  textarea, input { width: 100%; box-sizing: border-box; background: #161b22; color: #e6edf3; border: 1px solid #30363d; border-radius: 6px; padding: 10px; font-family: inherit; font-size: 13px; }
  label { display: block; font-size: 12px; color: #8b949e; margin: 12px 0 4px; }
  .row { display: flex; gap: 12px; align-items: center; margin-top: 10px; flex-wrap: wrap; }
  button { background: #238636; color: #fff; border: none; border-radius: 6px; padding: 10px 18px; font-family: inherit; font-weight: 600; cursor: pointer; }
  button:disabled { background: #30363d; cursor: not-allowed; }
  .stats { font-size: 12px; color: #58a6ff; margin-top: 10px; }
  pre { background: #161b22; border: 1px solid #30363d; border-radius: 6px; padding: 14px; white-space: pre-wrap; word-wrap: break-word; min-height: 80px; font-size: 13px; }
</style>
</head>
<body>
  <h1>H-SSA 4M Context Playground</h1>
  <div class="sub">Qwen3.5-4B (24 Gated DeltaNet + 8 H-SSA layers) · CPU-Offloaded FP8 KV · Single L40S 48GB GPU</div>

  <label>Upload large text / code file (optional — up to 4M tokens)</label>
  <input type="file" id="fileInput" />

  <label>Context / Document / Repository</label>
  <textarea id="ctx" rows="10" placeholder="Paste a large document, codebase, logs, or upload a file above..."></textarea>

  <label>Question</label>
  <input id="question" value="Summarize the key details or find specific records in the context above." />

  <div class="row">
    <button id="runBtn" onclick="runQuery()">Run H-SSA (up to 4M)</button>
    <span style="font-size:12px;color:#8b949e">Max tokens: <input id="maxTok" type="number" value="256" style="width:80px;display:inline"/></span>
  </div>
  <div class="stats" id="stats"></div>

  <label>Response</label>
  <pre id="out">Ready.</pre>

<script>
document.getElementById('fileInput').addEventListener('change', async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  document.getElementById('stats').textContent = `Loading ${f.name} (${(f.size/1e6).toFixed(2)} MB)...`;
  document.getElementById('ctx').value = await f.text();
  document.getElementById('stats').textContent = `Loaded ${f.name} (${(f.size/1e6).toFixed(2)} MB).`;
});

async function runQuery() {
  const btn = document.getElementById('runBtn');
  const out = document.getElementById('out');
  const stats = document.getElementById('stats');
  btn.disabled = true;
  out.textContent = 'Running chunked prefill + H-SSA sparse decode...';
  stats.textContent = '';
  try {
    const content = document.getElementById('ctx').value + "\\n\\n" + document.getElementById('question').value;
    const res = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({
        model: 'qwen35-4b-hssa-4m',
        messages: [{role: 'user', content}],
        max_tokens: parseInt(document.getElementById('maxTok').value || '256')
      })
    });
    const data = await res.json();
    if (!res.ok) throw new Error(JSON.stringify(data));
    out.textContent = data.choices[0].message.content;
    const m = data.hssa_metrics || {};
    stats.textContent = `Prompt: ${(data.usage.prompt_tokens||0).toLocaleString()} toks | Output: ${data.usage.completion_tokens} toks | Prefill: ${m.prefill_s}s | Total: ${m.total_s}s | Peak GPU VRAM: ${m.peak_gpu_gb} GB`;
  } catch (err) {
    out.textContent = 'Error: ' + err.message;
  } finally {
    btn.disabled = false;
  }
}
</script>
</body>
</html>
"""


@app.cls(
    image=image,
    gpu="L40S",
    memory=98304,  # 96 GiB host RAM for pinned 4M FP8 KV cache!
    volumes={"/cache": hf_cache, "/checkpoints": ckpt_vol},
    scaledown_window=300,
    timeout=1800,
)
class HSSAServer:
    @modal.enter()
    def load(self):
        import os
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        from hssa_core import HSSAConfig
        from qwen35_hssa import enable_cpu_offload_kv_cache, get_qwen35_layers, patch_qwen35_with_hssa

        self.torch = torch
        self.device = torch.device("cuda")
        dtype = torch.bfloat16

        cfg = AutoConfig.from_pretrained(BASE_ID)
        text_cfg = getattr(cfg, "text_config", cfg)
        if hasattr(text_cfg, "rope_parameters") and isinstance(text_cfg.rope_parameters, dict):
            text_cfg.rope_parameters["rope_type"] = "yarn"
            text_cfg.rope_parameters["factor"] = 16.0
            text_cfg.rope_parameters["original_max_position_embeddings"] = 262144
        text_cfg.max_position_embeddings = 4194304

        self.tokenizer = AutoTokenizer.from_pretrained(BASE_ID)
        self.model = AutoModelForCausalLM.from_pretrained(BASE_ID, config=cfg, dtype=dtype, device_map={"": 0})
        self.model.eval()

        hssa_cfg = HSSAConfig(
            block_size=64,
            q_block_size=32,
            branch_factor=16,
            top_k_blocks=64,
            beam_width=64,
            min_root_nodes=4096,
            local_window_blocks=16,
            sink_blocks=1,
            routing_mode="nope",
            nope_start_dim=64,
            dense_fallback_len=2048,
        )
        patched = patch_qwen35_with_hssa(self.model, hssa_cfg)
        layers = get_qwen35_layers(self.model)

        # Apply 50/50 WiSE-FT blend of base + trained H-SSA attention weights if checkpoint exists
        if os.path.exists(CKPT_PATH):
            ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
            with torch.no_grad():
                for idx, sd in ckpt["state_dict"].items():
                    attn = layers[int(idx)].self_attn
                    cur_sd = attn.state_dict()
                    blended = {
                        k: (1.0 - WISE_FT_ALPHA) * cur_sd[k] + WISE_FT_ALPHA * v.to(cur_sd[k].device, dtype=cur_sd[k].dtype)
                        for k, v in sd.items()
                    }
                    attn.load_state_dict(blended)
            print(f"Loaded WiSE-FT ({WISE_FT_ALPHA:.1f}) H-SSA checkpoint from {CKPT_PATH}")

        # CPU-offloaded FP8 KV (0 GPU VRAM for cold KV!) + ~2 GB GPU tree
        enable_cpu_offload_kv_cache(self.model, max_len=MAX_CONTEXT, device=self.device)
        self.first_cpu_kv = layers[patched[0]].self_attn.cpu_kv
        print(
            f"Ready on {torch.cuda.get_device_name(0)} | GPU mem after 4M tree alloc: "
            f"{torch.cuda.memory_allocated() / 1e9:.2f} GB"
        )

    def _run_chat(self, messages: list[dict], max_tokens: int = 256, chunk_size: int = 16384):
        import time
        from qwen35_hssa import reset_cpu_offload_kv_cache

        torch = self.torch
        reset_cpu_offload_kv_cache(self.model)

        prompt_text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        ids = self.tokenizer.encode(prompt_text, add_special_tokens=False)
        if len(ids) > MAX_CONTEXT - max_tokens - 16:
            ids = ids[-(MAX_CONTEXT - max_tokens - 16) :]
        input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
        L = input_ids.shape[1]

        cache = None
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.inference_mode():
            for start in range(0, L - 1, chunk_size):
                end = min(start + chunk_size, L - 1)
                cache_pos = torch.arange(start, end, device=self.device, dtype=torch.long)
                out = self.model(
                    input_ids=input_ids[:, start:end],
                    cache_position=cache_pos,
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = out.past_key_values
                cache.get_seq_length = lambda layer_idx=None: self.first_cpu_kv.seq_len
                del out

            torch.cuda.synchronize()
            t_prefill = time.perf_counter() - t0

            next_tok = input_ids[:, -1:]
            cur_pos = L - 1
            generated = []
            for _ in range(min(int(max_tokens), 2048)):
                cache_pos = torch.tensor([cur_pos], device=self.device, dtype=torch.long)
                out = self.model(
                    input_ids=next_tok,
                    cache_position=cache_pos,
                    cache=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                cache = out.past_key_values
                next_tok = out.logits[:, -1:, :].argmax(dim=-1)
                tid = next_tok.item()
                cur_pos += 1
                if tid == self.tokenizer.eos_token_id:
                    break
                generated.append(tid)
                del out

        torch.cuda.synchronize()
        t_total = time.perf_counter() - t0
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        del cache, input_ids
        torch.cuda.empty_cache()

        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        return text, L, len(generated), round(t_prefill, 2), round(t_total, 2), round(peak_gb, 2)

    @modal.asgi_app()
    def web(self):
        import time
        import uuid
        from fastapi import FastAPI
        from fastapi.responses import HTMLResponse

        api = FastAPI(title="H-SSA 4M Server")

        @api.get("/", response_class=HTMLResponse)
        def playground():
            return PLAYGROUND_HTML

        @api.get("/health")
        def health():
            return {"status": "ok", "model": "qwen35-4b-hssa-4m", "max_context": MAX_CONTEXT}

        @api.get("/v1/models")
        def models():
            return {
                "object": "list",
                "data": [{"id": "qwen35-4b-hssa-4m", "object": "model", "owned_by": "hssa"}],
            }

        @api.post("/v1/chat/completions")
        def chat(body: dict):
            messages = body.get("messages", [])
            max_tokens = int(body.get("max_tokens", 256))
            text, p_toks, c_toks, prefill_s, total_s, peak_gb = self._run_chat(messages, max_tokens=max_tokens)
            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": body.get("model", "qwen35-4b-hssa-4m"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": p_toks, "completion_tokens": c_toks, "total_tokens": p_toks + c_toks},
                "hssa_metrics": {"prefill_s": prefill_s, "total_s": total_s, "peak_gpu_gb": peak_gb},
            }

        return api
