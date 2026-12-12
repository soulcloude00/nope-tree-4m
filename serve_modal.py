"""Single-request Qwen3.5 research server with pinned FP8 KV and a strict causal index.

The optional attention checkpoint is loaded from the existing volume when present.
The health endpoint records which weights are in use. This demo has no built-in
authentication. Keep it private or protect access before deployment.
"""
from pathlib import Path

import modal

root = Path(__file__).resolve().parent

BASE_ID = "Qwen/Qwen3.5-4B"
CKPT_PATH = "/checkpoints/qwen35-4b-hssa-4m/hssa_attn.pt"
MAX_CONTEXT = 4_002_048
MAX_OUTPUT = 2048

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
    .add_local_file(root / "incremental_tree.py", "/root/incremental_tree.py")
    .add_local_file(root / "hssa_core.py", "/root/hssa_core.py")
    .add_local_file(root / "qwen35_hssa.py", "/root/qwen35_hssa.py")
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
    <span style="font-size:12px;color:#8b949e">Max tokens: <input id="maxTok" type="number" value="256" min="1" max="2048" style="width:80px;display:inline"/></span>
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
    memory=98304,
    volumes={"/cache": hf_cache, "/checkpoints": ckpt_vol},
    scaledown_window=60,
    timeout=1800,
)
class HSSAServer:
    @modal.enter()
    def load(self):
        import os
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
        from threading import Lock
        from qwen35_hssa import (enable_cpu_offload_kv_cache, get_qwen35_layers,
                                 offload_config, patch_qwen35_with_hssa)

        self.lock = Lock()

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

        patched = patch_qwen35_with_hssa(self.model, offload_config())
        self.weights = BASE_ID
        if os.path.exists(CKPT_PATH):
            layers = get_qwen35_layers(self.model)
            ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=True)
            if ckpt.get("base_model") != BASE_ID or set(map(int, ckpt["state_dict"])) != set(patched):
                raise ValueError("Checkpoint does not match the requested Qwen model")
            for idx, state in ckpt["state_dict"].items():
                layers[int(idx)].self_attn.load_state_dict(state)
            self.weights = "hssa_attn.pt"
            del ckpt

        enable_cpu_offload_kv_cache(self.model, max_len=MAX_CONTEXT, device=self.device,
                                    incremental=True, mapped=True)
        print(
            f"Ready on {torch.cuda.get_device_name(0)} | GPU mem after 4M tree alloc: "
            f"{torch.cuda.memory_allocated() / 1e9:.2f} GB"
        )

    def _run_chat(self, messages: list[dict], max_tokens: int = 256, chunk_size: int = 16384):
        from qwen35_hssa import OffloadedSession

        if type(max_tokens) is not int or not 1 <= max_tokens <= MAX_OUTPUT:
            raise ValueError(f"max_tokens must be an integer between 1 and {MAX_OUTPUT}")
        if not isinstance(messages, list) or not messages or any(
                not isinstance(m, dict) or m.get("role") not in ("user", "assistant", "system")
                or not isinstance(m.get("content"), str) for m in messages):
            raise ValueError("Expected a nonempty list of text chat messages")
        torch = self.torch
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = self.tokenizer.encode(prompt, add_special_tokens=False)
        if not ids or len(ids) + max_tokens > MAX_CONTEXT:
            raise ValueError(f"Prompt length {len(ids)} with output budget {max_tokens} is outside capacity {MAX_CONTEXT}")
        stop = {self.tokenizer.eos_token_id, self.tokenizer.pad_token_id}
        # Each request owns the offloaded buffers exclusively. No cross-user prefix reuse.
        with self.lock:
            x = torch.tensor([ids], dtype=torch.long, device=self.device)
            torch.cuda.reset_peak_memory_stats()
            session = OffloadedSession(self.model, chunk=chunk_size)
            generated, reason, first, total = session.generate(x, max_new=max_tokens, stop=stop)
            peak = torch.cuda.max_memory_allocated() / 1e9
        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        return text, len(ids), len(generated), reason, round(first, 4), round(total, 4), round(peak, 3)

    @modal.asgi_app()
    def web(self):
        import time
        import uuid
        from fastapi import FastAPI, HTTPException
        from fastapi.responses import HTMLResponse

        api = FastAPI(title="H-SSA 4M Server")

        @api.get("/", response_class=HTMLResponse)
        def playground():
            return PLAYGROUND_HTML

        @api.get("/health")
        def health():
            return {"status": "ok", "model": "qwen35-4b-hssa-4m", "max_context": MAX_CONTEXT,
                    "max_output": MAX_OUTPUT, "weights": self.weights, "strict_causal": True}

        @api.get("/v1/models")
        def models():
            return {
                "object": "list",
                "data": [{"id": "qwen35-4b-hssa-4m", "object": "model", "owned_by": "hssa"}],
            }

        @api.post("/v1/chat/completions")
        def chat(body: dict):
            messages = body.get("messages", [])
            if body.get("stream"):
                raise HTTPException(400, "This research endpoint supports non-streamed replies only")
            try:
                text, p_toks, c_toks, reason, prefill_s, total_s, peak_gb = self._run_chat(
                    messages, max_tokens=body.get("max_tokens", 256))
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": "qwen35-4b-hssa-4m",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": reason}],
                "usage": {"prompt_tokens": p_toks, "completion_tokens": c_toks, "total_tokens": p_toks + c_toks},
                "hssa_metrics": {"prefill_s": prefill_s, "total_s": total_s, "peak_gpu_gb": peak_gb},
            }

        return api
