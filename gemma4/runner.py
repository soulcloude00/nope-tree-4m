"""Single-sequence Gemma 4 text runner for synthetic research probes."""
import json
from pathlib import Path

import torch

from .tree import TreeAttention, invariant_dims
from .window import Sliding


def load(path):
    from transformers import AutoTokenizer, Gemma4ForCausalLM, logging

    logging.set_verbosity_error()
    logging.disable_progress_bar()
    options = {}
    if json.loads((Path(path) / "config.json").read_text())["model_type"] == "gemma4":
        options["key_mapping"] = {r"^model\.language_model\.": "model."}
    model, info = Gemma4ForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, device_map={"": "cuda"}, attn_implementation="sdpa",
        local_files_only=True, output_loading_info=True, **options,
    )
    if info["missing_keys"] or info["mismatched_keys"]:
        raise ValueError("Checkpoint did not supply every text parameter")
    torch.cuda.empty_cache()
    return model.eval(), AutoTokenizer.from_pretrained(path, local_files_only=True)


class Context:
    """Rolling tails for sliding layers, sequential writes to global layers."""

    def __init__(self, model, capacity, cfg=None):
        self.model, self.capacity, self.cfg = model, capacity, cfg
        self.cache = {}
        self.offset = 0
        self.readout = False
        self.read_kernel = "sdpa"
        self.window = model.config.sliding_window
        self.positions = torch.arange(capacity, device=model.device)
        self.resident = cfg is None or (
            cfg.fused and capacity <= min(cfg.offload_after, model.config.max_position_embeddings // 2))
        self.global_length = capacity if self.resident else min(capacity, cfg.dense)
        rotary = model.model.rotary_emb
        if model.config.num_kv_shared_layers:
            raise ValueError("Cross-layer KV sharing is unsupported")
        for block in model.model.layers:
            attn = block.self_attn
            if isinstance(attn, (TreeAttention, Sliding)):
                attn = attn.layer
            if attn.is_sliding and cfg and cfg.sliding_kernel:
                attn = Sliding(attn)
            elif not attn.is_sliding and cfg:
                if attn.v_proj is not None or not attn.is_causal:
                    raise ValueError("Requires causal global layers with tied K/V projections")
                dims = invariant_dims(rotary.full_attention_inv_freq)
                attn = TreeAttention(attn, rotary, dims, capacity, cfg)
            block.self_attn = attn

    def update(self, k, v, layer_idx):
        if self.model.config.layer_types[layer_idx] == "sliding_attention":
            if self.start:
                prev_k, prev_v = self.cache[layer_idx]
                k, v = torch.cat((prev_k, k), 2), torch.cat((prev_v, v), 2)
            self.cache[layer_idx] = k[:, :, 1-self.window:], v[:, :, 1-self.window:]
            return k, v
        stop = self.start + k.size(2)
        if layer_idx not in self.cache:
            self.cache[layer_idx] = k.new_empty(2, 1, k.size(1), self.global_length, k.size(-1))
        keys, values = self.cache[layer_idx].unbind()
        keys[:, :, self.start:stop] = k
        values[:, :, self.start:stop] = v
        return keys[:, :, :stop], values[:, :, :stop]

    @torch.inference_mode()
    def finish_prompt(self, ids, individual=32):
        """Route the final queries independently, keeping the earlier prefix tiled."""
        if ids.ndim != 1 or not 1 <= individual <= ids.numel():
            raise ValueError("Expected a final chunk containing the full independent suffix")
        if ids.numel() > individual:
            self.step(ids[:-individual])
        for token in ids[-individual:-1]:
            self.step(token[None])
        return self.step(ids[-1:], logits=True)

    @torch.inference_mode()
    def step(self, ids, *, logits=False, route_tile=None):
        start = self.offset
        end = start + ids.numel()
        if ids.ndim != 1 or not start < end <= self.capacity:
            raise ValueError("Expected a nonempty chunk within capacity")
        if self.readout and self.read_kernel != "sdpa":
            if self.read_kernel not in ("grouped", "split"):
                raise ValueError("Expected sdpa, grouped or split for the full read")
            if not self.cfg or not self.resident:
                raise ValueError("A packed read requires a resident tree context")
            if self.read_kernel == "split" and (not ids.is_cuda or ids.numel() > 512):
                raise ValueError("Split reads require a CUDA suffix of at most 512 rows")
        if self.cfg and route_tile is None and start < self.cfg.dense < end:
            n = self.cfg.dense - start
            self.step(ids[:n])
            return self.step(ids[n:], logits=logits)
        if route_tile is not None and (not self.cfg or start < self.cfg.dense or
                self.readout or route_tile not in (1, 2, 4, 8, 16, 32)
                or ids.numel() > 64 * route_tile):
            raise ValueError("Expected a bounded sparse turn on an initialized index")
        self.route_tile = route_tile
        self.start = start
        pos = self.positions[start:end]
        masks = {"sliding_attention": None, "full_attention": None}
        if not self.cfg or not self.cfg.sliding_kernel:
            local = self.positions[max(0, start + 1 - self.window):end]
            delta = pos[:, None] - local
            masks["sliding_attention"] = ((delta >= 0) & (delta < self.window))[None, None]
        packed = self.readout and self.read_kernel == "grouped"
        if packed or (start and (self.cfg is None or end <= self.cfg.dense or
                (self.readout and self.resident and self.read_kernel == "sdpa"))):
            masks["full_attention"] = (pos[:, None] >= self.positions[:end])[None, None]
        args = dict(input_ids=ids[None], position_ids=pos[None], attention_mask=masks,
                    use_cache=True, past_key_values=self)
        if logits:
            result = self.model(**args, logits_to_keep=1).logits[0, -1].float()
        else:
            self.model.model(**args)
            result = None
        self.offset = end
        return result
