"""Batch-one chunk pipeline for the Qwen3.5 text decoder. Each stage owns consecutive layers."""
import copy
import inspect
from contextlib import nullcontext

import torch
from transformers import DynamicCache

from qwen35_hssa import reset_fp8_kv_cache


def schedule(chunks, stages):
    """Drain consumers first so that each link holds at most one activation."""
    if chunks < 1 or stages < 1:
        raise ValueError("Expected positive chunk and stage counts")
    for wave in range(chunks + stages - 1):
        for rank in range(min(stages - 1, wave), max(-1, wave - chunks), -1):
            yield rank, wave - rank


class Pipeline:
    """Use the same BF16 layers and absolute positions, with device-local recurrent state.

    This moves modules in place. Model input and output embeddings stay together on device 0.
    Only the final hidden row needs to travel back for prediction.
    """

    def __init__(self, model, cuts, devices):
        self.model = model
        self.body = getattr(model.model, "language_model", model.model)
        self.devices = [torch.device(d) for d in devices]
        bounds = [0, *cuts, len(self.body.layers)]
        if len(bounds) != len(devices) + 1 or any(a >= b for a, b in zip(bounds, bounds[1:])):
            raise ValueError("Each stage must cover a nonempty consecutive range of layers")
        if any(d.type != self.devices[0].type for d in self.devices):
            raise ValueError("Devices must be of the same type")
        params = inspect.signature(self.body.layers[0].forward).parameters
        self.cache_arg = next((k for k in ("past_key_values", "cache") if k in params), None)
        if self.cache_arg is None:
            raise ValueError("Cannot identify decoder layer cache argument")
        self.body.embed_tokens.to(self.devices[0])
        model.lm_head.to(self.devices[0])
        self.body.norm.to(self.devices[-1])
        self.stages, self.rotary = [], []
        for rank, device in enumerate(self.devices):
            self.stages.append(self.body.layers[bounds[rank]:bounds[rank+1]].to(device))
            self.rotary.append(copy.deepcopy(self.body.rotary_emb).to(device))
        self.reset()

    def reset(self):
        reset_fp8_kv_cache(self.model)
        self.caches = [DynamicCache(config=self.body.config) for _ in self.devices]
        self.offsets = [0] * len(self.devices)

    def _stage(self, rank, x, start):
        device = self.devices[rank]
        if self.offsets[rank] != start:
            raise RuntimeError("Stage received a non-consecutive chunk")
        # The producer and consumer use their own current CUDA streams. Enqueue the
        # peer copy before scheduling the next chunk on the producer's stream.
        x = x.to(device, non_blocking=True)
        if rank == 0:
            x = self.body.embed_tokens(x)
        stop = start + x.size(1)
        pos = torch.arange(start, stop, device=device)[None]
        rope = self.rotary[rank](x, pos[None].expand(3, -1, -1))
        for layer in self.stages[rank]:
            x = layer(x, position_embeddings=rope, attention_mask=None, position_ids=pos, use_cache=True,
                      **{self.cache_arg: self.caches[rank]})
            kv = getattr(getattr(layer, "self_attn", None), "fp8_kv", None)
            if kv is not None and kv.seq_len != stop:
                raise RuntimeError("Attention cache lost synchronization")
        self.offsets[rank] = stop
        return x

    @torch.inference_mode()
    def forward(self, ids, chunk=32768, *, progress=False):
        """Process all rows and return next-token logits [1, vocabulary]."""
        if ids.ndim != 2 or ids.size(0) != 1 or not ids.size(1) or chunk < 1:
            raise ValueError("Expected one nonempty prompt and a positive chunk length")
        base = self.offsets[0]
        chunks = (ids.size(1) + chunk - 1) // chunk
        links = [None] * (len(self.devices) - 1)
        for rank, i in schedule(chunks, len(self.devices)):
            device = self.devices[rank]
            with torch.cuda.device(device) if device.type == "cuda" else nullcontext():
                x = ids[:, i*chunk:(i+1)*chunk] if rank == 0 else links[rank-1]
                x = self._stage(rank, x, base + i * chunk)
                if rank < len(links):
                    links[rank] = x
                elif i == chunks - 1:
                    last = self.body.norm(x[:, -1:]).to(self.devices[0], non_blocking=True)
                elif progress and (i+1) % 16 == 0:
                    torch.cuda.synchronize(device)
                    print("PREFILL", self.offsets[rank], flush=True)
        if any(n != base + ids.size(1) for n in self.offsets):
            raise RuntimeError("One or more stages failed to drain")
        return self.model.lm_head(last)[:, -1]
