"""Static native-context Gemma text decode for one live session. No host offload."""
import torch


class StaticDecoder:
    """Replay one greedy decode step with fixed addresses and device-side positions.

    Sliding layers are circular. Once K has been rotated at its true position,
    attention can permute the entries of K and V together without changing the
    set of logits or their weights in exact arithmetic.
    """

    def __init__(self, ctx, capacity):
        if ctx.cfg is not None or not 0 < ctx.offset < capacity <= ctx.model.config.max_position_embeddings:
            raise ValueError("Use a dense, nonempty prefix within native context")
        self.model, self.capacity = ctx.model, capacity
        self.window = min(ctx.window, capacity)
        self.device = self.model.device
        self.sliding = tuple(t == "sliding_attention" for t in self.model.config.layer_types)
        self.slot = torch.zeros(1, dtype=torch.long, device=self.device)
        self.current = self.slot.new_zeros((1, 1))
        self.positions = torch.arange(max(capacity, self.window), device=self.device)
        self.graph = None
        self.cache = {}
        for i, sliding in enumerate(self.sliding):
            k, v = ctx.cache[i]
            length = self.window if sliding else capacity
            self.cache[i] = tuple(t.new_zeros((*t.shape[:2], length, t.size(3))) for t in (k,v))
        self.remaining = 0

    @torch.inference_mode()
    def reset(self, ctx, first):
        """Import just the active prefix. Mask stale entries from a longer prior request."""
        if ctx.model is not self.model or ctx.cfg is not None or not 0 < ctx.offset < self.capacity:
            raise ValueError("Incompatible decoder prefix")
        self.slot.fill_(ctx.offset)
        self.current.fill_(first)
        self.remaining = self.capacity-ctx.offset
        positions = self.positions[max(0, ctx.offset-self.window+1):ctx.offset] % self.window
        for i, sliding in enumerate(self.sliding):
            for dest, src in zip(self.cache[i], ctx.cache[i]):
                if sliding:
                    dest.index_copy_(2, positions, src)
                else:
                    dest[:, :, :ctx.offset].copy_(src[:, :, :ctx.offset])

    def update(self, k, v, layer_idx):
        keys, values = self.cache[layer_idx]
        idx = self.local_slot if self.sliding[layer_idx] else self.slot
        keys.index_copy_(2, idx, k)
        values.index_copy_(2, idx, v)
        return keys, values

    def forward(self):
        self.local_slot = self.slot % self.window
        visible = self.positions <= self.slot
        masks = {"full_attention": visible[None,None,None,:self.capacity],
                 "sliding_attention": visible[None,None,None,:self.window]}
        logits = self.model(input_ids=self.current, position_ids=self.slot[None],
                            attention_mask=masks, past_key_values=self, use_cache=True, logits_to_keep=1).logits
        self.current.copy_(logits.argmax(dim=-1))
        self.slot.add_(1)
        return logits[0,-1]

    @torch.inference_mode()
    def capture(self):
        if self.device.type != "cuda" or self.remaining < 4:
            raise ValueError("Warm CUDA capture needs four free positions")
        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.forward()
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.logits = self.forward()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        self.remaining = 0  # require reset after the warm-up calls

    @torch.inference_mode()
    def next_token(self):
        if self.remaining < 1:
            raise ValueError("Import a new prefix or increase capacity")
        if self.graph is None:
            self.forward()
        else:
            self.graph.replay()
        self.remaining -= 1
        return self.current.item()
