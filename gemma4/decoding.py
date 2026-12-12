"""Static native-context Gemma text decode for one live session. No host offload."""
import torch

from .runner import Context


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


class ChatSession:
    """Greedy text streaming for one conversation on a dedicated dense model.

    Pass the entire templated prompt each time. A strict extension reuses the
    last input, then processes the previous reply and new user text together.
    Editing the input rebuilds the cache. Never share a session across users.
    """

    def __init__(self, model, capacity=8192, *, chunk=2048, graphs=True):
        if not 8 <= capacity <= model.config.max_position_embeddings or chunk < 1:
            raise ValueError("Expected a positive chunk and a native context of at least eight tokens")
        self.ctx = Context(model, capacity)
        self.chunk = chunk
        self.graphs = graphs and model.device.type == "cuda"
        self.decoders = {}
        self.busy = False
        self.clear()

    def clear(self, *, keep_graphs=False):
        """Discard the prefix. Optionally reuse captured slots in this session."""
        if self.busy:
            raise RuntimeError("Finish or close the current stream first")
        self.ctx.cache.clear()
        self.ctx.offset = self.reused = 0
        self.prefix, self.first = (), None
        if not keep_graphs:
            self.decoders.clear()

    def _bucket(self, end):
        return min(self.ctx.capacity, max(8, 1 << (end-1).bit_length()))

    @torch.inference_mode()
    def prepare(self, end):
        """Optionally prewarm one size before the first request, using a dummy token."""
        if self.busy:
            raise RuntimeError("Cannot capture during a turn")
        if not 1 <= end <= self.ctx.capacity:
            raise ValueError("Size exceeds the session limit")
        self._decoder(self._bucket(end))

    @torch.inference_mode()
    def _decoder(self, size):
        if size not in self.decoders:
            model = self.ctx.model
            demo = Context(model, 8)
            demo.step(torch.zeros(1, dtype=torch.long, device=model.device))
            decoder = StaticDecoder(demo, size)
            if self.graphs:
                decoder.reset(demo, 0)
                decoder.capture()
            self.decoders[size] = decoder
        return self.decoders[size]

    @torch.inference_mode()
    def _prefill(self, ids):
        ctx = self.ctx
        if ids[:len(self.prefix)] != self.prefix:
            ctx.offset = 0
            ctx.cache.clear()
        self.reused = ctx.offset
        if len(ids) > ctx.offset:
            x = torch.tensor(ids[ctx.offset:], device=ctx.model.device, dtype=torch.long)
            try:
                for lo in range(0, len(x), self.chunk):
                    final = lo + self.chunk >= len(x)
                    logits = ctx.step(x[lo:lo+self.chunk], logits=final)
                self.first = logits.argmax().item()
                self.prefix = ids
            except Exception:
                ctx.offset, self.prefix, self.first = 0, (), None
                ctx.cache.clear()
                raise
        return self.first

    def stream(self, prompt, max_new, stop=()):
        """Yield token IDs. Close the iterator when cancelling before completion."""
        if self.busy:
            raise RuntimeError("One active turn per session")
        ids = tuple(prompt)
        end = len(ids)+max_new
        if not ids or max_new < 1 or end > self.ctx.capacity:
            raise ValueError("Prompt and answer must fit in the session")
        self.busy = True
        try:
            token = self._prefill(ids)
            if token in stop:
                return
            yield token
            if max_new > 1:
                slot = self._decoder(self._bucket(end))
                slot.reset(self.ctx, token)
                for _ in range(max_new-1):
                    token = slot.next_token()
                    if token in stop:
                        break
                    yield token
        finally:
            self.busy = False
