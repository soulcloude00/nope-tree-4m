"""Bayesian calibration of a single proposed successor, using past outcomes only."""
import math
import torch


class CopyPosterior:
    """Compare signed logit changes and explicit copy probabilities online.

    All experts see the same causal history. Half the prior is on the original
    network. Even the worst history costs at most one extra bit per active bin
    relative to the original model (in exact arithmetic, before sampling).
    """

    TILTS = (0., -.375, .375, -.75, .75, -1.5, 1.5, -3., 3., 6., 12.)
    MASSES = (.02, .05, .10, .20, .35, .50, .70, .90, .99)
    BINS = 5*3*2  # suffix width, network confidence, digit vs. other byte

    def __init__(self):
        self.tilt = torch.tensor(self.TILTS, dtype=torch.float64)
        self.mass = torch.tensor(self.MASSES, dtype=torch.float64)
        n = len(self.tilt)+len(self.mass)
        self.weights = torch.full((self.BINS, n), -math.log(2*(n-1)), dtype=torch.float64)
        self.weights[:, 0] = -math.log(2)
        self.pending = None

    def evidence(self, lp):
        """Log likelihood ratios relative to the network on a hit and a miss."""
        other = -torch.log1p(lp.exp()*self.tilt.expm1())
        miss = torch.log1p(-self.mass).expand(len(lp), -1)
        copy = torch.logaddexp(miss, self.mass.log()-lp)
        return torch.cat((other+self.tilt, copy), 1), torch.cat((other, miss), 1)

    @torch.no_grad()
    def apply(self, scores, ids, reads):
        """One CPU stream. ids[t] is observed, scores[t] predicts the following byte."""
        if (scores.device.type != "cpu" or ids.ndim != 1 or not len(ids)
                or scores.shape != (len(ids),256) or len(reads) != 4
                or any(x.shape != ids.shape for x in reads)):
            raise ValueError("Expected a non-empty CPU stream with four phrase read arrays")
        if self.pending is not None:
            k, candidate, hit, miss = self.pending
            self.weights[k] = (self.weights[k]+(hit if int(ids[0]) == candidate else miss)).log_softmax(0)
            self.pending = None
        local, depth, remote, weight = reads
        band = torch.where(weight > 0, 4+(weight == .5).long(), depth)
        selected = torch.nonzero(band, as_tuple=True)[0]
        if not len(selected):
            return scores
        candidate = torch.where(weight > 0, remote, local)[selected]
        lp = scores[selected].double().log_softmax(1).gather(1, candidate[:,None])
        conf = (lp[:,0] >= -math.log(64)).long() + (lp[:,0] >= -math.log(4)).long()
        digit = (candidate >= 48) & (candidate <= 57)
        bins = ((band[selected]-1)*3+conf)*2 + digit.long()
        hit, miss = self.evidence(lp)
        # An update at t needs ids[t+1]. The final forecast remains pending.
        outcome = ids[(selected+1).clamp_max(len(ids)-1)] == candidate
        evidence = torch.where(outcome[:,None], hit, miss)
        if int(selected[-1]) == len(ids)-1:
            self.pending = int(bins[-1]), int(candidate[-1]), hit[-1].clone(), miss[-1].clone()
            evidence[-1].zero_()
        delta = torch.empty_like(lp[:,0])
        for k in torch.unique(bins).tolist():
            at = torch.nonzero(bins == k, as_tuple=True)[0]
            initial = self.weights[k:k+1]
            # Exclusive prefix. No posterior can see the event being scored.
            trace = torch.cat((initial, evidence[at]), 0).cumsum(0)
            prior = trace[:-1].log_softmax(1)
            delta[at] = ((prior+hit[at]).logsumexp(1) - (prior+miss[at]).logsumexp(1))
            self.weights[k] = trace[-1].log_softmax(0)
        result = scores.clone()
        result[selected,candidate] += delta.to(scores.dtype)
        return result


class Continuation:
    """Mix a sparse distribution of observed successors into one CPU stream."""

    BINS = 8*3*2
    CURSOR_BINS = 8*3
    MODES = ("length", "information", "mixture", "cursor")

    def __init__(self, library, horizon=4_000_000, *, mode="mixture"):
        import ctypes
        from pathlib import Path

        if mode not in self.MODES or type(horizon) is not int or not 5 <= horizon <= 2**26:
            raise ValueError("Choose a continuation mode and a history of 5 to 2^26 bytes")
        self.mode = mode
        if not library:
            raise ValueError("Continuation memory requires a library built with continuation.cpp")
        lib = self._lib = ctypes.CDLL(str(Path(library).resolve(strict=True)))
        if not hasattr(lib, "continuation_predict4"):
            raise ValueError("Build the library with continuation.cpp")
        ptr, size = ctypes.c_void_p, ctypes.c_size_t
        lib.continuation_create.argtypes = (ctypes.c_uint32,)
        lib.continuation_create.restype = ptr
        lib.continuation_clone.argtypes = (ptr,)
        lib.continuation_clone.restype = ptr
        lib.continuation_delete.argtypes = (ptr,)
        lib.continuation_delete.restype = None
        lib.continuation_storage.argtypes = (ptr,)
        lib.continuation_storage.restype = size
        lib.continuation_predict4.argtypes = (ptr, ctypes.c_char_p, size, ptr) + (ptr,)*len(self.MODES)
        lib.continuation_predict4.restype = ctypes.c_int
        self._attach(lib.continuation_create(horizon), 0)

    def _attach(self, handle, end):
        import weakref

        if not handle:
            raise MemoryError("Could not allocate continuation memory")
        self._handle, self.end = handle, end
        self.storage = self._lib.continuation_storage(handle)
        weakref.finalize(self, self._lib.continuation_delete, handle)

    def __copy__(self):
        other = object.__new__(type(self))
        other._lib, other.mode = self._lib, self.mode
        other._attach(self._lib.continuation_clone(self._handle), self.end)
        return other

    def start_prompt(self, *, extend=True, adapt=True):
        """For cursor reads, use no matching evidence from before this boundary."""
        if self.mode != "cursor":
            raise ValueError("Prompt boundaries apply only to cursor reads")
        if not hasattr(self._lib,"continuation_prompt_v2"):
            raise ValueError("Rebuild continuation.cpp for prompt boundaries")
        import ctypes
        start = self._lib.continuation_prompt_v2
        start.argtypes, start.restype = (ctypes.c_void_p,ctypes.c_int,ctypes.c_int), None
        start(self._handle, int(extend), int(adapt))

    def certified_tail(self, count):
        """A terminal greedy answer, or None to continue evaluating normally.

        This is a read-only shortcut. To reuse the state after the answer, feed
        the returned bytes back. The claim is for greedy output, never sampling.
        """
        if type(count) is not int or not 1<=count<2**32:
            raise ValueError("Expected a positive byte count smaller than 2^32")
        if self.mode!="cursor" or not hasattr(self._lib,"continuation_certified"):
            return None
        import ctypes
        fn = self._lib.continuation_certified
        fn.argtypes = (ctypes.c_void_p,ctypes.c_void_p,ctypes.c_size_t)
        fn.restype = ctypes.c_size_t
        if fn(self._handle,None,count)!=count:
            return None
        buf = ctypes.create_string_buffer(count)
        return buf.raw if fn(self._handle,buf,count)==count else None

    @torch.no_grad()
    def apply(self, data, scores, *, controls=False):
        """Return the chosen logits or all distributions from a shared lookup."""
        if (not isinstance(data, bytes) or not data or scores.device.type != "cpu"
                or scores.shape != (len(data), 256) or scores.dtype != torch.float32):
            raise ValueError("Expected nonempty bytes and their FP32 CPU scores")
        outputs = {k:scores.clone(memory_format=torch.contiguous_format)
                   for k in self.MODES if controls or k == self.mode}
        logp = scores.log_softmax(-1).contiguous()
        pointers = [outputs[k].data_ptr() if k in outputs else None for k in self.MODES]
        if not self._lib.continuation_predict4(self._handle, data, len(data), logp.data_ptr(), *pointers):
            raise OverflowError("Start a new stream before 2^32 bytes")
        self.end += len(data)
        return outputs if controls else outputs[self.mode]
