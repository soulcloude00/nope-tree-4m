"""Causal online inference with the validation-selected phrase reader."""
from collections import OrderedDict
from contextlib import contextmanager
import ctypes
from pathlib import Path
import weakref

import torch

from .memory import POLICIES


class OnlineReads:
    """Python reference with local and distant limits in bytes."""

    def __init__(self, window=2048, horizon=4000000, max_phrases=None):
        if type(window) is not int or type(horizon) is not int or not 1 <= window <= horizon:
            raise ValueError("Expected positive integer windows within the history")
        if max_phrases is not None and (type(max_phrases) is not int or max_phrases < 1):
            raise ValueError("Expected a positive phrase count")
        self.window, self.horizon = window, horizon
        self.limit = min(horizon, max_phrases or horizon)
        self.end, self.tail = 0, b""
        self.bands = POLICIES["phrase8_16"]
        self.tables = {w: OrderedDict() for w in (2, 4, 6, *self.bands)}

    def push(self, byte):
        if not 0 <= byte < 256:
            raise ValueError("Expected a byte")
        # Write only the preceding suffix, whose successor is now known.
        for width, table in self.tables.items():
            if len(self.tail) < width:
                break
            key = self.tail[-width:]
            table[key] = (self.end, byte)
            table.move_to_end(key)
            limit = self.window if width <= 6 else self.limit
            if len(table) > limit:
                table.popitem(last=False)
        self.tail = (self.tail + bytes((byte,)))[-16:]
        self.end += 1
        value = depth = remote = 0
        weight = 0.
        for width, table in self.tables.items():
            hit = table.get(self.tail[-width:])
            if hit is None:
                continue
            pos, successor = hit
            if width <= 6:
                if pos-width >= self.end-self.window:
                    value, depth = successor, width//2
            elif depth < 3 and pos-width >= self.end-self.horizon:
                remote, weight = successor, self.bands[width]
        return value, depth, remote, weight

    def read(self, data):
        if not isinstance(data, bytes) or not data:
            raise ValueError("Expected nonempty bytes")
        rows = zip(*(self.push(b) for b in data))
        return tuple(torch.tensor([x], dtype=torch.float32 if i == 3 else torch.long)
                     for i, x in enumerate(rows))


class PackedReads:
    """Explicitly load a local build of reader.cpp. One reader per sequence."""

    def __init__(self, library, window=2048, horizon=4000000):
        if (type(window) is not int or type(horizon) is not int or
                not 1 <= window <= horizon or not 16 <= horizon <= 2**26):
            raise ValueError("Expected a positive window within a 16 to 2^26 byte history")
        lib = self._lib = ctypes.CDLL(str(Path(library).resolve(strict=True)))
        ptr, size = ctypes.c_void_p, ctypes.c_size_t
        lib.reader_create.argtypes = (ctypes.c_uint32, ctypes.c_uint32)
        lib.reader_create.restype = ptr
        lib.reader_clone.argtypes = (ptr,)
        lib.reader_clone.restype = ptr
        lib.reader_delete.argtypes = (ptr,)
        lib.reader_delete.restype = None
        lib.reader_feed.argtypes = (ptr, ctypes.c_char_p, size, ptr)
        lib.reader_feed.restype = ctypes.c_int
        lib.reader_storage.argtypes = (ptr,)
        lib.reader_storage.restype = size
        self._attach(lib.reader_create(window, horizon), 0)

    def _attach(self, handle, end):
        self._handle = handle
        if not handle:
            raise MemoryError("Could not allocate the phrase reader")
        weakref.finalize(self, self._lib.reader_delete, handle)
        self.storage = self._lib.reader_storage(handle)
        self.end = end

    def __copy__(self):
        other = object.__new__(type(self))
        other._lib = self._lib
        other._attach(self._lib.reader_clone(self._handle), self.end)
        return other

    def __deepcopy__(self, memo):
        return self.__copy__()

    def packed(self, data):
        if not isinstance(data, bytes) or not data:
            raise ValueError("Expected nonempty bytes")
        out = torch.empty((4, 1, len(data)), dtype=torch.uint8, device="cpu")
        if not self._lib.reader_feed(self._handle, data, len(data), out.data_ptr()):
            raise OverflowError("Start a new stream before 2^32 bytes")
        self.end += len(data)
        return out

    @staticmethod
    def unpack(out):
        return (*out[:3].long().unbind(), out[3].float().mul_(.25))

    def read(self, data):
        return self.unpack(self.packed(data))


# Validation-selected interpolation in output space, separate from the hidden-state update.
COPY_MASS = {8: .10, 16: .35}


def mix_successor(scores, candidate, weight):
    """Return log probabilities when a long phrase matches, leaving other rows unchanged."""
    mass = torch.where(weight == .25, COPY_MASS[8], torch.where(weight == .5, COPY_MASS[16], 0.))
    logp = scores.double().log_softmax(-1)
    combined = logp + torch.log1p(-mass.double()).unsqueeze(-1)
    index = candidate.unsqueeze(-1)
    updated = torch.logaddexp(combined.gather(-1, index), mass.double().log().unsqueeze(-1))
    combined.scatter_(-1, index, updated)
    return torch.where(mass.unsqueeze(-1) > 0, combined.to(scores.dtype), scores)


class Stream:
    """One prompt and its continuation. No other stream shares its memory."""

    def __init__(self, model, *, window=2048, horizon=4000000, library=None, adapt=False, continuation=None, native=False):
        if not model.recurrent or model.read is None or model.token.weight.device.type != "cpu":
            raise ValueError("Expected the recurrent tree model on CPU")
        self.model, self.states = model, None
        self._stop = None
        self.posterior = self.continuation = self.engine = None
        if native:
            from .inference import Native
            self.engine = Native(model,library)
        if continuation:
            from .posterior import Continuation
            self.continuation = Continuation(library, horizon, mode=continuation)
        if adapt:
            from .posterior import CopyPosterior
            self.posterior = CopyPosterior()
        self.memory = (OnlineReads(window, horizon) if library is None
                       else PackedReads(library, window, horizon))

    def fork(self):
        """Copy one prefix for an independent continuation. Share only immutable weights."""
        from copy import copy, deepcopy

        if self._stop is not None:
            raise ValueError("Fork outside an active trial")
        other = copy(self)
        other.memory = deepcopy(self.memory)
        other.posterior = deepcopy(self.posterior)
        other.continuation = copy(self.continuation)
        if self.states is not None:
            other.states = self.states.clone() if self.engine else [s.clone() for s in self.states]
        return other

    @contextmanager
    def trial(self, capacity):
        """Restore this stream after a bounded, exclusive follow-up. Yield reserved native bytes.

        Use fork() for independent or concurrent requests. This faster transaction
        mutates the one prefix in place and always restores it on exit.
        """
        from copy import deepcopy

        if not isinstance(self.memory, PackedReads):
            raise ValueError("A trial requires the compiled reader")
        if self._stop is not None or type(capacity) is not int or not 1 <= capacity < 2**32-self.memory.end:
            raise ValueError("Expected one non-nested trial and a positive byte limit")
        saved = self.states, self.posterior, self.continuation
        mode = self.continuation.mode if self.continuation else None
        handles, reserved = [], 0
        try:
            for name, store in (("reader",self.memory), ("continuation",self.continuation)):
                if store is None:
                    continue
                lib = store._lib
                if not hasattr(lib,name+"_begin"):
                    raise ValueError("Rebuild the library to use trials")
                begin, restore = getattr(lib,name+"_begin"), getattr(lib,name+"_restore")
                begin.argtypes, begin.restype = (ctypes.c_void_p, ctypes.c_size_t), ctypes.c_size_t
                restore.argtypes, restore.restype = (ctypes.c_void_p,), None
                scratch = begin(store._handle,capacity)
                if not scratch:
                    raise MemoryError("Unable to reserve a prefix trial")
                handles.append((store,store.end,restore))
                reserved += scratch
            self._stop = self.memory.end+capacity
            self.posterior = deepcopy(self.posterior)
            yield reserved
        finally:
            for store, end, restore in reversed(handles):
                restore(store._handle)
                store.end = end
            self.states, self.posterior, self.continuation = saved
            if self.continuation:
                self.continuation.mode = mode
            self._stop = None

    @torch.inference_mode()
    def feed(self, data, *, last=True, mix=False):
        """Consume a block or a single byte without recomputing previous positions."""
        if not isinstance(data, bytes) or not data or type(last) is not bool:
            raise ValueError("Expected nonempty bytes and a boolean last flag")
        if mix and self.posterior is not None:
            raise ValueError("Choose fixed or adaptive copying")
        if self._stop is not None and self.memory.end + len(data) > self._stop:
            raise ValueError("Trial exceeds its reserved byte limit")
        only_last = last and self.posterior is None and self.continuation is None
        if self.engine:
            if len(data)>4096:
                pieces = []
                for i in range(0,len(data),2048):
                    scores = self.feed(data[i:i+2048],last=last,mix=mix)
                    if not last:
                        pieces.append(scores)
                return scores if last else torch.cat(pieces)
            packed = self.memory.packed(data)
            logits,self.states = self.engine.segment(data,packed,self.states,only_last)
            if mix or self.posterior is not None:
                reads = self.memory.unpack(packed)
            if self.posterior is not None:
                ids = torch.tensor([list(data)], dtype=torch.long)
        else:
            reads = self.memory.read(data)
            ids = torch.tensor([list(data)], dtype=torch.long)
            pos = torch.tensor([len(data)-1]) if only_last else None
            logits, self.states = self.model.segment(ids, reads, self.states, pos)
        if self.posterior is not None:
            logits = self.posterior.apply(logits[0], ids[0], tuple(z[0] for z in reads))[None]
        if mix:
            part = slice(-1, None) if only_last else slice(None)
            logits = mix_successor(logits, reads[2][:, part], reads[3][:, part])
        if self.continuation is not None:
            logits = self.continuation.apply(data, logits[0])[None]
        return logits[0, -1] if last else logits[0]
