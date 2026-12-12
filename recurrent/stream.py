"""Causal online inference with the validation-selected phrase reader."""
from collections import OrderedDict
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

    def read(self, data):
        if not isinstance(data, bytes) or not data:
            raise ValueError("Expected nonempty bytes")
        out = torch.empty((4, 1, len(data)), dtype=torch.uint8, device="cpu")
        if not self._lib.reader_feed(self._handle, data, len(data), out.data_ptr()):
            raise OverflowError("Start a new stream before 2^32 bytes")
        self.end += len(data)
        return (*out[:3].long().unbind(), out[3].float().mul_(.25))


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

    def __init__(self, model, *, window=2048, horizon=4000000, library=None):
        if not model.recurrent or model.read is None or model.token.weight.device.type != "cpu":
            raise ValueError("Expected the recurrent tree model on CPU")
        self.model, self.states = model, None
        self.memory = (OnlineReads(window, horizon) if library is None
                       else PackedReads(library, window, horizon))

    def fork(self):
        """Copy one prefix for an independent continuation. Share only immutable weights."""
        from copy import copy, deepcopy

        other = copy(self)
        other.memory = deepcopy(self.memory)
        if self.states is not None:
            other.states = [s.clone() for s in self.states]
        return other

    @torch.inference_mode()
    def feed(self, data, *, last=True, mix=False):
        """Consume a block or a single byte without recomputing previous positions."""
        reads = self.memory.read(data)
        ids = torch.tensor([list(data)], dtype=torch.long)
        pos = torch.tensor([len(data)-1]) if last else None
        logits, self.states = self.model.segment(ids, reads, self.states, pos)
        if mix:
            part = slice(-1, None) if last else slice(None)
            logits = mix_successor(logits, reads[2][:, part], reads[3][:, part])
        return logits[0, -1] if last else logits[0]
