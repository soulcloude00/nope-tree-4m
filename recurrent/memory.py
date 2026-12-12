"""Causal successor retrieval at even depths of a reversed byte trie."""
from collections import deque

import torch


class SuffixTree:
    """A streaming reference. Each 16-bit edge represents two prior bytes."""

    def __init__(self):
        self.root = {}
        self.tail = deque(maxlen=6)

    def _edges(self):
        for i in range(1, len(self.tail), 2):
            yield self.tail[i-1] | (self.tail[i] << 8)

    def push(self, byte):
        """Write byte after its previous contexts. Then look up its new contexts."""
        if not 0 <= byte < 256:
            raise ValueError("Expected a byte")
        node = self.root
        for code in self._edges():
            entry = node.setdefault(code, [None, {}])
            entry[0] = byte
            node = entry[1]
        self.tail.appendleft(byte)
        node = self.root
        value, depth = 0, 0
        for code in self._edges():
            if code not in node:
                break
            value, node = node[code]
            depth += 1
        return value, depth


def _events(ids, extended=False):
    """Yield (suffix width, query positions, previous successor positions). Zero means a miss."""
    if ids.ndim != 2 or ids.dtype != torch.long or not ids.size(1):
        raise ValueError("Expected a nonempty batch of int64 byte sequences")
    code = ids
    for shift in range(1, min(8 if extended else 6, ids.size(1))):
        code = code[:, 1:] | (ids[:, :-shift] << (8*shift))
        if shift % 2 == 0:
            continue
        key, order = code.sort(dim=1, stable=True)
        match = key[:, :-1] == key[:, 1:]
        earlier = (order[:, :-1] + shift + 1).masked_fill(~match, 0)
        yield shift+1, order[:, 1:]+shift, earlier
    if extended and ids.size(1) >= 16:
        # Sort two exact eight-byte words stably. Signed order is immaterial for equality.
        high, low = code[:, :-8], code[:, 8:]
        first = high.argsort(dim=1, stable=True)
        key, index = low.gather(1, first).sort(dim=1, stable=True)
        order = first.gather(1, index)
        other = high.gather(1, order)
        match = (key[:, :-1] == key[:, 1:]) & (other[:, :-1] == other[:, 1:])
        yield 16, order[:, 1:]+15, (order[:, :-1]+16).masked_fill(~match, 0)


def lookup(ids):
    """Batch the trie by sorting packed node addresses separately within each history.

    A stable sort orders events at a node by increasing time. The preceding
    equal event at i<t has successor i+1<=t. Missing contexts retain the value
    at the parent. Prefixes shorter than the selected depth never participate.
    """
    value, depth = torch.zeros_like(ids), torch.zeros_like(ids)
    for width, query, earlier in _events(ids):
        seen = ids.gather(1, earlier).masked_fill(earlier == 0, -1)
        read = torch.full_like(ids, -1).scatter_(1, query, seen)
        hit = read >= 0
        value = torch.where(hit, read, value)
        depth = torch.where(hit, width//2, depth)
    return value, depth


# Opt-in inference policies for continuous prose only. Keys are address lengths in bytes.
POLICIES = {"soft6": {6: .25}, "phrase16": {16: .5}, "phrase8_16": {8: .25, 16: .5}}


def rolling(ids, window=2048, policy="rolling"):
    """Require the full previous address and its successor inside the recent input.

    An optional remote read competes only when there is no local six-byte hit.
    A distant eight- or sixteen-byte match must also contain that six-byte suffix.
    """
    if window < 1 or policy not in ("rolling", *POLICIES):
        raise ValueError("Expected a positive window and a supported policy")
    bands = POLICIES.get(policy, {})
    end = torch.arange(1, ids.size(1)+1, device=ids.device)
    value, depth = torch.zeros_like(ids), torch.zeros_like(ids)
    if bands:
        remote, weight = torch.zeros_like(ids), torch.zeros_like(ids, dtype=torch.float32)
    for width, query, earlier in _events(ids, extended=16 in bands):
        previous = torch.zeros_like(ids).scatter_(1, query, earlier)
        if width <= 6:
            local = (previous > 0) & (previous-width >= end-window)
            value = torch.where(local, ids.gather(1, previous), value)
            depth = torch.where(local, width//2, depth)
        if width in bands:
            admit = (previous > 0) & (depth < 3)
            remote = torch.where(admit, ids.gather(1, previous), remote)
            weight.masked_fill_(admit, bands[width])
    return (value, depth, remote, weight) if bands else (value, depth)
