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


def lookup(ids):
    """Batch the trie by sorting packed node addresses separately within each history.

    A stable sort orders events at a node by increasing time. The preceding
    equal event at i<t has successor i+1<=t. Missing contexts retain the value
    at the parent. Prefixes shorter than the selected depth never participate.
    """
    if ids.ndim != 2 or ids.dtype != torch.long or not ids.size(1):
        raise ValueError("Expected a nonempty batch of int64 byte sequences")
    value, depth = torch.zeros_like(ids), torch.zeros_like(ids)
    code = ids
    for shift in range(1, min(6, ids.size(1))):
        code = code[:, 1:] | (ids[:, :-shift] << (8*shift))
        if shift % 2 == 0:
            continue
        key, order = code.sort(dim=1, stable=True)
        match = key[:, :-1] == key[:, 1:]
        earlier = (order[:, :-1] + shift + 1).masked_fill(~match, 0)
        seen = ids.gather(1, earlier).masked_fill(~match, -1)
        read = torch.full_like(ids, -1).scatter_(1, order[:, 1:]+shift, seen)
        hit = read >= 0
        value = torch.where(hit, read, value)
        depth = torch.where(hit, (shift+1)//2, depth)
    return value, depth
