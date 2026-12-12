"""Append-only packed boxes for strict NoPE routing."""
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PackedTree:
    """Views are valid for routing until the index is reset."""
    levels: list[torch.Tensor]
    first_dim: int
    block_size: int
    branch: int


class IncrementalTree:
    """Store each completed box once. Only incomplete groups need their exact extrema.

    Incomplete nodes may remain zero or stale in the backing buffers. Strict
    routing masks them before top-k and traverses their complete children.
    """

    def __init__(self, prototype, cfg):
        b, h, capacity, dim = prototype.shape
        self.block, self.branch = cfg.block_size, cfg.branch_factor
        self.first = cfg.nope_start_dim if cfg.routing_mode == "nope" else 0
        self.cap = cfg.min_root_nodes
        self.capacity = capacity
        if (not cfg.strict_causal or not 0 <= self.first < dim or self.block < 1
                or self.branch < 2 or self.cap < 1 or cfg.routing_mode not in ("nope", "full")):
            raise ValueError("Packed boxes require strict causal routing and valid geometry")
        self.levels = []
        nodes = (capacity+self.block-1) // self.block
        while True:
            self.levels.append(prototype.new_zeros((b, h, nodes, 2*(dim-self.first)), dtype=torch.bfloat16))
            if nodes <= self.cap:
                break
            nodes = (nodes+self.branch-1) // self.branch
        self.reset()

    def reset(self):
        self.length = 0
        self.pending = [None] * len(self.levels)

    @torch.no_grad()
    def append(self, start, key):
        if key.dtype != torch.bfloat16 or key.ndim != 4 or key.size(2) == 0:
            raise ValueError("Expected nonempty BF16 keys")
        end = start + key.size(2)
        if start != self.length or end > self.capacity:
            raise ValueError("Index must receive consecutive chunks within capacity")
        x = key[..., self.first:]
        if x.shape[:2] != self.levels[0].shape[:2] or 2*x.size(-1) != self.levels[0].size(-1):
            raise ValueError("Key shape and packed index disagree")
        low = high = x
        prior = start
        for depth, storage in enumerate(self.levels):
            size = self.block if depth == 0 else self.branch
            tail = self.pending[depth]
            if tail is not None:
                low = torch.cat((tail[0], low), 2)
                high = low if depth == 0 else torch.cat((tail[1], high), 2)
            count = low.size(2) // size
            used = count * size
            # Retain compact copies. A view would keep an entire prior chunk alive.
            if used < low.size(2):
                a = low[:, :, used:].clone()
                b = a if depth == 0 else high[:, :, used:].clone()
                self.pending[depth] = a, b
            else:
                self.pending[depth] = None
            if count == 0:
                break
            low = low[:, :, :used].unflatten(2, (count, size)).amin(3)
            high = high[:, :, :used].unflatten(2, (count, size)).amax(3)
            prior //= size
            mid, rad = storage[:, :, prior:prior+count].chunk(2, dim=-1)
            mid.copy_((high+low) * .5)
            rad.copy_((high-low) * .5)
        self.length = end
        nodes = (end+self.block-1) // self.block
        visible = []
        for storage in self.levels:
            visible.append(storage[:, :, :nodes])
            if nodes <= self.cap:
                break
            nodes = (nodes+self.branch-1) // self.branch
        return PackedTree(visible, self.first, self.block, self.branch)
