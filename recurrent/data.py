"""Uniformly labelled associative recall and sequential raw-byte language modelling."""
import hashlib

import torch


def recall(generator, batch, length, *, queries=8, heldout=False, mode="random", pairs=False):
    """Write rows are [op, name x 5, delimiter, value]. Final rows are questions.

    The first symbol tells the model whether to echo or transform the value.
    All answers are one byte. Decoder inputs are teacher-forced through prior
    questions. Targets are taken from the following byte of the same sequence.
    """
    if mode not in ("random", "early", "near", "update") or length % 8 or not 1 <= queries <= length//24:
        raise ValueError("Expected at least two writes per query and complete eight-byte rows")
    writes = length//8-queries
    if writes > 2**29 or batch < 1 or (mode == "near" and writes % 2):
        raise ValueError("Invalid number of records")
    device = generator.device

    def draw(n, *shape):
        return torch.randint(n, shape, generator=generator, device=device)

    def take(t, indices):
        return t.gather(1, indices[..., None].expand(-1, -1, t.size(-1)))

    # A bijection on 29-bit integers produces distinct row names. In near
    # mode each pair differs only in the first symbol. The low parity bit
    # partitions *all* five-symbol names between training and evaluation.
    row = torch.arange(writes, device=device)[None]
    bits = 28 if mode == "near" else 29
    mask = (1 << bits)-1
    z = ((row//2 if mode == "near" else row) + draw(1 << bits, batch, 1)) & mask
    for _ in range(2):
        z = ((z ^ (z >> 14))*0x45D9F3B) & mask
    if mode == "near":
        z = z | ((row % 2) << 28)
    symbols = [(z >> bit) & 63 for bit in (23, 17, 11, 5)]
    parity = (symbols[0] ^ symbols[1] ^ symbols[2] ^ symbols[3] ^ int(heldout)) & 1
    names = torch.stack(symbols + [((z & 31) << 1)+parity], dim=-1)+64
    values = draw(32, batch, writes, 1)
    if mode == "early":
        chosen = torch.arange(queries, device=device)[None].expand(batch, -1)
    elif mode == "near":
        chosen = 2*torch.arange(queries, device=device)[None].expand(batch, -1)
    elif mode == "update":
        names[:, -queries:] = names[:, :queries].clone()
        values[:, -queries:] = (values[:, :queries]+1+draw(31, batch, queries, 1)) % 32
        chosen = torch.arange(writes-queries, writes, device=device)[None].expand(batch, -1)
    else:
        chosen = draw(2**30, batch, writes).topk(queries, dim=1).indices
    answer = take(values, chosen)
    if pairs:
        if queries % 2:
            raise ValueError("Two-read probes require pairs of queries")
        # The first key has a placeholder where an answer would normally
        # appear. The second key asks for a byte outside the value alphabet.
        op = (torch.arange(queries, device=device) % 2)[None, :, None].expand(batch, -1, -1)
        operands = answer.squeeze(-1) & 15
        response = torch.full_like(answer, 21)
        response[:, 1::2, 0] = 192+(operands[:, ::2] ^ operands[:, 1::2])
    else:
        op = draw(2, batch, queries, 1)
        response = 128+torch.where(op == 0, answer, (13*answer+7) % 32)
    sets = torch.cat((torch.full_like(values, 11), names, torch.full_like(values, 20), 128+values), -1)
    asks = torch.cat((op+12, take(names, chosen), torch.full_like(op, 20), response), -1)
    seq = torch.cat((sets, asks), 1).flatten(1)
    positions = torch.arange(8*writes+6, length, 8, device=device)
    if pairs:
        positions = positions[1::2]
        return seq[:, :-1], positions, seq[:, positions+1], operands
    return seq[:, :-1], positions, seq[:, positions+1], op.squeeze(-1)


def wikitext(device):
    """Keep only per-split digests in reports. Never export corpus excerpts."""
    from datasets import load_dataset
    dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
    corpus, metadata = {}, {}
    for split in ("train", "validation", "test"):
        raw = bytearray("".join(dataset[split]["text"]).encode("utf-8"))
        corpus[split] = torch.frombuffer(raw, dtype=torch.uint8).to(device)
        metadata[split] = dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    return corpus, metadata


def text_batch(train, generator, batch, length):
    offsets = torch.randint(len(train)-length, (batch,), device=train.device, generator=generator)
    ids = train[offsets[:, None]+torch.arange(length+1, device=train.device)].long()
    return ids[:, :-1], None, ids[:, 1:], None
