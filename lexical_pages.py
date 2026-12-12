"""Query-dependent page hints from rare literal terms. This module never reads task labels."""
import numpy as np
import torch


def page_activation(ids, suffix=512, query=64, block=64, max_count=6, reserve=128):
    """Return the first causal position at which a remote page matches a rare term.

    The postings index covers the prefix only. Query unigrams and bigrams activate
    their matching prefix pages, followed by one hop over rare shared bigrams.
    Each event is immutable. Later terms can never remove or weaken earlier hints.
    """
    if not 0 < query <= suffix < len(ids) or block <= 0 or max_count < 1:
        raise ValueError("Expected a prefix followed by a bounded suffix")
    tokens = np.asarray(ids, dtype=np.int64)
    if tokens.ndim != 1 or tokens.min() < 0 or tokens.max() >= 2**20:
        raise ValueError("Expected a vector of nonnegative token IDs")
    split = len(ids)-suffix
    limit = split // block
    far = limit * block
    start = len(ids) - query
    empty = np.iinfo(np.int32).max
    active = np.full((len(ids)+reserve+block-1)//block, empty, np.int32)
    pairs = (tokens[:-1] << 31) | tokens[1:]
    pair_index = np.argsort(pairs[:max(0, far-1)], kind="stable")
    sorted_pairs = pairs[pair_index]

    def matches(pair):
        a, b = np.searchsorted(sorted_pairs, pair), np.searchsorted(sorted_pairs, pair, "right")
        if b-a <= max_count:
            return pair_index[a:b]
        return ()

    # Compute the earliest match per page. The event position is the final
    # token of the matched term, even if the term crosses a page boundary.
    def mark(pos, when):
        p = pos // block
        active[p] = min(active[p], when)

    if far:
        freq = np.bincount(tokens[:far], minlength=int(tokens.max())+1)
        for pos in range(start, len(tokens)):
            term = tokens[pos]
            if term < len(freq) and 0 < freq[term] <= max_count:
                for offset in np.flatnonzero(tokens[:far] == term):
                    mark(offset, pos)
            if pos > start:
                for offset in matches(pairs[pos-1]):
                    mark(offset, pos)
                    mark(offset+1, pos)
        direct = active.copy()
        for p in np.flatnonzero(direct[:limit] < empty):
            # Match only bigrams close to the original page. Require a
            # repeated term so the hop cannot introduce unrelated pages.
            for pair in np.unique(pairs[p*block:(p+1)*block-1]):
                locations = matches(pair)
                if len(locations) > 1:
                    for offset in locations:
                        mark(offset, direct[p])
                        mark(offset+1, direct[p])
    return torch.from_numpy(active)


def matching_spans(document, question, *, width=80, count=6, max_occurrences=12):
    """Rank short verbatim passages using only rare 1–3 token matches.

    Search a document separate from the query. Each occurrence of a query
    n-gram gets weight n² / frequency, with a cap on document frequency.
    Sum nearby hits, then greedily retain nonoverlapping windows in source
    order. Neither labels nor the positions of inserted facts are inputs.
    """
    source, query = (np.asarray(x, dtype=np.int64) for x in (document, question))
    if min(width, count, max_occurrences) <= 0 or len(source) < width:
        raise ValueError("Invalid span geometry")
    for x in (source, query):
        if x.ndim != 1 or not len(x) or x.min() < 0 or x.max() >= 2**20:
            raise ValueError("Expected a nonempty sequence of 20-bit token IDs")
    # Three 20-bit token IDs fit in a signed 64-bit word without collisions.
    hits = {}
    sequence, terms = source, query
    for n in range(1, min(3, len(query))+1):
        if n > 1:
            sequence = (sequence[:-1] << 20) | source[n-1:]
            terms = (terms[:-1] << 20) | query[n-1:]
        for term in np.unique(terms):
            offsets = np.flatnonzero(sequence == term)
            if 0 < len(offsets) <= max_occurrences:
                for pos in offsets:
                    hits[int(pos)] = hits.get(int(pos), 0.) + n*n / len(offsets)
    spans = []
    while hits and len(spans) < count:
        places = np.array(sorted(hits))
        weights = np.cumsum([0.] + [hits[p] for p in places])
        left = np.maximum(0, np.minimum(places-width//2, len(source)-width))
        scores = weights[np.searchsorted(places, left+width)] - weights[np.searchsorted(places, left)]
        start = int(left[scores.argmax()])
        end = start+width
        spans.append((start, end))
        hits = {p: w for p,w in hits.items() if p < start-width//2 or p >= end+width//2}
    return sorted(spans)


def replay(ids, question_length, tokenizer, *, linked=False):
    """Add document excerpts immediately before the question. Keep the original tokens."""
    if not 0 < question_length < len(ids):
        raise ValueError("Missing question boundary")
    prefix, query = ids[:-question_length], ids[-question_length:]
    if linked:
        from history_index import HistoryIndex
        spans = HistoryIndex(prefix).find(query)
    else:
        spans = matching_spans(prefix, query)
    if not spans:
        return ids, []
    marker = tokenizer.encode("\n\nExcerpts from the same document, in source order.\n", add_special_tokens=False)
    separator = tokenizer.encode("\n...\n", add_special_tokens=False)
    evidence = marker[:]
    for start, end in spans:
        evidence.extend(prefix[start:end])
        evidence.extend(separator)
    return prefix + evidence + query, spans
