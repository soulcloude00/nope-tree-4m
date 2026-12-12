"""Search tokenized messages in host memory when the full transformer cache is unavailable."""
import numpy as np


class HistoryIndex:
    """An immutable document with token and adjacent-token postings.

    Index only a single authorized history. All coordinates are relative to
    that document. Retrieval cannot depend on answer keys or record boundaries.
    """

    def __init__(self, ids):
        raw = np.asarray(ids)
        if (raw.ndim != 1 or len(raw) < 2 or len(raw) >= 2**32 or raw.dtype.kind not in "iu"
                or raw.min() < 0 or raw.max() >= 2**20):
            raise ValueError("Expected a nonempty document of 20-bit token IDs")
        self.ids = raw.astype(np.uint32)
        self.offsets = np.bincount(self.ids).cumsum(dtype=np.uint32)
        self.single = self.ids.argsort(kind="stable").astype(np.uint32)
        pairs = self._pairs(self.ids)
        self.positions = pairs.argsort(kind="stable").astype(np.uint32)
        self.pairs = pairs[self.positions]

    @staticmethod
    def _pairs(ids):
        return (ids[:-1].astype(np.uint64) << 20) | ids[1:]

    @property
    def nbytes(self):
        return sum(t.nbytes for t in (self.ids, self.offsets, self.single, self.positions, self.pairs))

    def _hits(self, terms, *, link, limit):
        scores = {}
        for term in np.unique(terms).tolist():
            if term >= len(self.offsets):
                continue
            a, b = int(self.offsets[term-1]) if term else 0, int(self.offsets[term])
            if link < b-a <= limit:
                for p in self.single[a:b].tolist():
                    scores[p] = 1/(b-a)
        pairs = np.unique(self._pairs(terms))
        first, last = self.pairs.searchsorted(pairs), self.pairs.searchsorted(pairs, side="right")
        for a, b in zip(first.tolist(), last.tolist()):
            if link < b-a <= limit:
                for p in self.positions[a:b].tolist():
                    scores[p] = scores.get(p, 0.) + 4/(b-a)
        return scores

    def find(self, question, *, width=80, count=8, hops=2, max_count=12):
        """Find a bounded set of excerpts, following rare terms between passages.

        Each link round searches a short neighborhood surrounding the last
        matches for terms repeated elsewhere. Return excerpts in source order.
        """
        query = np.asarray(question)
        if (query.ndim != 1 or not 0 < len(query) <= 512 or query.dtype.kind not in "iu"
                or query.min() < 0 or query.max() >= 2**20):
            raise ValueError("Use a question of at most 512 token IDs")
        if not 4 <= width <= len(self.ids) or min(count, max_count) <= 0 or not 0 <= hops <= 2:
            raise ValueError("Invalid search budget")
        spans = []
        queries = [query.astype(np.uint32)]
        for level in range(hops+1):
            votes = {}
            for q in queries:
                for p, score in self._hits(q, link=int(level>0), limit=max_count).items():
                    if all(p < a-width//2 or p >= b+width//2 for a,b in spans):
                        votes[p] = votes.get(p, 0.) + score
            queries = []
            # Reserve some room for content linked from the first few hits.
            budget = count if level == hops else max(1, (count-len(spans)+1)//2)
            for _ in range(budget):
                if not votes or len(spans) >= count:
                    break
                points = np.array(sorted(votes))
                weights = np.cumsum([0.] + [votes[p] for p in points])
                left = (points-width//2).clip(0, len(self.ids)-width)
                strength = weights[points.searchsorted(left+width)]-weights[points.searchsorted(left)]
                i = int(strength.argmax())
                a = int(left[i])
                b = a+width
                spans.append((a, b))
                p = int(points[i])
                queries.append(self.ids[max(a, p-20):min(b, p+24)])
                votes = {p: score for p,score in votes.items() if p < a-width//2 or p >= b+width//2}
            if not queries or len(spans) >= count:
                break
        return sorted(spans)


class WordHistory:
    """Map case-folded words to exact character ranges before following passage links.

    This avoids differences between subword tokenizations of the same name
    after spaces, punctuation and line breaks. It assumes word-delimited text.
    """

    def __init__(self, text):
        from array import array
        import re

        if len(text) >= 2**32:
            raise ValueError("Use a document with less than 2^32 characters")
        self.pattern = re.compile(r"[^\W_]+")
        self.text = text
        starts, ids = array("I"), array("I")
        self.words = {}
        for match in self.pattern.finditer(text):
            starts.append(match.start())
            ids.append(self.words.setdefault(match.group().casefold(), len(self.words)))
        if len(self.words) >= 2**20:
            raise ValueError("Vocabulary exceeds the available token range")
        starts.append(len(text))
        self.starts = np.asarray(starts)
        self.index = HistoryIndex(ids)

    @property
    def nbytes(self):
        """Resident arrays, text and dictionary. Excludes allocator overhead."""
        import sys
        return (self.index.nbytes + self.starts.nbytes + sys.getsizeof(self.text) + sys.getsizeof(self.words)
                + sum(sys.getsizeof(k)+sys.getsizeof(v) for k,v in self.words.items()))

    def find(self, question, *, width=56, count=8, hops=2):
        tokens = [self.words.get(m.group().casefold(), 2**20-1) for m in self.pattern.finditer(question)]
        if not tokens:
            return []
        spans = self.index.find(tokens, width=width, count=count, hops=hops)
        return [(int(self.starts[lo]), int(self.starts[hi])) for lo,hi in spans]
