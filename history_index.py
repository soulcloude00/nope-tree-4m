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
        symbols = getattr(self, "symbols", None)
        extra = 0 if symbols is None else (sys.getsizeof(symbols) +
                sum(sys.getsizeof(k)+sys.getsizeof(v)+sum(map(sys.getsizeof, v)) for k,v in symbols.items()))
        return (self.index.nbytes + self.starts.nbytes + sys.getsizeof(self.text) + sys.getsizeof(self.words)
                + sum(sys.getsizeof(k)+sys.getsizeof(v) for k,v in self.words.items()) + extra)

    def find(self, question, *, width=56, count=8, hops=2):
        tokens = [self.words.get(m.group().casefold(), 2**20-1) for m in self.pattern.finditer(question)]
        if not tokens:
            return []
        spans = self.index.find(tokens, width=width, count=count, hops=hops)
        return [(int(self.starts[lo]), int(self.starts[hi])) for lo,hi in spans]

    def _compounds(self, tokens, starts, text):
        """Remember separators between the components of identifiers."""
        compounds = {}
        for pair, pos in zip(self.index._pairs(tokens).tolist(), starts[1:]):
            separator = text[int(pos)-1]
            if separator in "_-":
                compounds.setdefault(pair, set()).add(separator)
        return compounds

    def _candidates(self, tokens, linked, names, compounds, query):
        """Group IDF-weighted unigram and bigram hits around an anchor."""
        starts, values = [], []
        max_freq = min(2048, max(4, len(self.index.ids)//200))
        pairs = np.unique(self.index._pairs(tokens))
        left = self.index.pairs.searchsorted(pairs)
        right = self.index.pairs.searchsorted(pairs, side="right")
        for pair, a, b in zip(pairs.tolist(), left.tolist(), right.tolist()):
            if linked < b-a <= max_freq:
                starts.append(self.index.positions[a:b])
                values.append(np.full(b-a, 2.0*np.log1p(max_freq/(b-a))))
            # An identifier can be rare even when its space-separated
            # counterpart is a common phrase. Bound posting scans.
            if pair in compounds and linked < b-a <= 2048:
                matches = [i for i in self.index.positions[a:b].tolist()
                           if self.text[int(self.starts[i+1])-1] in compounds[pair]]
                if len(matches) > linked:
                    starts.append(np.asarray(matches, dtype=np.uint32))
                    values.append(np.full(len(matches), 6.0*np.log1p(max_freq/len(matches))))
        for word in np.unique(tokens).tolist():
            if word >= len(self.index.offsets):
                continue
            a = int(self.index.offsets[word-1]) if word else 0
            b = int(self.index.offsets[word])
            if linked < b-a <= (2048 if not linked and word in names else max_freq):
                starts.append(self.index.single[a:b])
                boost = 4.0 if word in names and word not in query else 1.0
                values.append(np.full(b-a, boost*np.log1p(max_freq/(b-a))))
        if not starts:
            return []
        places, inv = np.unique(np.concatenate(starts).astype(np.int64), return_inverse=True)
        weight = np.bincount(inv, weights=np.concatenate(values))
        sums = np.cumsum(np.r_[0., weight])
        scores = weight + sums[places.searchsorted(places+7)]-sums[places.searchsorted(places-6)]
        if linked and names and query:
            # A newly discovered name or identifier is stronger when the
            # surrounding text mentions other terms from the question.
            fresh = np.isin(self.index.ids[places], list(names-query))
            if fresh.any():
                positions = places[fresh, None] + np.arange(-6, 7)
                neighborhood = self.index.ids[positions.clip(0, len(self.index.ids)-1)]
                scores[fresh] *= 1 + np.isin(neighborhood, list(query)).sum(axis=1).clip(max=2)
        rank = np.argsort(-scores, kind="stable")[:128]
        return [(int(places[i]), float(scores[i])) for i in rank]

    def _links(self, p):
        """Follow names and symbols within a line and its indented continuation."""
        mid = int(self.starts[p])
        lo = self.text.rfind("\n", max(0, mid-256), mid)
        hi = self.text.find("\n", mid, mid+256)
        while 0 <= hi < mid+256 and self.text[hi+1:hi+2] in (" ", "\t"):
            hi = self.text.find("\n", hi+1, mid+256)
        # Match the posting dtype so searchsorted needn't widen the entire
        # offsets array to match the default Python integer type.
        a = max(0, p-8, int(self.starts.searchsorted(np.uint32(lo+1))))
        b = min(len(self.index.ids), p+16, int(self.starts.searchsorted(np.uint32(hi))) if hi >= 0 else p+16)
        names = {int(self.index.ids[i]) for i in range(a,b) if self.text[int(self.starts[i])].isupper()}
        ids = self.index.ids[a:b]
        compounds = self._compounds(ids, self.starts[a:b], self.text)
        return ids, names, compounds

    def prepare_symbols(self):
        """Optionally index Python declarations once. Never execute archived code."""
        import re
        declaration = re.compile(
            r"(?m)^[ \t]*(?:(?:async[ \t]+)?def[ \t]+([^\W\d]\w*)[ \t]*\(|([^\W\d]\w*)[ \t]*=(?!=))")
        self.symbols = {}
        for match in declaration.finditer(self.text):
            name = match.group(1) or match.group(2)
            at = match.start(match.lastindex)
            self.symbols.setdefault(name, []).append(at)
        return self

    def _declarations(self, question, width, count):
        """Resolve named code references and up to two levels of dependencies."""
        import re
        table = getattr(self, "symbols", {})
        if not table:
            return []
        identifier = re.compile(r"\b[^\W\d]\w*\b")
        texts, selected, seen = [question], [], set()
        for depth in range(3):
            pending = []
            for text in texts:
                for m in identifier.finditer(text):
                    name = m.group()
                    if name in seen or name not in table:
                        continue
                    if depth == 0 and "_" not in name and not name.isupper() and not text[m.end():].lstrip().startswith("("):
                        continue
                    seen.add(name)
                    # Bound ambiguous references and prefer recent declarations.
                    for at in reversed(table[name][-2:]):
                        pos = int(self.starts.searchsorted(np.uint32(at)))
                        if any(abs(pos-p) < width for p in selected):
                            continue
                        selected.append(pos)
                        if len(selected) == count:
                            return selected
                        hi = self.text.find("\n", at, at+512)
                        while hi >= 0 and self.text[hi+1:hi+2] in (" ", "\t"):
                            hi = self.text.find("\n", hi+1, at+512)
                        pending.append(self.text[at:hi if hi >= 0 else at+512])
            texts = pending
        return selected

    def nearby(self, question, *, width=44, count=8, references=False):
        """Expand compact phrase matches through at most two local links."""
        matches = list(self.pattern.finditer(question))
        terms = [m.group().casefold() for m in matches]
        if not terms:
            return []
        if len(terms) > 512 or not 16 <= width <= len(self.index.ids) or not 1 <= count <= 32:
            raise ValueError("Invalid search bounds")
        variants = [terms]
        singular = [t[:-1] if len(t)>3 and t.endswith("s") and not t.endswith("ss") else t for t in terms]
        if singular != terms:
            variants.append(singular)
        query = {self.words[t] for t in terms if t in self.words and len(t) >= 4}
        end = self.index.offsets
        query = {t for t in query if int(end[t]) - (int(end[t-1]) if t else 0) <= 2048}
        frontier = []
        starts = [m.start() for m in matches]
        for variant in variants:
            tokens = np.asarray([self.words.get(t, 2**20-1) for t in variant], dtype=np.uint32)
            frontier.append((tokens, set(), self._compounds(tokens, starts, question), 1.))
        selected = self._declarations(question, width, count) if references else []
        names_in_question = {self.words[t] for m,t in zip(matches,terms)
                             if references and m.group().istitle() and t in self.words and self.words[t] in query}
        base = {}
        for depth in range(3):
            if len(selected) == count:
                break
            votes = {}
            for context, names, compounds, strength in frontier:
                for p, score in self._candidates(context, int(depth>0), names if depth else names_in_question, compounds, query):
                    if any(abs(p-anchor) < width for anchor in selected):
                        continue
                    votes[p] = max(votes.get(p, 0.), score*strength)
            if not votes:
                break
            if depth == 0:
                base = votes.copy()
            else:
                # Prefer links corroborated by another term in the question.
                for p in votes:
                    votes[p] += max(base.get(p+j, 0.) for j in range(-6, 7)) * .6
            maximum = max(votes.values())
            budget = count-len(selected)
            if depth < 2:
                budget = (budget+1)//2
            frontier = []
            start_count = len(selected)
            ranked = sorted(votes, key=votes.get, reverse=True)
            if depth == 0 and len(names_in_question) > 1:
                # Cover each distinct name before repeatedly matching one of them.
                priority = []
                for p in ranked:
                    if any(abs(p-other) < width for other in priority):
                        continue
                    nearby = self.index.ids[max(0,p-6):p+7].tolist()
                    if names_in_question.intersection(nearby):
                        priority.append(p)
                        names_in_question.difference_update(nearby)
                        if not names_in_question or len(priority) == budget:
                            break
                ranked = priority + ranked
            for p in ranked:
                if any(abs(p-other) < width for other in selected):
                    continue
                selected.append(p)
                if depth < 2:
                    frontier.append((*self._links(p), (votes[p]/maximum)**1.5))
                if len(selected)-start_count >= budget:
                    break
            if len(selected) == count:
                break
        return [(int(self.starts[max(0,p-width//2)]), int(self.starts[min(len(self.index.ids),p+(width+1)//2)]))
                for p in sorted(selected)]


def excerpt_prompt(tok, ids, lo, pos, suffix, index, spans, *, words):
    """Compose a short native prompt in source order without changing the archive."""
    sep = tok.encode("\n...\n", add_special_tokens=False)
    marker = tok.encode("\nEarlier excerpts in source order.\n", add_special_tokens=False)
    prompt = ids[:lo]
    if spans:
        prompt.extend(marker)
    for a,b in spans:
        snippet = tok.encode(index.text[a:b], add_special_tokens=False) if words else ids[lo+a:lo+b]
        prompt.extend(snippet)
        prompt.extend(sep)
    prompt.extend(ids[pos:])
    prompt.extend(suffix)
    return prompt
