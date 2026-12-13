"""A lexical control for changed word order. No field names or number rules."""
from collections import Counter, defaultdict
from math import factorial, fsum, isqrt, log
import re

WORD = re.compile(rb"[A-Za-z0-9]+")


def inclusion(source, pattern, forced):
    """Count all order-preserving alignments covering the required positions.

    Return one integer per source position, counting alignments including that
    position. A forward and a backward pass suffice for every candidate.
    """
    n,k = len(source),len(pattern)
    if k>n or not k:
        return [0]*n

    def advance(a,i,x):
        b = [0]*(k+1) if i in forced else a.copy()
        for j,t in enumerate(x):
            if source[i] == t:
                b[j+1] += a[j]
        return b

    rows = [[1]+[0]*k]
    for i in range(n):
        rows.append(advance(rows[-1],i,pattern))
    tail = [1]+[0]*k
    result = [0]*n
    for i in range(n-1,-1,-1):
        result[i] = sum(rows[i][j]*tail[k-1-j] for j,t in enumerate(pattern) if source[i]==t)
        tail = advance(tail,i,pattern[::-1])
    return result


class Terms:
    """Index complete lines of a supplied history. Store recent offsets per distinct term."""

    def __init__(self, data, probes=32):
        if not isinstance(data,bytes) or not data or type(probes) is not int or probes < 1:
            raise ValueError("Expected history bytes and a positive posting budget")
        self.data, self.probes = data, probes
        self.count = Counter()
        self.recent = {}
        self.rows = 0
        start = 0
        while start < len(data):
            line = self.line(start)
            words = set(WORD.findall(line.lower()))
            self.rows += bool(words)
            for word in words:
                self.count[word] += 1
                matches = self.recent.setdefault(word,[])
                if len(matches) == probes:
                    del matches[0]
                matches.append(start)
            start += len(line)+1

    def line(self, at):
        stop = self.data.find(b"\n",at)
        return self.data[at:stop] if stop >= 0 else self.data[at:]

    def discover(self):
        """Find words interchangeable in the same observed context.

        Collapse low-frequency words to holes. Varying one *frequent* term
        while holding the whole remaining pattern fixed reveals an alternative.
        Read only retained offsets, never the queries.
        """
        self.threshold = isqrt(self.rows)
        common = {w for w,n in self.count.items() if n>self.threshold}
        rows = {i for w in common for i in self.recent[w]}
        patterns = defaultdict(set)
        self.patterns = Counter()
        for at in rows:
            tokens = WORD.findall(self.line(at).lower())
            if len(tokens)>32:
                continue
            terms = tuple(w if w in common else None for w in tokens)
            self.patterns[terms] += 1
            for j,w in enumerate(terms):
                if w is not None:
                    patterns[terms[:j],terms[j+1:]].add(w)
        self.slots = {w for values in patterns.values() if len(values)>1 for w in values}
        self.examples = defaultdict(set)
        for pattern in self.patterns:
            for _,_,_,gap in self.gaps(pattern):
                self.examples[gap].add(pattern)
        return self.slots

    def gaps(self, pattern):
        """All one-block deletions that leave an observed shorter template."""
        for i in range(len(pattern)):
            for j in range(i+1,len(pattern)+1):
                gap = pattern[i:j]
                if None not in gap:
                    continue
                shorter = pattern[:i]+pattern[j:]
                if shorter in self.patterns:
                    yield i,j,shorter,gap

    def share(self, pattern, forced, tokens, scores):
        # Give an edit support only from *different* template types. A single
        # ambiguous record must never be able to endorse its own deletion.
        for i,j,shorter,gap in self.gaps(pattern):
            if any(i<=z<j for z in forced):
                continue
            supporting = self.examples.get(gap,())
            votes = len(supporting)-int(pattern in supporting)
            if votes:
                for p,t in enumerate(tokens):
                    if t in scores and not i<=p<j:
                        scores[t] += votes*self.patterns[shorter]

    def resolve(self, at, required, choices, *, share):
        """Weight every candidate by the support of templates that include it."""
        tokens = WORD.findall(self.line(at).lower())
        if len(tokens)>32:
            return None
        pattern = tuple(w if self.count[w]>self.threshold else None for w in tokens)
        forced = {i for i,w in enumerate(tokens) if w in required}
        if not any(pattern[i] is None for i in forced):
            return None  # no rare identifier in the question
        scores = {w:0 for w in choices}
        n = len(tokens)
        if share:
            self.share(pattern,forced,tokens,scores)
            best = max(scores.values())
            winners = [w for w,v in scores.items() if v==best]
            if best and len(winners)==1:
                return winners[0]
            scores = dict.fromkeys(winners,0)
        # Multiplying by n! makes the reciprocal-binomial weights integers.
        for template,count in self.patterns.items():
            k = len(template)
            if not len(forced)<k<=n or not required.intersection(template):
                continue
            weight = count*factorial(k)*factorial(n-k)
            support = inclusion(pattern,template,forced)
            for i,w in enumerate(tokens):
                if w in scores:
                    scores[w] += weight*support[i]
        best = max(scores.values())
        winners = [w for w,v in scores.items() if v==best]
        return winners[0] if best and len(winners)==1 else None

    def read(self, query, *, mode="shared"):
        """Return one word with its source line's offset, or abstain."""
        if not isinstance(query,bytes) or mode not in ("plain","guard","slots","aligned","shared"):
            raise ValueError("Expected query bytes and an overlap policy")
        words = set(WORD.findall(query.lower()))
        candidates = {i for w in words for i in self.recent.get(w,())}
        required = set()
        if mode in ("slots","aligned","shared"):
            if not hasattr(self,"slots"):
                self.discover()
            required = self.slots & words
            if required:
                required |= {w for w in words if 0<self.count[w]<=self.threshold}
        weight = {w:log((1+self.rows)/(1+self.count[w])) for w in words}
        best, at = 0., -1
        for start in candidates:
            matched = words.intersection(WORD.findall(self.line(start).lower()))
            # With explicit shared alternatives, a rephrased update can have
            # lower lexical overlap than an older entry. Prefer the last full key.
            score = float(required <= matched) if required else fsum(weight[w] for w in matched)
            if (score,start) > (best,at):
                best, at = score,start
        if not best:
            return None
        source = {w.lower():w for w in WORD.findall(self.line(at))}
        absent = sorted(source.keys()-words,key=self.count.get)
        if not absent:
            return None
        if mode in ("aligned","shared") and required:
            rare = [w for w in absent if self.count[w]<=self.threshold]
            if len(rare)>1:
                chosen = self.resolve(at,required,rare,share=mode=="shared")
                return (source[chosen],at) if chosen else None
        if len(absent) >= 2:
            first, second = [self.count[w] for w in absent[:2]]
            anchor = min(self.count[w] for w in source.keys() & words)
            # If two unknown terms are rarer than everything the query matched,
            # it may be missing the subject itself. Break no rarity ties.
            if first == second or (mode != "plain" and second < anchor):
                return None
        return source[absent[0]],at
