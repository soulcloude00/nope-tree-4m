"""Infer a possible field slot from earlier unlabeled questions in the same session."""
from collections import OrderedDict
from itertools import permutations

from .roles import NUMBER, normalize
from .transfer import WORD


class Frames:
    """Record alternatives at one word position. Ignore number values, writes and known fields."""

    def __init__(self, transfer, capacity=256):
        if type(capacity) is not int or capacity<1 or len(transfer.labels)!=3 or set(transfer.labels)!={0,1,2}:
            raise ValueError("Expected a positive capacity and one training name for each of three fields")
        self.names = transfer.names
        self.known = transfer.known
        self.capacity = capacity
        self.frames = OrderedDict()
        self.current = []

    def observe(self, question):
        """Return a word and its three alternatives including itself, or defer to the reader."""
        self.current = []
        if not isinstance(question,bytes):
            raise ValueError("Expected question bytes")
        line = normalize(question)
        if len(NUMBER.findall(line))!=1 or len(line)>512:
            return None
        terms = list(WORD.finditer(line))
        if any(t[0] in self.names for t in terms):
            return None
        groups = []
        for match in terms:
            word = match[0]
            if word in self.known:
                continue
            key = line[:match.start()],line[match.end():]
            words = self.frames.setdefault(key,set())
            self.frames.move_to_end(key)
            if len(self.frames)>self.capacity:
                self.frames.popitem(last=False)
            if len(words)<4:
                words.add(word)
            if len(words)<=3:
                self.current.append(word)
            if len(words)==3:
                groups.append((word,tuple(sorted(words))))
        # More than one slot could be responsible. A fourth term rules out a unique triple.
        return groups[0] if len(groups)==1 else None

    def connected(self):
        """Accept one connected triple witnessed by at least two question forms."""
        if not self.current:
            return None
        edges = [v for v in self.frames.values() if len(v)>1]
        candidates = []
        for word in self.current:
            component = {word}
            for _ in range(3):
                updated = component.union(*(v for v in edges if component & v))
                if updated==component or len(updated)>3:
                    break
                component = updated
            if len(updated)==3 and sum(bool(updated & v) for v in edges)>=2:
                candidates.append((word,tuple(sorted(updated))))
        return candidates[0] if len(candidates)==1 else None


def match_triple(transfer, group, *, assign=True):
    """Either require a bijection or let each word independently choose the closest label."""
    if group is None:
        return None
    word,words = group
    if transfer.external is not None and any(w not in transfer.external for w in words):
        return None
    scores = (transfer.vectors(words) @ transfer.fields.T).tolist()
    i = words.index(word)
    if assign:
        pairs = [(sum(scores[k][j] for k,j in enumerate(p)),p) for p in permutations(range(3))]
        pairs.sort(reverse=True)
        if pairs[0][0]==pairs[1][0]:
            return None
        selected = pairs[0][1][i]
    else:
        row = scores[i]
        if row.count(max(row))>1:
            return None
        selected = row.index(max(row))
    return transfer.labels[selected],word


def consensus(model, spelling, group):
    """Accept only complete permutations that agree at every position."""
    if group is None:
        return None
    word,words = group
    for w in words:
        option = (w,words)
        x = match_triple(model,option)
        if x is None or x!=match_triple(spelling,option):
            return None
        if w==word:
            selected = x
    return selected


def witnesses(statements, names):
    """Latest literal co-occurrence. No numeric role prediction or proposed answer here."""
    latest = {}
    for line in statements:
        fields = {names[w] for w in WORD.findall(normalize(line)) if w in names}
        digits = NUMBER.findall(line)
        if len(fields)==1 and len(digits)==2:
            slot, = fields
            a,b = digits
            latest[a,slot],latest[b,slot] = b,a
    return latest


def supported(model, spelling, group):
    """Require direct evidence for the chosen pair as well as global agreement."""
    vote = consensus(model,spelling,group)
    if vote and any(vote==match_triple(t,group,assign=False) for t in (model,spelling)):
        return vote
    return None


def verified_change(key,pick,memory,latest):
    """Reject unsupported changes. The witness index never supplies the answer."""
    if pick:
        address = key,pick[0]
        if address in memory and memory[address]==latest.get(address):
            return pick
    return None


class Session:
    """One set of completed station records and one chronological question stream."""

    def __init__(self,reader,encoder,statements):
        from .roles import index_records
        from .transfer import Transfer

        self.reader = reader
        self.model = Transfer(None,encoder)
        self.spelling = Transfer(None,None)
        self.tracker = Frames(self.model)
        self.memory = index_records(reader,statements)
        self.latest = witnesses(statements,self.model.names)

    def ask(self,question):
        """Return the code, selected class and alternative word, if the change was approved."""
        if not isinstance(question,bytes) or len(NUMBER.findall(question))!=1:
            raise ValueError("Expected a question with one number")
        key = NUMBER.search(question)[0]
        self.tracker.observe(question)
        proposal = supported(self.model,self.spelling,self.tracker.connected())
        change = verified_change(key,proposal,self.memory,self.latest)
        if change is None:
            change = self.reader([question])[0][0],None
        field,word = change
        return self.memory.get((key,field)),field,word
