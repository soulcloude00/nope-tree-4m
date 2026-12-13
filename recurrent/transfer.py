"""Transfer field names using the frozen byte LM and the original record reader."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

import torch
import torch.nn.functional as F

from .generate import load
from .model import ByteLM
from .roles import (ALTERNATES, FRESH, FIELDS, NUMBER, TRAIN, Reader, encode, examples,
                    normalize, paired_pretraining, panel, predict, save_reader, tune)

WORD = re.compile(rb"[a-z]+")
GLOVE_SHA = "4934d4708bf3d65f28fc984dbbfa18af9cbd2505d166a7258a1a957808559b43"
NEW = (
    "Please check {f} for station {s}.",
    "At station {s}, can I get the {f} digits?",
    "Station {s} — tell me its {f} number.",
    "Which digits belong under {f} at station {s}?",
)
# No field in these three sets starts with the initial of its training label.
DISTANT = (("enrollment", "shipping", "permission"),
           ("listing", "consignment", "entry"),
           ("directory", "mailing", "clearance"))


def schema(aliases=False):
    """Infer terms exclusive to one class and shared background words from TRAIN."""
    data, labels = examples(TRAIN, ("", "Update. ", "Today, ", "Notice. ", "Record. "), aliases)
    classes = defaultdict(set)
    for line, i in zip(data, labels[:, :3].argmax(1).tolist(), strict=True):
        for word in WORD.findall(line):
            classes[word].add(i)
    field = {w: min(s) for w, s in classes.items() if len(s) == 1}
    return field, set(classes)-field.keys()


@torch.inference_mode()
def features(encoder, words, mode):
    """No read from a document. A single leading space marks the word boundary."""
    ids, _ = encode([b" "+w for w in words])
    if encoder is None:
        h = F.one_hot(ids, 256).float()
    else:
        h, _ = encoder.segment(ids, memory=None)
    first = F.normalize(h[:, 1])
    avg = F.normalize((h*(ids != 0).unsqueeze(-1)).sum(1))
    if mode == "first":
        return first
    if mode == "mean":
        return avg
    if mode != "both":
        raise ValueError("Unexpected word representation")
    return F.normalize(torch.cat((first, avg), dim=-1))


def glove(path):
    """Optional external-data control. Read compressed text only, with a pinned digest."""
    import numpy as np

    if sha256(path.read_bytes()).hexdigest() != GLOVE_SHA:
        raise ValueError("Expected the Gensim GloVe Wiki Gigaword 100d archive")
    table = {}
    with gzip.open(path, "rb") as file:
        count, width = map(int, next(file).split())
        for line in file:
            key, raw = line.split(b" ", 1)
            if WORD.fullmatch(key):
                table[key] = torch.from_numpy(np.fromstring(raw, dtype=np.float32, sep=" ", count=width))
    return table


class Transfer:
    """Leave writes and questions with a learned term entirely on the same reader."""

    def __init__(self, reader, encoder, *, mode="both", aliases=False, external=None):
        self.reader = reader
        self.encoder = encoder
        self.mode = mode
        self.external = external
        self.names, self.background = schema(aliases)
        self.known = self.background | self.names.keys()
        self.cache = {}
        self.labels = [self.names[w] for w in sorted(self.names)]
        self.fields = self.vectors(sorted(self.names))
        background = sorted(w for w in self.background if external is None or w in external)
        self.center = self.vectors(background).mean(0)

    def vectors(self, words):
        if self.external is not None:
            return F.normalize(torch.stack([self.external[w] for w in words]))
        unseen = list(dict.fromkeys(w for w in words if w not in self.cache))
        if unseen:
            for w, v in zip(unseen, features(self.encoder, unseen, self.mode), strict=True):
                self.cache[w] = v.clone()
        return torch.stack([self.cache[w] for w in words])

    def match(self, line):
        """Expose the actual winning word so evaluation can detect shortcuts."""
        if len(NUMBER.findall(line)) != 1:
            return None
        words = WORD.findall(line.lower())
        if any(w in self.names for w in words):
            return None
        unknown = [w for w in words if w not in self.known and
                   (self.external is None or w in self.external)]
        if not unknown:
            return None
        # Subtract the mean similarity to non-field training words. This
        # penalizes generic context words that match every label well.
        scores = self.vectors(unknown) @ (self.fields-self.center).T
        i, j = divmod(int(scores.argmax()), len(self.labels))
        return self.labels[j], unknown[i]

    def resolve(self, line):
        match = self.match(line)
        return match[0] if match else None

    def __call__(self, lines):
        slots = [self.resolve(line) for line in lines]
        original = [line for line, slot in zip(lines, slots) if slot is None]
        kept = iter(self.reader(original) if original else ())
        return [next(kept) if slot is None else (slot, 0) for slot in slots]


def datasets():
    for name, words in (("known", FIELDS), ("renamed", ALTERNATES)):
        cases = [panel(s, forms=FRESH, question_fields=words)[1:] for s in (11027,11161,11903)]
        yield name, cases
    for name, vocab in (("new_phrasing", (ALTERNATES,)), ("different_initials", DISTANT)):
        cases = []
        for seed in (17011, 17021, 17027):
            # Every wording asks about every field at every station.
            writes, queries = None, []
            for fields in vocab:
                for template in NEW:
                    forms = FRESH[:6] + ((template, None),)*4
                    _, lines, pairs = panel(seed, forms=forms, question_fields=fields)
                    if writes is not None and lines != writes:
                        raise RuntimeError("Unmatched histories")
                    writes = lines
                    queries.extend(pairs)
            cases.append((writes, queries))
        yield name, cases


def answers(reader, cases):
    return [p for writes, questions in cases for p in predict(reader, writes, questions)]


def attribution(reader, name, cases, predictions):
    """Test labels are used here only, after the reader has committed to its answers."""
    names = DISTANT if name == "different_initials" else (ALTERNATES,)
    fields = {w.encode():i for group in names for i,w in enumerate(group)}
    correct = 0
    decisions = {}
    questions = [pair for _, queries in cases for pair in queries]
    for (query, truth), observed in zip(questions, predictions, strict=True):
        line = normalize(query)
        if line not in decisions:
            word, = [w for w in WORD.findall(line) if w in fields]
            decision = reader.match(line)
            if decision is None:
                decisions[line] = False, False
            else:
                slot, chosen = decision
                decisions[line] = word == chosen, slot == fields[word]
        correct += all(decisions[line]) and observed == truth
    return dict(forms=len(decisions), word=sum(v[0] for v in decisions.values()),
                field=sum(v[1] for v in decisions.values()), both=sum(map(all,decisions.values())),
                strict_correct=correct)


def paired(truth, original, proposed):
    old = [a == t for a, t in zip(original, truth, strict=True)]
    new = [a == t for a, t in zip(proposed, truth, strict=True)]
    return dict(correct=sum(new), gained=sum(b and not a for a,b in zip(old,new)),
                lost=sum(a and not b for a,b in zip(old,new)), missing=proposed.count(None),
                digest=sha256(b"\0".join(x or b"" for x in proposed)).hexdigest())


def panel_data():
    sets = dict(datasets())
    truths = {k: [v for _, pairs in cases for _, v in pairs] for k, cases in sets.items()}
    panels = {}
    for name, cases in sets.items():
        raw = b"\n".join(x for logs, pairs in cases for x in logs+[q+b"\0"+v for q,v in pairs])
        panels[name] = dict(questions=len(truths[name]), sha256=sha256(raw).hexdigest(),
                            forms=len({normalize(q) for _, pairs in cases for q,_ in pairs}))
    return sets, truths, panels


def compare_encoders(checkpoint, others, lr=.0015):
    """Change only the frozen word encoder. Hold writes and the base reader fixed."""
    torch.set_num_threads(1)
    sets, truths, panels = panel_data()
    env = dict(task="transfer_scale", seeds=[37,101,149], torch=str(torch.__version__), panels=panels,
               lr=lr, encoders={}, readers={}, references={})
    readers = {}
    for seed in env["seeds"]:
        readers[seed], env["readers"][str(seed)] = tune(load(checkpoint), seed, lr=lr)
    reference = {}
    for name, cases in sets.items():
        ref = [answers(reader, cases) for reader in readers.values()]
        reference[name] = ref
        env["references"][name] = [paired(truths[name], p, p) for p in ref]
    base = json.loads(checkpoint.with_suffix(".json").read_text())
    rows = []
    for path in (checkpoint, *others):
        meta = json.loads(path.with_suffix(".json").read_text())
        if (meta["fit"]["first_batch"] != base["fit"]["first_batch"] or
                any(meta[k] != base[k] for k in ("steps","length","batch","seed","corpus"))):
            raise ValueError("Unmatched encoder training")
        model = load(path)
        count = sum(p.numel() for p in model.parameters())
        key = f'{meta["model"]}/{count}/{meta.get("readout","silu")}'
        if key in env["encoders"]:
            raise ValueError("Duplicate encoder")
        env["encoders"][key] = meta["sha256"]
        encoder = Reader(model).model
        for i, (seed, reader) in enumerate(readers.items()):
            method = Transfer(reader, encoder)
            scores = {}
            for name, cases in sets.items():
                pred = answers(method, cases)
                scores[name] = paired(truths[name], reference[name][i], pred)
                if name != "known":
                    scores[name]["attribution"] = attribution(method, name, cases, pred)
            rows.append(dict(encoder=key, seed=seed, scores=scores))
            print(key, seed, {k: v["correct"] for k,v in scores.items()}, flush=True)
        del model, encoder, method
    return dict(env=env, rows=rows)


def run(checkpoint, control=None, vectors=None, lr=.0015, save=None):
    torch.set_num_threads(1)
    configs = {"recurrent": checkpoint}
    if control is not None:
        paired_pretraining(checkpoint, control)
        configs["transformer"] = control
    external = glove(vectors) if vectors else None
    sets, truths, panels = panel_data()
    env = dict(task="transfer", seeds=[37,101,149], torch=str(torch.__version__), training={}, panels=panels,
               glove=GLOVE_SHA if vectors else None, lr=lr)
    rows = []
    for family, path in configs.items():
        kind = family+"_tree"
        encoder = Reader(load(path, kind=kind)).model
        meta = json.loads(path.with_suffix(".json").read_text())
        env["training"][family] = dict(sha256=meta["sha256"], width=encoder.token.embedding_dim,
                                        layers=len(encoder.blocks), first_batch=meta["fit"]["first_batch"])
        for seed in env["seeds"]:
            base, info = tune(load(path, kind=kind), seed, lr=lr)
            if family == "recurrent" and seed == 37 and save:
                save_reader(base, save)
            taught, known = tune(load(path, kind=kind), seed, aliases=True, lr=lr)
            torch.manual_seed(seed)
            random = Reader(ByteLM(kind, encoder.token.embedding_dim, len(encoder.blocks))).model
            methods = {mode: Transfer(base, encoder, mode=mode) for mode in ("first","mean","both")}
            methods["random"] = Transfer(base, random)
            methods["letters"] = Transfer(base, None)
            if external is not None:
                methods["glove"] = Transfer(base, None, external=external)
            scores = {}
            for name, cases in sets.items():
                truth = truths[name]
                ref = answers(base, cases)
                scores[name] = {"base": paired(truth, ref, ref)}
                for key, reader in methods.items():
                    pred = answers(reader, cases)
                    scores[name][key] = paired(truth, ref, pred)
                    if name != "known":
                        scores[name][key]["attribution"] = attribution(reader, name, cases, pred)
                if name in ("known", "renamed"):
                    ref = answers(taught, cases)
                    guarded = Transfer(taught, encoder, aliases=True)
                    scores[name]["taught"] = paired(truth, ref, ref)
                    scores[name]["taught_transfer"] = paired(truth, ref, answers(guarded, cases))
                print(family, seed, name, {k:v["correct"] for k,v in scores[name].items()}, flush=True)
            rows.append(dict(family=family, seed=seed, reader=info, taught=known, scores=scores))
    return dict(env=env, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("recurrent/local/wiki37.safetensors"))
    parser.add_argument("--control", type=Path)
    parser.add_argument("--encoders", type=Path, nargs="+", help="Compare additional frozen byte checkpoints")
    parser.add_argument("--vectors", type=Path)
    parser.add_argument("--lr", type=float, default=.0015)
    parser.add_argument("--save", type=Path, help="Save the canonical-only recurrent reader with seed 37")
    parser.add_argument("--write", type=Path, required=True)
    args = parser.parse_args()
    if args.encoders:
        if args.control or args.vectors or args.save:
            parser.error("The encoder comparison uses only frozen checkpoints and the original learned reader")
        report = compare_encoders(args.checkpoint, args.encoders, args.lr)
    else:
        report = run(args.checkpoint, args.control, args.vectors, args.lr, args.save)
    args.write.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
