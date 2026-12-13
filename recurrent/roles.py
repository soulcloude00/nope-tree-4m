"""A supervised test of number roles with matched recurrent and attention controls."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
import re

import torch

from .generate import load, train
from .model import ByteLM
from .stream_eval import records

FIELDS = ("registry", "dispatch", "access")
ALTERNATES = ("registration", "shipment", "admission")
# Each template specifies the position of the station among the two numeric spans.
# A query has one span. All numeric identities are removed before classification.
TRAIN = (
    ("Station {s} now has the {f} code {v}.", 0),
    ("The {f} code of station {s} changed to {v}.", 0),
    ("For station {s}, use {v} as the {f} code.", 0),
    ("Station {s} lists {v} for {f}.", 0),
    ("Use {v} as the {f} code for station {s}.", 1),
    ("The {f} code {v} belongs to station {s}.", 1),
    ("An update assigned {v} to station {s} for {f}.", 1),
    ("Code {v} indicates the {f} value at station {s}.", 1),
    ("Which {f} code goes with station {s}?", None),
    ("Give the {f} value of station {s}.", None),
    ("Station {s} requires a code for {f}.", None),
    ("For station {s}, what is the {f} code?", None),
)
VALIDATE = (
    ("The record for station {s} gives {v} for {f}.", 0),
    ("The station {s} {f} value is now {v}.", 0),
    ("For {f}, enter {v} against station {s}.", 1),
    ("The revised code {v} is for {f} at station {s}.", 1),
    ("Find the {f} number for station {s}.", None),
    ("What does station {s} list for {f}?", None),
)
TEST = (
    ("Station {s} uses {v} for its {f} code.", 0),
    ("The current {f} number for station {s} reads {v}.", 0),
    ("At station {s} set the {f} code to {v}.", 0),
    ("The value {v} appears under {f} for station {s}.", 1),
    ("For {f} the code {v} applies to station {s}.", 1),
    ("Assign {v} to the {f} record of station {s}.", 1),
    ("Look up station {s} and report its {f} code.", None),
    ("What number is used for {f} by station {s}?", None),
    ("I need the {f} code associated with station {s}.", None),
    ("Station {s} needs its {f} number.", None),
)
FRESH = (
    ("The clerk entered {v} for {f} at station {s}.", 1),
    ("The {f} department gave station {s} number {v}.", 0),
    ("For station {s}, the new {f} number will be {v}.", 0),
    ("Station {s} received number {v} from {f}.", 0),
    ("{v} is the active {f} number at station {s}.", 1),
    ("On the {f} list, {v} stands for station {s}.", 1),
    ("Can you read the {f} entry at station {s}?", None),
    ("Fetch the number assigned to station {s} by {f}.", None),
    ("At station {s}, which number is in the {f} column?", None),
    ("Show the {f} details for station {s}.", None),
)
NUMBER = re.compile(rb"[0-9]+")


def normalize(text):
    return NUMBER.sub(b"0", text.strip().lower())


def examples(templates, prefixes, aliases=False):
    data, labels = [], []
    for pi, prefix in enumerate(prefixes):
        for ti, (form, position) in enumerate(templates):
            for idx, field in enumerate(FIELDS):
                if aliases and (ti + pi) % 2:
                    field = ALTERNATES[idx]
                line = prefix + form.format(s=4121, v=9613, f=field)
                data.append(normalize(line.encode()))
                labels.append([float(idx == i) for i in range(3)] + [0 if position is None else 1-2*position])
    return data, torch.tensor(labels, dtype=torch.double)


def encode(data):
    """The input gives only span boundaries. The labels determine each span's role."""
    ids = torch.nn.utils.rnn.pad_sequence([torch.tensor(list(x)) for x in data], batch_first=True)
    cuts = (ids == 48).long().cumsum(1) - (ids == 48).long()
    pools = [(ids != 0) & (cuts == i) for i in range(3)]
    pools += [(ids == 48) & (cuts == i) for i in range(2)]
    masks = torch.stack(pools, dim=1).float()
    return ids, masks/masks.sum(2, keepdim=True).clamp_min(1)


def hidden(model, ids, masks):
    vectors, _ = model.segment(ids, memory=None)
    return (masks @ vectors).flatten(1)


def tune(model, seed, *, aliases=False, steps=160, lr=.0015):
    """Train the recurrent encoder and classifier. Validation picks a checkpoint."""
    import copy
    import torch.nn.functional as F

    starts = ("", "Update. ", "Today, ", "Notice. ", "Record. ")
    data, labels = examples(TRAIN, starts, aliases=aliases)
    valid, target = examples(VALIDATE, ("", "Change. "))
    ids, masks = encode(data)
    vx, vm = encode(valid)
    labels, target = labels.float(), target.float()
    torch.manual_seed(seed)
    reader = Reader(model)
    reader.model.read = None
    head = torch.nn.Linear(5*model.token.embedding_dim, 4, bias=False)
    params = list(model.parameters())+list(head.parameters())
    optimizer = torch.optim.AdamW(params, lr=lr)
    rng = torch.Generator().manual_seed(seed+900)
    draws = torch.randint(len(data), (steps, 24), generator=rng)
    best = None

    def loss(logits, y):
        field = F.cross_entropy(logits[:, :3], y[:, :3].argmax(-1))
        order = F.softplus(-logits[:, 3]*y[:, 3])
        return field + (order * y[:, 3].abs()).sum()/y[:, 3].abs().sum().clamp_min(1)

    for step, batch in enumerate(draws, 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        output = head(hidden(model, ids[batch], masks[batch]))
        objective = loss(output, labels[batch])
        objective.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        optimizer.step()
        if step % 10 == 0 or step == steps:
            with torch.no_grad():
                pred = head(hidden(model.eval(), vx, vm))
                hit = pred[:, :3].argmax(1) == target[:, :3].argmax(1)
                ok = hit & ((target[:, 3] == 0) | (pred[:, 3].sign() == target[:, 3]))
                criterion = (-int(ok.sum()), float(loss(pred, target)))
                if best is None or criterion < best[0]:
                    best = criterion, step, copy.deepcopy(model.state_dict()), head.weight.T.double().clone()
    model.load_state_dict(best[2])
    reader.weights = best[3]
    return reader, dict(seed=seed, parameters=sum(x.numel() for x in params),
                        draws=sha256(draws.numpy().tobytes()).hexdigest(), steps=steps, batch=24,
                        training=len(data), validation=len(valid), unique=len(set(data)),
                        selected=best[1], correct=-best[0][0], loss=round(best[0][1], 7))


class Reader:
    """Use a dedicated copy of the model as a line encoder with four linear outputs."""

    def __init__(self, model):
        self.model = model.eval()
        self.model.head = torch.nn.Identity()
        self.cache = {}

    @torch.no_grad()
    def features(self, data):
        new = list(dict.fromkeys(x for x in data if x not in self.cache))
        for start in range(0, len(new), 128):
            group = new[start:start+128]
            vectors = hidden(self.model, *encode(group))
            for text, vector in zip(group, vectors):
                self.cache[text] = vector.double()
        return torch.stack([self.cache[x] for x in data])

    def fit(self):
        data, labels = examples(TRAIN, ("", "Update. ", "Today, ", "Notice. ", "Record. "))
        verify, target = examples(VALIDATE, ("", "Change. "))
        x, v = self.features(data), self.features(verify)
        kernel = x @ x.T
        scores, candidates = {}, {}
        for penalty in (.01, .1, 1., 10., 100.):
            weights = x.T @ torch.linalg.solve(kernel + penalty*torch.eye(len(x), dtype=x.dtype), labels)
            pred = v @ weights
            right = pred[:, :3].argmax(-1) == target[:, :3].argmax(-1)
            direction = (pred[:, 3].sign() == target[:, 3]) | (target[:, 3] == 0)
            scores[penalty] = int((right & direction).sum())
            candidates[penalty] = weights
        selected = max(scores, key=scores.get)
        self.weights = candidates[selected]
        return dict(training=len(data), validation=len(verify), correct=scores, selected=selected,
                    parameters=self.weights.numel())

    def __call__(self, lines):
        scores = self.features([normalize(x) for x in lines]) @ self.weights
        return list(zip(scores[:, :3].argmax(-1).tolist(), (scores[:, 3] < 0).long().tolist()))


def lexical(lines, *, aliases=False):
    """Explicit parser for the three known field words and 'station <number>'."""
    result = []
    for text in lines:
        line = text.lower()
        subject = re.search(rb"\bstation\s+([0-9]+)", line)
        words = set(re.findall(rb"[a-z]+", line))
        names = FIELDS + ALTERNATES if aliases else FIELDS
        field = next((i % 3 for i,f in enumerate(names) if f.encode() in words), None)
        if field is None or subject is None:
            result.append((None, None))
        else:
            result.append((field, NUMBER.findall(line).index(subject[1])))
    return result


def index_records(reader, statements):
    """Index completed two-number lines, overwriting any older assignment."""
    memory = {}
    labels = reader(statements)
    for line, (field, index) in zip(statements, labels, strict=True):
        if field is not None:
            numbers = NUMBER.findall(line)
            memory[numbers[index], field] = numbers[1-index]
    return memory


def predict(reader, statements, questions):
    """Read out a stored byte string for each one-number query."""
    memory = index_records(reader, statements)
    queries = reader([query for query, _ in questions])
    return [memory.get((NUMBER.search(q)[0], slot)) for (q, _),(slot, _) in zip(questions, queries, strict=True)]


def evaluate(reader, statements, questions):
    predicted = predict(reader, statements, questions)
    return dict(correct=sum(a == b for a,(_,b) in zip(predicted, questions)), missing=predicted.count(None),
                count=len(questions), digest=sha256(b"\0".join(p or b"" for p in predicted)).hexdigest())


def previous(seed):
    log, cases = records(seed)
    statements = [line for line in log.splitlines() if len(NUMBER.findall(line)) == 2]
    questions = [(q.strip(), str(writes[-1][1]).encode()) for _,writes,_,q in cases]
    return sha256(log).hexdigest(), statements, questions


def panel(seed, fields=FIELDS, forms=TEST, question_fields=None):
    """Equal-length, disjoint identifiers and values. Every station has three fields."""
    aliases = dict(zip(fields, question_fields or fields, strict=True))
    rng = random.Random(seed)
    stations = rng.sample(range(100000, 999999), 24)
    values = iter(rng.sample(range(100000, 999999), 180))
    assignments = [(s,f) for s in stations for f in fields]
    rng.shuffle(assignments)
    writes = assignments + rng.sample(assignments, 24)
    lines, truths = [], {}
    for i,(s,f) in enumerate(writes):
        code = next(values)
        while code in stations:
            code = next(values)
        template = forms[i%6][0]
        lines.append(template.format(s=s,v=code,f=f).encode())
        truths[s,f] = str(code).encode()
    questions = [(forms[6+i%4][0].format(s=s,f=aliases[f]).encode(), truths[s,f])
                 for i,(s,f) in enumerate(assignments)]
    payload = b"\n".join(lines + [q+b"\0"+a for q,a in questions])
    return sha256(payload).hexdigest(), lines, questions


def save_reader(reader, output):
    from safetensors.torch import save_file

    if output.suffix != ".safetensors" or output.exists():
        raise ValueError("Choose an unused .safetensors path")
    output.parent.mkdir(parents=True, exist_ok=True)
    state = reader.model.state_dict()
    state["roles.weight"] = reader.weights.T.float().contiguous()
    save_file(state, str(output))
    return sha256(output.read_bytes()).hexdigest()


def paired_pretraining(path, control):
    """Require the same text, sampling recipe and training budget."""
    left, right = [json.loads(p.with_suffix(".json").read_text()) for p in (path, control)]
    same = ("seed", "steps", "batch", "length", "torch", "corpus")
    if (left["model"] != "recurrent_tree" or right["model"] != "transformer_tree"
            or any(left[k] != right[k] for k in same)
            or any(left.get(k, v) != right.get(k, v) for k, v in (("width", 96), ("layers", 3), ("lr", .003)))
            or left["fit"]["first_batch"] != right["fit"]["first_batch"]
            or any(x["fit"]["trace"][-1]["step"] != x["steps"] for x in (left, right))):
        raise ValueError("The two checkpoints must share training data and budget")
    return dict(recurrent=left, transformer=right)


def run(checkpoint, save=None, control=None):
    torch.set_num_threads(1)
    pretrained = Reader(load(checkpoint))
    torch.manual_seed(37)
    random_features = Reader(ByteLM("recurrent_tree"))
    env = dict(task="roles", seeds=[37, 101, 149], checkpoint=sha256(checkpoint.read_bytes()).hexdigest(),
               torch=torch.__version__, pretrained=pretrained.fit(), random=random_features.fit(),
               readers={}, demo="aliases_37")
    methods = {"first_key": lambda lines: [(0, 0)]*len(lines), "lexical": lexical,
               "random": random_features, "pretrained": pretrained}
    rows = []

    def compare(task, seed, case):
        digest, entries, queries = case
        scores = {name:evaluate(fn, entries, queries) for name,fn in methods.items()}
        rows.append(dict(task=task, seed=seed, digest=digest, writes=len(entries), scores=scores))

    for seed in (3877, 4523, 6301):
        compare("previous", seed, previous(seed))
    for seed in (9701, 9743, 9829):
        compare("new", seed, panel(seed))
        compare("both_renamed", seed, panel(seed, ALTERNATES))
    conditions = (("base", None, False), ("aliases", None, True),
                  ("random", "recurrent_tree", False), ("random_aliases", "recurrent_tree", True),
                  ("transformer", "transformer_tree", False), ("transformer_aliases", "transformer_tree", True))
    if control is not None:
        env["pretraining"] = paired_pretraining(checkpoint, control)
        conditions += (("transformer_pretrained", "control", False),
                       ("transformer_pretrained_aliases", "control", True))
    for seed in env["seeds"]:
        for name, kind, aliases in conditions:
            torch.manual_seed(seed)
            if kind == "control":
                model = load(control, kind="transformer_tree")
            else:
                model = ByteLM(kind) if kind else load(checkpoint)
            key = f"{name}_{seed}"
            reader, info = tune(model, seed, aliases=aliases)
            methods[key], env["readers"][key] = reader, info
            if save and key == env["demo"]:
                env["reader_sha256"] = save_reader(reader, save)
            print(key, info, flush=True)
    methods["lexical_aliases"] = lambda lines: lexical(lines, aliases=True)
    for seed in (11027, 11161, 11903):
        compare("fresh", seed, panel(seed, forms=FRESH))
        compare("query_renamed", seed, panel(seed, forms=FRESH, question_fields=ALTERNATES))
    return dict(env=env, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=Path("recurrent/local/wiki37.safetensors"))
    parser.add_argument("--write", type=Path, required=True)
    parser.add_argument("--save", type=Path, help="Optional new path for the seed-37 reader")
    pair = parser.add_mutually_exclusive_group()
    pair.add_argument("--train-control", type=Path, help="Train and save the CPU Transformer before comparison")
    pair.add_argument("--control", type=Path, help="Use a previously trained CPU Transformer")
    args = parser.parse_args()
    if args.train_control:
        torch.set_num_threads(3)
        train(args.train_control, kind="transformer_tree")
    report = run(args.checkpoint, args.save, args.control or args.train_control)
    args.write.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
