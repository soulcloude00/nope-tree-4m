"""Four-task curriculum and provenance checks for Qwen attention training."""
_FILLERS = [
    "Distributed worker node synced checkpoint metadata across regional replicas without error. ",
    "Background compaction job verified shard checksums and updated catalog timestamps. ",
    "Telemetry aggregator flushed metric buffers to cold storage during the maintenance window. ",
    "Routing daemon refreshed peer health probes and balanced ingress traffic across zones. ",
    "Quarterly supply audits confirmed balanced inventory across eastern and western depots. ",
    "Environmental monitoring stations reported steady barometric readings throughout the week. ",
    "Storage controller completed background scrubbing on volume blocks with zero parity faults. ",
    "Scheduler dispatched batch analytics jobs across idle compute pools under nominal load. ",
]

_WORDS = [
    "ORBIT", "QUARTZ", "COBALT", "PRISM", "NOVA", "VORTEX", "PULSE", "ZENITH",
    "AMBER", "CIPHER", "SOLAR", "VECTOR", "APEX", "TITAN", "FLUENT", "KINETIC",
]


def bindings(tok, names, values, depths, rng):
    """Permute both the requested order and the placement of the named records."""
    n = len(names)
    if n < 2 or n != len(values) or n != len(depths) or len(set(names)) != n or len(set(values)) != n:
        raise ValueError("Expected distinct keys and values with one depth per pair")
    placement = rng.sample(range(n), n)
    order = rng.sample(range(n), n)
    records = [(d, tok.encode(f"\n[VAULT RECORD] {names[i]} = {values[i]}\n", add_special_tokens=False))
               for d,i in zip(sorted(depths), placement)]
    query = ("\n\nRetrieve the exact values for " + ", ".join(names[i] for i in order)
             + " in that order. Reply with comma-separated key=value pairs.")
    answer = ", ".join(f"{names[i]}={values[i]}" for i in order)
    return records, query, answer


def pack_sample(length, prefix, question, middle, answer, records, filler):
    """Index all insertions in the original filler so adjacent notes cannot split each other."""
    spare = length - len(prefix) - len(question) - len(middle) - len(answer) - sum(len(x) for _,x in records)
    if spare < 0 or not answer or any(not 0 <= d <= 1 for d,_ in records):
        raise ValueError("The complete training record and answer must fit")
    text = filler(spare)
    if len(text) != spare:
        raise ValueError("Filler length mismatch")
    for depth, record in sorted(records, key=lambda x:x[0], reverse=True):
        pos = int(spare*depth)
        text[pos:pos] = record
    prompt = prefix + text + question + middle
    return prompt + answer, len(prompt)


def inherited_steps(checkpoint):
    """A legacy checkpoint may declare steps without recording their individual metrics."""
    step = int(checkpoint.get("global_step", 0))
    history = list(checkpoint.get("history", []))
    if step < len(history) or any(item["step"] != i for i,item in enumerate(history, step-len(history)+1)):
        raise ValueError("Inconsistent checkpoint steps and metrics")
    return step, history


def order_panel(tok, seed, placement, length=32768):
    """Hold positions and values fixed across all six orders of the same question."""
    from itertools import permutations
    import random

    if sorted(placement) != [0, 1, 2] or length < 4096:
        raise ValueError("Expected three distinct slots and a complete prefix")
    rng = random.Random(seed)
    keys = ["KEY_ALPHA", "KEY_BETA", "KEY_GAMMA"]
    values = [f"{word}-{number}" for word, number in zip(
        rng.sample(_WORDS, 3), rng.sample(range(1000, 10000), 3))]
    def encode(text):
        return tok.encode(text, add_special_tokens=False)
    filler = encode("".join(rng.sample(_FILLERS, len(_FILLERS))))
    start = encode("<|im_start|>user\n")
    history = (start + filler * (1+length//len(filler)))[:length]
    for depth, i in zip((.15,.50,.85), placement):
        note = encode(f"\n[VAULT RECORD] {keys[i]} = {values[i]}\n")
        offset = int(depth*length)
        history[offset:offset+len(note)] = note
    questions = []
    for order in permutations(range(3)):
        query = ", ".join(keys[i] for i in order)
        tail = encode(f"\n\nRetrieve the exact values for {query} from the log above."
                      " Reply with the three key=value pairs in that order, separated by commas."
                      "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        questions.append((order, tail))
    return history, dict(zip(keys, values)), questions


def sample_task(tok, seq_len: int, rng) -> tuple[str, list[int], int]:
    prefix = tok.encode("<|im_start|>user\n", add_special_tokens=False)
    mid = tok.encode("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", add_special_tokens=False)
    task_kind = rng.choice(["mk_niah", "multihop_vt", "code_trace", "agg_audit"])

    if task_kind == "mk_niah":
        n_keys = rng.randint(3, 4)
        names = [f"KEY_{chr(65 + i)}_{rng.randint(10, 99)}" for i in range(n_keys)]
        vals = [f"{rng.choice(_WORDS)}-{n}" for n in rng.sample(range(1000, 10000), n_keys)]
        depths = [rng.uniform(0.05, 0.92) for _ in range(n_keys)]
        inserts, q_text, a_text = bindings(tok, names, vals, depths, rng)

    elif task_kind == "multihop_vt":
        hops = rng.randint(3, 4)
        code = f"{rng.choice(_WORDS)}-{rng.randint(1000, 9999)}"
        vnames = [f"VAR_{n}" for n in rng.sample(range(100, 1000), hops)]
        facts = [f"\n[ASSIGN] {vnames[0]} = {code}\n"] + [
            f"\n[ASSIGN] {vnames[i]} = {vnames[i-1]}\n" for i in range(1, hops)
        ]
        depths = sorted([rng.uniform(0.05, 0.92) for _ in range(hops)])
        rng.shuffle(depths)  # arbitrary order!
        inserts = [(d, tok.encode(f, add_special_tokens=False)) for d, f in zip(depths, facts)]
        q_text = f"\n\nTrace the chain of assignments above. What is the resolved value of {vnames[-1]}?"
        chain = " = ".join(reversed(vnames)) + f" = {code}"
        a_text = chain

    elif task_kind == "code_trace":
        base_val = rng.randint(10, 95)
        mult = rng.randint(2, 9)
        offset = rng.randint(1, 40)
        res = base_val * mult + offset
        svc = f"svc_{rng.randint(10, 99)}"
        snippets = [
            f"\n# file: config_{svc}.py\nBASE_RATE_{svc.upper()} = {base_val}\n",
            f"\n# file: calc_{svc}.py\ndef compute_{svc}(x):\n    return x * {mult} + {offset}\n",
            f"\n# file: endpoint_{svc}.py\ndef run_{svc}():\n    return compute_{svc}(BASE_RATE_{svc.upper()})\n",
        ]
        depths = sorted([rng.uniform(0.06, 0.30), rng.uniform(0.38, 0.65), rng.uniform(0.72, 0.93)])
        inserts = [(d, tok.encode(s, add_special_tokens=False)) for d, s in zip(depths, snippets)]
        q_text = f"\n\nAcross the files above, what integer value does run_{svc}() return?"
        a_text = f"run_{svc}() calls compute_{svc}({base_val}) = {base_val} * {mult} + {offset} = {res}."

    else:  # agg_audit
        tag = f"ERR_{rng.choice(_WORDS)}_{rng.randint(10, 99)}"
        n_occ = rng.randint(3, 5)
        depths = sorted([rng.uniform(0.05, 0.92) for _ in range(n_occ)])
        node_ids = [f"node-{n}" for n in rng.sample(range(10, 100), n_occ)]
        inserts = [
            (d, tok.encode(f"\n[CRITICAL ALERT] code={tag} host={nid}\n", add_special_tokens=False))
            for d, nid in zip(depths, node_ids)
        ]
        q_text = f"\n\nHow many times did critical alert {tag} occur, and on which hosts?"
        a_text = f"{tag} occurred {n_occ} times on hosts: " + ", ".join(node_ids) + "."

    q_ids = tok.encode(q_text, add_special_tokens=False)
    a_ids = tok.encode(a_text + "<|im_end|>", add_special_tokens=False)
    def filler(n):
        shuffled = list(_FILLERS)
        rng.shuffle(shuffled)
        unit = tok.encode("".join(shuffled), add_special_tokens=False)
        return (unit * (n//len(unit)+1))[:n]

    full, prompt_len = pack_sample(seq_len, prefix, q_ids, mid, a_ids, inserts, filler)
    return task_kind, full, prompt_len
