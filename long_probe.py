"""One reproducible prompt family with per-tokenizer lengths and absolute depths."""
import random


def codes(tok, length, seed):
    if not 8192 <= length <= 4_000_000:
        raise ValueError("Expected 8192 through 4000000 prompt tokens")
    rng = random.Random(seed)
    values = rng.sample(range(100000, 1000000), 3)
    names = ["Cedar", "Lapwing", "Juniper"]
    question = "Give the six-digit codes for Cedar, Lapwing and Juniper in that order, separated by spaces."
    messages = [{"role": "system", "content": "Reply using only the codes from the record."},
                {"role": "user", "content": "Here is the log.\n[NOTES]\n" + question}]
    template = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    before, after = [tok.encode(x, add_special_tokens=False) for x in template.split("[NOTES]")]
    filler = tok.encode("The support team reviewed the weekly report. Routine maintenance was completed. "
                        "The delivery schedule was confirmed with the regional office. "
                        "QA checks passed. The design team reviewed the notes and updated the documentation. ",
                        add_special_tokens=False)
    n = length - len(before) - len(after)
    tokens = before + (filler * (1 + n // len(filler)))[:n] + after
    for fraction, name, value in zip((0.15, 0.50, 0.85), names, values):
        words = tok.encode(f"\nThe six-digit code for {name} is {value}.\n", add_special_tokens=False)
        pos = int(length * fraction)
        tokens[pos:pos+len(words)] = words
    assert len(tokens) == length
    return tokens, values


def wiki_cases(tok, length, seed, background):
    """Three synthetic tasks sharing a disjoint, unrepeated corpus window per seed."""
    if len(background) < length or length < 8192:
        raise ValueError("Supply at least one complete corpus window")
    rng = random.Random(seed)
    depths = [rng.uniform(.1, .25), rng.uniform(.42, .58), rng.uniform(.75, .90)]
    keys = ("KEY_ALPHA", "KEY_BETA", "KEY_GAMMA")
    labels = rng.sample("ORBIT QUARTZ COBALT PRISM NOVA VORTEX PULSE ZENITH AMBER CIPHER".split(), 3)
    values = [f"{label}-{rng.randrange(1000,10000)}" for label in labels]
    a, b, c = [f"variable_{x}" for x in rng.sample(range(1000, 10000), 3)]
    code = rng.randrange(100000, 1000000)
    base, mult, inc = rng.randint(12, 85), rng.randint(2, 9), rng.randint(5, 40)
    cases = [
        ("bindings", [f"[VAULT RECORD] {key} = {value}" for key, value in zip(keys, values)],
         "Retrieve KEY_ALPHA, KEY_BETA, KEY_GAMMA in that order. Reply only with the three complete "
         "values separated by spaces.", " ".join(values)),
        ("tracking", [f"[ASSIGN] {a} = {code}", f"[ASSIGN] {b} = {a}", f"[ASSIGN] {c} = {b}"],
         f"Follow the assignments. What is the resolved value of {c}? Return only the integer.", str(code)),
        ("code", [f"# config_billing.py\nBASE_RATE_BILLING = {base}",
                  f"# calc_billing.py\ndef compute_billing(x):\n    return x * {mult} + {inc}",
                  "# endpoint_billing.py\ndef run_billing():\n    return compute_billing(BASE_RATE_BILLING)"],
         "Across the files, what value does run_billing() return? Return only the integer.", str(base*mult+inc)),
    ]
    for kind, records, question, expected in cases:
        chat = tok.apply_chat_template([{"role": "user", "content": "[CORPUS]\n\n" + question}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
        prefix, suffix = [tok.encode(s, add_special_tokens=False) for s in chat.split("[CORPUS]")]
        tokens = prefix + background[:length-len(prefix)-len(suffix)] + suffix
        for depth, record in zip(depths, records):
            piece = tok.encode("\n" + record + "\n", add_special_tokens=False)
            offset = int(length*depth)
            tokens[offset:offset+len(piece)] = piece
        assert len(tokens) == length
        yield kind, tokens, expected, depths, len(suffix)


def direct_answer(text):
    """LongBench-v2 direct-answer extraction. A malformed output counts as a miss."""
    import re

    text = text.replace("*", "")
    for pattern in (r"The correct answer is \(([A-D])\)", r"The correct answer is ([A-D])"):
        match = re.search(pattern, text)
        if match:
            return match.group(1)
    return None


def direct_ids(tok, template, row, limit, *, continuation=""):
    """Retain both ends of the formatted chat, including the actual question and choices."""
    import re

    fields = {"DOC": row["context"].strip(), "Q": row["question"].strip()}
    fields.update({"C_"+c: row["choice_"+c].strip() for c in "ABCD"})
    prompt = re.sub(r"\$(DOC|Q|C_[ABCD])\$", lambda match: fields[match.group(1)], template)
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    ids = tok.encode(text + continuation, add_special_tokens=False)
    full = len(ids)
    if full > limit:
        ids = ids[:limit//2] + ids[-(limit-limit//2):]
    return ids, full


def conversation_cases(tok, length, seed, background, *, bounds=False, alternate=False, support=False):
    """One token-identical past conversation with five independent follow-up questions."""
    if length < 16384 or len(background) < length:
        raise ValueError("Expected enough background tokens for the shared history")
    rng = random.Random(seed)
    codes = rng.sample(range(100000, 1000000), 4)
    cities = rng.sample(["Dublin", "Cairo", "Kyoto", "Lima", "Paris", "Oslo", "Seoul", "Madrid"], 4)
    base, mul, offset = rng.randrange(11, 60), rng.randrange(3, 9), rng.randrange(7, 25)
    records = [
        (.08, f"The check-in code for Silverfen is {codes[0]}."),
        (.13, f"Project Rosebay meets in {cities[0]}."),
        (.19, f"# rates.py\nGARDEN_FEE = {base}"),
        (.26, "Kira Lind coordinates the Juniper group."),
        (.33, f"The check-in code for Newbridge is {codes[3]}."),
        (.39, f"Project Rosedale meets in {cities[1]}."),
        (.48, f"The check-in code for Goldbrook is {codes[1]}."),
        (.55, f"# tariffs.py\ndef garden_total(x):\n    return x * {mul} + {offset}"),
        (.61, "The Juniper group will attend retreat RQX-492."),
        (.69, f"Retreat RQX-491 is hosted in {cities[1]}."),
        (.75, f"Retreat RQX-492 is hosted in {cities[2]}."),
        (.83, f"The check-in code for Oakford is {codes[2]}."),
        (.87, "# kiosk.py\ndef garden_charge():\n    return garden_total(GARDEN_FEE)"),
        (.94, f"Correction. Project Rosebay moved its meeting to {cities[3]} and canceled the old venue."),
    ]
    prompts = [
        ("bindings", "Give the check-in codes for Oakford, Silverfen and Goldbrook in that order. "
         "Reply only with the three codes, separated by spaces.", f"{codes[2]} {codes[0]} {codes[1]}"),
        ("tracking", "Which city hosts the retreat attended by Kira Lind's group? Reply with the city only.", cities[2]),
        ("update", "What is the current meeting city for Project Rosebay? Reply with the city only.", cities[3]),
        ("code", "Across the files, what value does garden_charge() return? Reply only with the integer.", str(base*mul+offset)),
        ("absent", "What is the check-in code for RZQ-916-Lakeford? Reply UNKNOWN if no code was given.", "UNKNOWN"),
    ]
    if alternate:
        # Hold out new names, phrasings, positions and near-miss identifiers.
        projects = rng.sample(["Daffodil", "Bluebell", "Starling", "Aster", "Brook", "Meadow"], 3)
        person = rng.choice(["Sora Birch", "Mila Cross", "Kai Nadir"])
        unit = rng.choice(["Prairie", "Ridgemont", "Verdant"])
        project = rng.choice(["Timberline", "Rainfall", "Sundial"])
        event = rng.randrange(1000, 8000)
        site = rng.choice(["lodge", "cafe", "station"])
        positions = sorted(rng.sample(range(4, 96), 16))
        notes = [
            f"Access pin for {projects[2]} is {codes[2]}.",
            f"Hold the {project} review in {cities[0]}.",
            f"# table.py\n{site.upper()}_UNITS = {base}",
            f"Entry for {person} lists their division as {unit}.",
            f"{unit} division has a reservation for summit NX-{event}.",
            f"Access pin for {projects[2]} Annex is {codes[3]}.",
            f"Summit NX-{event+1} takes place in {cities[1]}.",
            f"Access pin for {projects[0]} is {codes[0]}.",
            f"# fee.py\ndef price_{site}(units):\n    return {offset} + units * {mul}",
            f"Old plans had {project} in {cities[0]}.",
            f"Access pin for {projects[1]} is {codes[1]}.",
            f"Summit NX-{event} takes place in {cities[2]}.",
            f"Move the {project} review to {cities[3]}. This supersedes all previous plans.",
            f"# store.py\ndef total_{site}():\n    return price_{site}({site.upper()}_UNITS)",
            f"The {project} East review is in {cities[1]}.",
            f"The West division is booked for summit NX-{event+1}.",
        ]
        records = [(p/100, note) for p, note in zip(positions, notes)]
        prompts = [
            ("bindings", f"List the access pins of {projects[1]}, {projects[2]} and {projects[0]} in this order, "
             "without their annexes. Only the numbers separated by spaces.", f"{codes[1]} {codes[2]} {codes[0]}"),
            ("tracking", f"Where is the summit that {person}'s division booked? Give only the city.", cities[2]),
            ("update", f"After all the changes, where is the {project} review? Ignore the East review. "
             "Give just the city.", cities[3]),
            ("code", f"What integer does total_{site}() compute in the supplied modules? "
             "Reply with the result only.", str(base*mul+offset)),
            ("absent", "Find the access pin for Quasar PXQ-383. Say UNKNOWN if it is missing.", "UNKNOWN"),
        ]
    groups = ((0,7,10), (3,4,11), (1,12), (2,8,13), ()) if alternate else (
        (0,6,11), (3,8,10), (1,13), (2,7,12), ())
    return render_cases(tok, length, background, records, prompts, groups, bounds=bounds, support=support)


def render_cases(tok, length, background, records, prompts, groups, *, bounds=True, support=True):
    """Build independent questions with a shared exact token prefix."""
    if len(background) < length or len(prompts) != len(groups):
        raise ValueError("Insufficient background or missing support groups")
    history = [dict(role="user", content="Keep these project notes for later.\n[NOTES]"),
               dict(role="assistant", content="I have the notes. What would you like to know?")]

    def render(messages, generate):
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=generate, enable_thinking=False)
        return [tok.encode(s, add_special_tokens=False) for s in text.split("[NOTES]")]

    before, past_end = render(history, False)
    turns = []
    for kind, question, answer in prompts:
        a, b = render(history+[dict(role="user", content=question)], True)
        if a != before:
            raise ValueError("Chat formatting changed the beginning of the history")
        # Only the exact shared token prefix is reusable.
        common = next((i for i,(x,y) in enumerate(zip(b, past_end)) if x != y), min(len(b), len(past_end)))
        past_end = past_end[:common]
        turns.append((kind, b, answer))
    head = before + background[:length-len(before)-len(past_end)] + past_end
    for depth, note in records:
        words = tok.encode("\n"+note+"\n", add_special_tokens=False)
        i = int(depth*length)
        head[i:i+len(words)] = words
    assert len(head) == length
    cases = [(kind, b[len(past_end):], answer) for kind, b, answer in turns]
    if support:
        # Held separately for scoring after retrieval. No retrieval function sees these labels.
        return head, cases, (len(before), length-len(past_end)), {
            key: [records[i][1] for i in group] for (key,_,_),group in zip(cases, groups)
        }
    if bounds:
        return head, cases, (len(before), length-len(past_end))
    return head, cases


def letter_ids(tok, prefix):
    """Require that each next letter is one token following this exact prefix."""
    stem = tok.encode(prefix, add_special_tokens=False)
    choices = []
    for letter in "ABCD":
        ids = tok.encode(prefix+letter, add_special_tokens=False)
        if len(ids) != len(stem)+1 or ids[:-1] != stem or tok.decode(ids[-1:]) != letter:
            raise ValueError("Choice is not a stable one-token continuation")
        choices.append(ids[-1])
    if len(set(choices)) != 4:
        raise ValueError("Duplicate choice tokens")
    return choices
