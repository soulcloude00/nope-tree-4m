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
