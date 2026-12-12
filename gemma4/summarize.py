"""Summarize alternating matched trials with descriptive paired intervals."""
import json
import statistics as st
import sys
from pathlib import Path


def summarize(rows, method):
    if len(rows) != 6 or sorted(x["trial"] for x in rows) != list(range(6)):
        raise ValueError("Expected six paired trials")
    if len({row["tokens"] for row in rows}) != 1:
        raise ValueError("Pairs must use a common input length")
    for key in ("prefill_s", "decode_ms"):
        a = [x["dense"][key] for x in rows]
        b = [x[method][key] for x in rows]
        diff = [x-y for x, y in zip(a, b)]
        center = st.mean(diff)
        delta = 2.570582 * st.stdev(diff) / 6**0.5
        print(key, "dense", st.median(a), method, st.median(b), "ratio", round(st.median(a)/st.median(b), 3),
              "wins", sum(x > 0 for x in diff), "paired difference 95% t interval",
              round(center-delta, 4), round(center+delta, 4))
    for label in ("dense", method):
        print(label, "correct", sum(x[label]["correct"] for x in rows), "peak GiB", max(x[label]["peak_gib"] for x in rows))
    print("first matches", sum(x["first_match"] for x in rows), "max first KL", max(x["first_kl"] for x in rows))


if __name__ == "__main__":
    summarize(json.loads(Path(sys.argv[1]).read_text()), sys.argv[2])
