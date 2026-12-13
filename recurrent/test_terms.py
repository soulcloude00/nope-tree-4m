"""Tests of the line retrieval control, independent of any language model."""
from itertools import combinations
import json
from pathlib import Path
import random

import pytest

from .summarize import summarize
from .terms import Terms, inclusion


def test_forward_backward_counts_equal_all_subsequence_alignments_with_required_positions():
    rng = random.Random(25619)
    for _ in range(400):
        source = rng.choices([None,b"a",b"b"],k=rng.randrange(11))
        pattern = rng.choices([None,b"a",b"b"],k=rng.randrange(10))
        forced = {i for i in range(len(source)) if rng.random()<.3}
        explicit = [0]*len(source)
        for where in combinations(range(len(source)),len(pattern)):
            if forced.issubset(where) and [source[j] for j in where]==pattern:
                for j in where:
                    explicit[j] += 1
        assert inclusion(source,pattern,forced) == explicit


def test_covering_an_anchor_handles_extra_rare_terms_and_updates():
    lines = [f"name{i} has {w} value{i}{w}".encode()
             for i in range(35) for w in ("green","blue","orange")]
    prefix = b"\n".join(lines)
    line = b"name2 signed by Sandy has green Turtle"
    # Extra common words let us distinguish an insertion from the actual
    # value. Both rare names are otherwise equally probable.
    noise = [f"name{i} signed by x{i} has green y{i}".encode() for i in range(3,20)]
    raw = b"\n".join([prefix,*noise,line])
    memory = Terms(raw,128)
    assert memory.read(b"find Green for name2",mode="slots") is None
    assert memory.read(b"find Green for name2") == (b"Turtle",raw.rfind(line))
    assert memory.read(b"find blue for name2")[0] == b"value2blue"
    assert memory.read(b"find green for name404") is None
    assert memory.read(b"unknown") is None
    assert all(len(postings)<=128 for postings in memory.recent.values())


def test_unresolvable_alignment_abstains_and_input_contract_is_checked():
    text = b"\n".join(f"user{i} {field} value{i}{field} nonce{i}{field}".encode()
                      for i in range(16) for field in ("light","dark"))
    reader = Terms(text)
    assert reader.read(b"what is light on user0") is None
    assert reader.read(b"") is None
    with pytest.raises(ValueError):
        Terms(b"")
    with pytest.raises(ValueError):
        Terms(b"x",0)
    with pytest.raises(ValueError):
        reader.read("x")
    with pytest.raises(ValueError):
        reader.read(b"x",mode="unrecognized")


def test_original_histories_and_independent_structured_controls():
    root = Path(__file__).parent/"results"
    data = json.loads((root/"terms.json").read_text())
    stream = json.loads((root/"prefix_trials.json").read_text())
    scores = summarize(data)
    assert [r["sha256"] for r in data["rows"][:3]] == [r["sha256"] for r in stream["rows"]]
    assert scores["historical/paraphrase/shared"]["correct"] == 72
    assert scores["historical/absent_subject/plain"]["correct"] == 0
    assert scores["historical/absent_subject/shared"]["correct"] == 72
    assert scores["dense/revised/shared"]["correct"] == 288
    assert scores["transfer/distractor/shared"] == dict(queries=355,correct=350,abstained=5)
    for task in ("dense","noisy","insert","transfer"):
        for panel in ("absent_subject","absent_field"):
            assert scores[f"{task}/{panel}/shared"] == dict(queries=576,correct=576,abstained=576)
    data["rows"][-1]["scores"]["absent_subject"]["shared"]["correct"] -= 1
    with pytest.raises(ValueError,match="lexical outcome"):
        summarize(data)
