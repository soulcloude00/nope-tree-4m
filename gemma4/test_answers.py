from dataclasses import replace

import pytest
import torch

from .answers import questions
from .chat import branch, excerpt_prompt
from .runner import Context
from .test_tree import CFG, model


class Text:
    eos_token_id = 1

    def encode(self, s, **kwargs):
        return list(map(ord,s))

    def decode(self, ids, **kwargs):
        return "".join(map(chr,ids))

    def apply_chat_template(self, messages, **kwargs):
        return "".join(m["content"]+"|" for m in messages)


@pytest.mark.parametrize("seed", [509, 613, 877, 1129, 1303, 1409, 1511, 1621])
def test_new_questions_keep_answers_and_exclude_evidence_from_recent(seed):
    tok = Text()
    old = None
    for n in (16384,65536):
        ids, cases, (lo,hi), support = questions(tok, n, seed, [32]*n, alternate=seed>=1303)
        assert len(ids) == n
        assert len(cases) == 5 and len(set(t[2] for t in cases)) == 5
        if old:
            assert old == cases
        old = cases
        for key, suffix, expected in cases:
            past = tok.decode(ids[lo:hi-256])
            short = tok.decode(excerpt_prompt(tok, ids, lo, hi-256, suffix, None, [], words=True))
            assert all(s in past and s not in short for s in support[key])
            if key != "absent":
                assert expected not in short
            else:
                assert not support[key] and "Redshank" not in past


@pytest.mark.parametrize("cfg", [None, replace(CFG, sample=1,offload_after=0)])
def test_branches_are_isolated_even_after_longer_answer(cfg):
    m = model()
    ctx = Context(m, 192, cfg)
    ids = torch.randint(3, 90, (127,))
    ctx.step(ids)
    old = ctx.cache.copy()
    mode = "dense" if cfg is None else "1"
    def ask(suffix):
        return branch(ctx, Text(), len(ids), old, suffix, mode, 5)
    initial = ask([61, 15, 27])
    ask([41, 23, 80, 14, 59, 48, 6, 29, 33])
    repeat = ask([61, 15, 27])
    assert initial[0] == repeat[0]
    assert initial[1]["answer_digest"] == repeat[1]["answer_digest"]


def test_matched_questions_outputs_and_evidence_are_paired():
    import json
    from pathlib import Path
    from collections import Counter
    from hashlib import sha256

    report = json.loads((Path(__file__).parents[1]/"results"/"gemma4_answer_validation.json").read_text())
    histories = report["env"]["history"]
    assert len({h[k] for h in histories for k in ("matched_digest", "archive_digest")}) == 8
    answers = Counter()
    for h in histories:
        cases = questions(Text(), 16384, h["seed"], [32]*16384)[1]
        assert all(t > 0 for t in h["prefill_s"].values())
        for kind, _, expected in cases:
            group = [r for r in report["rows"] if r["seed"] == h["seed"] and r["task"] == kind]
            assert len(group) == 6 and {r["method"] for r in group} == {
                "dense","original","weighted","learned_weighted","recent","nearby"}
            for r in group:
                assert r["expected"] == expected
                assert r["exact"] == (r["answer_digest"] == sha256(expected.encode()).hexdigest())
                assert 0 < r["first_s"] <= r["total_s"] and r["output"] <= 40
                archive = r["method"] in ("recent","nearby")
                assert r["length"] == (4000000 if archive else 65536)
                if archive:
                    assert len(r["covered"]) == {"absent": 0, "update": 2}.get(kind, 3)
                answers[r["method"]] += r["exact"]
    assert len(report["rows"]) == 120
    assert answers == dict(dense=19,original=10,weighted=6,learned_weighted=10,recent=4,nearby=15)


def test_followup_pairs_resident_and_archive_readouts_on_both_panels():
    import json
    from collections import Counter
    from hashlib import sha256
    from pathlib import Path

    root = Path(__file__).parents[1] / "results"
    before = json.loads((root / "gemma4_answer_validation.json").read_text())
    report = json.loads((root / "gemma4_reference_check.json").read_text())
    env, rows = report["env"], report["rows"]
    history = env["history"]
    assert len(rows) == 160 and len(history) == 8 and env["references"]
    assert len({h[k] for h in history for k in ("matched_digest", "archive_digest")}) == 16
    for h, original in zip(history, before["env"]["history"]):
        for k in ("seed", "matched_digest", "archive_digest"):
            assert h[k] == original[k]
    control = {(r["seed"], r["task"]):r for r in before["rows"] if r["method"] == "nearby"}
    scores, evidence = Counter(), Counter()
    for i, h in enumerate(history):
        fresh = i >= 4
        assert h["alternate"] == fresh and h["prefill_s"]["shared_sparse"] > 0
        assert h["with_symbols_bytes"] >= h["bytes"] and h["symbols_s"] > 0
        cases = questions(Text(), 16384, h["seed"], [32]*16384, alternate=fresh)[1]
        for task, _, expected in cases:
            group = [r for r in rows if (r["seed"],r["task"]) == (h["seed"],task)]
            assert len(group) == 4 and {r["method"] for r in group} == {
                "resident_sparse", "resident_full", "nearby", "references"}
            for r in group:
                method = r["method"]
                assert r["expected"] == expected
                assert r["exact"] == (r["answer_digest"] == sha256(expected.encode()).hexdigest())
                assert 0 < r["first_s"] <= r["total_s"] and 0 <= r["output"] <= env["limit"]
                scores[fresh, method] += r["exact"]
                if method.startswith("resident_"):
                    assert r["length"] == 65536 and r["peak_gib"] > 0
                    continue
                assert r["length"] == 4000000 and 0 < r["prompt"] <= 4096 - env["limit"]
                assert len(r["covered"]) == {"absent":0, "update":2}.get(task,3)
                evidence[fresh, method] += sum(r["covered"])
                if not fresh and method == "nearby":
                    original = control[h["seed"], task]
                    assert all(r[k] == original[k] for k in ("prompt", "answer_digest", "covered"))
    for method, counts in (("resident_sparse",(9,11)), ("resident_full",(17,14)),
                           ("nearby",(15,10)), ("references",(19,15))):
        assert (scores[False, method], scores[True, method]) == counts
    assert evidence == {(False,"nearby"):39, (True,"nearby"):27,
                        (False,"references"):43, (True,"references"):41}


def test_readout_kernels_repeat_the_same_decoded_answers():
    import json
    from hashlib import sha256
    from pathlib import Path

    root = Path(__file__).parents[1] / "results"
    original = json.loads((root / "gemma4_reference_check.json").read_text())
    report = json.loads((root / "gemma4_readout_kernels.json").read_text())
    env = report["env"]
    assert len(env["kernels"]) == 9 and max(env["kernels"].values()) < .003
    for key in ("dataset_fingerprint", "skip_rows", "matched_length", "limit", "chunk"):
        assert env[key] == original["env"][key]
    for key in ("seed", "matched_digest", "alternate"):
        assert [h[key] for h in env["history"]] == [h[key] for h in original["env"]["history"]]
    controls = {(r["seed"], r["task"]): r for r in original["rows"] if r["method"] == "resident_full"}
    assert len(controls) == 40 and len(report["rows"]) == 120
    for key, expected in controls.items():
        group = [r for r in report["rows"] if (r["seed"], r["task"]) == key]
        assert {r["method"] for r in group} == {"resident_full", "grouped", "split"}
        for r in group:
            for field in ("length", "expected", "answer_digest", "exact", "new", "output"):
                assert r[field] == expected[field]
            assert r["exact"] == (sha256(r["expected"].encode()).hexdigest() == r["answer_digest"])
            assert 0 < r["first_s"] <= r["total_s"] and r["peak_gib"] > 0
