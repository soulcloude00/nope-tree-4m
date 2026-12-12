"""No weights needed for curriculum, scoring and training history checks."""
import io
from itertools import permutations
import random
import re

import pytest
import torch

from qwen_training import bindings, inherited_steps, order_panel, pack_sample, sample_task
from score_probes import assignment_score


class Text:
    @staticmethod
    def encode(text, **kwargs):
        return list(map(ord, text))

    @staticmethod
    def decode(tokens):
        return "".join(map(chr, tokens))


def test_every_placement_and_answer_order_occurs_with_the_same_truth():
    truth = dict(A="NOVA-1529",B="EMBER-1363",C="CORAL-4150")
    seen = set()
    rng = random.Random(61)
    for _ in range(512):
        records, question, answer = bindings(Text, list(truth), list(truth.values()), [.7,.3,.5], rng)
        pairs = [Text.decode(r).split("[VAULT RECORD] ")[1].strip().split(" = ") for _,r in records]
        assert dict(pairs) == truth
        order = [item.split("=")[0] for item in answer.split(", ")]
        assert ", ".join(order) in question
        assert dict(item.split("=") for item in answer.split(", ")) == truth
        seen.add((tuple(p[0] for p in pairs), tuple(order)))
    assert len(seen) == 36


def test_overlapping_offsets_never_split_a_record_or_clip_an_answer():
    records = [(.91,[8]*55), (.92,[9]*53)]
    args = ([1],[3],[5],[6,7],records,lambda n:[0]*n)
    sample, split = pack_sample(256, *args)
    assert split == 254 and sample[split:] == [6,7]
    assert all(bytes(record) in bytes(sample) for _,record in records)
    with pytest.raises(ValueError):
        pack_sample(106, *args)


def test_full_curriculum_is_deterministic_and_labeled():
    kinds = set()
    for seed in range(100):
        kind, ids, split = sample_task(Text, 4096, random.Random(seed))
        assert (kind,ids,split) == sample_task(Text,4096,random.Random(seed))
        kinds.add(kind)
        assert len(ids) == 4096 and 0 < split < 4096
        assert Text.decode(ids[split:]).endswith("<|im_end|>")
        if kind == "multihop_vt":
            lhs = re.findall(r"\[ASSIGN\] (VAR_\d+) =", Text.decode(ids))
            assert len(set(lhs)) == len(lhs) >= 3
    assert kinds == {"mk_niah","multihop_vt","code_trace","agg_audit"}


def test_optimizer_restart_does_not_erase_earlier_steps_or_repeat_draws():
    assert inherited_steps({"global_step":70}) == (70, [])
    with pytest.raises(ValueError):
        inherited_steps({"global_step":4, "history":[{"step":2}, {"step":4}]})
    rng = random.Random(2026)
    sample_task(Text, 4096, rng)
    out = io.BytesIO()
    torch.save(dict(global_step=72, history=[{"step":71},{"step":72}], sample_state=rng.getstate()), out)
    out.seek(0)
    saved = torch.load(out, weights_only=True)
    step, history = inherited_steps(saved)
    assert step == 72 and history == [{"step":71},{"step":72}]
    other = random.Random()
    other.setstate(saved["sample_state"])
    assert sample_task(Text,4096,rng) == sample_task(Text,4096,other)


def test_order_probe_reorders_the_question_without_changing_any_facts():
    ids, truth, queries = order_panel(Text, 109, (0,1,2))
    alternate, same, again = order_panel(Text, 109, (2,0,1))
    assert len(ids) == len(alternate) == 32768 and ids != alternate
    assert truth == same and queries == again
    assert [o for o,_ in queries] == list(permutations(range(3)))
    for k,v in truth.items():
        assert all(Text.decode(seq).count(f"{k} = {v}") == 1 for seq in (ids,alternate))
    answer = ", ".join(f"{k}={v}" for k,v in truth.items())
    assert assignment_score(answer, truth, (0,1,2)) == dict(hits=3,complete=True,ordered=True,exact=True)
    assert assignment_score(answer, truth, (2,0,1)) == dict(hits=3,complete=True,ordered=False,exact=False)
    other = dict(zip(truth, reversed(list(truth.values()))))
    assert assignment_score(answer, other, (0,1,2))["hits"] == 1


def test_published_order_trial_has_all_matched_permutations_and_scores():
    import json
    from pathlib import Path

    result = json.loads((Path(__file__).parent / "results/qwen_order_audit.json").read_text())
    env, rows = result["env"], result["rows"]
    assert env["same_final"] and env["length"] == 32768
    assert [env["metadata"][f"hssa_cpt_{stage}k"]["step"] for stage in (32,64,128)] == [80,40,70]
    cases, prefixes, suffixes, totals = set(), {}, {}, {}
    for r in rows:
        placement, order = tuple(r["placement"]), tuple(r["order"])
        prefix = r["seed"],placement
        assert prefixes.setdefault(prefix, r["prefix_digest"]) == r["prefix_digest"]
        assert suffixes.setdefault(order, r["query_digest"]) == r["query_digest"]
        assert r["truth"] == order_panel(Text, r["seed"], placement, length=4096)[1]
        score = assignment_score(r["answer"],r["truth"],order)
        assert all(r[k] == v for k,v in score.items())
        cases.add((r["method"], r["seed"], placement, order))
        sums = totals.setdefault(r["method"], [0,0,0,0])
        for i,key in enumerate(("hits","complete","ordered","exact")):
            sums[i] += score[key]
    assert len(rows) == len(cases) == 120 and len(prefixes) == 4 and len(suffixes) == 6
    assert cases == {(name, seed, placement, order) for name in totals for seed in (3317,5119)
                     for placement in ((0,1,2),(2,0,1)) for order in permutations(range(3))}
    assert totals == {"base_dense":[72,24,23,22], "base_sparse":[72,24,23,23],
                      "hssa_cpt_32k":[71,23,23,23], "hssa_attn":[71,23,23,23],
                      "nope_tree_final":[72,24,23,23]}
