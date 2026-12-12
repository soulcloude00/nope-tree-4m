"""No downloads or pretrained weights are needed for the role tests."""
import json
from hashlib import sha256
from pathlib import Path

import pytest
import torch

from .model import ByteLM
from .roles import (FIELDS, FRESH, NUMBER, TEST, TRAIN, ALTERNATES, VALIDATE, encode,
                    evaluate, examples, lexical, normalize, panel, previous, tune)
from .summarize import summarize


def test_held_out_sentences_are_disjoint_after_number_masking():
    prefixes = ("", "Update. ", "Today, ", "Notice. ", "Record. ")
    train, y = examples(TRAIN, prefixes)
    other, alt_y = examples(TRAIN, prefixes, aliases=True)
    valid, _ = examples(VALIDATE, ("", "Change. "))
    dev, _ = examples(TEST, ("",))
    fresh, _ = examples(FRESH, ("",))
    assert len(set(train)) == len(set(other)) == 180
    assert sum(x != z for x,z in zip(train,other)) == 90
    torch.testing.assert_close(y, alt_y)
    seen = set(train+other)
    for group in (valid, dev, fresh):
        assert seen.isdisjoint(group)
        seen.update(group)
    for table in (TRAIN, VALIDATE, TEST, FRESH):
        for template, pos in table:
            line = template.format(s=410274, v=752396, f=FIELDS[1]).encode()
            assert NUMBER.findall(line)[pos or 0] == b"410274"
            assert normalize(line).count(b"0") == (1 if pos is None else 2)


def test_numeric_identity_is_external_and_the_padding_has_zero_weight():
    left = normalize(b"Code 815 is assigned to station 1892.")
    right = normalize(b"Code 87 is assigned to station 900011.")
    assert left == right
    ids, masks = encode([left,b"station 0"])
    assert not (masks * (ids==0)[:,None]).any()
    torch.testing.assert_close(masks.sum(-1), torch.tensor([[1.,1.,1.,1.,1.],[1.,0.,0.,1.,0.]]))
    assert torch.equal(ids[0, masks[0,3:].bool().any(0)], torch.tensor([48,48]))


def test_updates_and_missing_fields_are_scored_as_read():
    facts = [b"The registry code 0198 belongs to station 365.",
             b"Station 365 now has the registry code 1002.",
             b"Use 7468 as the access code for station 365."]
    queries = [(b"Find the registry code for station 365.", b"1002"),
               (b"Find the dispatch code for station 365.", b"8097")]
    observed = evaluate(lexical, facts, queries)
    assert observed["count"] == 2 and observed["correct"] == observed["missing"] == 1
    assert observed["digest"] == sha256(b"1002\0").hexdigest()


def test_short_training_changes_the_recurrence_and_restores_selected_weights(tmp_path):
    from .roles import save_reader
    from .export import export
    from safetensors.torch import save_file

    torch.manual_seed(8)
    model = ByteLM("recurrent_tree")
    base = tmp_path / "base.safetensors"
    save_file(model.state_dict(), str(base))
    base.with_suffix(".json").write_text(json.dumps(dict(
        model="recurrent_tree", sha256=sha256(base.read_bytes()).hexdigest())))
    before = model.blocks[0].mix.input.weight.detach().clone()
    reader, info = tune(model, 83, steps=2)
    assert info["selected"] == 2 and info["parameters"] == 303936
    assert not torch.equal(reader.model.blocks[0].mix.input.weight, before)
    assert reader.model.recurrent and reader.model.read is None
    path = tmp_path / "reader.safetensors"
    assert save_reader(reader, path) == sha256(path.read_bytes()).hexdigest()
    output = export(base, tmp_path/"local.html", reader=path)
    assert "__READER" not in output.read_text()
    with pytest.raises(ValueError):
        export(base, tmp_path/"local.html", reader=base)
    with pytest.raises(ValueError):
        save_reader(reader, path)


def test_saved_readers_and_matching_controls():
    folder = Path(__file__).parent / "results"
    data = json.loads((folder/"roles.json").read_text())
    parent = json.loads((folder/"stream.json").read_text())
    summary = summarize(data)
    assert data["env"]["checkpoint"] == parent["env"]["train"]["sha256"]
    history = {r["seed"]:r["sha256"] for r in parent["probes"]}
    for r in data["rows"]:
        seed, task = r["seed"], r["task"]
        if task == "previous":
            case = previous(seed)
            assert case[0] == history[seed]
        elif task in ("fresh", "query_renamed"):
            case = panel(seed, forms=FRESH, question_fields=FIELDS if task=="fresh" else ALTERNATES)
        else:
            case = panel(seed, ALTERNATES if task=="both_renamed" else FIELDS)
        digest, lines, questions = case
        assert digest == r["digest"] and len(lines) == r["writes"]
        if task != "previous":
            identities = {n for line in lines for n in NUMBER.findall(line)}
            assert len(identities) == 120 and {len(n) for n in identities} == {6}
        assert evaluate(lexical, lines, questions) == r["scores"]["lexical"]
        if "lexical_aliases" in r["scores"]:
            check = evaluate(lambda x:lexical(x, aliases=True), lines, questions)
            assert check == r["scores"]["lexical_aliases"] and check["correct"] == 72
        assert evaluate(lambda xs:[(0,0)]*len(xs), lines, questions) == r["scores"]["first_key"]
    assert summary["roles/fresh"]["correct"]["pretrained"] == 128
    assert summary["roles/query_renamed"]["correct"]["aliases_37"] == 189
    for task, totals in (("fresh", (537, 322, 424, 360)), ("query_renamed", (297, 203, 438, 359))):
        correct = summary["roles/"+task]["correct"]
        for method, count in zip(("random", "transformer", "random_aliases", "transformer_aliases"), totals):
            assert sum(correct[f"{method}_{s}"] for s in (37, 101, 149)) == count
    pair = data["env"]["pretraining"]
    assert pair["recurrent"] == parent["env"]["train"]
    for condition, total in (("fresh", 597), ("query_renamed", 393)):
        count = summary["roles/"+condition]["correct"]
        assert sum(count[f"transformer_pretrained_{s}"] for s in (37, 101, 149)) == total
        assert sum(count[f"transformer_pretrained_aliases_{s}"] for s in (37, 101, 149)) == 614
    pair["transformer"]["steps"] -= 1
    with pytest.raises(ValueError, match="pretraining"):
        summarize(data)
    pair["transformer"]["steps"] += 1
    data["env"]["readers"]["aliases_37"]["draws"] = "changed"
    with pytest.raises(ValueError, match="minibatches"):
        summarize(data)


def test_text_pretraining_control_uses_matched_inputs_and_rejects_mismatch(tmp_path, monkeypatch):
    from . import data
    from .generate import load, train
    from .roles import paired_pretraining

    def corpus(device):
        return {"train":torch.arange(1024, device=device).to(torch.uint8)}, {"train":{"bytes":1024}}

    monkeypatch.setattr(data, "wikitext", corpus)
    left, right = tmp_path/"r.safetensors", tmp_path/"t.safetensors"
    train(left, 1)
    train(right, 1, kind="transformer_tree")
    assert not load(right, kind="transformer_tree").recurrent
    with pytest.raises(ValueError):
        load(right)
    pair = paired_pretraining(left, right)
    assert pair["transformer"]["fit"]["first_batch"] == pair["recurrent"]["fit"]["first_batch"]
    control, stats = tune(load(right, kind="transformer_tree"), 42, steps=1)
    assert not control.model.recurrent and stats["parameters"] == 303648
    pair["transformer"]["corpus"]["train"]["bytes"] += 1
    right.with_suffix(".json").write_text(json.dumps(pair["transformer"]))
    with pytest.raises(ValueError, match="data and budget"):
        paired_pretraining(left, right)
