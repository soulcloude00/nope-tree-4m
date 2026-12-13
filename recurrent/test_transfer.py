"""The transfer path reads training vocabulary and query text only."""
from hashlib import sha256
import json
from pathlib import Path

import pytest
import torch

from .model import ByteLM
from .roles import ALTERNATES, FIELDS, TRAIN, VALIDATE, FRESH, TEST, Reader, normalize
from .summarize import summarize
from .transfer import (DISTANT, NEW, GLOVE_SHA, Transfer, datasets, features, glove, paired, schema)


def test_no_held_out_words_in_the_training_schema():
    names, shared = schema()
    assert names == {word.encode():i for i,word in enumerate(FIELDS)}
    assert set(names).isdisjoint(shared)
    assert not (shared|set(names)) & {w.encode() for ws in (ALTERNATES,*DISTANT) for w in ws}
    taught,_ = schema(True)
    assert taught == {word.encode():i for fields in (FIELDS,ALTERNATES) for i,word in enumerate(fields)}
    assert all(a[0] != b[0] for words in DISTANT for a,b in zip(words,FIELDS))
    old = {t for table in (TRAIN,VALIDATE,TEST,FRESH) for t,_ in table}
    assert old.isdisjoint(NEW)
    data = dict(datasets())
    for (a,x),(b,y) in zip(data["known"], data["renamed"], strict=True):
        assert a == b and [v for _,v in x] == [v for _,v in y]
    for name,n in (("known",12),("renamed",12),("new_phrasing",12),("different_initials",36)):
        assert len({normalize(q) for _,pairs in data[name] for q,_ in pairs}) == n


def test_mixed_requests_preserve_original_answers_and_padding():
    torch.manual_seed(117)
    encoder = Reader(ByteLM("recurrent_tree",64,2)).model
    calls = []

    def answer(lines):
        calls.extend(lines)
        return [(2,1)]*len(lines)

    reader = Transfer(answer,encoder)
    lines = [b"Station 18 has 41 for a novel entry.", b"Show my registry code for station 18.",
             b"Which new term is listed for 18?", b"ACCESS 322", b"registrycopy 458"]
    result = reader(lines)
    assert calls == [lines[0],lines[1],lines[3]]
    assert len(result) == len(lines)
    assert result[0] == result[1] == result[3] == (2,1)
    assert result[2][1] == result[4][1] == 0
    for mode in ("first","mean","both"):
        f = features(encoder,[b"a",b"unfamiliar"],mode)
        torch.testing.assert_close(f[:1],features(encoder,[b"a"],mode))
    assert reader([]) == []
    table = {k: torch.randn(10) for k in reader.known}
    external = Transfer(answer,None,external=table)
    assert external([b"Unlisted 123?"]) == [(2,1)]


def test_transfer_pairing_and_archive_hash(tmp_path):
    r = paired([b"a",b"b",b"c"], [b"a",None,b"x"], [None,b"b",b"x"])
    assert r["gained"] == r["lost"] == r["missing"] == r["correct"] == 1
    invalid = tmp_path/"vectors.gz"
    invalid.write_bytes(b"bad")
    with pytest.raises(ValueError,match="archive"):
        glove(invalid)


def test_published_transfer_scores_match_previous_readers():
    folder = Path(__file__).parent/"results"
    data = json.loads((folder/"transfer.json").read_text())
    original = json.loads((folder/"roles.json").read_text())
    baseline = summarize(original)
    assert data["env"]["glove"] == GLOVE_SHA
    for name,cases in datasets():
        raw = b"\n".join(x for logs,pairs in cases for x in logs+[q+b"\0"+v for q,v in pairs])
        assert data["env"]["panels"][name]["sha256"] == sha256(raw).hexdigest()
    s = summarize(data)
    for row in data["rows"]:
        method = "base" if row["family"]=="recurrent" else "transformer_pretrained"
        taught = "aliases" if method=="base" else method+"_aliases"
        for panel,old in (("known","fresh"),("renamed","query_renamed")):
            prev = baseline["roles/"+old]["correct"]
            for key, prefix in (("base",method),("taught",taught)):
                assert row["scores"][panel][key]["correct"] == prev[f'{prefix}_{row["seed"]}']
    same = s["transfer/recurrent/known"]
    assert sum(same["correct"]["both"]) == 635 and sum(same["correct"]["taught_transfer"])==621
    updated = s["transfer/recurrent/renamed"]
    assert sum(updated["correct"]["base"])==296
    assert sum(updated["correct"]["both"])==578
    assert sum(updated["lost"]["both"])==1
    other = s["transfer/recurrent/different_initials"]["mean_percent"]
    assert other["both"] < other["base"] < other["glove"]
    for task, byte, external in (("renamed",419,602), ("new_phrasing",1640,2504), ("different_initials",209,4948)):
        audited = s["transfer/recurrent/"+task]
        assert sum(audited["strict"]["both"]) == byte
        assert sum(audited["strict"]["glove"]) == external
    assert sum(updated["strict"]["letters"]) == 428
    entry = data["rows"][0]["scores"]["renamed"]["both"]
    removed = entry.pop("attribution")
    with pytest.raises(ValueError,match="Missing word"):
        summarize(data)
    entry["attribution"] = dict(removed, strict_correct=entry["correct"]+1)
    with pytest.raises(ValueError,match="Invalid word"):
        summarize(data)
    entry["attribution"] = removed
    data["rows"][0]["scores"]["known"]["both"]["digest"] = "edited"
    with pytest.raises(ValueError,match="protected"):
        summarize(data)


def test_browser_projection_retains_all_scores_with_no_evaluation_word_list(monkeypatch):
    import base64
    from .export import projection
    from . import transfer

    names, shared = schema()
    torch.manual_seed(51)
    vocabulary = {w:torch.randn(32) for w in set(names)|shared|{b"strange",b"novel",b"unused"}}
    monkeypatch.setattr(transfer,"glove",lambda path:vocabulary)
    saved = projection("test.gz",False)
    words = saved["words"].encode().split()
    assert words == [b"novel",b"strange",b"unused"]
    vectors = torch.frombuffer(bytearray(base64.b64decode(saved["scores"])),dtype=torch.float32).view(-1,3)
    reference = Transfer(None,None,external=vocabulary)
    torch.testing.assert_close(vectors,reference.vectors(words)@(reference.fields-reference.center).T)
