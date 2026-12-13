"""A live reader may use earlier query text. It must never consult later queries or answers."""
import pytest
import torch

from .frame_eval import FORMS, NEGATIVE, UNSEEN, additional, cases, decisions, resolve
from .frames import Frames, match_triple
from .roles import FIELDS, NUMBER, TRAIN, TEST, VALIDATE, FRESH, normalize, predict
from .transfer import ALTERNATES, DISTANT, NEW, Transfer, WORD


def test_synthetic_panels_do_not_overlap_slot_training_or_expose_number_values():
    forms = set(NEW)|{t for items in (TRAIN,TEST,VALIDATE,FRESH) for t,_ in items}
    assert not forms.intersection(FORMS)
    previous = set(FIELDS)|set(ALTERNATES)|{w for group in DISTANT for w in group}
    assert not previous.intersection(w for group in UNSEEN for w in group)
    for (x,a),(y,b) in zip(additional(False),additional(True),strict=True):
        assert x==y and len(a)==len(b)==288
        assert len({v for _,v in a})==72 and len({v for _,v in b})==48
        assert all(NUMBER.findall(qa)==NUMBER.findall(qb) for (qa,_),(qb,_) in zip(a,b,strict=True))
        assert {word.encode() for word in NEGATIVE} <= {w for q,_ in b for w in WORD.findall(normalize(q))}


def test_only_unique_triples_and_no_memory_leaks_between_sessions():
    reader = Transfer(None,None)
    tracker = Frames(reader)
    series = [b"Code for Xray 34?",b"code for echo 80?",b"Code for delta 6565?"]
    assert tracker.observe(series[0]) is None
    assert tracker.observe(series[0]) is None
    assert tracker.observe(series[1]) is None
    assert tracker.observe(b"code for registry 1?") is None
    assert tracker.observe(b"code for delta 1? 3") is None
    assert tracker.observe(series[2])==(b"delta",(b"delta",b"echo",b"xray"))
    assert tracker.observe(b"code for bravo 80?") is None
    assert tracker.observe(series[0]) is None
    assert Frames(reader).observe(series[-1]) is None
    assert decisions(series[:2],reader,reader)=={k:v[:2] for k,v in decisions(series,reader,reader).items()}
    with pytest.raises(ValueError):
        Frames(reader,0)
    with pytest.raises(ValueError):
        Frames(Transfer(None,None,aliases=True))


def test_assignment_breaks_a_collision_but_ties_and_unknown_vectors_defer():
    t = Transfer(None,None)
    t.fields = torch.eye(3)
    t.labels = [0,1,2]
    x = torch.tensor([[.91,.10,0.],[.7,.6,.2],[.1,.3,.9]])
    t.vectors = lambda names:x
    group = b"b",(b"a",b"b",b"c")
    assert match_triple(t,group,assign=False)==(0,b"b")
    assert match_triple(t,group)==(1,b"b")
    t.vectors = lambda names:torch.ones(3,3)
    assert match_triple(t,group) is None
    assert match_triple(t,group,assign=False) is None
    t.external = {}
    assert match_triple(t,group) is None


def test_frame_budget_guards_ambiguity_and_canonical_answers():
    reader = Transfer(None,None)
    context = Frames(reader,capacity=2)
    for word in (b"mango",b"banana",b"pear"):
        context.observe(b"42 "+word+b"?")
    for mark in (b".",b"!"):
        context.observe(b"42 mango"+mark)
    assert len(context.frames)==2 and context.observe(b"42 mango?") is None
    context = Frames(reader)
    for item in (b"pear flat",b"pear newish",b"orange blue",b"copper blue"):
        context.observe(b"42 "+item)
    assert context.observe(b"42 pear blue") is None
    _,histories,_ = next(cases())
    for logs,questions in histories:
        lines = [q for q,_ in questions]
        def fallback(batch):
            return [(1,0) for _ in batch]
        choices = decisions(lines,reader,reader)
        expected = predict(fallback,logs,questions)
        for values in resolve(fallback,logs,lines,choices,{})[0].values():
            assert values==expected
        assert all(not any(group) for group in choices.values())


def test_linking_requires_two_contexts_and_disables_a_conflicting_fourth_term():
    tracker = Frames(Transfer(None,None))
    for word in (b"blue",b"pink",b"grey"):
        tracker.observe(b"Code 59 "+word+b"?")
        assert tracker.connected() is None
    tracker.observe(b"Would you return pink at 287?")
    assert tracker.connected() is None
    tracker.observe(b"Would you return blue at 287?")
    assert tracker.connected()==(b"blue",(b"blue",b"grey",b"pink"))
    tracker.observe(b"New context for grey 501")
    assert tracker.connected()==(b"grey",(b"blue",b"grey",b"pink"))
    tracker.observe(b"Code 72 purple?")
    tracker.observe(b"New context for grey 507")
    assert tracker.connected() is None
    tracker.observe(b"Request a registry code for 507")
    assert tracker.connected() is None


def test_latest_literal_check_can_only_veto_a_change():
    from .frames import witnesses
    logs = [b"Code 43 for registry at station 1.",b"Code 71 for registry at station 1.",
            b"Code 21 for dispatch at station 1."]
    reader = Transfer(None,None)
    latest = witnesses(logs,reader.names)
    assert latest[b"1",0]==b"71"
    # The trained reader misfiles the second write, leaving an obsolete code for registry.
    def fake(batch):
        return [(0,1),(2,1),(1,1)] if len(batch)==3 else [(1,0)]
    choice = {"linked":[(0,b"label")],"consensus":[(0,b"label")]}
    pred,status = resolve(fake,logs,[b"Please give label 1?"],choice,latest)
    assert pred["consensus"]==[b"43"]
    assert pred["verified"]==pred["linked"]==[b"21"]
    assert status["verified"]==status["linked"]==[None]


def test_archive_uses_identical_histories_readers_and_greedy_answers():
    from hashlib import sha256
    import random
    from .summarize import summarize
    from .test_scaling import archive

    data = archive("frames")
    env = data["env"]
    original = archive("transfer")
    prior = [r for r in original["rows"] if r["family"]=="recurrent"]
    assert [r["reader"] for r in prior]==env["readers"]
    assert original["env"]["training"]["recurrent"]["sha256"]==env["checkpoint"]
    scores = summarize(data)
    for name,histories,_ in cases():
        parts = [s for logs,pairs in histories for s in logs+[q+b"\0"+a for q,a in pairs]]
        signature = sha256(b"\n".join(parts)).hexdigest()
        assert env["panels"][name]["sha256"]==signature
        for row in (r for r in data["rows"] if r["panel"]==name):
            order = row["order"]
            digest = sha256()
            for i,(_,pairs) in enumerate(histories):
                seq = [q for q,_ in pairs]
                if order is not None:
                    random.Random(order+31*i).shuffle(seq)
                digest.update(b"\n".join(seq))
            assert digest.hexdigest()==row["sha256"]
            assert all(seed["linked"]["lost"]==0 for seed in row["scores"].values())
            if name in original["env"]["panels"] and order is None:
                assert original["env"]["panels"][name]["sha256"]==signature
                for r in prior:
                    assert r["scores"][name]["base"]==row["scores"][str(r["seed"])]["base"]
    assert scores["known/given/linked"]["correct"]==635
    assert scores["renamed/given/base"]["correct"]==296
    assert scores["renamed/given/linked"]["correct"]==612
    assert scores["renamed/given/linked"]["strict"]==588
    assert scores["different_initials/given/linked"]["strict"]==0
    assert scores["varied/given/linked_letters"]["strict"]>scores["varied/given/linked"]["strict"]
    data["rows"][0]["scores"]["37"]["linked"]["digest"] = "e"*64
    with pytest.raises(ValueError,match="protected"):
        summarize(data)


def test_live_session_reproduces_online_choices_one_question_at_a_time():
    from .frames import Session, witnesses
    from .roles import FIELDS

    def reader(batch):
        def item(text):
            label = next((i for i,f in enumerate(FIELDS) if f.encode() in text),0)
            return label,1
        return [item(t) for t in batch]

    logs = [f"Code {v} for {field} at station 9.".encode()
            for v,field in enumerate(FIELDS,34)]
    session = Session(reader,None,logs)
    queries = [form.format(f=term,s=9).encode() for form in FORMS for term in ALTERNATES]
    choices = decisions(queries,session.model,session.spelling)
    ans,methods = resolve(reader,logs,queries,choices,witnesses(logs,session.model.names))
    actual = [session.ask(q) for q in queries]
    assert any(methods["linked"])
    assert [x[0] for x in actual]==ans["linked"]
    assert [x[1:] if x[2] else None for x in actual]==methods["linked"]
    with pytest.raises(ValueError):
        session.ask(b"No number")
