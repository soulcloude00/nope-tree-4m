import numpy as np
import pytest

from history_index import HistoryIndex


def test_literal_links_work_with_only_the_question():
    tokens = [0] * 10000
    tokens[200:204] = [11, 12, 22, 23]
    tokens[3401:3405] = [22, 23, 44, 45]
    tokens[7500:7504] = [44, 45, 56, 57]
    index = HistoryIndex(tokens)
    assert len(index.find([11, 12], hops=0)) == 1
    assert len(index.find([11, 12], hops=1)) == 2
    spans = index.find([11, 12])
    assert len(spans) == 3
    for (lo,hi), target in zip(spans, (200, 3401, 7500)):
        assert lo <= target < hi
    assert index.find([0, 333]) == []
    tokens[200:204] = [0,0,0,0]
    assert index.find([11,12]) == spans


def test_search_budgets_boundaries_and_repeated_order():
    rng = np.random.default_rng(827)
    ids = rng.integers(0, 97, 50000)
    ids[0] = 230
    ids[-1] = 260
    index = HistoryIndex(ids)
    assert index.nbytes <= len(ids)*21
    assert (0, 80) in index.find([230])
    assert (len(ids)-80, len(ids)) in index.find([260])
    for _ in range(20):
        query = rng.integers(0,97,64)
        spans = index.find(query, count=7)
        assert len(spans) <= 7 and spans == index.find(query, count=7)
        assert all(b <= c for (a,b),(c,d) in zip(spans,spans[1:]))


@pytest.mark.parametrize("tokens", [[1], [3,-2], [2,2**20], [1.2,3.7], [[1,2],[3,4]]])
def test_reject_invalid_ids(tokens):
    with pytest.raises(ValueError):
        HistoryIndex(tokens)


def test_word_normalization_preserves_source_and_follows_two_links():
    from history_index import WordHistory
    body = "First.Name runs Pilot_X.\n" + "filler " * 100
    body += "Pilot-X is on voyage VX-123.\n" + "filler " * 100
    body += "VX 123 moors at Greystone.\n" + "filler " * 100
    index = WordHistory(body)
    assert index.find("...") == []
    assert index.find("nevermentioned") == []
    sections = index.find("first name", width=20)
    assert len(sections) == 3
    assert "Greystone" in body[slice(*sections[-1])]
    assert len(index.find("first name", width=20, hops=0)) == 1
    assert index.nbytes >= index.index.nbytes


def test_nearby_hops_preserve_non_overlapping_text():
    from history_index import WordHistory
    source = "QXP Miller belongs to Whisper Resort. " + "else " * 80
    source += "Whisper Resort offers event 6120. " + "else " * 80
    source += "Event 6120 is under contract in Puglia."
    idx = WordHistory(source)
    spans = idx.nearby("Where does QXP Miller go?")
    assert all(b <= c for (a,b),(c,d) in zip(spans, spans[1:]))
    assert len(spans) == 3 and "Puglia" in source[slice(*spans[-1])]


def test_follow_indented_calls_and_ignore_nonwords():
    from history_index import WordHistory
    source = "def sample_price():\n    return adjust_cost(BASIC_UNITS)\n" + "body " * 500
    source += "\nBASIC_UNITS = 12\n" + "body " * 1000
    source += "\ndef adjust_cost(x):\n    return x * 3\n"
    index = WordHistory(source)
    spans = index.nearby("What does sample_price() compute?")
    result = "\n".join(source[a:b] for a,b in spans)
    assert "BASIC_UNITS = 12" in result and "return x * 3" in result
    assert index.nearby("?") == []
    with pytest.raises(ValueError):
        index.nearby("word " * 513)
    with pytest.raises(ValueError):
        index.nearby("word", count=0)


def test_preserve_identifiers_against_frequent_space_separated_phrases():
    from history_index import WordHistory
    notes = ["def derive_cost():\n    return scale_cost(SAMPLE_UNITS)"]
    notes.extend(f"scale cost and sample units are {i}." for i in range(16))
    notes.extend(["SAMPLE_UNITS = 19", "def scale_cost(n):\n    return n * 10"])
    source = ("\n" + "filler " * 160 + "\n").join(notes)
    index = WordHistory(source)
    spans = index.nearby("What value does derive_cost() return?")
    result = "\n".join(source[a:b] for a,b in spans)
    for note in (notes[0], *notes[-2:]):
        assert note in result


def test_hyphenated_id_wins_over_unpunctuated_and_underscore_lookalikes():
    from history_index import WordHistory
    notes = ["LS 729 is scheduled.", "LS_729 is on hold.", "LS-729 has shipped."]
    source = ("filler " * 120).join(notes)
    index = WordHistory(source)
    for key, note in [("ls-729", notes[-1]), ("ls_729", notes[1])]:
        spans = index.nearby(key, count=1)
        assert len(spans) == 1
        assert note in source[slice(*spans[0])]


def test_new_name_with_query_overlap_leads_to_another_passage():
    from history_index import WordHistory
    notes = ["Employee Max Hart was assigned to Northwind."]
    notes.extend(f"Employee {i} was assigned to Northwind." for i in range(8))
    notes.append("Northwind unit has retreat VX-562.")
    notes.extend(f"Unit item {i} takes place in Sierra." for i in range(12))
    notes.append("The retreat VX-562 is scheduled in Kiruna.")
    source = ("\n" + "filler " * 160 + "\n").join(notes)
    index = WordHistory(source)
    question = "Where is Max Hart's unit holding its retreat?"
    spans = index.nearby(question)
    assert spans == index.nearby(question)
    assert len(spans) <= 8 and all(b <= c for (_,b),(c,_) in zip(spans, spans[1:]))
    result = "\n".join(source[a:b] for a,b in spans)
    assert all(note in result for note in (notes[0], notes[9], notes[-1]))


def test_nearby_boundaries_and_odd_width():
    from history_index import WordHistory
    text = "αρχή " + "body " * 100 + "middle " + "body " * 100 + "Schluß"
    index = WordHistory(text)
    spans = index.nearby("ΑΡΧΉ middle SCHLUSS", width=17)
    assert spans[0][0] == 0 and spans[-1][1] == len(text)
    assert len(spans) == 3 and len(text[slice(*spans[1])].split()) == 17
    assert index.nearby("missing") == []
    with pytest.raises(ValueError):
        index.nearby("middle", width=15)
    with pytest.raises(ValueError):
        index.nearby("middle", count=33)


def test_reference_search_resolves_single_word_calls_in_common_prose():
    from history_index import WordHistory
    prose = "The total and final quantities rose as packages were mailed on time. " * 300
    notes = ["MAX_ORDER = 12", "async def mailed(n):\n    return n + 5",
             "def final():\n    return mailed(MAX_ORDER)"]
    text = prose+("\n"+prose+"\n").join(["",*notes])
    index = WordHistory(text)
    before, size = index.nearby("Evaluate final()"), index.nbytes
    index.prepare_symbols()
    assert index.nbytes > size and index.nearby("Evaluate final()") == before
    results = index.nearby("Evaluate final()", count=3, references=True)
    assert len(results) == 3
    assert all(note in text[a:b] for note,(a,b) in zip(notes, results))
    assert len(index.nearby("Evaluate final()", count=1, references=True)) == 1
    assert index._declarations("What is the final number?", 44, 3) == []


def test_reference_search_prefers_distinct_names_and_respects_budget():
    from history_index import WordHistory
    notes = ["Merlin left a number on file."] + ["Heron left a number on file."]*8
    notes += ["The number Sandpiper provided was 338."]
    text = ("\n"+"filler "*100+"\n").join(notes)
    index = WordHistory(text).prepare_symbols()
    q = "Whose number is on file for Merlin, Heron and Sandpiper?"
    result = index.nearby(q, count=6, references=True)
    assert 3 <= len(result) <= 6
    assert all(b <= c for (a,b),(c,d) in zip(result,result[1:]))
    assert all(any(name in text[a:b] for a,b in result) for name in ("Merlin","Heron","Sandpiper"))


def test_reference_search_handles_cycles_and_long_identifier_chains():
    from history_index import WordHistory
    notes = ["def alpha():\n    return bravo()", "def bravo():\n    return charlie()",
             "def charlie():\n    return alpha()"]
    text = ("\n"+"filler "*100+"\n").join(notes)
    index = WordHistory(text).prepare_symbols()
    assert len(index._declarations("alpha()", 44, 8)) == 3
    assert len(index._declarations("alpha()", 44, 2)) == 2
