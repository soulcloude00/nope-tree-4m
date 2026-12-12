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
