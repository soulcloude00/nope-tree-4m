import numpy as np
import torch

from lexical_pages import page_activation


def test_literal_match_and_one_hop():
    ids = np.zeros(96, dtype=int)
    ids[5:7] = 11, 12
    ids[35:37] = 11, 12
    ids[6:9] = 12, 44, 46
    ids[88:90] = 44, 46
    times = page_activation(ids, suffix=24, query=8, block=16, reserve=0)
    assert times[0] == times[2] == 88
    assert (times[[1,3,4,5]] == torch.iinfo(torch.int32).max).all()


def test_unseen_query_cannot_change_active_pages():
    rng = np.random.default_rng(9)
    ids = rng.integers(0, 53, 2800)
    ref = page_activation(ids)
    for cut in (2736, 2750, 2787, 2799):
        alt = ids.copy()
        alt[cut:] = ids[100:100+len(ids)-cut]
        changed = page_activation(alt)
        assert torch.equal(ref.clamp_max(cut), changed.clamp_max(cut))


def test_repeated_queries_have_no_matching_rare_pages():
    ids = np.ones(8192, dtype=int)
    assert (page_activation(ids) == torch.iinfo(torch.int32).max).all()


def test_matching_spans_rare_phrases_and_order():
    from lexical_pages import matching_spans
    doc = [1, 2, 3, 4] * 500
    doc[37:40] = [4, 1, 3]
    doc[1000:1003] = [2, 3, 1]
    doc[1997:] = [4, 1, 3]
    spans = matching_spans(doc, [2, 3, 1, 4, 1, 3])
    assert len(spans) == 3
    assert all(a <= p < b for (a, b), p in zip(spans, [37, 1000, 1997]))
    assert matching_spans([1] * 4096, [1] * 10) == []


def test_matching_spans_are_bounded_nonoverlapping_and_deterministic():
    from lexical_pages import matching_spans
    rng = np.random.default_rng(382)
    for _ in range(20):
        doc = rng.integers(0, 35, 4000)
        q = rng.integers(0, 35, 50)
        spans = matching_spans(doc, q)
        assert len(spans) <= 6 and all(0 <= a < b <= len(doc) and b-a == 80 for a,b in spans)
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))
        assert spans == matching_spans(doc, q)


def test_replay_preserves_original_and_inserts_only_retrieved_excerpts():
    from lexical_pages import replay

    class Tok:
        def encode(self, text, **kwargs):
            return [9999]

    ids = list(range(2000)) + [386, 387, 388]
    new, spans = replay(ids, 3, Tok())
    assert len(spans) == 1
    a, b = spans[0]
    assert new == ids[:-3] + [9999] + ids[a:b] + [9999] + ids[-3:]
