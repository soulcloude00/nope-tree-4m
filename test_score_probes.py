from pathlib import Path

from score_probes import audit, bindings, score


def test_require_correct_binding():
    expected = {"A": "CAT-11", "B": "DOG-22"}
    assert bindings('{"B": "DOG-22", "A": "CAT-11"}', expected) == [True, True]
    assert bindings("A=DOG-22, B=CAT-11", expected) == [False, False]
    assert bindings("A=CAT-11, A=CAT-12, B=DOG-221", expected) == [False, False]
    assert bindings("A=11, B=22", expected) == [False, False]


def test_final_result():
    assert score("Code-Trace", "37 * 4 + 19 = 167.", ["167"]) == [True]
    for bad in ("1167", "167.4", "167 or 165", "-167", "abc167"):
        assert score("Code-Trace", bad, ["167"]) == [False]
    assert score("RULER-VT-3hop", "VAR_889 = PRISM-65290", ["PRISM-6529"]) == [False]


def test_saved_results():
    result = audit(Path(__file__).parent / "results")
    assert len(result["recomputed_ruler"]) == 5
    multi = [x for x in result["probes"] if x["task"] == "MK-NIAH-3"]
    assert [x["revised_hits"] for x in multi] == [3, 0, 1, 0]
