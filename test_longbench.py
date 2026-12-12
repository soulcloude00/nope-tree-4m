"""Checks for paired scoring, direct answer parsing and head-tail truncation."""
import pytest
from long_probe import direct_answer, direct_ids
from summarize_longbench import summarize, validate


def fixture():
    def answer(c):
        return dict(answer=c, correct=c == "A", generated=7, prefill_s=1, total_s=1.2)
    rows = [dict(index=i, id=str(i), expected="A", domain="doc", difficulty="easy", length="short",
                 used=64, full=64+i, dense=answer(a), readout512=answer(b))
            for i, (a, b) in enumerate([("A", "A"), ("B", "A"), ("A", None), ("A", "C")])]
    return dict(env=dict(cap=64, start=0, count=4, dataset_size=4), rows=rows)


def test_raw_flags_and_paired_differences():
    stats = summarize(fixture(), 100)
    assert stats["all"]["readout512"]["invalid"] == 1
    assert stats["all"]["diff_pp"] == -25
    assert stats["all"]["wins"] == 1 and stats["all"]["losses"] == 2
    assert stats["all"]["mcnemar_exact_p"] == 1
    assert stats["truncation"]["whole"]["n"] == 1
    assert stats["truncation"]["capped"]["n"] == 3


@pytest.mark.parametrize("case", ["mismatch", "duplicate", "incomplete", "invalid_cap", "invalid_time"])
def test_rejects_invalid_rows(case):
    data = fixture()
    r = data["rows"][-1]
    if case == "mismatch":
        r["readout512"]["correct"] = True
    elif case == "duplicate":
        r["id"] = "0"
    elif case == "incomplete":
        data["rows"].pop()
    elif case == "invalid_cap":
        r["used"] -= 1
    else:
        r["dense"]["total_s"] = float("inf")
    with pytest.raises(ValueError):
        validate(data)


def test_parser_and_truncation_keep_question():
    assert direct_answer("**The correct answer is (A)**.") == "A"
    assert direct_answer("The correct answer is B.") == "B"
    assert direct_answer("Maybe A") is None

    class Tok:
        def apply_chat_template(self, messages, **kwargs):
            return "<"+messages[0]["content"]+">"

        def encode(self, text, **kwargs):
            return list(text)

    row = dict(context="DOC$Q$" + "x"*90, question="Q?", choice_A="a", choice_B="b", choice_C="c", choice_D="d")
    ids, full = direct_ids(Tok(), "$DOC$ $Q$ $C_A$$C_B$$C_C$$C_D$", row, 21)
    assert len(ids) == 21 and full > len(ids)
    assert "".join(ids).startswith("<DOC$Q$") and "".join(ids).endswith(" Q? abcd>")
