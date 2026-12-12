"""Checks for paired scoring, direct answer parsing and head-tail truncation."""
import pytest
from long_probe import direct_answer, direct_ids
from summarize_longbench import compare_protocols, summarize, validate


def fixture():
    def answer(c):
        return dict(answer=c, correct=c == "A", generated=7, prefill_s=1, total_s=1.2)
    rows = [dict(index=i, id=str(i), expected="A", domain="doc", difficulty="easy", length="short",
                 used=64, full=64+i, dense=answer(a), readout512=answer(b))
            for i, (a, b) in enumerate([("A", "A"), ("B", "A"), ("A", None), ("A", "C")])]
    return dict(env=dict(cap=64, start=0, count=4, dataset_size=4, fingerprint="data", template_revision="v1"),
                rows=rows)


def test_raw_flags_and_paired_differences():
    stats = summarize(fixture(), 100)
    assert stats["all"]["readout512"]["invalid"] == 1
    assert stats["all"]["diff_pp"] == -25
    assert stats["all"]["wins"] == 1 and stats["all"]["losses"] == 2
    assert stats["all"]["mcnemar_exact_p"] == 1
    assert stats["truncation"]["whole"]["n"] == 1
    assert stats["truncation"]["capped"]["n"] == 3
    assert stats["all"]["tokens"] == 256 and stats["all"]["full_tokens"] == 262


def forced_fixture():
    report = fixture()
    report["env"].update(forced=True, continuation="The correct answer is (")
    for row in report["rows"]:
        row["full"] += 5
        row["dense"].update(answer="B", correct=False, generated=1)
        row["readout512"].update(answer="A", correct=True, generated=1)
    return report


def test_protocol_changes_require_same_data_but_allow_different_prompt_lengths():
    direct, forced = fixture(), forced_fixture()
    changes = compare_protocols(direct, forced)
    assert changes["dense"] == dict(gained=0, lost=3, gained_from_invalid=0)
    assert changes["readout512"] == dict(gained=2, lost=0, gained_from_invalid=1)
    with pytest.raises(ValueError):
        compare_protocols(direct, direct)
    forced["env"]["fingerprint"] = "other data"
    with pytest.raises(ValueError):
        compare_protocols(direct, forced)
    forced = forced_fixture()
    forced["rows"][0]["id"] = "other"
    with pytest.raises(ValueError):
        compare_protocols(direct, forced)


def test_invalid_and_timing_counts_include_ties_and_truncation():
    report = fixture()
    report["rows"][2]["dense"].update(answer=None, generated=128, correct=False)
    report["rows"][1]["dense"]["total_s"] = 2
    stats = summarize(report, 100)["all"]
    assert stats["both_invalid"] == 1
    assert stats["dense"]["invalid_at_limit"] == 1
    assert stats["readout512"]["invalid_at_limit"] == 0
    assert stats["total_wins"] == 1 and stats["prefill_wins"] == 0


@pytest.mark.parametrize("field,value", [("generated", 2), ("answer", None)])
def test_forced_answers_require_single_valid_token(field, value):
    report = forced_fixture()
    report["rows"][0]["dense"][field] = value
    with pytest.raises(ValueError, match="one choice token"):
        validate(report)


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


def test_choice_ids_require_stable_prefix_tokens():
    from long_probe import letter_ids

    class Tok:
        def encode(self, text, **kwargs):
            return list(map(ord, text))

        def decode(self, ids):
            return "".join(map(chr, ids))

    class Merges(Tok):
        def encode(self, text, **kwargs):
            return super().encode(text.replace("(C", "#"))

    assert letter_ids(Tok(), "Answer (") == list(map(ord, "ABCD"))
    with pytest.raises(ValueError):
        letter_ids(Merges(), "Answer (")
