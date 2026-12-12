"""Report paired, complete results or stop before producing an aggregate."""
import pytest

from summarize_readout import METHODS, TASKS, summarize, validate


def fixture():
    return {"env": {"samples": 2},
            "rows": [dict(task=task, method=method, per_sample=[50, 100], score=75,
                          prefill_s=[2, 2] if method == "dense" else [1, 1], total_s=[3, 3], limit=32,
                          lengths=[101, 99], generated=[12, 13], digest=task)
                     for task in TASKS for method in METHODS]}


def test_paired_report():
    stats = summarize(fixture(), replicates=50)
    assert stats["dense"]["score"] == 75
    assert stats["final65"]["prefill_ratio"] == 2
    assert stats["readout512"]["total_ratio"] == 1
    assert stats["readout512"]["vs_dense"]["ties"] == 26
    assert stats["readout512"]["score_diff_ci95_pp"] == [0, 0]


@pytest.mark.parametrize("field,value", [("digest", "wrong"), ("limit", 20), ("score", 100),
                                         ("base_digest", "wrong"),
                                         ("per_sample", [75]), ("total_s", [-1, 3])])
def test_rejects_mismatched_results(field, value):
    data = fixture()
    data["rows"][-1][field] = value
    with pytest.raises(ValueError):
        validate(data)


def test_rejects_incomplete_and_duplicate_reports():
    data = fixture()
    row = data["rows"].pop()
    with pytest.raises(ValueError):
        validate(data)
    data["rows"].extend((row, row))
    with pytest.raises(ValueError):
        validate(data)


def test_reject_truncated_or_unexplained_results():
    data = fixture()
    data["rows"][0]["generated"][0] = 33
    with pytest.raises(ValueError):
        validate(data)
    data = fixture()
    data["env"]["methods"] = ("dense", "mystery")
    with pytest.raises(ValueError):
        validate(data)


def test_development_screen_labeled_against_sparse_reference():
    from summarize_readout import SCREEN, DIAGNOSTIC
    data = fixture()
    data["env"]["methods"] = SCREEN
    data["rows"] = [dict(data["rows"][0], task=task, method=m)
                    for task in DIAGNOSTIC for m in SCREEN]
    result = summarize(data, replicates=100)
    assert "dense" not in result
    assert result["wide"]["vs_readout512"]["ties"] == 8
    assert result["local"]["total_ratio"] == 1


def test_direct_comparison_to_sparse_reference_in_full_run():
    data = fixture()
    data["env"]["methods"] = ("dense", "readout512", "local")
    for row in data["rows"]:
        if row["method"] == "final65":
            row.update(method="local", per_sample=[100, 100], score=100, prefill_s=[2, 2])
    result = summarize(data, replicates=100, baseline="readout512")
    assert result["local"]["vs_readout512"] == dict(wins=13, ties=13, losses=0)
    assert result["local"]["score_diff_pp"] == 25
    assert result["local"]["prefill_ratio"] == .5
    assert result["dense"]["vs_readout512"]["ties"] == 26
    with pytest.raises(ValueError, match="Baseline missing"):
        summarize(data, baseline="wide")
