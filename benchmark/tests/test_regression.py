import pytest

from drum_bench.regression import (
    BaselineError,
    baseline_key,
    compare_metrics,
    compare_result,
    flatten_metrics,
    load_baseline,
    save_baseline,
)

KEY = baseline_key("reference-spectral-flux", "BabySlakh", "validation")


def baseline_entries():
    return {
        KEY: {
            "metrics": {
                "macro_f1": 0.80,
                "residual_drums_db": -20.0,
                "per_instrument": {"kick": {"f1": 0.5}},
            }
        }
    }


def current_result(macro_f1=0.80, residual=-20.0, kick=0.5):
    return {
        "split": "validation",
        "models": {"transcription": "reference-spectral-flux"},
        "dataset": {"name": "BabySlakh"},
        "metrics": {
            "macro_f1": macro_f1,
            "residual_drums_db": residual,
            "per_instrument": {"kick": {"f1": kick}},
        },
    }


def test_flatten_metrics():
    assert flatten_metrics({"a": 1, "b": {"c": 2.5}, "d": None}) == {"a": 1.0, "b.c": 2.5}


def test_unchanged_and_improved_pass():
    baseline = {"schema_version": 1, "entries": baseline_entries()}
    assert compare_result(current_result(), baseline).passed
    assert compare_result(current_result(macro_f1=0.9, residual=-30.0), baseline).passed


def test_primary_drop_fails():
    baseline = {"schema_version": 1, "entries": baseline_entries()}
    comparison = compare_result(current_result(macro_f1=0.70), baseline)
    assert not comparison.passed
    assert any(finding.metric == "macro_f1" for finding in comparison.findings)


def test_guard_worsening_fails():
    baseline = {"schema_version": 1, "entries": baseline_entries()}
    comparison = compare_result(current_result(residual=-10.0), baseline)
    assert not comparison.passed
    assert any(finding.metric == "residual_drums_db" for finding in comparison.findings)


def test_within_tolerance_passes():
    baseline = {"schema_version": 1, "entries": baseline_entries()}
    assert compare_result(current_result(macro_f1=0.795, residual=-20.005), baseline).passed


def test_missing_metric_fails_conservatively():
    baseline = {"schema_version": 1, "entries": baseline_entries()}
    result = current_result()
    del result["metrics"]["macro_f1"]
    comparison = compare_result(result, baseline)
    assert not comparison.passed
    assert comparison.missing == ["macro_f1"]


def test_baseline_round_trip_and_unknown_key(tmp_path):
    path = save_baseline(tmp_path / "baseline.json", baseline_entries())
    loaded = load_baseline(path)
    assert loaded["entries"][KEY]["metrics"]["macro_f1"] == 0.80
    with pytest.raises(BaselineError, match="no baseline entry"):
        compare_result(current_result(), loaded, key="does-not-exist")

    path.write_text('{"schema_version": 99, "entries": {}}')
    with pytest.raises(BaselineError, match="schema_version"):
        load_baseline(path)
