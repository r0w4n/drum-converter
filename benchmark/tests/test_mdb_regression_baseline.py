"""Focused checks for the real-data MDB Drums regression baseline."""

from pathlib import Path

import pytest

from drum_bench.regression import (
    METRIC_SPECS,
    baseline_key,
    compare_result,
    load_baseline,
)

BASELINE_PATH = Path(__file__).resolve().parents[1] / "baselines" / "mdb-drums-adtof-demucs.json"
KEY = baseline_key("adtof-Frame_RNN-adtofAll-fold0", "MDB Drums", "validation")
PRIMARY_METRIC = "aggregate.transcription_drums.macro_f1"


def _baseline() -> dict[str, object]:
    return load_baseline(BASELINE_PATH)


def _metrics(baseline: dict[str, object]) -> dict[str, float]:
    return dict(baseline["entries"][KEY]["metrics"])


def _result(metrics: dict[str, float]) -> dict[str, object]:
    return {
        "split": "validation",
        "models": {"transcription": "adtof-Frame_RNN-adtofAll-fold0"},
        "dataset": {"name": "MDB Drums"},
        "metrics": metrics,
    }


def test_mdb_baseline_loads_with_provenance():
    baseline = _baseline()
    assert KEY in baseline["entries"]
    metrics = _metrics(baseline)
    assert metrics
    assert all(name.rsplit(".", 1)[-1] in METRIC_SPECS for name in metrics)
    assert all(value is not None for value in metrics.values())

    provenance = baseline["provenance"]
    assert provenance["source_result"] == "research/mdb-drums/output/mdb-baseline.json"
    assert len(provenance["source_sha256"]) == 64
    assert provenance["source_git_sha"]
    assert provenance["dataset"]["tracks"] == 11
    assert provenance["dataset"]["licence"] == "CC BY-NC-SA 4.0"
    assert provenance["alignment_erratum"]


def test_unchanged_mdb_result_passes():
    baseline = _baseline()
    metrics = _metrics(baseline)
    comparison = compare_result(_result(metrics), baseline, key=KEY)
    assert comparison.passed, comparison.to_dict()
    assert sorted(comparison.compared) == sorted(metrics)


def test_worsened_primary_metric_is_rejected():
    baseline = _baseline()
    metrics = _metrics(baseline)
    metrics[PRIMARY_METRIC] -= 0.02
    comparison = compare_result(_result(metrics), baseline, key=KEY)
    assert not comparison.passed
    assert [finding.metric for finding in comparison.findings] == [PRIMARY_METRIC]
    finding = comparison.findings[0]
    assert finding.kind == "primary"
    assert finding.delta == pytest.approx(-0.02)
    assert finding.reason == "primary metric dropped beyond tolerance 0.01"
