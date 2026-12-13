import json

import pytest

from drum_bench.results import (
    BenchmarkResult,
    ResultValidationError,
    collect_environment,
    load_result,
    validate_result,
)


def make_result():
    return BenchmarkResult(
        git_sha="abc123",
        dataset={"name": "BabySlakh", "version": "1", "checksums": {"t": {"mixture": "sha256:" + "0" * 64}}},
        models={"separation": "reference-identity", "transcription": "reference-spectral-flux"},
        split="development",
        metrics={"macro_f1": 0.5},
        timings={"separation": 0.01},
        limitations=["plumbing only"],
        environment=collect_environment(),
    )


def test_result_round_trip_and_validation(tmp_path):
    result = make_result()
    payload = result.to_dict()
    validate_result(payload)
    path = result.write_json(tmp_path / "result.json")
    assert load_result(path)["git_sha"] == "abc123"

    markdown = result.to_markdown()
    for expected in ("abc123", "BabySlakh", "reference-identity", "plumbing only", "numpy"):
        assert expected in markdown
    assert "environment" in payload
    assert "packages" in payload["environment"]


def test_result_rejects_missing_and_wrong_schema():
    payload = make_result().to_dict()
    del payload["metrics"]
    with pytest.raises(ResultValidationError, match="missing"):
        validate_result(payload)

    payload = make_result().to_dict()
    payload["schema_version"] = 99
    with pytest.raises(ResultValidationError, match="schema_version"):
        validate_result(payload)


def test_environment_is_json_serialisable():
    environment = collect_environment({"browser": "chromium-test"})
    assert environment["browser"] == "chromium-test"
    json.dumps(environment)
