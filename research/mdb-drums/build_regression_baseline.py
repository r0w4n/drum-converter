"""Convert the merged MDB Drums result into a benchmark regression baseline.

The source is the committed 11-track MDB Drums result
(``research/mdb-drums/output/mdb-baseline.json``). The script flattens its
``metrics`` object with the benchmark's own ``flatten_metrics`` and keeps every
non-null leaf whose name is a metric the comparator knows about
(``benchmark/drum_bench/regression.py::METRIC_SPECS``). Non-gated leaves are
omitted because ``compare_metrics`` would ignore them, and null leaves are
omitted because ``flatten_metrics`` drops them.

It also writes two demonstration outputs next to the source result:

* an unchanged comparison, which must pass;
* a copy with one primary metric worsened by 0.02, which must fail.

Usage (from the repository root, with ``drum_bench`` importable):

    python research/mdb-drums/build_regression_baseline.py

The benchmark package is added to ``sys.path`` automatically, so only its
runtime dependencies (numpy) need to be installed. Add ``--check`` to verify the
committed files without rewriting them.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "benchmark"))

from drum_bench.regression import (  # noqa: E402
    DEFAULT_GUARD_TOLERANCE,
    DEFAULT_PRIMARY_TOLERANCE,
    METRIC_SPECS,
    baseline_key,
    compare_result,
    flatten_metrics,
)

SOURCE_RELATIVE = "research/mdb-drums/output/mdb-baseline.json"
BASELINE_RELATIVE = "benchmark/baselines/mdb-drums-adtof-demucs.json"
DEMO_PASS_RELATIVE = "research/mdb-drums/output/mdb-regression-compare-pass.json"
DEMO_FAIL_RELATIVE = "research/mdb-drums/output/mdb-regression-compare-fail.json"
RECORD_RELATIVE = "docs/research/records/2026-12-14-mdb-drums-regression-baseline.md"

# One primary metric and a drop larger than the 0.01 default tolerance.
DEMO_METRIC = "aggregate.transcription_drums.macro_f1"
DEMO_WORSEN = 0.02


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _select_gated_metrics(metrics: object) -> dict[str, float]:
    flat = flatten_metrics(metrics)
    return {
        name: value
        for name, value in sorted(flat.items())
        if name.rsplit(".", 1)[-1] in METRIC_SPECS
    }


def _model_id(model: object) -> str:
    if isinstance(model, dict):
        return str(model["id"])
    return str(model)


def _entry_key(source: dict[str, object]) -> str:
    models = source["models"]
    dataset = source["dataset"]
    assert isinstance(models, dict) and isinstance(dataset, dict)
    return baseline_key(
        _model_id(models["transcription"]),
        str(dataset["name"]),
        str(source["split"]),
    )


def _provenance(source: dict[str, object], source_path: Path) -> dict[str, object]:
    models = source["models"]
    dataset = source["dataset"]
    alignment = source["alignment_protocol"]
    assert isinstance(models, dict)
    assert isinstance(dataset, dict)
    assert isinstance(alignment, dict)
    return {
        "source_result": SOURCE_RELATIVE,
        "source_sha256": _sha256(source_path),
        "source_git_sha": source.get("git_sha"),
        "source_generated_at": source.get("generated_at"),
        "dataset": {
            "name": dataset.get("name"),
            "version": dataset.get("version"),
            "commit": dataset.get("commit"),
            "licence": dataset.get("licence"),
            "manifest": dataset.get("manifest"),
            "tracks": len(dataset.get("tracks", [])),
            "split": source.get("split"),
        },
        "models": models,
        "tolerances": {
            "primary_abs": DEFAULT_PRIMARY_TOLERANCE,
            "guard_abs": DEFAULT_GUARD_TOLERANCE,
        },
        "alignment_protocol": alignment.get("protocol"),
        "alignment_erratum": alignment.get("erratum"),
        "conversion": (
            "flatten_metrics(metrics), then keep non-null leaves whose final "
            "name segment is in METRIC_SPECS; see " + RECORD_RELATIVE
        ),
    }


def _write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _comparison(
    result: dict[str, object],
    baseline: dict[str, object],
    key: str,
) -> dict[str, object]:
    comparison = compare_result(result, baseline, key=key)
    return comparison.to_dict()


def _worsened_result(source: dict[str, object]) -> dict[str, object]:
    result = copy.deepcopy(source)
    node: object = result["metrics"]
    parts = DEMO_METRIC.split(".")
    for part in parts[:-1]:
        assert isinstance(node, dict)
        node = node[part]
    assert isinstance(node, dict)
    node[parts[-1]] = float(node[parts[-1]]) - DEMO_WORSEN
    return result


def build(check: bool) -> int:
    source_path = REPO_ROOT / SOURCE_RELATIVE
    source = json.loads(source_path.read_text())
    key = _entry_key(source)
    metrics = _select_gated_metrics(source["metrics"])

    baseline = {
        "schema_version": 1,
        "entries": {
            key: {
                "metrics": metrics,
                "note": (
                    "Real-data research baseline from 11 MDB Drums MIREX 2017 test "
                    "tracks (Demucs htdemucs + ADTOF). Directional evidence, not a "
                    "population estimate. See " + RECORD_RELATIVE
                ),
            }
        },
        "provenance": _provenance(source, source_path),
    }

    pass_output = _comparison(source, baseline, key)
    fail_output = _comparison(_worsened_result(source), baseline, key)

    if not pass_output["passed"]:
        raise SystemExit(f"unchanged comparison did not pass: {pass_output}")
    findings = fail_output["findings"]
    if fail_output["passed"] or [item["metric"] for item in findings] != [DEMO_METRIC]:
        raise SystemExit(f"worsened comparison did not fail on {DEMO_METRIC}: {fail_output}")

    targets = {
        REPO_ROOT / BASELINE_RELATIVE: baseline,
        REPO_ROOT / DEMO_PASS_RELATIVE: pass_output,
        REPO_ROOT / DEMO_FAIL_RELATIVE: fail_output,
    }
    if check:
        for path, payload in targets.items():
            expected = json.dumps(payload, indent=2, sort_keys=True) + "\n"
            if not path.exists() or path.read_text() != expected:
                raise SystemExit(f"{path.relative_to(REPO_ROOT)} is stale; rerun without --check")
    else:
        for path, payload in targets.items():
            _write_json(path, payload)

    print(f"baseline key: {key}")
    print(f"gated metrics: {len(metrics)}")
    print(f"unchanged: passed={pass_output['passed']} compared={len(pass_output['compared'])}")
    print(
        f"worsened {DEMO_METRIC} by {DEMO_WORSEN}: "
        f"passed={fail_output['passed']} findings={len(findings)}"
    )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="verify committed outputs without writing")
    args = parser.parse_args()
    return build(check=args.check)


if __name__ == "__main__":
    raise SystemExit(main())
