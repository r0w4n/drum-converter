"""Baseline comparison and regression gates.

Tolerances are absolute and documented in ``benchmark/README.md``:

* primary metric drop beyond ``primary_abs`` (default 0.01) fails;
* guard metric worsening beyond ``guard_abs`` (default 0.01) fails;
* a metric present in the baseline but missing now fails conservatively.

Directions matter: higher is better for accuracy/SI-SDR, lower is better for
residual drum energy, distortion, onset error and false positives/misses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

BASELINE_SCHEMA_VERSION = 1
DEFAULT_PRIMARY_TOLERANCE = 0.01
DEFAULT_GUARD_TOLERANCE = 0.01


@dataclass(frozen=True)
class MetricSpec:
    kind: str  # "primary" or "guard"
    direction: str  # "maximize" or "minimize"
    tolerance: float


METRIC_SPECS: dict[str, MetricSpec] = {
    # Primary quality metrics (higher is better).
    "macro_f1": MetricSpec("primary", "maximize", DEFAULT_PRIMARY_TOLERANCE),
    "drums_si_sdr": MetricSpec("primary", "maximize", DEFAULT_PRIMARY_TOLERANCE),
    "drumless_si_sdr": MetricSpec("primary", "maximize", DEFAULT_PRIMARY_TOLERANCE),
    # Guard metrics (lower is better).
    "residual_drums_db": MetricSpec("guard", "minimize", DEFAULT_GUARD_TOLERANCE),
    "non_drum_damage_lsd_db": MetricSpec("guard", "minimize", DEFAULT_GUARD_TOLERANCE),
    "non_drum_damage_si_sdr": MetricSpec("guard", "maximize", DEFAULT_GUARD_TOLERANCE),
    "onset_abs_error_median": MetricSpec("guard", "minimize", DEFAULT_GUARD_TOLERANCE),
    "onset_abs_error_p95": MetricSpec("guard", "minimize", DEFAULT_GUARD_TOLERANCE),
    "false_positives": MetricSpec("guard", "minimize", DEFAULT_GUARD_TOLERANCE),
    "misses": MetricSpec("guard", "minimize", DEFAULT_GUARD_TOLERANCE),
    "velocity_mae": MetricSpec("guard", "minimize", DEFAULT_GUARD_TOLERANCE),
}


class BaselineError(ValueError):
    pass


@dataclass(frozen=True)
class RegressionFinding:
    metric: str
    kind: str
    baseline: float
    current: float
    delta: float
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "metric": self.metric,
            "kind": self.kind,
            "baseline": self.baseline,
            "current": self.current,
            "delta": self.delta,
            "reason": self.reason,
        }


@dataclass
class ComparisonResult:
    key: str
    passed: bool
    findings: list[RegressionFinding] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    compared: list[str] = field(default_factory=list)
    ignored: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "key": self.key,
            "passed": self.passed,
            "findings": [finding.to_dict() for finding in self.findings],
            "missing": self.missing,
            "compared": self.compared,
            "ignored": self.ignored,
        }


def baseline_key(model_id: str, dataset: str, split: str) -> str:
    return f"model={model_id}|dataset={dataset}|split={split}"


def flatten_metrics(payload: object, prefix: str = "") -> dict[str, float]:
    """Flatten nested metric dictionaries to ``a.b.c -> float``."""

    flat: dict[str, float] = {}
    if isinstance(payload, dict):
        for key, value in payload.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            flat.update(flatten_metrics(value, name))
    elif isinstance(payload, (int, float)) and not isinstance(payload, bool):
        flat[prefix] = float(payload)
    return flat


def _leaf_spec(metric: str) -> MetricSpec | None:
    leaf = metric.rsplit(".", 1)[-1]
    return METRIC_SPECS.get(leaf)


def compare_metrics(
    key: str,
    baseline: dict[str, float],
    current: dict[str, float],
    specs: dict[str, MetricSpec] | None = None,
) -> ComparisonResult:
    specs = specs or METRIC_SPECS
    findings: list[RegressionFinding] = []
    missing: list[str] = []
    compared: list[str] = []
    ignored: list[str] = []

    for metric, base_value in sorted(baseline.items()):
        spec = specs.get(metric.rsplit(".", 1)[-1]) if specs is METRIC_SPECS else specs.get(metric)
        if spec is None:
            ignored.append(metric)
            continue
        if metric not in current:
            missing.append(metric)
            continue
        value = current[metric]
        delta = value - base_value
        compared.append(metric)
        if spec.direction == "maximize":
            regressed = value < base_value - spec.tolerance
        else:
            regressed = value > base_value + spec.tolerance
        if regressed:
            findings.append(
                RegressionFinding(
                    metric=metric,
                    kind=spec.kind,
                    baseline=base_value,
                    current=value,
                    delta=delta,
                    reason=(
                        f"{spec.kind} metric {'dropped' if spec.direction == 'maximize' else 'worsened'} "
                        f"beyond tolerance {spec.tolerance}"
                    ),
                )
            )
    return ComparisonResult(
        key=key,
        passed=not findings and not missing,
        findings=findings,
        missing=missing,
        compared=compared,
        ignored=ignored,
    )


def load_baseline(path: str | Path) -> dict[str, object]:
    payload = json.loads(Path(path).read_text())
    if payload.get("schema_version") != BASELINE_SCHEMA_VERSION:
        raise BaselineError(
            f"unsupported baseline schema_version {payload.get('schema_version')!r}; "
            f"expected {BASELINE_SCHEMA_VERSION}"
        )
    if not isinstance(payload.get("entries"), dict):
        raise BaselineError("baseline must contain an 'entries' object")
    return payload


def save_baseline(path: str | Path, entries: dict[str, object]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({"schema_version": BASELINE_SCHEMA_VERSION, "entries": entries}, indent=2, sort_keys=True)
        + "\n"
    )
    return path


def compare_result(
    result: dict[str, object],
    baseline: dict[str, object],
    key: str | None = None,
) -> ComparisonResult:
    entries = baseline.get("entries", {})
    if not isinstance(entries, dict):
        raise BaselineError("baseline entries must be an object")
    models = result.get("models", {})
    dataset = result.get("dataset", {})
    if key is None:
        if not isinstance(models, dict) or not isinstance(dataset, dict):
            raise BaselineError("result must contain models and dataset objects")
        model_id = str(models.get("transcription") or models.get("separation") or "unknown")
        dataset_name = str(dataset.get("name") or "unknown")
        key = baseline_key(model_id, dataset_name, str(result.get("split", "unknown")))
    if key not in entries:
        raise BaselineError(f"no baseline entry for {key!r}; available: {sorted(entries)}")
    entry = entries[key]
    if not isinstance(entry, dict) or not isinstance(entry.get("metrics"), dict):
        raise BaselineError(f"baseline entry {key!r} has no metrics object")
    baseline_metrics = flatten_metrics(entry["metrics"])
    current_metrics = flatten_metrics(result.get("metrics", {}))
    return compare_metrics(key, baseline_metrics, current_metrics)
