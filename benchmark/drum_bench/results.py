"""Versioned benchmark result format and human-readable summary."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys

RESULT_SCHEMA_VERSION = 1

REQUIRED_TOP_LEVEL = (
    "schema_version",
    "git_sha",
    "generated_at",
    "environment",
    "dataset",
    "models",
    "split",
    "metrics",
    "timings",
    "limitations",
)

_TRACKED_PACKAGES = (
    "numpy",
    "onnx",
    "onnxruntime",
    "onnxruntime-web",
    "pytest",
    "demucs",
    "adtof",
)


class ResultValidationError(ValueError):
    pass


def get_git_sha(cwd: str | Path | None = None) -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return os.environ.get("GITHUB_SHA", "unknown")


def collect_environment(extra: dict[str, object] | None = None) -> dict[str, object]:
    packages: dict[str, str] = {}
    for name in _TRACKED_PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not installed"
    environment: dict[str, object] = {
        "python": sys.version.split()[0],
        "implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_count": os.cpu_count(),
        "packages": packages,
    }
    if extra:
        environment.update(extra)
    return environment


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


@dataclass
class BenchmarkResult:
    git_sha: str
    dataset: dict[str, object]
    models: dict[str, object]
    split: str
    metrics: dict[str, object]
    timings: dict[str, object] = field(default_factory=dict)
    limitations: list[str] = field(default_factory=list)
    environment: dict[str, object] = field(default_factory=dict)
    heldout_reason: str | None = None
    generated_at: str = field(default_factory=_utc_now)
    schema_version: int = RESULT_SCHEMA_VERSION

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "schema_version": self.schema_version,
            "git_sha": self.git_sha,
            "generated_at": self.generated_at,
            "environment": self.environment or collect_environment(),
            "dataset": self.dataset,
            "models": self.models,
            "split": self.split,
            "metrics": self.metrics,
            "timings": self.timings,
            "limitations": list(self.limitations),
        }
        if self.heldout_reason is not None:
            payload["heldout_reason"] = self.heldout_reason
        return payload

    def write_json(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n")
        return path

    def to_markdown(self) -> str:
        payload = self.to_dict()
        lines = [
            "# Drum benchmark result",
            "",
            f"- Schema: v{payload['schema_version']}",
            f"- Git SHA: `{payload['git_sha']}`",
            f"- Generated: {payload['generated_at']}",
            f"- Split: `{payload['split']}`",
        ]
        if payload.get("heldout_reason"):
            lines.append(f"- Held-out reason: {payload['heldout_reason']}")
        lines += [
            "",
            "## Dataset",
            "",
            "```json",
            json.dumps(payload["dataset"], indent=2, sort_keys=True),
            "```",
            "",
            "## Models",
            "",
            "```json",
            json.dumps(payload["models"], indent=2, sort_keys=True),
            "```",
            "",
            "## Environment",
            "",
            "```json",
            json.dumps(payload["environment"], indent=2, sort_keys=True),
            "```",
            "",
            "## Metrics",
            "",
            "```json",
            json.dumps(payload["metrics"], indent=2, sort_keys=True),
            "```",
            "",
            "## Timings (seconds)",
            "",
            "```json",
            json.dumps(payload["timings"], indent=2, sort_keys=True),
            "```",
            "",
            "## Limitations",
            "",
        ]
        if payload["limitations"]:
            lines += [f"- {item}" for item in payload["limitations"]]
        else:
            lines.append("- None recorded (this does not mean there are none).")
        lines.append("")
        return "\n".join(lines)

    def write_markdown(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_markdown())
        return path


def validate_result(payload: dict[str, object]) -> None:
    if not isinstance(payload, dict):
        raise ResultValidationError("result must be a JSON object")
    missing = [key for key in REQUIRED_TOP_LEVEL if key not in payload]
    if missing:
        raise ResultValidationError(f"missing required fields: {missing}")
    if payload["schema_version"] != RESULT_SCHEMA_VERSION:
        raise ResultValidationError(
            f"unsupported schema_version {payload['schema_version']!r}; expected {RESULT_SCHEMA_VERSION}"
        )
    for key in ("dataset", "models", "metrics", "timings", "environment"):
        if not isinstance(payload[key], dict):
            raise ResultValidationError(f"{key} must be an object")
    if not isinstance(payload["limitations"], list):
        raise ResultValidationError("limitations must be a list")
    if not isinstance(payload["git_sha"], str) or not payload["git_sha"]:
        raise ResultValidationError("git_sha must be a non-empty string")
    if not isinstance(payload["split"], str) or not payload["split"]:
        raise ResultValidationError("split must be a non-empty string")


def load_result(path: str | Path) -> dict[str, object]:
    payload = json.loads(Path(path).read_text())
    validate_result(payload)
    return payload
