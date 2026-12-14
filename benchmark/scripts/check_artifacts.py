#!/usr/bin/env python3
"""Validate committed benchmark artifacts.

By default every JSON file under ``benchmark/baselines`` and
``benchmark/records`` is checked:

* baselines must be ``{"schema_version": 1, "entries": {...}}`` with an object
  of entries whose ``metrics`` are nested numeric dictionaries;
* a record containing a top-level ``schema_version`` is treated as a result
  artifact and validated against ``benchmark/schema/result.schema.json``;
* any other record is a compact summary and only has to be well-formed JSON.

Every artifact is also rejected when it contains a non-finite number (``NaN``,
``Infinity``, ``-Infinity``), a duplicate object key, or a non-object document.

The schema validator implements only the keywords used by the committed result
schema (``type``, ``required``, ``properties``, ``additionalProperties``,
``const``, ``enum``, ``minLength`` and ``items``) and fails loudly on an
unsupported keyword instead of silently ignoring it.

Usage::

    python benchmark/scripts/check_artifacts.py
    python benchmark/scripts/check_artifacts.py path/to/artifact.json

Exit codes: 0 = all valid, 1 = invalid artifact, 2 = usage or schema error.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

BENCHMARK_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCHEMA = BENCHMARK_ROOT / "schema" / "result.schema.json"
DEFAULT_TARGETS = (BENCHMARK_ROOT / "baselines", BENCHMARK_ROOT / "records")
BASELINE_SCHEMA_VERSION = 1

_ANNOTATIONS = {"$schema", "$id", "title", "description", "$comment"}
_SUPPORTED_SCHEMA_KEYWORDS = {
    "type",
    "required",
    "properties",
    "additionalProperties",
    "const",
    "enum",
    "minLength",
    "items",
}


class ArtifactError(ValueError):
    """An artifact or schema is malformed."""


def _pairs_without_duplicates(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ArtifactError(f"duplicate object key {key!r}")
        result[key] = value
    return result


def _check_finite(value: object, path: str) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise ArtifactError(f"non-finite number at {path}: {value!r}")
    if isinstance(value, dict):
        for key, item in value.items():
            _check_finite(item, f"{path}.{key}")
    elif isinstance(value, list):
        for index, item in enumerate(value):
            _check_finite(item, f"{path}[{index}]")


def load_json(path: Path) -> object:
    try:
        text = path.read_text()
    except OSError as error:
        raise ArtifactError(f"cannot read file: {error}") from error
    try:
        payload = json.loads(text, object_pairs_hook=_pairs_without_duplicates)
    except json.JSONDecodeError as error:
        raise ArtifactError(f"invalid JSON: {error}") from error
    _check_finite(payload, "$")
    return payload


def _type_matches(instance: object, expected: str) -> bool:
    if expected == "object":
        return isinstance(instance, dict)
    if expected == "array":
        return isinstance(instance, list)
    if expected == "string":
        return isinstance(instance, str)
    if expected == "number":
        return isinstance(instance, (int, float)) and not isinstance(instance, bool)
    if expected == "integer":
        return isinstance(instance, int) and not isinstance(instance, bool)
    if expected == "boolean":
        return isinstance(instance, bool)
    if expected == "null":
        return instance is None
    raise ArtifactError(f"unsupported JSON schema type {expected!r}")


def validate_schema(instance: object, schema: object, path: str = "$") -> list[str]:
    """Return a list of human-readable schema violations."""

    if not isinstance(schema, dict):
        raise ArtifactError(f"schema at {path} must be an object")
    unknown = set(schema) - _ANNOTATIONS - _SUPPORTED_SCHEMA_KEYWORDS
    if unknown:
        raise ArtifactError(f"unsupported schema keyword(s) at {path}: {sorted(unknown)}")

    errors: list[str] = []
    if "const" in schema and instance != schema["const"]:
        errors.append(f"{path}: expected {schema['const']!r}, got {instance!r}")
    if "enum" in schema and instance not in schema["enum"]:
        errors.append(f"{path}: {instance!r} is not one of {schema['enum']!r}")
    if "type" in schema:
        expected = schema["type"]
        if not isinstance(expected, str):
            raise ArtifactError(f"schema 'type' at {path} must be a string")
        if not _type_matches(instance, expected):
            errors.append(f"{path}: expected {expected}, got {type(instance).__name__}")
    if "minLength" in schema:
        minimum = schema["minLength"]
        if not isinstance(minimum, int) or isinstance(minimum, bool):
            raise ArtifactError(f"schema 'minLength' at {path} must be an integer")
        if not isinstance(instance, str) or len(instance) < minimum:
            errors.append(f"{path}: expected a string of at least {minimum} character(s)")

    if isinstance(instance, dict):
        required = schema.get("required", [])
        if not isinstance(required, list) or not all(isinstance(item, str) for item in required):
            raise ArtifactError(f"schema 'required' at {path} must be a list of strings")
        for key in required:
            if key not in instance:
                errors.append(f"{path}: missing required key {key!r}")
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            raise ArtifactError(f"schema 'properties' at {path} must be an object")
        for key, value in instance.items():
            if key in properties:
                errors.extend(validate_schema(value, properties[key], f"{path}.{key}"))
                continue
            additional = schema.get("additionalProperties", True)
            if additional is False:
                errors.append(f"{path}: unexpected key {key!r}")
            elif isinstance(additional, dict):
                errors.extend(validate_schema(value, additional, f"{path}.{key}"))
            elif additional is not True:
                raise ArtifactError(f"schema 'additionalProperties' at {path} must be bool or object")

    if isinstance(instance, list) and "items" in schema:
        for index, item in enumerate(instance):
            errors.extend(validate_schema(item, schema["items"], f"{path}[{index}]"))

    return errors


def _flatten_numeric(value: object, path: str) -> list[str]:
    errors: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            errors.extend(_flatten_numeric(item, f"{path}.{key}"))
    elif isinstance(value, list):
        for index, item in enumerate(value):
            errors.extend(_flatten_numeric(item, f"{path}[{index}]"))
    elif isinstance(value, bool) or not isinstance(value, (int, float)):
        errors.append(f"{path}: expected a number, got {type(value).__name__}")
    return errors


def validate_baseline(payload: object) -> list[str]:
    if not isinstance(payload, dict):
        return ["baseline must be a JSON object"]
    errors: list[str] = []
    if payload.get("schema_version") != BASELINE_SCHEMA_VERSION:
        errors.append(
            f"$.schema_version: expected {BASELINE_SCHEMA_VERSION}, got {payload.get('schema_version')!r}"
        )
    entries = payload.get("entries")
    if not isinstance(entries, dict):
        errors.append("$.entries: expected an object")
        return errors
    for key, entry in entries.items():
        where = f"$.entries[{key!r}]"
        if not isinstance(entry, dict):
            errors.append(f"{where}: expected an object")
            continue
        metrics = entry.get("metrics")
        if not isinstance(metrics, dict):
            errors.append(f"{where}.metrics: expected an object")
            continue
        errors.extend(_flatten_numeric(metrics, f"{where}.metrics"))
        if "note" in entry and not isinstance(entry["note"], str):
            errors.append(f"{where}.note: expected a string")
    return errors


def validate_record(payload: object, schema: object) -> list[str]:
    if isinstance(payload, dict) and "schema_version" in payload:
        return validate_schema(payload, schema)
    return []


def check_path(path: Path, schema: object, kind: str = "auto") -> list[str]:
    payload = load_json(path)
    if kind == "baseline":
        return validate_baseline(payload)
    if kind == "record":
        return validate_record(payload, schema)
    if isinstance(payload, dict) and "entries" in payload:
        return validate_baseline(payload)
    return validate_record(payload, schema)


def _targets(explicit: list[str]) -> list[tuple[Path, str]]:
    if explicit:
        targets: list[tuple[Path, str]] = []
        for item in explicit:
            path = Path(item)
            if path.is_dir():
                for child in sorted(path.glob("*.json")):
                    targets.append((child, _kind_for(child)))
            else:
                targets.append((path, _kind_for(path)))
        return targets
    targets = []
    for directory in DEFAULT_TARGETS:
        for child in sorted(directory.glob("*.json")):
            targets.append((child, _kind_for(child)))
    return targets


def _kind_for(path: Path) -> str:
    try:
        relative = path.resolve().relative_to(BENCHMARK_ROOT)
    except ValueError:
        return "auto"
    if relative.parts and relative.parts[0] == "baselines":
        return "baseline"
    if relative.parts and relative.parts[0] == "records":
        return "record"
    return "auto"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate committed benchmark JSON artifacts.")
    parser.add_argument("paths", nargs="*", help="Files or directories (default: baselines and records)")
    parser.add_argument("--schema", default=str(DEFAULT_SCHEMA), help="Result schema path")
    args = parser.parse_args(argv)

    schema_path = Path(args.schema)
    try:
        schema = load_json(schema_path)
    except ArtifactError as error:
        print(f"check_artifacts: ERROR cannot load schema {schema_path}: {error}", file=sys.stderr)
        return 2
    if not isinstance(schema, dict):
        print(f"check_artifacts: ERROR schema {schema_path} must be a JSON object", file=sys.stderr)
        return 2

    targets = _targets(args.paths)
    if not targets:
        print("check_artifacts: ERROR no artifacts found", file=sys.stderr)
        return 2

    invalid = 0
    for path, kind in targets:
        try:
            errors = check_path(path, schema, kind)
        except ArtifactError as error:
            errors = [str(error)]
        if errors:
            invalid += 1
            print(f"FAIL {path}")
            for error in errors:
                print(f"  - {error}")
        else:
            print(f"OK   {path}")

    print("")
    if invalid:
        print(f"check_artifacts: FAILED ({invalid} of {len(targets)} artifact(s) invalid)")
        return 1
    print(f"check_artifacts: PASS ({len(targets)} artifact(s) valid)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
