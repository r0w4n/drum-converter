#!/usr/bin/env python3
"""Offline validator for the DC02 evaluation protocol (``dc02-v1``).

The protocol freezes the evaluation contract for Drum Converter: ancestry-safe
recording splits, predeclared separation and transcription measures, the fixed
pilot gates and the release thresholds. This module validates a *manifest* of
metadata against that contract. It never reads audio, MIDI, model weights or the
network, so it runs anywhere Python 3 runs.

Manifest shape (see ``manifests/synthetic.manifest.json``)::

    {
      "schema_version": 1,
      "protocol_version": "dc02-v1",
      "fixtures": [
        {
          "id": "passage-01",
          "dataset": "SyntheticKit",
          "recording": "pilot-rec-1",
          "ancestry": "pilot-rec-1",
          "midi_performance": "pilot-midi-1",
          "kind": "passage",              // passage | full_song
          "split": "validation",         // development | validation |
                                         // evaluation | reserve | regression
          "unfamiliar": true,
          "artifacts": [],
          "rights": {"licence": "CC BY 4.0", "cleared": true},
          "pretraining_overlap": "unknown"
        }
      ],
      "pilot": {
        "passage_ids": ["passage-01"],
        "full_song_ids": ["song-01"],
        "baseline": "baseline-v1",
        "candidate": "candidate-v1",
        "baseline_qualifies": true,
        "results": {
          "usable_ids": ["passage-01"],
          "candidate_wins": 8,
          "baseline_wins": 3,
          "ties": 1,
          "formerly_usable_ids": ["passage-01"]
        }
      },
      "release_evidence": {
        "B1-first-result-model-size": {"value": 50.0}
      }
    }

Exit codes: ``0`` manifest valid (release gates may be ``unknown`` or ``fail``),
``1`` contract violation, ``2`` usage or file error.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

PROTOCOL_PATH = Path(__file__).with_name("protocol-v1.json")
DEFAULT_MANIFEST = Path(__file__).with_name("manifests") / "synthetic.manifest.json"

SPLIT_ROLES = ("development", "validation", "evaluation", "reserve")
REGRESSION_SPLIT = "regression"
MDB_DATASET = "MDB Drums"
GATE_OPERATORS = ("<=", "<", ">=", ">", "==")

# Gate values frozen by issue #148 and ADR-0003. ``validate_protocol`` rejects a
# protocol file that changes any of them, so a version bump is required.
FROZEN_GATES: dict[str, dict[str, Any]] = {
    "B1-first-result-model-size": {"operator": "<=", "limit": 50},
    "B2-wasm-memory-desktop": {"operator": "<=", "limit": 1024},
    "B2-wasm-memory-mobile": {"operator": "<=", "limit": 512},
    "B3b-desktop-separation-time": {"operator": "<=", "limit": 30},
    "B7-full-180s-conversion": {
        "operator": "<",
        "limit": 90,
        "input_duration_seconds": 180,
    },
}


class ProtocolError(ValueError):
    """The protocol file violates the frozen contract."""


class ManifestError(ValueError):
    """The manifest is malformed or violates the protocol."""


class SplitViolation(ManifestError):
    """A recording or relative appears in more than one split."""


class RightsViolation(ManifestError):
    """A fixture has no usable licence or has not been cleared."""


class PilotViolation(ManifestError):
    """The fixed pilot does not meet its predeclared composition or gates."""


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ManifestError(f"{path} must contain a JSON object")
    return payload


def _mapping(parent: Mapping[str, Any], key: str, error: type[ValueError]) -> Mapping[str, Any]:
    value = parent.get(key)
    if not isinstance(value, dict):
        raise error(f"{key!r} must be an object")
    return value


def _sequence(parent: Mapping[str, Any], key: str, error: type[ValueError]) -> Sequence[Any]:
    value = parent.get(key)
    if not isinstance(value, list):
        raise error(f"{key!r} must be a list")
    return value


def _require(condition: bool, message: str, error: type[ValueError]) -> None:
    if not condition:
        raise error(message)


def validate_protocol(protocol: Mapping[str, Any]) -> None:
    """Reject a protocol that does not encode the frozen DC02 contract."""

    _require(protocol.get("schema_version") == 1, "schema_version must be 1", ProtocolError)
    _require(
        protocol.get("protocol_version") == "dc02-v1",
        "protocol_version must be 'dc02-v1'",
        ProtocolError,
    )
    _require(protocol.get("frozen") is True, "protocol must be frozen", ProtocolError)

    splits = _mapping(protocol, "splits", ProtocolError)
    _require(
        list(_sequence(splits, "roles", ProtocolError)) == list(SPLIT_ROLES),
        f"splits.roles must be exactly {list(SPLIT_ROLES)}",
        ProtocolError,
    )
    _require(
        splits.get("regression") == REGRESSION_SPLIT,
        "splits.regression must be 'regression'",
        ProtocolError,
    )
    _require(
        splits.get("mdb_regression_only") is True,
        "splits.mdb_regression_only must be true (MDB-11 is regression only)",
        ProtocolError,
    )
    _require(
        splits.get("mdb_fills_missing_material") is False,
        "splits.mdb_fills_missing_material must be false (MDB never fills a missing independent cell)",
        ProtocolError,
    )

    ancestry = _mapping(protocol, "ancestry", ProtocolError)
    group_keys = list(_sequence(ancestry, "group_keys", ProtocolError))
    for key in ("recording", "ancestry", "midi_performance"):
        _require(key in group_keys, f"ancestry.group_keys must include {key!r}", ProtocolError)
    _require(
        ancestry.get("reject_cross_split_relatives") is True,
        "ancestry.reject_cross_split_relatives must be true",
        ProtocolError,
    )

    rights = _mapping(protocol, "rights", ProtocolError)
    _require(rights.get("require_licence") is True, "rights.require_licence must be true", ProtocolError)
    _require(rights.get("require_cleared") is True, "rights.require_cleared must be true", ProtocolError)
    reject_values = {str(value).lower() for value in _sequence(rights, "reject_licence_values", ProtocolError)}
    _require(
        {"unknown", "unlicensed"}.issubset(reject_values),
        "rights.reject_licence_values must reject 'unknown' and 'unlicensed'",
        ProtocolError,
    )
    overlap = list(_sequence(rights, "pretraining_overlap_labels", ProtocolError))
    _require(
        set(overlap) == {"known-none", "known-overlap", "unknown"},
        "rights.pretraining_overlap_labels must be known-none, known-overlap and unknown",
        ProtocolError,
    )

    metrics = _mapping(protocol, "metrics", ProtocolError)
    measures = _mapping(metrics, "separation_measures", ProtocolError)
    for channel in ("stereo", "mono"):
        values = _sequence(measures, channel, ProtocolError)
        _require(bool(values), f"metrics.separation_measures.{channel} must not be empty", ProtocolError)
    class_mapping = _mapping(metrics, "class_mapping", ProtocolError)
    _require(bool(class_mapping.get("source")), "metrics.class_mapping.source is required", ProtocolError)
    _require(
        bool(class_mapping.get("unmapped_policy")),
        "metrics.class_mapping.unmapped_policy is required",
        ProtocolError,
    )
    matching = _mapping(metrics, "matching", ProtocolError)
    _require(
        matching.get("primary_tolerance_ms") == 50,
        "metrics.matching.primary_tolerance_ms must be 50",
        ProtocolError,
    )
    _require(
        list(_sequence(matching, "auxiliary_tolerances_ms", ProtocolError)) == [20, 10],
        "metrics.matching.auxiliary_tolerances_ms must be [20, 10]",
        ProtocolError,
    )
    _require(matching.get("one_to_one") is True, "matching must be one-to-one", ProtocolError)
    _require(matching.get("per_instrument") is True, "matching must be per instrument", ProtocolError)
    velocity = _mapping(metrics, "velocity", ProtocolError)
    _require(
        velocity.get("report_matched_coverage") is True,
        "velocity.report_matched_coverage must be true",
        ProtocolError,
    )
    _require(
        velocity.get("error_only_with_reliable_truth") is True,
        "velocity.error_only_with_reliable_truth must be true",
        ProtocolError,
    )
    aggregation = _mapping(metrics, "aggregation", ProtocolError)
    _require(aggregation.get("per_song") is True, "aggregation.per_song must be true", ProtocolError)
    _require(
        aggregation.get("then") == "macro_mean",
        "aggregation.then must be 'macro_mean'",
        ProtocolError,
    )
    runs = _mapping(metrics, "runs", ProtocolError)
    run_count = runs.get("count")
    _require(
        isinstance(run_count, int) and run_count >= 3,
        "runs.count must be an integer >= 3",
        ProtocolError,
    )
    _require(runs.get("aggregate") == "median", "runs.aggregate must be 'median'", ProtocolError)
    _require(runs.get("report_spread") is True, "runs.report_spread must be true", ProtocolError)
    seeds = list(_sequence(runs, "seeds", ProtocolError))
    _require(
        len(seeds) == run_count and len(set(seeds)) == len(seeds),
        "runs.seeds must have one distinct seed per run",
        ProtocolError,
    )
    paired = _mapping(metrics, "paired_comparisons", ProtocolError)
    _require(paired.get("same_songs") is True, "paired comparisons must use the same songs", ProtocolError)
    _require(paired.get("same_runs") is True, "paired comparisons must use the same runs", ProtocolError)
    _require(
        paired.get("report_wins_losses_ties") is True,
        "paired comparisons must report wins, losses and ties",
        ProtocolError,
    )
    _require(
        paired.get("tie_policy") == "retain_qualifying_baseline",
        "paired tie policy must retain the qualifying baseline",
        ProtocolError,
    )
    missing = _mapping(metrics, "missing_data", ProtocolError)
    _require(
        missing.get("policy") == "exclude_with_reason",
        "missing_data.policy must be 'exclude_with_reason'",
        ProtocolError,
    )
    _require(missing.get("never_impute") is True, "missing_data.never_impute must be true", ProtocolError)
    _require(
        missing.get("report_coverage") is True,
        "missing_data.report_coverage must be true",
        ProtocolError,
    )

    pilot = _mapping(protocol, "pilot", ProtocolError)
    expected_pilot = {
        "passages": 12,
        "min_recordings": 6,
        "full_songs": 4,
        "min_usable": 9,
        "min_candidate_wins": 8,
        "max_formerly_usable_lost": 1,
    }
    for key, value in expected_pilot.items():
        _require(
            pilot.get(key) == value,
            f"pilot.{key} must be {value}",
            ProtocolError,
        )
    _require(
        pilot.get("tie_policy") == "retain_qualifying_baseline",
        "pilot.tie_policy must retain the qualifying baseline",
        ProtocolError,
    )
    reject_artifacts = set(_sequence(pilot, "reject_artifacts", ProtocolError))
    _require(
        {"repeated_click", "sustained_drift"}.issubset(reject_artifacts),
        "pilot.reject_artifacts must reject repeated_click and sustained_drift",
        ProtocolError,
    )

    gates = _sequence(protocol, "release_gates", ProtocolError)
    by_id: dict[str, Mapping[str, Any]] = {}
    for gate in gates:
        _require(isinstance(gate, dict), "each release gate must be an object", ProtocolError)
        gate_id = gate.get("id")
        _require(isinstance(gate_id, str) and gate_id, "each release gate needs an id", ProtocolError)
        _require(gate_id not in by_id, f"duplicate release gate {gate_id!r}", ProtocolError)
        _require(
            gate.get("operator") in GATE_OPERATORS,
            f"release gate {gate_id!r} has an invalid operator",
            ProtocolError,
        )
        by_id[gate_id] = gate
    for gate_id, expected in FROZEN_GATES.items():
        _require(gate_id in by_id, f"missing release gate {gate_id!r}", ProtocolError)
        gate = by_id[gate_id]
        for key, value in expected.items():
            _require(
                gate.get(key) == value,
                f"release gate {gate_id!r} {key} must be {value!r}, got {gate.get(key)!r}",
                ProtocolError,
            )


def _check_rights(fixture: Mapping[str, Any], protocol: Mapping[str, Any]) -> None:
    fixture_id = fixture.get("id")
    rights = fixture.get("rights")
    if not isinstance(rights, dict):
        raise RightsViolation(f"fixture {fixture_id!r} has no rights block")
    rights_rule = protocol["rights"]
    licence = str(rights.get("licence", "")).strip()
    if not licence:
        raise RightsViolation(f"fixture {fixture_id!r} has no licence")
    if licence.lower() in {str(value).lower() for value in rights_rule["reject_licence_values"]}:
        raise RightsViolation(f"fixture {fixture_id!r} has unusable licence {licence!r}")
    if rights_rule.get("require_cleared") and rights.get("cleared") is not True:
        raise RightsViolation(f"fixture {fixture_id!r} is not cleared for use")
    overlap = fixture.get("pretraining_overlap")
    if overlap not in rights_rule["pretraining_overlap_labels"]:
        raise ManifestError(
            f"fixture {fixture_id!r} pretraining_overlap must be one of "
            f"{rights_rule['pretraining_overlap_labels']}, got {overlap!r}"
        )


def validate_splits(fixtures: Sequence[Mapping[str, Any]], protocol: Mapping[str, Any]) -> None:
    """Reject duplicate fixtures, unlicensed fixtures and cross-split relatives."""

    _require(bool(fixtures), "manifest must declare at least one fixture", ManifestError)
    valid_splits = (*SPLIT_ROLES, REGRESSION_SPLIT)
    seen: set[str] = set()
    for fixture in fixtures:
        _require(isinstance(fixture, dict), "each fixture must be an object", ManifestError)
        fixture_id = fixture.get("id")
        _require(
            isinstance(fixture_id, str) and fixture_id,
            "each fixture needs a non-empty id",
            ManifestError,
        )
        _require(fixture_id not in seen, f"duplicate fixture id {fixture_id!r}", ManifestError)
        seen.add(fixture_id)
        split = fixture.get("split")
        _require(
            split in valid_splits,
            f"fixture {fixture_id!r} has invalid split {split!r}",
            ManifestError,
        )
        if fixture.get("dataset") == MDB_DATASET:
            _require(
                split == REGRESSION_SPLIT,
                f"MDB fixture {fixture_id!r} must be in the regression split, got {split!r}",
                SplitViolation,
            )
        _check_rights(fixture, protocol)

    for key in protocol["ancestry"]["group_keys"]:
        groups: dict[str, list[Mapping[str, Any]]] = {}
        for fixture in fixtures:
            value = fixture.get(key)
            if not value:
                if key == "midi_performance":
                    continue
                raise ManifestError(f"fixture {fixture.get('id')!r} is missing {key!r}")
            groups.setdefault(str(value), []).append(fixture)
        for value, members in groups.items():
            splits = sorted({str(member["split"]) for member in members})
            if len(splits) > 1:
                ids = ", ".join(sorted(str(member["id"]) for member in members))
                raise SplitViolation(
                    f"{key} {value!r} spans multiple splits {splits} ({ids}); "
                    "split by recording ancestry"
                )


@dataclass(frozen=True)
class PilotSummary:
    passages: int
    recordings: int
    full_songs: int
    usable: int
    candidate_wins: int
    baseline_wins: int
    ties: int
    formerly_usable_lost: int
    baseline_qualifies: bool


def validate_pilot(
    manifest: Mapping[str, Any],
    fixtures_by_id: Mapping[str, Mapping[str, Any]],
    protocol: Mapping[str, Any],
) -> PilotSummary:
    rules = protocol["pilot"]
    pilot = manifest.get("pilot")
    _require(isinstance(pilot, dict), "manifest.pilot must be an object", PilotViolation)
    passage_ids = list(pilot.get("passage_ids") or [])
    _require(
        len(passage_ids) == rules["passages"],
        f"pilot must declare exactly {rules['passages']} passages, got {len(passage_ids)}",
        PilotViolation,
    )
    _require(
        len(set(passage_ids)) == len(passage_ids),
        "pilot passage ids must be distinct",
        PilotViolation,
    )
    passages = []
    for passage_id in passage_ids:
        _require(passage_id in fixtures_by_id, f"unknown pilot passage {passage_id!r}", PilotViolation)
        fixture = fixtures_by_id[passage_id]
        _require(
            fixture.get("kind") == "passage",
            f"pilot fixture {passage_id!r} must have kind 'passage'",
            PilotViolation,
        )
        _require(
            fixture.get("unfamiliar") is True,
            f"pilot passage {passage_id!r} must be marked unfamiliar",
            PilotViolation,
        )
        artifacts = set(fixture.get("artifacts") or [])
        rejected = artifacts & set(rules["reject_artifacts"])
        _require(
            not rejected,
            f"pilot passage {passage_id!r} has rejected artifacts {sorted(rejected)}",
            PilotViolation,
        )
        passages.append(fixture)

    recordings = {str(fixture.get("recording")) for fixture in passages}
    _require(
        len(recordings) >= rules["min_recordings"],
        f"pilot needs passages from at least {rules['min_recordings']} recordings, "
        f"got {len(recordings)}",
        PilotViolation,
    )

    full_song_ids = list(pilot.get("full_song_ids") or [])
    _require(
        len(full_song_ids) == rules["full_songs"],
        f"pilot must declare exactly {rules['full_songs']} full songs, got {len(full_song_ids)}",
        PilotViolation,
    )
    for song_id in full_song_ids:
        _require(song_id in fixtures_by_id, f"unknown pilot full song {song_id!r}", PilotViolation)
        _require(
            fixtures_by_id[song_id].get("kind") == "full_song",
            f"pilot fixture {song_id!r} must have kind 'full_song'",
            PilotViolation,
        )

    results = pilot.get("results")
    _require(isinstance(results, dict), "pilot.results must be an object", PilotViolation)
    usable_ids = list(results.get("usable_ids") or [])
    _require(
        set(usable_ids).issubset(set(passage_ids)),
        "pilot.results.usable_ids must be a subset of the pilot passages",
        PilotViolation,
    )
    _require(
        len(usable_ids) >= rules["min_usable"],
        f"pilot needs at least {rules['min_usable']} usable passages, got {len(usable_ids)}",
        PilotViolation,
    )
    candidate_wins = results.get("candidate_wins")
    baseline_wins = results.get("baseline_wins")
    ties = results.get("ties")
    for name, value in (
        ("candidate_wins", candidate_wins),
        ("baseline_wins", baseline_wins),
        ("ties", ties),
    ):
        _require(
            isinstance(value, int) and value >= 0,
            f"pilot.results.{name} must be a non-negative integer",
            PilotViolation,
        )
    _require(
        candidate_wins >= rules["min_candidate_wins"],
        f"pilot needs at least {rules['min_candidate_wins']} candidate wins, got {candidate_wins}",
        PilotViolation,
    )
    _require(
        candidate_wins + baseline_wins + ties == len(passage_ids),
        "pilot wins, baseline wins and ties must account for every passage",
        PilotViolation,
    )
    formerly_usable_ids = list(results.get("formerly_usable_ids") or [])
    _require(
        set(formerly_usable_ids).issubset(set(passage_ids)),
        "pilot.results.formerly_usable_ids must be a subset of the pilot passages",
        PilotViolation,
    )
    lost = set(formerly_usable_ids) - set(usable_ids)
    _require(
        len(lost) <= rules["max_formerly_usable_lost"],
        f"pilot lost {len(lost)} formerly usable passages; at most "
        f"{rules['max_formerly_usable_lost']} is allowed",
        PilotViolation,
    )
    baseline_qualifies = results.get("baseline_qualifies")
    _require(
        isinstance(baseline_qualifies, bool),
        "pilot.results.baseline_qualifies must be a boolean",
        PilotViolation,
    )
    if ties:
        _require(
            baseline_qualifies is True,
            "a tie retains the baseline only when the baseline qualifies",
            PilotViolation,
        )
    return PilotSummary(
        passages=len(passage_ids),
        recordings=len(recordings),
        full_songs=len(full_song_ids),
        usable=len(usable_ids),
        candidate_wins=candidate_wins,
        baseline_wins=baseline_wins,
        ties=ties,
        formerly_usable_lost=len(lost),
        baseline_qualifies=baseline_qualifies,
    )


@dataclass(frozen=True)
class GateResult:
    gate_id: str
    status: str
    value: Any
    operator: str
    limit: Any
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "status": self.status,
            "value": self.value,
            "operator": self.operator,
            "limit": self.limit,
            "reason": self.reason,
        }


def _compare(value: Any, operator: str, limit: Any) -> bool:
    if operator == "<=":
        return value <= limit
    if operator == "<":
        return value < limit
    if operator == ">=":
        return value >= limit
    if operator == ">":
        return value > limit
    if operator == "==":
        return value == limit
    raise ProtocolError(f"unsupported operator {operator!r}")


def evaluate_release_gates(
    protocol: Mapping[str, Any], manifest: Mapping[str, Any]
) -> list[GateResult]:
    """Evaluate each frozen gate as ``pass``, ``fail`` or ``unknown``.

    Missing or null evidence is always ``unknown``: absence of proof is never
    treated as a pass.
    """

    evidence = manifest.get("release_evidence")
    if evidence is None:
        evidence = {}
    _require(isinstance(evidence, dict), "release_evidence must be an object", ManifestError)

    results: list[GateResult] = []
    for gate in protocol["release_gates"]:
        gate_id = gate["id"]
        operator = gate["operator"]
        limit = gate["limit"]
        entry = evidence.get(gate_id)
        value = entry.get("value") if isinstance(entry, dict) else entry
        if value is None:
            results.append(
                GateResult(
                    gate_id=gate_id,
                    status="unknown",
                    value=None,
                    operator=operator,
                    limit=limit,
                    reason="no recorded evidence",
                )
            )
            continue
        if isinstance(value, bool) and operator != "==":
            results.append(
                GateResult(
                    gate_id=gate_id,
                    status="unknown",
                    value=value,
                    operator=operator,
                    limit=limit,
                    reason="boolean evidence for a numeric gate",
                )
            )
            continue
        if not isinstance(value, (int, float, bool)):
            results.append(
                GateResult(
                    gate_id=gate_id,
                    status="unknown",
                    value=value,
                    operator=operator,
                    limit=limit,
                    reason="non-numeric evidence",
                )
            )
            continue
        passed = _compare(value, operator, limit)
        results.append(
            GateResult(
                gate_id=gate_id,
                status="pass" if passed else "fail",
                value=value,
                operator=operator,
                limit=limit,
                reason="within threshold" if passed else "outside threshold",
            )
        )
    return results


@dataclass(frozen=True)
class ValidationReport:
    fixtures: int
    pilot: PilotSummary
    gates: tuple[GateResult, ...]

    def to_dict(self) -> dict[str, Any]:
        counts = {"pass": 0, "fail": 0, "unknown": 0}
        for gate in self.gates:
            counts[gate.status] += 1
        return {
            "fixtures": self.fixtures,
            "pilot": {
                "passages": self.pilot.passages,
                "recordings": self.pilot.recordings,
                "full_songs": self.pilot.full_songs,
                "usable": self.pilot.usable,
                "candidate_wins": self.pilot.candidate_wins,
                "baseline_wins": self.pilot.baseline_wins,
                "ties": self.pilot.ties,
                "formerly_usable_lost": self.pilot.formerly_usable_lost,
                "baseline_qualifies": self.pilot.baseline_qualifies,
            },
            "release_gates": {
                "counts": counts,
                "gates": [gate.to_dict() for gate in self.gates],
            },
        }


def validate_manifest(
    protocol: Mapping[str, Any], manifest: Mapping[str, Any]
) -> ValidationReport:
    """Validate a manifest against the protocol and return its gate report."""

    validate_protocol(protocol)
    _require(manifest.get("schema_version") == 1, "manifest.schema_version must be 1", ManifestError)
    _require(
        manifest.get("protocol_version") == protocol["protocol_version"],
        f"manifest.protocol_version must be {protocol['protocol_version']!r}",
        ManifestError,
    )
    fixtures = _sequence(manifest, "fixtures", ManifestError)
    validate_splits(fixtures, protocol)
    fixtures_by_id = {str(fixture["id"]): fixture for fixture in fixtures}
    pilot = validate_pilot(manifest, fixtures_by_id, protocol)
    gates = evaluate_release_gates(protocol, manifest)
    return ValidationReport(fixtures=len(fixtures), pilot=pilot, gates=tuple(gates))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Validate an evaluation manifest against the DC02 protocol.",
        epilog=(
            "Exit codes: 0 valid manifest (gate failures are reported), "
            "1 contract violation, 2 usage or file error."
        ),
    )
    parser.add_argument("--protocol", type=Path, default=PROTOCOL_PATH)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument(
        "--require-release-gates",
        action="store_true",
        help="exit 1 when any release gate fails (unknown gates still do not fail)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        protocol = load_json(args.protocol)
        manifest = load_json(args.manifest)
        report = validate_manifest(protocol, manifest)
    except (OSError, json.JSONDecodeError) as error:
        print(f"error: cannot read input: {error}", file=sys.stderr)
        return 2
    except (ProtocolError, ManifestError) as error:
        print(f"invalid: {error}", file=sys.stderr)
        return 1
    print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    if args.require_release_gates and any(gate.status == "fail" for gate in report.gates):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
