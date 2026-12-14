#!/usr/bin/env python3
"""Parse MDB Drums class/subclass annotations into benchmark drum events.

MDB Drums ships two plain-text annotation levels per track, one onset per row
as ``time <tab> label``: a six-class file (KD, SD, HH, TT, CY, OT) and a
21-subclass file that resolves hi-hat openness, tom tier and cymbal type.

The subclass file is authoritative for events. Class rows are only a
cross-check: both files must have the same onsets and the same coarse rollup.
The label mapping is not duplicated here; it is read from the merged taxonomy
proposal in ``research/datasets/instrument-taxonomy.yaml`` (issue #23), and each
internal class is rolled up to the benchmark's current coarse instruments.

MDB Drums has no velocity field, so events carry ``velocity=None``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from drum_bench.events import DrumEvent


DEFAULT_TAXONOMY = (
    Path(__file__).resolve().parents[2] / "research" / "datasets" / "instrument-taxonomy.yaml"
)


class AnnotationError(ValueError):
    pass


@dataclass
class Mapping:
    """Internal taxonomy resolved from the merged YAML."""

    rollup: dict[str, str | None]
    scoring: dict[str, bool]
    class_labels: dict[str, str]
    subclass_labels: dict[str, str]
    mdb_mapping_status: dict[tuple[str, str], dict[str, object]] = field(default_factory=dict)


def load_mapping(taxonomy_path: str | Path = DEFAULT_TAXONOMY) -> Mapping:
    payload = yaml.safe_load(Path(taxonomy_path).read_text())
    rollup: dict[str, str | None] = {}
    scoring: dict[str, bool] = {}
    for entry in payload.get("taxonomy", []):
        rollup[str(entry["id"])] = entry.get("rollup")
        scoring[str(entry["id"])] = bool(entry.get("scoring", False))

    mdb = next(
        (dataset for dataset in payload.get("datasets", []) if dataset.get("id") == "mdb-drums"),
        None,
    )
    if mdb is None:
        raise AnnotationError(f"no mdb-drums section in {taxonomy_path}")

    class_labels: dict[str, str] = {}
    subclass_labels: dict[str, str] = {}
    status: dict[tuple[str, str], dict[str, object]] = {}
    for entry in mdb.get("mappings", []):
        level = str(entry.get("level", ""))
        sources = entry.get("source")
        labels = [sources] if isinstance(sources, str) else list(sources or [])
        for label in labels:
            label = str(label)
            internal = str(entry["internal"])
            if level == "class":
                class_labels[label] = internal
            elif level == "subclass":
                subclass_labels[label] = internal
            else:
                continue
            status[(level, label)] = {
                "internal": internal,
                "status": entry.get("status"),
                "source_name": entry.get("source_name"),
                "note": entry.get("note"),
            }
    return Mapping(
        rollup=rollup,
        scoring=scoring,
        class_labels=class_labels,
        subclass_labels=subclass_labels,
        mdb_mapping_status=status,
    )


def read_rows(path: str | Path) -> list[tuple[float, str]]:
    rows: list[tuple[float, str]] = []
    for line_number, line in enumerate(Path(path).read_text().splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) != 2:
            raise AnnotationError(f"{path}:{line_number}: expected 'time label', got {stripped!r}")
        try:
            onset = float(parts[0])
        except ValueError as exc:
            raise AnnotationError(f"{path}:{line_number}: invalid onset {parts[0]!r}") from exc
        if onset < 0:
            raise AnnotationError(f"{path}:{line_number}: negative onset {onset}")
        rows.append((onset, parts[1]))
    return rows


def _coarse(mapping: Mapping, internal: str, label: str) -> str | None:
    if internal not in mapping.rollup:
        raise AnnotationError(f"label {label!r} maps to unknown internal class {internal!r}")
    return mapping.rollup[internal]


def events_from_annotations(
    class_path: str | Path,
    subclass_path: str | Path,
    mapping: Mapping | None = None,
) -> tuple[list[DrumEvent], dict[str, object]]:
    """Return coarse benchmark events plus an auditable mapping diagnostic.

    Non-scoring internal classes (``other``, ``unresolved``, and generic
    ``*_unknown`` labels) are counted but never emitted as events.
    """

    mapping = mapping or load_mapping()
    class_rows = read_rows(class_path)
    subclass_rows = read_rows(subclass_path)
    if len(class_rows) != len(subclass_rows):
        raise AnnotationError(
            f"{class_path} has {len(class_rows)} rows but {subclass_path} has {len(subclass_rows)}"
        )

    events: list[DrumEvent] = []
    source_label_counts: dict[str, int] = {}
    coarse_counts: dict[str, int] = {}
    skipped: dict[str, int] = {}
    for index, ((class_onset, class_label), (sub_onset, sub_label)) in enumerate(
        zip(class_rows, subclass_rows)
    ):
        # The two annotation files round the same onset independently; observed
        # differences are below 0.1 ms. 1 ms is far tighter than the 50 ms
        # metric tolerance while tolerating that text rounding.
        if abs(class_onset - sub_onset) > 1e-3:
            raise AnnotationError(
                f"row {index}: class onset {class_onset} != subclass onset {sub_onset}"
            )
        if class_label not in mapping.class_labels:
            raise AnnotationError(f"unknown MDB class label {class_label!r}")
        if sub_label not in mapping.subclass_labels:
            raise AnnotationError(f"unknown MDB subclass label {sub_label!r}")
        class_internal = mapping.class_labels[class_label]
        sub_internal = mapping.subclass_labels[sub_label]
        class_status = mapping.mdb_mapping_status.get(("class", class_label), {}).get("status")
        if (
            class_status != "ambiguous"
            and _coarse(mapping, class_internal, class_label)
            != _coarse(mapping, sub_internal, sub_label)
        ):
            raise AnnotationError(
                f"row {index} ({sub_onset}s): class {class_label!r} and subclass "
                f"{sub_label!r} disagree on the coarse instrument"
            )

        source_label_counts[sub_label] = source_label_counts.get(sub_label, 0) + 1
        if not mapping.scoring.get(sub_internal, False):
            skipped[sub_internal] = skipped.get(sub_internal, 0) + 1
            continue
        instrument = _coarse(mapping, sub_internal, sub_label)
        if instrument is None:
            skipped[sub_internal] = skipped.get(sub_internal, 0) + 1
            continue
        coarse_counts[instrument] = coarse_counts.get(instrument, 0) + 1
        events.append(DrumEvent(onset=sub_onset, instrument=instrument))

    events.sort(key=lambda event: (event.onset, event.instrument))
    diagnostics = {
        "rows": len(subclass_rows),
        "emitted_events": len(events),
        "source_label_counts": dict(sorted(source_label_counts.items())),
        "coarse_instrument_counts": dict(sorted(coarse_counts.items())),
        "skipped_non_scoring": dict(sorted(skipped.items())),
        "mapping_status": {
            label: details
            for (level, label), details in sorted(mapping.mdb_mapping_status.items())
            if level == "subclass"
        },
        "velocity_available": False,
    }
    return events, diagnostics


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--class-file", required=True)
    parser.add_argument("--subclass-file", required=True)
    parser.add_argument("--taxonomy", default=str(DEFAULT_TAXONOMY))
    args = parser.parse_args()
    events, diagnostics = events_from_annotations(
        args.class_file, args.subclass_file, load_mapping(args.taxonomy)
    )
    import json

    print(json.dumps(diagnostics, indent=2))
    print(f"{len(events)} coarse events")
