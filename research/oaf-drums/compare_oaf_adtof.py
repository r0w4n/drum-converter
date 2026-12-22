#!/usr/bin/env python3
"""Compare the E-GMD Onsets and Frames drums contract with ADTOF charts.

The common five-class view is scored first (kick, snare, hi-hat, tom, cymbal),
then the ride, crash and bell detail is scored only on disjoint truth.  The
tool reuses the frozen chart comparator in ``research/evaluation`` so the 50 ms
primary matching rule is the same as every other transcription record.

Inputs here are deterministic event fixtures, not model output: no ONNX graph
and no ADTOF checkpoint is executed.  The fixture exists to prove the mapping
and the metric split behave as specified.  Real-audio numbers stay unmeasured
until an authorised run exports both models on identical stems.

Usage::

    python3 research/oaf-drums/compare_oaf_adtof.py \
        --output research/oaf-drums/output/2026-12-22-oaf-adtof-fixture-comparison.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Mapping, Sequence

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "evaluation"))

from chart_compare import ChartEvent, ChartTrack, score_view  # noqa: E402
from oaf_contract import (  # noqa: E402
    AMBIGUOUS_INSTRUMENTS,
    DETAILED_INSTRUMENTS,
    PITCH_ORDER,
    PRODUCT_MAP,
    mapping_hazards,
    pitch_instrument,
    velocity_to_midi,
)

# A merged cymbal label for ADTOF's single CY+RD output class, and an
# unidentifiable reference class used only for the disjoint-truth accounting.
CYMBAL = "cymbal"
CYMBAL_UNKNOWN = "cymbal_unknown"

FIVE_CLASS: dict[str, str] = {
    **PRODUCT_MAP,
    CYMBAL: CYMBAL,
    CYMBAL_UNKNOWN: CYMBAL,
}


def product_view(events: Sequence[ChartEvent]) -> tuple[list[ChartEvent], int]:
    """Keep only events the five-class product taxonomy can score.

    Clave is not a product class, so it is dropped before scoring instead of
    becoming an accidental sixth class in the macro F1.  The number of dropped
    events is returned so the exclusion stays visible in the report.
    """

    kept = [event for event in events if event.instrument in FIVE_CLASS]
    return kept, len(events) - len(kept)


def ev(onset: float, instrument: str, velocity: int | None = None) -> ChartEvent:
    return ChartEvent(onset=round(onset, 6), instrument=instrument, velocity=velocity)


# Deterministic fixture: (onset, column index, raw velocity) per OAF event.
# Column indices are model columns, so the mapping under test is the only thing
# that turns them into instruments.
OAF_COLUMNS: tuple[tuple[float, int, float | None], ...] = (
    (1.000, 0, 0.90),   # kick
    (1.000, 3, 0.80),   # hihat
    (1.520, 1, 0.70),   # snare, 20 ms late
    (2.020, 6, 0.60),   # crash
    (2.480, 4, 0.55),   # ride
    (3.030, 5, None),   # ride bell, velocity missing
    (3.540, 4, 1.60),   # ride over ambiguous truth, raw velocity > 1
    (4.000, 2, 0.50),   # tom
    (4.620, 4, 0.45),   # ride, 120 ms late: miss plus false hit
    (5.000, 7, 0.40),   # clave: not a product class
    (0.500, 0, 0.95),   # ballad kick
    (0.500, 3, 0.75),   # ballad hihat
    (1.000, 1, 0.65),   # ballad snare
    (1.500, 6, 0.58),   # ballad crash (truth is ride)
    (2.000, 4, 0.52),   # ballad ride (truth is crash)
    (2.500, 5, 0.30),   # ballad bell (ambiguous truth)
)


def reference_events() -> list[ChartEvent]:
    return [
        ev(1.000, "kick"), ev(1.000, "hihat"),
        ev(1.500, "snare"),
        ev(2.000, "crash"), ev(2.500, "ride"), ev(3.000, "ride_bell"),
        ev(3.500, CYMBAL_UNKNOWN),
        ev(4.000, "tom"), ev(4.500, "ride"),
        ev(0.500, "kick"), ev(0.500, "hihat"), ev(1.000, "snare"),
        ev(1.500, "ride"), ev(2.000, "crash"), ev(2.500, "ride_bell"),
    ]


def adtof_events() -> list[ChartEvent]:
    """ADTOF-style predictions: one merged cymbal class, no ride/crash split."""

    return [
        ev(1.000, "kick"), ev(1.000, "hihat"), ev(1.510, "snare"),
        ev(2.030, CYMBAL), ev(2.490, CYMBAL), ev(3.040, CYMBAL),
        ev(3.530, CYMBAL), ev(4.000, "tom"), ev(4.610, CYMBAL),
        ev(0.500, "kick"), ev(0.500, "hihat"), ev(1.000, "snare"),
        ev(1.520, CYMBAL), ev(2.020, CYMBAL), ev(2.520, CYMBAL),
    ]


def oaf_events(*, naive_order: bool = False) -> list[ChartEvent]:
    """OAF events decoded from model columns.

    ``naive_order`` reproduces the tempting mistake of sorting the pitched
    columns ascending, which swaps ride and crash.
    """

    events: list[ChartEvent] = []
    for onset, column, raw_velocity in OAF_COLUMNS:
        pitch = PITCH_ORDER[column]
        instrument = pitch_instrument(column)
        if naive_order:
            # The same pitch, looked up by its rank in the sorted pitch list.
            rank = sorted(PITCH_ORDER).index(pitch)
            instrument = pitch_instrument(rank)
        events.append(ev(onset, instrument, velocity_to_midi(raw_velocity)))
    return events


def _tracks(reference: Sequence[ChartEvent], views: Mapping[str, Sequence[ChartEvent]]) -> list[ChartTrack]:
    return [
        ChartTrack(
            track_id="fixture-oaf-adtof",
            duration=10.0,
            reference=list(reference),
            predictions={name: list(events) for name, events in views.items()},
        )
    ]


def _summary(entry: Mapping[str, object]) -> dict[str, object]:
    return {
        "macro_f1_mean_over_tracks": entry["macro_f1_mean_over_tracks"],
        "pooled_macro_f1": entry["pooled_macro_f1"],
        "pooled_per_instrument": entry["pooled_per_instrument"],
        "pooled_onset_errors": entry["pooled_onset_errors"],
        "correction_burden": entry["correction_burden"],
        "accounting_totals": entry["accounting_totals"],
    }


def disjoint_reference(events: Sequence[ChartEvent]) -> tuple[list[ChartEvent], dict[str, int]]:
    """Keep only ride/crash truth that is unambiguous.

    Bell truth is excluded because the model card cannot distinguish ride bell
    from cowbell, and an unlabeled cymbal is not ride or crash truth.  The
    excluded counts are returned so a small support cannot be mistaken for a
    broad claim.
    """

    kept = [event for event in events if event.instrument in ("ride", "crash")]
    excluded = {
        "ride_bell": sum(1 for event in events if event.instrument == "ride_bell"),
        "cymbal_unknown": sum(1 for event in events if event.instrument == CYMBAL_UNKNOWN),
        "merged_cymbal": sum(1 for event in events if event.instrument == CYMBAL),
    }
    return kept, excluded


def build_report() -> dict[str, object]:
    reference = reference_events()
    oaf = oaf_events()
    oaf_naive = oaf_events(naive_order=True)
    adtof = adtof_events()

    oaf_five, oaf_excluded = product_view(oaf)
    oaf_naive_five, oaf_naive_excluded = product_view(oaf_naive)
    adtof_five, adtof_excluded = product_view(adtof)
    five_class = {
        "tracks": _tracks(
            reference,
            {
                "oaf": oaf_five,
                "oaf_naive_pitch_order": oaf_naive_five,
                "adtof": adtof_five,
            },
        ),
    }
    five_report = {
        view: _summary(score_view(five_class["tracks"], view, 0.05, taxonomy=FIVE_CLASS))
        for view in ("oaf", "oaf_naive_pitch_order", "adtof")
    }

    detail_reference, excluded = disjoint_reference(reference)
    detail_tracks = _tracks(
        detail_reference,
        {
            "oaf_ride_crash": [event for event in oaf if event.instrument in ("ride", "crash")],
            "oaf_naive_ride_crash": [
                event for event in oaf_naive if event.instrument in ("ride", "crash")
            ],
            "adtof_merged_cymbal": [event for event in adtof if event.instrument == CYMBAL],
        },
    )
    detail_report = {
        view: _summary(score_view(detail_tracks, view, 0.05))
        for view in ("oaf_ride_crash", "oaf_naive_ride_crash", "adtof_merged_cymbal")
    }

    oaf_missing = sum(1 for event in oaf if event.velocity is None)
    oaf_total = len(oaf)
    bell_reference = sum(1 for event in reference if event.instrument == "ride_bell")
    bell_predicted = sum(1 for event in oaf if event.instrument == "ride_bell")

    return {
        "schema_version": 1,
        "kind": "oaf-adtof-fixture-comparison",
        "date": "2026-12-22",
        "primary_tolerance_seconds": 0.05,
        "common_five_class": {
            "taxonomy": dict(sorted(FIVE_CLASS.items())),
            "excluded_events": {
                "oaf": oaf_excluded,
                "oaf_naive_pitch_order": oaf_naive_excluded,
                "adtof": adtof_excluded,
                "why": "clave is not a product class, so it is dropped before macro F1",
            },
            "views": five_report,
        },
        "detailed_disjoint_truth": {
            "scored_classes": ["ride", "crash"],
            "excluded_reference_counts": excluded,
            "views": detail_report,
            "bell_ambiguity": {
                "reference_ride_bell": bell_reference,
                "oaf_ride_bell_predictions": bell_predicted,
                "scored": False,
                "why": AMBIGUOUS_INSTRUMENTS["ride_bell"],
            },
        },
        "mapping_hazards": mapping_hazards(),
        "velocity_coverage": {
            "oaf_events": oaf_total,
            "missing": oaf_missing,
            "fraction_present": round((oaf_total - oaf_missing) / oaf_total, 6) if oaf_total else None,
            "note": "missing velocity stays null; a raw value above 1 is clipped before scaling",
        },
        "limitations": [
            "Deterministic event fixture only: no ONNX graph, ADTOF checkpoint or audio runs here.",
            "The fixture proves mapping, matching and accounting behaviour, not model accuracy.",
            "Real identical-stem comparison, disjoint E-GMD/Groove evaluation and corrected-chart burden are unmeasured offline.",
            "ADTOF emits one merged cymbal class, so it cannot be scored for ride versus crash; that row reports the merged view.",
            "Pitch 53 cannot be attributed to ride bell versus cowbell, so bell truth is excluded rather than guessed.",
            "E-GMD derives from Groove MIDI; overlapping Groove performances cannot count as independent evidence.",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default=None, help="report JSON output path")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    report = build_report()
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload)
        print(f"wrote {output}")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
