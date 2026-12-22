#!/usr/bin/env python3
"""Compare a predicted drum chart with a reference chart across input views.

The tool measures how a predicted chart differs from a reference chart for each
view (for example the mixture and the separated drum stem).  It keeps the frozen
protocol's one-to-one matching at the primary +/-50 ms tolerance and adds the
+/-20 ms and +/-10 ms auxiliary views, then reports the errors a user would have
to correct:

* dropped reference events (misses);
* duplicate predictions near an already matched reference event;
* false hits that match no reference event;
* simultaneous reference and predicted events, including coincident
  cross-instrument hits such as kick and hi-hat at the same onset;
* signed onset bias, absolute median and p95 error on matched pairs;
* false hits and misses per minute, correction burden and uncertainty.

It can also project events into the product's five-class taxonomy (a generic
merged cymbal and a generic tom) while keeping the native six-class detail, and
test whether a class merge raises F1 without moving a single onset.

Inputs are plain event lists or JSON packages.  No audio, model or network
access is needed, so the contract is exercised offline with deterministic
fixtures.  Real-audio accuracy still needs a separate authorised run with ADTOF
and the dataset.

Usage::

    # Deterministic contract fixture, both views, with the merge test.
    python3 research/evaluation/chart_compare.py --fixture \
        --view drums --view mixture --merge-test \
        --output /tmp/chart-report.json

    # Score saved packages (one package per track).
    python3 research/evaluation/chart_compare.py \
        --package /tmp/charts/track-01.json --view drums --output /tmp/report.json

Package format (``schema_version`` 1, ``kind`` ``drum-chart``)::

    {"schema_version": 1, "kind": "drum-chart", "track_id": "...",
     "duration_seconds": 12.0,
     "reference": [{"onset": 1.0, "instrument": "kick", "velocity": null}],
     "views": {"drums": [...], "mixture": [...]},
     "metadata": {}}
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import random
import statistics
from typing import Mapping, Sequence

SCHEMA_VERSION = 1
PRIMARY_TOLERANCE = 0.05
AUXILIARY_TOLERANCES = (0.02, 0.01)
NATIVE_CLASSES: tuple[str, ...] = ("kick", "snare", "hihat", "tom", "ride", "crash")
PRODUCT_CLASSES: tuple[str, ...] = ("kick", "snare", "hihat", "tom", "cymbal")
# ADTOF's merged CY+RD is one generic cymbal class and its TT is one generic
# tom.  Reference crash and ride both project into cymbal.
PRODUCT_MAP: dict[str, str] = {
    "kick": "kick",
    "snare": "snare",
    "hihat": "hihat",
    "tom": "tom",
    "crash": "cymbal",
    "ride": "cymbal",
}
_SIMULTANEOUS_EPSILON = 0.001


# ---------------------------------------------------------------------------
# Events


@dataclass(frozen=True, order=True)
class ChartEvent:
    """A drum hit at ``onset`` seconds with an arbitrary class label.

    Labels are not restricted to one vocabulary so a native chart
    (``crash``/``ride``) and a product chart (``cymbal``) can be compared.  The
    benchmark adapter below checks names against the benchmark vocabulary.
    """

    onset: float
    instrument: str
    velocity: int | None = None

    def __post_init__(self) -> None:
        if self.onset < 0:
            raise ValueError("onset must be non-negative")
        if not self.instrument:
            raise ValueError("instrument must be non-empty")
        if self.velocity is not None and not 0 <= self.velocity <= 127:
            raise ValueError("velocity must be in 0..127")


def to_dict(event: ChartEvent) -> dict[str, object]:
    return {"onset": round(event.onset, 9), "instrument": event.instrument, "velocity": event.velocity}


def from_dict(payload: Mapping[str, object]) -> ChartEvent:
    velocity = payload.get("velocity")
    return ChartEvent(
        onset=float(payload["onset"]),
        instrument=str(payload["instrument"]),
        velocity=int(velocity) if velocity is not None else None,
    )


# ---------------------------------------------------------------------------
# Matching and accounting


@dataclass(frozen=True)
class MatchedPair:
    predicted: ChartEvent
    reference: ChartEvent

    @property
    def signed_error(self) -> float:
        """Prediction minus reference, in seconds (positive means late)."""

        return self.predicted.onset - self.reference.onset


@dataclass
class EventAccounting:
    reference_total: int
    predicted_total: int
    matched: int
    dropped: int
    duplicate: int
    false_hits: int
    simultaneous_reference: int
    simultaneous_predicted: int
    coincident_cross_instrument_reference: int
    coincident_cross_instrument_predicted: int

    def to_dict(self) -> dict[str, object]:
        return {
            "reference_total": self.reference_total,
            "predicted_total": self.predicted_total,
            "matched": self.matched,
            "dropped": self.dropped,
            "duplicate": self.duplicate,
            "false_hits": self.false_hits,
            "simultaneous_reference": self.simultaneous_reference,
            "simultaneous_predicted": self.simultaneous_predicted,
            "coincident_cross_instrument_reference": self.coincident_cross_instrument_reference,
            "coincident_cross_instrument_predicted": self.coincident_cross_instrument_predicted,
        }


def _match(
    predicted: Sequence[ChartEvent], reference: Sequence[ChartEvent], tolerance: float
) -> tuple[list[MatchedPair], list[ChartEvent], list[ChartEvent]]:
    """Greedy nearest one-to-one matching per instrument (deterministic)."""

    matches: list[MatchedPair] = []
    false_hits: list[ChartEvent] = []
    misses: list[ChartEvent] = []
    for instrument in sorted({event.instrument for event in (*predicted, *reference)}):
        predicted_for = [event for event in predicted if event.instrument == instrument]
        reference_for = [event for event in reference if event.instrument == instrument]
        candidates = sorted(
            (
                (abs(pred.onset - ref.onset), pred_index, ref_index)
                for pred_index, pred in enumerate(predicted_for)
                for ref_index, ref in enumerate(reference_for)
                if abs(pred.onset - ref.onset) <= tolerance
            ),
            key=lambda item: item,
        )
        used_pred: set[int] = set()
        used_ref: set[int] = set()
        for _distance, pred_index, ref_index in candidates:
            if pred_index in used_pred or ref_index in used_ref:
                continue
            used_pred.add(pred_index)
            used_ref.add(ref_index)
            matches.append(MatchedPair(predicted_for[pred_index], reference_for[ref_index]))
        false_hits.extend(
            event for index, event in enumerate(predicted_for) if index not in used_pred
        )
        misses.extend(
            event for index, event in enumerate(reference_for) if index not in used_ref
        )
    matches.sort(key=lambda pair: (pair.reference.onset, pair.reference.instrument))
    false_hits.sort(key=lambda event: (event.onset, event.instrument))
    misses.sort(key=lambda event: (event.onset, event.instrument))
    return matches, false_hits, misses


def _is_duplicate(event: ChartEvent, reference: Sequence[ChartEvent], tolerance: float) -> bool:
    return any(
        other.instrument == event.instrument and abs(other.onset - event.onset) <= tolerance
        for other in reference
    )


def _simultaneous(events: Sequence[ChartEvent]) -> tuple[int, int]:
    """Return (events sharing an onset, events in cross-instrument groups)."""

    groups: list[list[ChartEvent]] = []
    for event in sorted(events, key=lambda item: (item.onset, item.instrument)):
        if groups and abs(event.onset - groups[-1][0].onset) <= _SIMULTANEOUS_EPSILON:
            groups[-1].append(event)
        else:
            groups.append([event])
    simultaneous = sum(len(group) for group in groups if len(group) > 1)
    cross_instrument = sum(
        len(group) for group in groups if len({event.instrument for event in group}) > 1
    )
    return simultaneous, cross_instrument


def account_events(
    predicted: Sequence[ChartEvent],
    reference: Sequence[ChartEvent],
    tolerance: float = PRIMARY_TOLERANCE,
) -> tuple[EventAccounting, list[MatchedPair]]:
    matches, unmatched_predicted, misses = _match(predicted, reference, tolerance)
    duplicate = sum(
        1 for event in unmatched_predicted if _is_duplicate(event, reference, tolerance)
    )
    simultaneous_reference, coincident_reference = _simultaneous(reference)
    simultaneous_predicted, coincident_predicted = _simultaneous(predicted)
    accounting = EventAccounting(
        reference_total=len(reference),
        predicted_total=len(predicted),
        matched=len(matches),
        dropped=len(misses),
        duplicate=duplicate,
        false_hits=len(unmatched_predicted),
        simultaneous_reference=simultaneous_reference,
        simultaneous_predicted=simultaneous_predicted,
        coincident_cross_instrument_reference=coincident_reference,
        coincident_cross_instrument_predicted=coincident_predicted,
    )
    return accounting, matches


# ---------------------------------------------------------------------------
# Scores


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def percentile(values: Sequence[float], percent: float) -> float:
    """Linear-interpolation percentile (the same rule as numpy's default)."""

    ordered = sorted(float(value) for value in values)
    if not ordered:
        raise ValueError("percentile of an empty sequence")
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * percent / 100.0
    lower = math.floor(rank)
    upper = math.ceil(rank)
    if lower == upper:
        return ordered[int(rank)]
    fraction = rank - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def wilson_interval(successes: int, total: int, z: float = 1.959963984540054) -> list[float] | None:
    """Wilson score 95% interval, or ``None`` for an empty sample."""

    if total <= 0:
        return None
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return [round(max(0.0, centre - margin), 6), round(min(1.0, centre + margin), 6)]


def _class_scores(
    matches: Sequence[MatchedPair],
    false_hits: Sequence[ChartEvent],
    misses: Sequence[ChartEvent],
    reference: Sequence[ChartEvent],
    predicted: Sequence[ChartEvent],
) -> dict[str, dict[str, object]]:
    scores: dict[str, dict[str, object]] = {}
    for instrument in sorted({event.instrument for event in (*reference, *predicted)}):
        support = sum(1 for event in reference if event.instrument == instrument)
        predicted_count = sum(1 for event in predicted if event.instrument == instrument)
        tp = sum(1 for pair in matches if pair.reference.instrument == instrument)
        fp = sum(1 for event in false_hits if event.instrument == instrument)
        fn = sum(1 for event in misses if event.instrument == instrument)
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * precision * recall, precision + recall)
        scores[instrument] = {
            "support": support,
            "predicted": predicted_count,
            "true_positives": tp,
            "false_positives": fp,
            "misses": fn,
            "precision": round(precision, 6),
            "recall": round(recall, 6),
            "f1": round(f1, 6),
            "precision_wilson95": wilson_interval(tp, tp + fp),
            "recall_wilson95": wilson_interval(tp, tp + fn),
        }
    return scores


def _macro_f1(scores: Mapping[str, Mapping[str, object]]) -> float:
    if not scores:
        return 1.0
    return statistics.fmean(float(score["f1"]) for score in scores.values())


def _onset_errors(matches: Sequence[MatchedPair]) -> dict[str, object]:
    signed = [pair.signed_error for pair in matches]
    absolute = [abs(value) for value in signed]
    if not signed:
        return {
            "matches": 0,
            "signed_bias_seconds": None,
            "mean_absolute_seconds": None,
            "median_absolute_seconds": None,
            "p95_absolute_seconds": None,
            "late": 0,
            "early": 0,
        }
    return {
        "matches": len(signed),
        "signed_bias_seconds": round(statistics.fmean(signed), 6),
        "mean_absolute_seconds": round(statistics.fmean(absolute), 6),
        "median_absolute_seconds": round(percentile(absolute, 50), 6),
        "p95_absolute_seconds": round(percentile(absolute, 95), 6),
        "late": sum(1 for value in signed if value > 0),
        "early": sum(1 for value in signed if value < 0),
    }


def _bootstrap_macro_interval(
    per_track_macro: Sequence[float], seed: int = 0, resamples: int = 1000
) -> list[float] | None:
    if len(per_track_macro) < 2:
        return None
    generator = random.Random(seed)
    values = [float(value) for value in per_track_macro]
    draws = [
        statistics.fmean(generator.choices(values, k=len(values))) for _ in range(resamples)
    ]
    return [round(percentile(draws, 2.5), 6), round(percentile(draws, 97.5), 6)]


def _per_minute(count: int, duration_seconds: float) -> float:
    return count * 60.0 / duration_seconds if duration_seconds > 0 else 0.0


def _project(events: Sequence[ChartEvent], taxonomy: Mapping[str, str] | None) -> list[ChartEvent]:
    if taxonomy is None:
        return list(events)
    projected = [
        ChartEvent(
            onset=event.onset,
            instrument=taxonomy.get(event.instrument, event.instrument),
            velocity=event.velocity,
        )
        for event in events
    ]
    projected.sort(key=lambda event: (event.onset, event.instrument))
    return projected


def score_view(
    tracks: Sequence["ChartTrack"],
    view: str,
    tolerance: float,
    *,
    taxonomy: Mapping[str, str] | None = None,
    seed: int = 0,
) -> dict[str, object]:
    """Score one view across tracks at one tolerance."""

    per_track: list[dict[str, object]] = []
    pooled_matches: list[MatchedPair] = []
    pooled_false: list[ChartEvent] = []
    pooled_misses: list[ChartEvent] = []
    pooled_reference: list[ChartEvent] = []
    pooled_predicted: list[ChartEvent] = []
    total_duration = 0.0
    accounting_totals: dict[str, int] = {}

    for track in tracks:
        reference = _project(track.reference, taxonomy)
        predicted = _project(track.predicted(view), taxonomy)
        accounting, matches = account_events(predicted, reference, tolerance)
        _matches, false_hits, misses = _match(predicted, reference, tolerance)
        scores = _class_scores(matches, false_hits, misses, reference, predicted)
        macro = _macro_f1(scores)
        duration = float(track.duration)
        total_duration += duration
        per_track.append(
            {
                "track_id": track.track_id,
                "duration_seconds": round(duration, 3),
                "macro_f1": round(macro, 6),
                "per_instrument": scores,
                "accounting": accounting.to_dict(),
                "onset_errors": _onset_errors(matches),
                "false_hits_per_minute": round(_per_minute(len(false_hits), duration), 6),
                "misses_per_minute": round(_per_minute(len(misses), duration), 6),
                "correction_burden": len(false_hits) + len(misses),
            }
        )
        pooled_matches.extend(matches)
        pooled_false.extend(false_hits)
        pooled_misses.extend(misses)
        pooled_reference.extend(reference)
        pooled_predicted.extend(predicted)
        for key, value in accounting.to_dict().items():
            accounting_totals[key] = accounting_totals.get(key, 0) + int(value)

    pooled_scores = _class_scores(
        pooled_matches, pooled_false, pooled_misses, pooled_reference, pooled_predicted
    )
    per_track_macro = [float(item["macro_f1"]) for item in per_track]
    correction = len(pooled_false) + len(pooled_misses)
    return {
        "view": view,
        "tolerance_seconds": tolerance,
        "role": "primary" if tolerance == PRIMARY_TOLERANCE else "auxiliary",
        "taxonomy": "product" if taxonomy else "native",
        "tracks": len(tracks),
        "total_duration_seconds": round(total_duration, 3),
        "macro_f1_mean_over_tracks": (
            round(statistics.fmean(per_track_macro), 6) if per_track_macro else None
        ),
        "macro_f1_bootstrap95": _bootstrap_macro_interval(per_track_macro, seed=seed),
        "pooled_macro_f1": round(_macro_f1(pooled_scores), 6),
        "pooled_per_instrument": pooled_scores,
        "pooled_onset_errors": _onset_errors(pooled_matches),
        "pooled_false_hits_per_minute": round(_per_minute(len(pooled_false), total_duration), 6),
        "pooled_misses_per_minute": round(_per_minute(len(pooled_misses), total_duration), 6),
        "correction_burden": correction,
        "correction_burden_per_minute": round(_per_minute(correction, total_duration), 6),
        "accounting_totals": accounting_totals,
        "per_track": per_track,
    }


# ---------------------------------------------------------------------------
# Class merge


def class_merge_test(
    predicted: Sequence[ChartEvent],
    reference: Sequence[ChartEvent],
    merge: Mapping[str, str],
    tolerance: float = PRIMARY_TOLERANCE,
) -> dict[str, object]:
    """Merge classes and check whether F1 rises without moving any onset.

    The onset/velocity multiset of each chart is compared before and after, so a
    reported gain can only come from relabelling, never from adding, dropping or
    shifting an event.
    """

    def relabel(events: Sequence[ChartEvent]) -> list[ChartEvent]:
        return [
            ChartEvent(
                onset=event.onset,
                instrument=merge.get(event.instrument, event.instrument),
                velocity=event.velocity,
            )
            for event in events
        ]

    def fingerprint(events: Sequence[ChartEvent]) -> list[tuple[float, int | None]]:
        return sorted((round(event.onset, 9), event.velocity) for event in events)

    def score(pred: Sequence[ChartEvent], ref: Sequence[ChartEvent]) -> dict[str, object]:
        matches, false_hits, misses = _match(pred, ref, tolerance)
        scores = _class_scores(matches, false_hits, misses, ref, pred)
        return {"macro_f1": round(_macro_f1(scores), 6), "per_instrument": scores}

    merged_predicted = relabel(predicted)
    merged_reference = relabel(reference)
    before = score(list(predicted), list(reference))
    after = score(merged_predicted, merged_reference)
    onsets_unchanged = (
        fingerprint(predicted) == fingerprint(merged_predicted)
        and fingerprint(reference) == fingerprint(merged_reference)
    )
    return {
        "merge": dict(sorted(merge.items())),
        "tolerance_seconds": tolerance,
        "onset_multisets_unchanged": onsets_unchanged,
        "before": before,
        "after": after,
        "macro_f1_delta": round(float(after["macro_f1"]) - float(before["macro_f1"]), 6),
        "merge_raises_f1": onsets_unchanged
        and float(after["macro_f1"]) > float(before["macro_f1"]),
    }


# ---------------------------------------------------------------------------
# Packages


@dataclass
class ChartTrack:
    track_id: str
    duration: float
    reference: list[ChartEvent]
    predictions: dict[str, list[ChartEvent]] = field(default_factory=dict)

    def predicted(self, view: str) -> list[ChartEvent]:
        if view not in self.predictions:
            raise KeyError(f"track {self.track_id!r} has no prediction for view {view!r}")
        return self.predictions[view]


def write_chart_package(
    path: str | Path,
    track: ChartTrack,
    *,
    metadata: Mapping[str, object] | None = None,
) -> Path:
    path = Path(path)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "kind": "drum-chart",
        "track_id": track.track_id,
        "duration_seconds": round(track.duration, 6),
        "reference": [to_dict(event) for event in track.reference],
        "views": {
            view: [to_dict(event) for event in events]
            for view, events in sorted(track.predictions.items())
        },
        "metadata": dict(metadata or {}),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return path


def load_chart_package(path: str | Path) -> ChartTrack:
    payload = json.loads(Path(path).read_text())
    if payload.get("schema_version") != SCHEMA_VERSION or payload.get("kind") != "drum-chart":
        raise ValueError(f"{path}: not a drum-chart package (schema {SCHEMA_VERSION})")
    return ChartTrack(
        track_id=str(payload["track_id"]),
        duration=float(payload["duration_seconds"]),
        reference=[from_dict(item) for item in payload["reference"]],
        predictions={
            view: [from_dict(item) for item in events]
            for view, events in payload.get("views", {}).items()
        },
    )


# ---------------------------------------------------------------------------
# Deterministic fixture


def build_chart_fixture() -> list[ChartTrack]:
    """Three deterministic tracks with flams, fast doubles, swing and coincidence.

    Fixed constants only, never random.  The fixture exercises the contract; it
    is not accuracy evidence for any model.
    """

    def ev(onset: float, instrument: str) -> ChartEvent:
        return ChartEvent(onset=round(onset, 6), instrument=instrument)

    tracks: list[ChartTrack] = []

    # Track 1: a busy groove with a flam, a fast double, swing and coincident
    # kick + hi-hat.  The drum-stem view is close; the mixture view is worse.
    reference = [
        ev(1.000, "kick"), ev(1.000, "hihat"),
        ev(1.500, "hihat"),
        ev(2.000, "kick"), ev(2.000, "snare"), ev(2.030, "snare"),  # flam
        ev(2.500, "hihat"),
        ev(3.000, "hihat"), ev(3.060, "hihat"),  # fast double
        ev(3.500, "snare"),
        ev(4.500, "hihat"), ev(4.830, "hihat"),  # swung eighths
        ev(5.000, "crash"), ev(5.500, "ride"), ev(6.000, "ride"),
        ev(6.500, "tom"),
    ]
    drums = [
        ev(1.000, "kick"), ev(1.000, "hihat"),
        ev(1.500, "hihat"),
        ev(2.000, "kick"), ev(2.010, "snare"),  # flam collapsed to one hit
        ev(2.020, "kick"),  # duplicate near the matched kick
        ev(2.500, "hihat"),
        ev(3.000, "hihat"),  # fast double collapsed
        ev(3.500, "snare"),
        ev(4.500, "hihat"), ev(4.750, "hihat"),  # straight eighths: 80 ms early
        ev(5.000, "crash"), ev(5.500, "crash"), ev(6.000, "crash"),  # merged cymbal
        ev(6.500, "tom"),
        ev(9.000, "kick"),  # false hit
    ]
    mixture = [
        ev(1.000, "kick"), ev(1.000, "hihat"),
        ev(2.000, "kick"), ev(2.040, "snare"),  # flam: second hit 40 ms late
        ev(2.500, "hihat"),
        ev(3.000, "hihat"), ev(3.110, "hihat"),  # fast double: second 110 ms off
        ev(4.500, "hihat"), ev(4.750, "hihat"),
        ev(5.500, "crash"), ev(6.000, "crash"),
        ev(6.500, "tom"), ev(6.520, "tom"),  # duplicate tom
        ev(7.000, "snare"),  # false hit
    ]
    tracks.append(
        ChartTrack(
            track_id="fixture-groove",
            duration=10.0,
            reference=reference,
            predictions={"drums": drums, "mixture": mixture},
        )
    )

    # Track 2: sparse ballad with coincident kick + hat, dropped events, an
    # early snare and a ride-only reference (native cymbal detail).
    reference2 = [
        ev(0.500, "kick"), ev(0.500, "hihat"),
        ev(1.000, "snare"),
        ev(1.500, "kick"), ev(1.500, "hihat"),
        ev(2.000, "ride"),
        ev(2.500, "snare"),
        ev(3.000, "kick"), ev(3.000, "hihat"),
    ]
    drums2 = [
        ev(0.500, "kick"), ev(0.500, "hihat"),
        ev(0.980, "snare"),
        ev(1.500, "kick"), ev(1.500, "hihat"),
        ev(2.000, "crash"),
        ev(2.500, "snare"),
    ]
    mixture2 = [
        ev(0.500, "kick"),
        ev(1.000, "snare"),
        ev(1.500, "kick"), ev(1.500, "hihat"),
        ev(2.000, "crash"),
        ev(3.050, "kick"),
        ev(3.200, "hihat"),  # false hit
    ]
    tracks.append(
        ChartTrack(
            track_id="fixture-ballad",
            duration=6.0,
            reference=reference2,
            predictions={"drums": drums2, "mixture": mixture2},
        )
    )

    # Track 3: swing and tom detail with an auxiliary-tolerance boundary.
    reference3 = [
        ev(0.250, "hihat"), ev(0.583, "hihat"),  # swung
        ev(1.000, "tom"), ev(1.200, "tom"),
        ev(1.500, "kick"), ev(1.500, "hihat"),
        ev(2.000, "ride"),
    ]
    drums3 = [
        ev(0.250, "hihat"), ev(0.600, "hihat"),  # 17 ms late: passes 20 ms, not 10
        ev(1.000, "tom"),
        ev(1.500, "kick"), ev(1.500, "hihat"),
        ev(2.000, "crash"),
    ]
    mixture3 = [
        ev(0.250, "hihat"), ev(0.640, "hihat"),  # 57 ms late
        ev(1.020, "tom"), ev(1.240, "tom"),
        ev(1.500, "kick"),
        ev(2.000, "crash"),
    ]
    tracks.append(
        ChartTrack(
            track_id="fixture-swing",
            duration=4.0,
            reference=reference3,
            predictions={"drums": drums3, "mixture": mixture3},
        )
    )
    return tracks


def fixture_class_merge() -> dict[str, object]:
    """Crash+ride merge on the fixture's drum-stem view, track 1."""

    track = build_chart_fixture()[0]
    return class_merge_test(
        track.predicted("drums"),
        track.reference,
        {"crash": "cymbal", "ride": "cymbal"},
    )


def compare_charts(
    tracks: Sequence[ChartTrack],
    views: Sequence[str],
    *,
    tolerances: Sequence[float] = (PRIMARY_TOLERANCE, *AUXILIARY_TOLERANCES),
    seed: int = 0,
) -> dict[str, object]:
    """Full comparison report for the requested views and tolerances."""

    if not views:
        raise ValueError("at least one view is required")
    report: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "kind": "drum-chart-comparison",
        "tolerances_seconds": list(tolerances),
        "primary_tolerance_seconds": PRIMARY_TOLERANCE,
        "auxiliary_tolerances_seconds": list(AUXILIARY_TOLERANCES),
        "tracks": [track.track_id for track in tracks],
        "views": {},
        "limitations": [
            "Event-list comparison only: no audio, model or separator runs here.",
            "The deterministic fixture exercises the contract, not model accuracy.",
            "A real MDB-11 regression or disjoint evaluation needs the pinned audio, "
            "weights and an authorised run; it is unmeasured offline.",
            "The product taxonomy merges crash and ride into one cymbal class; native "
            "crash and ride detail is kept alongside it.",
        ],
    }
    for view in views:
        entries: dict[str, object] = {}
        for tolerance in tolerances:
            native = score_view(tracks, view, tolerance, seed=seed)
            product = score_view(tracks, view, tolerance, taxonomy=PRODUCT_MAP, seed=seed)
            entries[f"{tolerance:.3f}"] = {"native": native, "product": product}
        report["views"][view] = entries
    return report


# ---------------------------------------------------------------------------
# CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--package",
        action="append",
        default=None,
        help="drum-chart JSON package (repeatable; each package is one track)",
    )
    parser.add_argument(
        "--fixture",
        action="store_true",
        help="add the deterministic flam/fast-double/swing/coincidence fixture",
    )
    parser.add_argument(
        "--write-fixture",
        default=None,
        help="write the deterministic fixture packages to this directory",
    )
    parser.add_argument(
        "--view",
        action="append",
        required=True,
        help="prediction view to score, e.g. drums or mixture (repeatable; no default)",
    )
    parser.add_argument("--output", default=None, help="report JSON output path")
    parser.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    parser.add_argument(
        "--merge-test",
        action="store_true",
        help="include the fixture crash+ride merge test (F1 vs unchanged onsets)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    tracks = [load_chart_package(path) for path in args.package or []]
    if args.fixture:
        fixture = build_chart_fixture()
        if args.write_fixture:
            directory = Path(args.write_fixture)
            for track in fixture:
                write_chart_package(directory / f"{track.track_id}.json", track)
            print(f"wrote {len(fixture)} fixture package(s) to {directory}")
        tracks.extend(fixture)
    if not tracks:
        print("error: pass --fixture or at least one --package")
        return 2
    report = compare_charts(tracks, args.view, seed=args.seed)
    if args.merge_test:
        report["class_merge_test"] = fixture_class_merge()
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
