"""Pure helpers for the matched-onset velocity view.

The view asks how velocity estimators fare on onsets produced by a real
transcriber instead of ground-truth onsets.  Everything here is deliberately
independent of audio and of any model so it can be unit-tested with hand-made
event lists: event loading, one-to-one onset matching, detector statistics and
the additive attribution of the oracle-versus-matched MAE gap.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

# ADTOF's five General MIDI classes.  CY+RD merges crash and ride, so the
# agreement view collapses truth crash/ride into one cymbal class while the
# velocity view keeps the native six-class truth taxonomy.
ADTOF_GM_TO_INSTRUMENT = {35: "kick", 38: "snare", 47: "tom", 42: "hihat", 49: "crash"}
ADTOF_GM_TO_CLASS = {35: "BD", 38: "SD", 47: "TT", 42: "HH", 49: "CY+RD"}


@dataclass(frozen=True)
class DetectedEvent:
    onset: float
    instrument: str
    class_name: str | None = None
    gm_pitch: int | None = None


def collapse_instrument(name: str) -> str:
    """Collapse native instruments to the classes ADTOF can distinguish."""

    if name in ("ride", "crash", "cymbal"):
        return "cymbal"
    return name


def load_adtof_events(path: Path) -> list[DetectedEvent]:
    """Read one event file written by ``run_adtof_events.py``.

    A bare list of events is accepted as well, so a hand-written fixture or an
    earlier dump can be scored without conversion.
    """

    payload = json.loads(Path(path).read_text())
    raw = payload.get("events", []) if isinstance(payload, dict) else payload
    events = []
    for item in raw:
        instrument = item.get("instrument")
        if instrument is None and item.get("gm_pitch") is not None:
            instrument = ADTOF_GM_TO_INSTRUMENT.get(int(item["gm_pitch"]))
        if instrument is None:
            continue
        events.append(
            DetectedEvent(
                onset=float(item["onset"]),
                instrument=str(instrument),
                class_name=item.get("class"),
                gm_pitch=int(item["gm_pitch"]) if item.get("gm_pitch") is not None else None,
            )
        )
    return sorted(events, key=lambda event: (event.onset, event.instrument))


def match_events(
    detected: list[DetectedEvent] | list[float],
    truth: list[DetectedEvent] | list[float],
    tolerance: float = 0.05,
) -> list[tuple[int, int]]:
    """Greedy one-to-one nearest matching, in detected order.

    Each truth onset is used at most once and a pair is only formed within
    ``tolerance`` seconds.  This is the same rule as the reference matched view,
    kept identical so the two detectors are comparable.
    """

    def onset(value) -> float:
        return float(value.onset) if hasattr(value, "onset") else float(value)

    pairs: list[tuple[int, int]] = []
    used_truth: set[int] = set()
    for detected_index, value in enumerate(detected):
        position = onset(value)
        best_index, best_distance = None, tolerance
        for truth_index, truth_value in enumerate(truth):
            if truth_index in used_truth:
                continue
            distance = abs(onset(truth_value) - position)
            if distance <= best_distance:
                best_index, best_distance = truth_index, distance
        if best_index is not None:
            used_truth.add(best_index)
            pairs.append((detected_index, best_index))
    return pairs


def onset_error_stats(
    pairs: list[tuple[int, int]],
    detected: list[DetectedEvent] | list[float],
    truth: list[DetectedEvent] | list[float],
) -> dict:
    """Signed detected-minus-truth onset error in milliseconds."""

    def onset(value) -> float:
        return float(value.onset) if hasattr(value, "onset") else float(value)

    errors_ms = np.asarray(
        [(onset(detected[di]) - onset(truth[ti])) * 1000.0 for di, ti in pairs], dtype=np.float64
    )
    if not len(errors_ms):
        return {"n": 0, "mean_signed_ms": None, "mean_abs_ms": None, "p50_abs_ms": None, "p90_abs_ms": None}
    absolute = np.abs(errors_ms)
    return {
        "n": int(len(errors_ms)),
        "mean_signed_ms": float(errors_ms.mean()),
        "mean_abs_ms": float(absolute.mean()),
        "p50_abs_ms": float(np.percentile(absolute, 50)),
        "p90_abs_ms": float(np.percentile(absolute, 90)),
    }


def detector_counts(
    pairs: list[tuple[int, int]], detected_count: int, truth_count: int
) -> dict:
    """Precision/recall/F1 for onset detection, with explicit denominators."""

    matched = len(pairs)
    precision = matched / detected_count if detected_count else None
    recall = matched / truth_count if truth_count else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and (precision + recall) > 0
        else None
    )
    return {
        "detected": int(detected_count),
        "truth": int(truth_count),
        "matched": int(matched),
        "false_positives": int(detected_count - matched),
        "misses": int(truth_count - matched),
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def instrument_agreement(
    pairs: list[tuple[int, int]],
    detected: list[DetectedEvent],
    truth: list[DetectedEvent],
) -> dict:
    """Agreement on the collapsed taxonomy plus a truth-by-detected confusion."""

    labels = sorted(
        {collapse_instrument(event.instrument) for event in detected}
        | {collapse_instrument(event.instrument) for event in truth}
    )
    confusion = {name: {other: 0 for other in labels} for name in labels}
    agreed = 0
    for detected_index, truth_index in pairs:
        predicted = collapse_instrument(detected[detected_index].instrument)
        actual = collapse_instrument(truth[truth_index].instrument)
        confusion[actual][predicted] += 1
        agreed += int(predicted == actual)
    return {
        "matched": len(pairs),
        "agreed": agreed,
        "agreement": agreed / len(pairs) if pairs else None,
        "confusion_truth_by_detected": confusion,
    }


def decompose_mae(
    oracle_all: float | None,
    oracle_matched: float | None,
    matched_oracle_label: float | None,
    matched_detected_label: float | None,
) -> dict:
    """Additively split the oracle-to-production MAE gap.

    ``oracle_all``          every held-out ground-truth onset
    ``oracle_matched``      the subset of truth onsets the detector matched
    ``matched_oracle_label`` detected onset time, ground-truth instrument label
    ``matched_detected_label`` detected onset time and detected instrument label

    The first difference is detector selection (misses and false positives),
    the second is onset-time error, and the third is instrument labelling.  The
    residual is reported so an arithmetic mismatch is never hidden.
    """

    values = [oracle_all, oracle_matched, matched_oracle_label, matched_detected_label]
    if any(value is None for value in values):
        return {
            "oracle_all": oracle_all,
            "oracle_matched": oracle_matched,
            "matched_oracle_label": matched_oracle_label,
            "matched_detected_label": matched_detected_label,
            "gap_total": None,
            "detector_selection": None,
            "onset_timing": None,
            "instrument_labelling": None,
            "residual": None,
        }
    gap = oracle_all - matched_detected_label
    selection = oracle_all - oracle_matched
    timing = oracle_matched - matched_oracle_label
    labelling = matched_oracle_label - matched_detected_label
    return {
        "oracle_all": oracle_all,
        "oracle_matched": oracle_matched,
        "matched_oracle_label": matched_oracle_label,
        "matched_detected_label": matched_detected_label,
        "gap_total": gap,
        "detector_selection": selection,
        "onset_timing": timing,
        "instrument_labelling": labelling,
        "residual": gap - (selection + timing + labelling),
    }
