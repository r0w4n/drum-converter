"""Match transcription-model onsets to ground-truth drum events.

The benchmark's transcription metrics match predicted to reference events
greedily, one-to-one per instrument, within an onset tolerance. This module
exposes the matched pairs so that velocity can be scored on *detected* onsets as
a secondary view next to the oracle-onset baseline. A transcriber need not emit
velocity itself: the reference event supplies the velocity truth.
"""

from __future__ import annotations

from drum_bench.events import DrumEvent, INSTRUMENTS


def match_events(
    detected: list[DrumEvent],
    reference: list[DrumEvent],
    tolerance: float = 0.05,
) -> list[tuple[DrumEvent, DrumEvent]]:
    """Return ``(detected, reference)`` pairs using the benchmark matching policy.

    Matching is one-to-one and only within the same instrument. Candidate pairs
    are consumed in increasing onset distance, so a detection can never be
    credited to two reference hits (and vice versa).
    """

    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    matches: list[tuple[DrumEvent, DrumEvent]] = []
    for instrument in INSTRUMENTS:
        detected_for = [event for event in detected if event.instrument == instrument]
        reference_for = [event for event in reference if event.instrument == instrument]
        candidates = sorted(
            (
                (abs(pred.onset - ref.onset), pred_index, ref_index)
                for pred_index, pred in enumerate(detected_for)
                for ref_index, ref in enumerate(reference_for)
                if abs(pred.onset - ref.onset) <= tolerance
            ),
            key=lambda item: item,
        )
        used_detected: set[int] = set()
        used_reference: set[int] = set()
        for _distance, pred_index, ref_index in candidates:
            if pred_index in used_detected or ref_index in used_reference:
                continue
            used_detected.add(pred_index)
            used_reference.add(ref_index)
            matches.append((detected_for[pred_index], reference_for[ref_index]))
    matches.sort(key=lambda pair: (pair[1].onset, pair[1].instrument))
    return matches


def detection_counts(
    detected: list[DrumEvent], reference: list[DrumEvent], matches: list[tuple[DrumEvent, DrumEvent]]
) -> dict[str, object]:
    """Precision/recall of onset detection, so velocity scores are read in context."""

    matched = len(matches)
    return {
        "detected": len(detected),
        "reference": len(reference),
        "matched": matched,
        "precision": matched / len(detected) if detected else None,
        "recall": matched / len(reference) if reference else None,
    }
