"""Hand-computed tests for detected-to-reference onset matching."""

from __future__ import annotations

from drum_bench.events import DrumEvent

from matched_onsets import detection_counts, match_events


def _event(onset: float, instrument: str, velocity: int | None = None) -> DrumEvent:
    return DrumEvent(onset=onset, instrument=instrument, velocity=velocity)


def test_matches_within_tolerance_and_keeps_reference_velocity():
    detected = [_event(1.00, "kick"), _event(2.03, "snare")]
    reference = [_event(1.02, "kick", 96), _event(2.00, "snare", 64)]
    matches = match_events(detected, reference, tolerance=0.05)
    assert [(pred.onset, ref.onset, ref.velocity) for pred, ref in matches] == [
        (1.00, 1.02, 96),
        (2.03, 2.00, 64),
    ]


def test_out_of_tolerance_is_not_matched():
    matches = match_events([_event(1.0, "kick")], [_event(1.2, "kick", 100)], tolerance=0.05)
    assert matches == []


def test_matching_is_per_instrument():
    matches = match_events([_event(1.0, "kick")], [_event(1.0, "snare", 100)], tolerance=0.05)
    assert matches == []


def test_matching_is_one_to_one_nearest_first():
    # Two detections compete for one reference; only the nearest is matched.
    detected = [_event(1.04, "hihat"), _event(1.01, "hihat")]
    reference = [_event(1.00, "hihat", 80)]
    matches = match_events(detected, reference, tolerance=0.05)
    assert len(matches) == 1
    assert matches[0][0].onset == 1.01


def test_detection_counts_report_precision_and_recall():
    detected = [_event(1.0, "kick"), _event(5.0, "snare")]
    reference = [_event(1.01, "kick", 90), _event(2.0, "snare", 70)]
    matches = match_events(detected, reference, tolerance=0.05)
    counts = detection_counts(detected, reference, matches)
    assert counts == {
        "detected": 2,
        "reference": 2,
        "matched": 1,
        "precision": 0.5,
        "recall": 0.5,
    }


def test_detection_counts_on_empty_input():
    counts = detection_counts([], [], [])
    assert counts["matched"] == 0
    assert counts["precision"] is None
    assert counts["recall"] is None
