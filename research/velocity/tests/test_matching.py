"""Tests for matching transcribed onsets to MIDI ground truth."""

from __future__ import annotations

from drum_bench.events import DrumEvent

from onset_matching import match_events


def _event(onset: float, instrument: str = "kick", velocity: int | None = None) -> DrumEvent:
    return DrumEvent(onset=onset, instrument=instrument, velocity=velocity)


def test_matches_nearest_pair_one_to_one():
    detected = [_event(0.10), _event(0.51)]
    truth = [_event(0.11, velocity=90), _event(0.49, velocity=110)]
    result = match_events(detected, truth, tolerance=0.05)
    assert result.matched == 2
    assert [(event.onset, reference.onset) for event, reference in result.pairs] == [
        (0.10, 0.11),
        (0.51, 0.49),
    ]
    assert [reference.velocity for _, reference in result.pairs] == [90, 110]


def test_tolerance_rejects_far_events():
    result = match_events([_event(0.10)], [_event(0.20)], tolerance=0.05)
    assert result.matched == 0
    assert result.summary()["unmatched_detected"] == 1
    assert result.summary()["unmatched_truth"] == 1


def test_one_detection_cannot_match_two_truth_events():
    detected = [_event(0.10)]
    truth = [_event(0.10), _event(0.11)]
    result = match_events(detected, truth, tolerance=0.05)
    assert result.matched == 1


def test_instrument_agreement_is_diagnostic_and_truth_is_kept():
    detected = [_event(0.10, "hihat")]
    truth = [_event(0.10, "snare", velocity=80)]
    result = match_events(detected, truth, tolerance=0.05)
    assert result.matched == 1
    assert result.instrument_agreement == 0.0
    assert result.pairs[0][1].instrument == "snare"
    assert result.pairs[0][1].velocity == 80


def test_empty_inputs_are_explicit():
    result = match_events([], [], tolerance=0.05)
    assert result.matched == 0
    assert result.instrument_agreement is None
    assert result.summary()["matched_onsets"] == 0
