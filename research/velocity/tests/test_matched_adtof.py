"""Hand-computed tests for the ADTOF matched-onset helpers."""

from __future__ import annotations

import json

import numpy as np
import pytest

from matched import (
    DetectedEvent,
    collapse_instrument,
    decompose_mae,
    detector_counts,
    instrument_agreement,
    load_adtof_events,
    match_events,
    onset_error_stats,
)


def test_collapse_keeps_adtof_classes_and_merges_cymbals():
    assert collapse_instrument("kick") == "kick"
    assert collapse_instrument("ride") == "cymbal"
    assert collapse_instrument("crash") == "cymbal"


def test_match_events_is_one_to_one_and_nearest():
    detected = [DetectedEvent(0.101, "kick"), DetectedEvent(0.102, "kick")]
    truth = [DetectedEvent(0.100, "kick")]
    assert match_events(detected, truth) == [(0, 0)]


def test_match_events_rejects_outside_tolerance():
    assert match_events([DetectedEvent(0.20, "snare")], [DetectedEvent(0.10, "snare")]) == []
    assert match_events([DetectedEvent(0.14, "snare")], [DetectedEvent(0.10, "snare")]) == [(0, 0)]


def test_detector_counts_names_every_denominator():
    counts = detector_counts([(0, 0), (1, 1)], detected_count=3, truth_count=4)
    assert counts["matched"] == 2
    assert counts["false_positives"] == 1
    assert counts["misses"] == 2
    assert counts["precision"] == pytest.approx(2 / 3)
    assert counts["recall"] == pytest.approx(2 / 4)
    assert counts["f1"] == pytest.approx(2 * (2 / 3) * (2 / 4) / ((2 / 3) + (2 / 4)))


def test_onset_error_is_signed_detected_minus_truth_in_ms():
    stats = onset_error_stats(
        [(0, 0), (1, 1)],
        [DetectedEvent(0.110, "kick"), DetectedEvent(0.190, "snare")],
        [DetectedEvent(0.100, "kick"), DetectedEvent(0.200, "snare")],
    )
    assert stats["n"] == 2
    assert stats["mean_signed_ms"] == pytest.approx(0.0)
    assert stats["mean_abs_ms"] == pytest.approx(10.0)
    assert stats["p90_abs_ms"] == pytest.approx(10.0)


def test_instrument_agreement_uses_collapsed_labels():
    detected = [DetectedEvent(0.10, "crash"), DetectedEvent(0.20, "snare")]
    truth = [DetectedEvent(0.10, "ride"), DetectedEvent(0.20, "tom")]
    result = instrument_agreement([(0, 0), (1, 1)], detected, truth)
    assert result["agreed"] == 1
    assert result["agreement"] == pytest.approx(0.5)
    assert result["confusion_truth_by_detected"]["cymbal"]["cymbal"] == 1
    assert result["confusion_truth_by_detected"]["tom"]["snare"] == 1


def test_score_table_masks_predictions_to_the_requested_split():
    from run_matched import _score_table

    table = {
        "split": np.asarray(["development", "held-out", "held-out"]),
        "instrument": np.asarray(["kick", "kick", "snare"]),
        "y": np.asarray([100, 40, 80]),
    }
    # The development prediction is deliberately wrong: if it leaks into the
    # held-out pairing the MAE becomes 40 instead of 0.
    predictions = np.asarray([0.0, 40.0, 80.0])
    assert _score_table(table, predictions)["summary"]["mae"] == pytest.approx(0.0)


def test_decompose_mae_is_additive():
    result = decompose_mae(20.0, 22.0, 25.0, 30.0)
    assert result["detector_selection"] == pytest.approx(-2.0)
    assert result["onset_timing"] == pytest.approx(-3.0)
    assert result["instrument_labelling"] == pytest.approx(-5.0)
    assert result["gap_total"] == pytest.approx(-10.0)
    assert result["residual"] == pytest.approx(0.0)


def test_decompose_mae_reports_nulls_instead_of_guessing():
    result = decompose_mae(20.0, None, 25.0, 30.0)
    assert result["gap_total"] is None
    assert result["residual"] is None


def test_load_adtof_events_accepts_runner_payload_and_bare_list(tmp_path):
    payload = {
        "events": [
            {"onset": 0.20, "instrument": "snare", "gm_pitch": 38},
            {"onset": 0.10, "gm_pitch": 35},
        ]
    }
    path = tmp_path / "events.json"
    path.write_text(json.dumps(payload))
    events = load_adtof_events(path)
    assert [event.instrument for event in events] == ["kick", "snare"]
    assert [event.onset for event in events] == [0.10, 0.20]

    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps([{"onset": 0.3, "instrument": "hihat"}]))
    assert load_adtof_events(bare)[0].instrument == "hihat"
