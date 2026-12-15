"""Hand-computed tests for matched transcription onsets."""

from __future__ import annotations

import pytest

from run_baseline import match_onsets, matched_onset_diagnostics


def test_exact_onsets_match_one_to_one():
    pairs = match_onsets([0.10, 0.50], [0.10, 0.50])
    assert pairs == [(0, 0), (1, 1)]


def test_onsets_outside_tolerance_are_rejected():
    assert match_onsets([0.20], [0.10]) == []
    assert match_onsets([0.14], [0.10]) == [(0, 0)]


def test_each_truth_onset_is_used_once():
    # Both detections are near the single truth onset; only the first matches.
    pairs = match_onsets([0.101, 0.102], [0.10])
    assert pairs == [(0, 0)]


def test_nearest_truth_onset_wins():
    pairs = match_onsets([0.12], [0.10, 0.30])
    assert pairs == [(0, 0)]


def _event(onset, instrument=None):
    return {"onset": onset, "instrument": instrument}


def test_matched_diagnostics_reports_onset_error():
    pairs = [
        (_event(0.12), _event(0.10)),  # +20 ms
        (_event(0.08), _event(0.10)),  # -20 ms
        (_event(0.105), _event(0.10)),  # +5 ms
    ]
    diagnostics = matched_onset_diagnostics(pairs)
    assert diagnostics["matched"] == 3
    errors = diagnostics["onset_error_ms"]
    assert errors["bias"] == pytest.approx(5 / 3)
    assert errors["mean_abs"] == pytest.approx(15.0)
    assert errors["median_abs"] == pytest.approx(20.0)
    assert errors["p90_abs"] == pytest.approx(20.0)
    assert errors["max_abs"] == pytest.approx(20.0)


def test_matched_diagnostics_reports_instrument_agreement_and_confusion():
    pairs = [
        (_event(0.1, "kick"), _event(0.1, "kick")),
        (_event(0.2, "snare"), _event(0.2, "hihat")),
    ]
    diagnostics = matched_onset_diagnostics(pairs)
    assert diagnostics["instrument"]["labelled"] == 2
    assert diagnostics["instrument"]["agreement"] == pytest.approx(0.5)
    assert diagnostics["instrument"]["confusion"] == {"snare->hihat": 1}


def test_matched_diagnostics_without_detector_labels():
    pairs = [(_event(0.11), _event(0.10, "kick"))]
    diagnostics = matched_onset_diagnostics(pairs)
    assert diagnostics["matched"] == 1
    assert diagnostics["onset_error_ms"]["mean_abs"] == pytest.approx(10.0)
    assert diagnostics["instrument"]["labelled"] == 0
    assert diagnostics["instrument"]["agreement"] is None
    assert diagnostics["instrument"]["confusion"] == {}


def test_matched_diagnostics_handles_no_matches():
    diagnostics = matched_onset_diagnostics([])
    assert diagnostics["matched"] == 0
    assert diagnostics["onset_error_ms"] == {
        "bias": None,
        "mean_abs": None,
        "median_abs": None,
        "p90_abs": None,
        "max_abs": None,
    }
    assert diagnostics["instrument"] == {"labelled": 0, "agreement": None, "confusion": {}}
