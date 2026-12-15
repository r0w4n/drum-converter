"""Hand-computed tests for matched transcription onsets."""

from __future__ import annotations

from run_baseline import match_onsets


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
