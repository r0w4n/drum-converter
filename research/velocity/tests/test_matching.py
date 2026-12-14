"""Tests for detected-to-truth onset matching in :mod:`run_baseline`."""

from types import SimpleNamespace

import pytest

from run_baseline import match_onsets


def _events(onsets):
    return [SimpleNamespace(onset=onset) for onset in onsets]


def test_matches_nearest_within_tolerance():
    detected = _events([0.0, 0.040])
    truth = _events([0.045])

    pairs = match_onsets(detected, truth, tolerance=0.05)

    assert len(pairs) == 1
    assert pairs[0][0].onset == 0.040
    assert pairs[0][1].onset == 0.045
    assert pairs[0][2] == pytest.approx(0.005)


def test_truth_is_used_at_most_once():
    detected = _events([0.0, 0.001])
    truth = _events([0.0])

    pairs = match_onsets(detected, truth, tolerance=0.05)

    assert len(pairs) == 1
    assert pairs[0][0].onset == 0.0


def test_rejects_pairs_outside_tolerance():
    pairs = match_onsets(_events([0.0]), _events([0.2]), tolerance=0.05)

    assert pairs == []


def test_empty_inputs():
    assert match_onsets([], _events([0.0])) == []
    assert match_onsets(_events([0.0]), []) == []
