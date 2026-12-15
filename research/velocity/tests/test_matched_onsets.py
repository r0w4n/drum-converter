"""Tests for the matched-onset secondary view."""

from __future__ import annotations

import numpy as np

from run_baseline import (
    FEATURE_NAMES,
    DrumEvent,
    fit_heuristic,
    fit_learned,
    match_detected_events,
    predictions_by_split,
)


def test_matching_is_one_to_one_per_instrument_and_keeps_velocity_truth():
    reference = [
        DrumEvent(1.0, "kick", 90),
        DrumEvent(1.0, "snare", 80),
        DrumEvent(2.0, "kick", 110),
        DrumEvent(3.0, "snare", None),
    ]
    detected = [
        DrumEvent(1.01, "kick"),
        DrumEvent(1.02, "kick"),
        DrumEvent(1.01, "hihat"),
        DrumEvent(2.01, "kick"),
        DrumEvent(3.0, "snare"),
    ]
    pairs = match_detected_events(detected, reference)
    assert [(ref.instrument, ref.velocity) for _pred, ref in pairs] == [
        ("kick", 90),
        ("kick", 110),
    ]


def test_matching_respects_onset_tolerance():
    reference = [DrumEvent(1.0, "kick", 90)]
    detected = [DrumEvent(1.2, "kick")]
    assert match_detected_events(detected, reference) == []


def test_predictions_by_split_align_rows():
    table = {"split": np.array(["development", "validation", "held-out", "held-out"])}
    predictions = predictions_by_split(table, lambda other: np.arange(len(other["split"]), dtype=float))
    assert list(predictions["development"]) == [0.0]
    assert list(predictions["validation"]) == [1.0]
    assert list(predictions["held-out"]) == [2.0, 3.0]


def _synthetic_table(development: int = 12, validation: int = 3) -> dict:
    rng = np.random.default_rng(0)
    count = development + validation
    X = rng.normal(size=(count, len(FEATURE_NAMES)))
    peak = FEATURE_NAMES.index("peak_db")
    X[:, peak] = np.linspace(-40.0, -5.0, count)
    instrument = np.array(["kick" if index % 2 == 0 else "snare" for index in range(count)])
    y = np.clip(80.0 + 2.0 * X[:, peak] + 10.0 * rng.normal(size=count), 1, 127).astype(np.int64)
    return {
        "X": X,
        "y": y,
        "instrument": instrument,
        "split": np.array(["development"] * development + ["validation"] * validation),
        "dataset": np.array(["synthetic"] * count),
        "recording": np.array([f"rec{index}" for index in range(count)]),
        "feature_names": FEATURE_NAMES,
    }


def test_estimators_transfer_to_new_onsets_and_unknown_instruments():
    table = _synthetic_table()
    instruments = sorted(set(table["instrument"]))

    _calibration, heuristic = fit_heuristic(table, instruments)
    heuristic_values = heuristic(table)
    assert heuristic_values.shape == (len(table["y"]),)
    assert np.all((heuristic_values >= 1) & (heuristic_values <= 127))

    learned = fit_learned(table, instruments, seed=0)
    transferred = {
        "X": table["X"][:4],
        "y": table["y"][:4],
        "instrument": np.array(["kick", "snare", "tom", "tom"]),
        "split": np.array(["held-out"] * 4),
    }
    learned_values = learned["predict"](transferred)
    assert learned_values.shape == (4,)
    assert np.all((learned_values >= 1) & (learned_values <= 127))

    # The heuristic falls back to the development mean for an unseen instrument.
    fallback = heuristic(transferred)
    assert np.all((fallback >= 1) & (fallback <= 127))
