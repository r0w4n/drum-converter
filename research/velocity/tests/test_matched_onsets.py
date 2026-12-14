"""Tests for the matched detected-onset secondary view."""

from __future__ import annotations

import numpy as np
import pytest

from run_baseline import (
    _concat_tables,
    _table_from_payload,
    fit_heuristic,
    instrument_one_hot,
    score,
)
from velocity_features import FEATURE_NAMES


def _table(rows: list[tuple[str, str, float, int]]) -> dict:
    """Build a table from ``(instrument, split, peak_db, velocity)`` rows."""

    X = np.zeros((len(rows), len(FEATURE_NAMES)), dtype=np.float64)
    peak = FEATURE_NAMES.index("peak_db")
    for index, (_instrument, _split, peak_db, _velocity) in enumerate(rows):
        X[index, peak] = peak_db
    return {
        "X": X,
        "y": np.asarray([row[3] for row in rows], dtype=np.int64),
        "instrument": np.asarray([row[0] for row in rows]),
        "split": np.asarray([row[1] for row in rows]),
        "dataset": np.asarray(["toy"] * len(rows)),
        "recording": np.asarray([f"rec{i}" for i in range(len(rows))]),
        "feature_names": FEATURE_NAMES,
    }


def test_matched_split_is_kept_separate_and_scored():
    oracle = _table(
        [
            ("kick", "development", -20.0, 80),
            ("kick", "development", -10.0, 90),
            ("kick", "development", 0.0, 100),
            ("kick", "development", 10.0, 110),
        ]
    )
    matched = _table(
        [
            ("snare", "matched", -5.0, 70),
            ("snare", "matched", 5.0, 120),
        ]
    )
    combined = _concat_tables(oracle, matched)

    _calibration, predictions = fit_heuristic(combined, ["kick"])
    assert predictions["development"].shape == (4,)
    assert predictions["matched"].shape == (2,)

    result = score(combined, predictions, "matched")
    assert result["summary"]["support"] == 2
    assert set(result["per_instrument"]) == {"snare"}
    # "snare" has no development calibration, so it falls back to the
    # development mean velocity (95) for both matched onsets.
    assert result["summary"]["mae"] == pytest.approx(25.0)


def test_instrument_one_hot_leaves_unknown_instrument_empty():
    matrix = instrument_one_hot(np.asarray(["kick", "crash"]), ["kick"])
    assert matrix.tolist() == [[1.0], [0.0]]


def test_matched_payload_rows_use_matched_split():
    payload = {
        "X": [[0.0]],
        "y": [100],
        "instrument": ["kick"],
        "split": ["development"],
        "dataset": ["toy"],
        "recording": ["a"],
        "matched_X": [[1.0], [2.0]],
        "matched_y": [80, 90],
        "matched_instrument": ["snare", "hihat"],
        "matched_dataset": ["toy", "toy"],
        "matched_recording": ["a", "b"],
        "feature_names": ["only"],
    }
    matched = _table_from_payload(payload, prefix="matched_")
    assert matched["split"].tolist() == ["matched", "matched"]
    assert matched["y"].tolist() == [80, 90]
