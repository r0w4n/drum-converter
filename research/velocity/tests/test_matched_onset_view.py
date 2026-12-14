"""Tests for the matched-onset secondary view (detected onsets, velocity scoring)."""

from __future__ import annotations

import numpy as np
import pytest

from run_baseline import (
    adtof_load_status,
    matched_rows_for_audio,
    score_matched_rows,
)
from drum_bench.events import DrumEvent
from velocity_features import FEATURE_NAMES


class _FixedTranscriber:
    """Stand-in for a transcriber: returns a fixed event list."""

    model_id = "test-fixed"

    def __init__(self, events: list[DrumEvent]) -> None:
        self.events = events

    def transcribe(self, audio) -> list[DrumEvent]:  # noqa: ANN001 - matches the protocol
        return list(self.events)


class _ConstantModel:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, matrix: np.ndarray) -> np.ndarray:
        return np.full(len(matrix), self.value)


def _click(sr: int = 16000, seconds: float = 0.6, onset: float = 0.25) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    envelope = np.exp(-np.maximum(0.0, t - onset) * 40.0)
    envelope[t < onset] = 0.0
    return (0.8 * np.sin(2 * np.pi * 220.0 * t) * envelope).astype(np.float32)


def test_matched_rows_keep_only_one_to_one_matches():
    audio = _click()
    truth = [DrumEvent(0.25, "snare", 90)]
    transcriber = _FixedTranscriber([DrumEvent(0.26, "snare"), DrumEvent(0.70, "kick")])
    rows, counts = matched_rows_for_audio(audio, 16000, truth, transcriber)

    assert counts == {
        "detected": 2,
        "matched": 1,
        "matched_with_features": 1,
        "false_positives": 1,
        "misses": 0,
    }
    assert len(rows) == 1
    assert rows[0]["instrument"] == "snare"
    assert rows[0]["truth_velocity"] == 90
    assert np.isfinite(rows[0]["features"]).all()


def test_matched_rows_report_misses():
    audio = _click()
    truth = [DrumEvent(0.25, "snare", 90), DrumEvent(0.40, "kick", 110)]
    transcriber = _FixedTranscriber([DrumEvent(0.26, "snare")])
    _rows, counts = matched_rows_for_audio(audio, 16000, truth, transcriber)

    assert counts["matched"] == 1
    assert counts["misses"] == 1


def _row(instrument: str, truth: int, split: str, peak_db: float) -> dict:
    features = np.zeros(len(FEATURE_NAMES))
    features[FEATURE_NAMES.index("peak_db")] = peak_db
    return {
        "instrument": instrument,
        "features": features,
        "truth_velocity": truth,
        "split": split,
    }


def _learned(value: float = 100.0) -> dict:
    return {
        "model": _ConstantModel(value),
        "mean": np.zeros(len(FEATURE_NAMES)),
        "std": np.ones(len(FEATURE_NAMES)),
    }


def test_score_matched_rows_constant_mae_is_hand_computable():
    rows = [_row("kick", 100, "held-out", 90.0), _row("snare", 80, "held-out", 70.0)]
    calibration = {"kick": (1.0, 0.0), "snare": (1.0, 0.0)}
    result = score_matched_rows(rows, ["kick", "snare"], calibration, _learned(100.0))

    assert result["support"]["held-out"] == 2
    assert result["estimators"]["constant"]["held-out"]["summary"]["mae"] == pytest.approx(10.0)
    # Heuristic predicts the peak dB value directly: 90 and 70 -> errors 10 and 10.
    assert result["estimators"]["heuristic"]["held-out"]["summary"]["mae"] == pytest.approx(10.0)
    assert result["estimators"]["learned"]["held-out"]["summary"]["mae"] == pytest.approx(10.0)


def test_score_matched_rows_drops_instruments_absent_from_training():
    rows = [_row("kick", 100, "validation", 90.0), _row("tom", 90, "validation", 80.0)]
    result = score_matched_rows(rows, ["kick"], {"kick": (1.0, 0.0)}, _learned())

    assert result["dropped_unknown_instrument"] == 1
    assert result["support"]["validation"] == 1


def test_score_matched_rows_empty_is_explicit():
    result = score_matched_rows([], ["kick"], {}, _learned())

    assert result["support"] == {}
    assert result["estimators"] == {}


def test_adtof_status_records_concrete_probe():
    status = adtof_load_status()

    assert status["loaded"] is False
    assert set(status["modules_importable"]) == {"adtof", "tensorflow", "tf_keras", "keras", "madmom"}
    assert isinstance(status["checkpoint_in_checkout"], list)
