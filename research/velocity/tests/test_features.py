"""Tests for onset feature extraction on synthetic signals."""

from __future__ import annotations

import numpy as np

from velocity_features import FEATURE_NAMES, build_recording_context, extract_onset_features


def _click(frequency: float, sr: int = 16000, seconds: float = 0.4, onset: float = 0.1) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    envelope = np.exp(-np.maximum(0.0, t - onset) * 40.0)
    envelope[t < onset] = 0.0
    return (0.8 * np.sin(2 * np.pi * frequency * t) * envelope).astype(np.float32)


def test_feature_vector_is_finite_and_named():
    sr = 16000
    audio = _click(220.0, sr)
    features = extract_onset_features(audio, sr, 0.1, "kick")
    assert features.values.shape == (len(FEATURE_NAMES),)
    assert np.isfinite(features.values).all()


def test_low_tone_energy_is_in_low_band():
    sr = 16000
    low = extract_onset_features(_click(80.0, sr), sr, 0.1, "kick").values
    high = extract_onset_features(_click(6000.0, sr), sr, 0.1, "hihat").values
    band_names = [name for name in FEATURE_NAMES if name.startswith("band_") and name[5].isdigit()]
    low_bands = low[[FEATURE_NAMES.index(name) for name in band_names]]
    high_bands = high[[FEATURE_NAMES.index(name) for name in band_names]]
    assert int(np.argmax(low_bands)) < int(np.argmax(high_bands))


def test_relative_peak_uses_recording_context():
    sr = 16000
    rng = np.random.default_rng(0)
    t = np.arange(int(0.4 * sr)) / sr
    onset = 0.1
    envelope = np.exp(-np.maximum(0.0, t - onset) * 40.0)
    envelope[t < onset] = 0.0
    audio = (rng.standard_normal(len(t)) * envelope).astype(np.float32)
    context = build_recording_context(audio, sr, [(onset, "snare")])
    features = extract_onset_features(audio, sr, onset, "snare", context)
    absolute = FEATURE_NAMES.index("peak_db")
    relative = FEATURE_NAMES.index("peak_rel_db")
    assert np.isclose(features.values[relative], 0.0, atol=1e-6)
    assert np.isclose(features.values[absolute], context.peak_db_by_instrument["snare"])


def test_silence_returns_finite_floor():
    sr = 16000
    audio = np.zeros(sr, dtype=np.float32)
    features = extract_onset_features(audio, sr, 0.5, "kick")
    assert np.isfinite(features.values).all()
