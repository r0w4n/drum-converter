import sys

import numpy as np
import pytest

import drum_bench
from drum_bench.adapters import OptionalDependencyError
from drum_bench.audio import Audio
from drum_bench.models import (
    IdentitySeparator,
    SpectralFluxTranscriber,
    available_models,
    load_separation,
    load_transcription,
)


def test_import_does_not_pull_heavy_models():
    for forbidden in ("demucs", "adtof", "torch", "tensorflow", "madmom"):
        assert not any(name == forbidden or name.startswith(forbidden + ".") for name in sys.modules)


def test_reference_models_load():
    models = available_models()
    assert "reference-identity" in models["separation"]
    assert "reference-spectral-flux" in models["transcription"]
    assert isinstance(load_separation("reference-identity"), IdentitySeparator)
    assert isinstance(load_transcription("reference-spectral-flux"), SpectralFluxTranscriber)


def test_optional_adapter_missing_dependency_is_lazy():
    with pytest.raises(OptionalDependencyError):
        load_separation("demucs")
    with pytest.raises(OptionalDependencyError):
        load_transcription("adtof")


def test_identity_separator():
    mixture = Audio(np.array([[0.1, 0.2, 0.3]], dtype=np.float32), 8000)
    stems = IdentitySeparator().separate(mixture)
    np.testing.assert_allclose(stems["drums"].samples, mixture.samples)
    np.testing.assert_allclose(stems["drumless"].samples, np.zeros_like(mixture.samples))


def test_spectral_flux_detects_clicks():
    sample_rate = 22050
    signal = np.zeros(sample_rate, dtype=np.float32)
    rng = np.random.default_rng(1)
    for onset in (0.2, 0.6):
        start = int(onset * sample_rate)
        signal[start : start + 200] += rng.normal(0, 0.5, 200).astype(np.float32)
    events = SpectralFluxTranscriber().transcribe(Audio(signal[None, :], sample_rate))
    assert events
    assert all(event.instrument in {"kick", "snare", "hihat"} for event in events)
    assert all(event.velocity is None for event in events)
    # Each click should produce an onset near it; extra onsets are allowed but
    # the detector must not miss both.
    for expected in (0.2, 0.6):
        assert min(abs(event.onset - expected) for event in events) < 0.1
