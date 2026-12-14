from __future__ import annotations

import importlib.util
import math

import numpy as np
import pytest

from loudness import (
    DEFAULT_METHOD,
    NormalizationError,
    measure_level,
    normalize,
)


SAMPLE_RATE = 16000


def _sine(amplitude: float, frequency: float = 220.0, seconds: float = 0.5) -> np.ndarray:
    times = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return (amplitude * np.sin(2 * math.pi * frequency * times)).astype(np.float32)[None, :]


def test_default_method_is_rms() -> None:
    assert DEFAULT_METHOD == "rms"


def test_measure_level_reports_rms_and_peak_in_dbfs() -> None:
    level = measure_level(_sine(0.5))
    assert level["rms"] == pytest.approx(0.5 / math.sqrt(2), rel=1e-4)
    assert level["rms_dbfs"] == pytest.approx(-9.0309, abs=1e-3)
    assert level["peak_dbfs"] == pytest.approx(-6.0206, abs=1e-3)


def test_measure_level_of_silence_has_no_dbfs() -> None:
    level = measure_level(np.zeros((1, 128), dtype=np.float32))
    assert level["rms"] == 0.0
    assert level["rms_dbfs"] is None
    assert level["peak_dbfs"] is None


def test_rms_normalisation_hits_the_target_and_records_provenance() -> None:
    scaled, provenance = normalize(_sine(0.1), SAMPLE_RATE, method="rms", target_dbfs=-20.0)
    assert measure_level(scaled)["rms_dbfs"] == pytest.approx(-20.0, abs=1e-6)
    assert provenance["requested_method"] == "rms"
    assert provenance["applied_method"] == "rms"
    assert provenance["meter"] == "rms"
    assert provenance["target_dbfs"] == -20.0
    assert provenance["scale_factor_db"] == pytest.approx(20.0 * math.log10(10 ** (-1.0) / (0.1 / math.sqrt(2))), abs=1e-5)
    assert provenance["clipped_samples"] == 0


def test_none_keeps_the_samples_but_still_measures() -> None:
    original = _sine(0.25)
    scaled, provenance = normalize(original, SAMPLE_RATE, method="none")
    assert np.array_equal(scaled, original)
    assert provenance["applied_method"] == "none"
    assert provenance["meter"] is None
    assert provenance["target_dbfs"] is None
    assert provenance["input_level"] == provenance["output_level"]


def test_normalisation_reports_clipping_instead_of_hiding_it() -> None:
    scaled, provenance = normalize(_sine(1.0), SAMPLE_RATE, method="rms", target_dbfs=0.0)
    assert np.max(np.abs(scaled)) > 1.0
    assert provenance["clipped_samples"] > 0


def test_silence_cannot_be_rms_normalised() -> None:
    with pytest.raises(NormalizationError, match="silence"):
        normalize(np.zeros((1, 64), dtype=np.float32), SAMPLE_RATE, method="rms")


def test_unknown_method_is_rejected() -> None:
    with pytest.raises(NormalizationError, match="unknown normalisation method"):
        normalize(_sine(0.1), SAMPLE_RATE, method="peak")


def test_lufs_requires_a_meter_or_records_the_meter() -> None:
    if importlib.util.find_spec("pyloudnorm") is None:
        with pytest.raises(NormalizationError, match="no loudness meter"):
            normalize(_sine(0.1), SAMPLE_RATE, method="lufs")
    else:  # pragma: no cover - only when the optional meter is installed
        scaled, provenance = normalize(_sine(0.1), SAMPLE_RATE, method="lufs", target_dbfs=-20.0)
        assert scaled.shape == _sine(0.1).shape
        assert provenance["meter"] == "itu-r-bs.1770-4 (pyloudnorm)"
