from __future__ import annotations

import math

import numpy as np
import pytest

from crash_band import band_power, crash_band_report


SAMPLE_RATE = 16000


def _tone(frequency: float, amplitude: float = 0.5, seconds: float = 1.0) -> np.ndarray:
    times = np.arange(int(SAMPLE_RATE * seconds)) / SAMPLE_RATE
    return (amplitude * np.sin(2 * math.pi * frequency * times)).astype(np.float32)[None, :]


def test_low_tone_has_little_high_band_energy() -> None:
    low = band_power(_tone(200.0), SAMPLE_RATE, 4000.0, 8000.0)
    total = band_power(_tone(200.0), SAMPLE_RATE, 0.0, 8000.0)
    assert low / total < 1e-3


def test_high_tone_is_inside_the_crash_band() -> None:
    high = band_power(_tone(6000.0), SAMPLE_RATE, 4000.0, 8000.0)
    total = band_power(_tone(6000.0), SAMPLE_RATE, 0.0, 8000.0)
    assert high / total > 0.9


def test_band_power_is_on_the_signal_variance_scale() -> None:
    # A 0.5-amplitude tone has mean square 0.5**2 / 2 = 0.125; the band power
    # must be comparable to that, not an arbitrary FFT scale.
    measured = band_power(_tone(6000.0), SAMPLE_RATE, 4000.0, 8000.0)
    assert measured == pytest.approx(0.125, rel=0.02)


def test_report_caps_the_band_at_nyquist() -> None:
    report = crash_band_report(_tone(6000.0), SAMPLE_RATE)
    assert report["nyquist_hz"] == 8000.0
    assert report["band_hz"] == [4000.0, 8000.0]
    assert report["band_fraction"] is not None
    assert 0.0 <= report["band_fraction"] <= 1.0
    assert report["band_fraction"] > 0.9
    assert report["band_to_total_db"] == pytest.approx(10 * math.log10(report["band_fraction"]), abs=1e-5)


def test_report_on_silence_is_null_not_fabricated() -> None:
    report = crash_band_report(np.zeros((1, 256), dtype=np.float32), SAMPLE_RATE)
    assert report["band_rms_dbfs"] is None
    assert report["band_to_total_db"] is None
    assert report["band_fraction"] is None
