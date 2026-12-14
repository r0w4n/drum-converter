#!/usr/bin/env python3
"""Crash-band energy proxy for the cymbal-loss diagnosis.

Cymbals are broadband with most of their energy above a few kHz, so a
high-frequency band power is a cheap, model-independent proxy for how much
cymbal content an input carries. It is *not* a crash detector: it measures
energy in a fixed band, not instrument identity.

The band defaults to 4 kHz up to the lower of 16 kHz and the input Nyquist
frequency, which keeps the measurement comparable between the 16 kHz
BabySlakh data and the 44.1 kHz model rate. The report includes absolute band
level, total level and the band-to-total ratio in dB.
"""

from __future__ import annotations

from typing import Any

import numpy as np

DEFAULT_BAND_HZ = (4000.0, 16000.0)


def _db(value: float) -> float | None:
    return 10.0 * float(np.log10(value)) if value > 0 else None


def band_power(samples: np.ndarray, sample_rate: int, low_hz: float, high_hz: float) -> float:
    """Mean-square power in ``[low_hz, high_hz)``, comparable to the signal variance.

    The input is averaged to mono, windowed with a Hann window and transformed
    with a real FFT. The one-sided spectrum is Parseval-weighted (interior bins
    count twice) and divided by the window energy and length, so the result is
    an estimate of the mean square in the band rather than an arbitrary FFT
    scale.
    """

    data = np.asarray(samples, dtype=np.float64)
    if data.ndim > 1:
        data = data.mean(axis=0)
    if data.size == 0:
        return 0.0
    nyquist = sample_rate / 2.0
    high = min(high_hz, nyquist)
    if low_hz >= high:
        return 0.0
    window = np.hanning(data.size)
    spectrum = np.fft.rfft(data * window)
    frequencies = np.fft.rfftfreq(data.size, d=1.0 / sample_rate)
    mask = (frequencies >= low_hz) & (frequencies < high)
    if not mask.any():
        return 0.0
    weights = np.full(spectrum.shape, 2.0)
    weights[0] = 1.0
    if data.size % 2 == 0:
        weights[-1] = 1.0
    power = (np.abs(spectrum) ** 2) * weights
    window_energy = float(np.sum(window**2))
    return float(power[mask].sum() / (data.size * window_energy))


def total_power(samples: np.ndarray) -> float:
    data = np.asarray(samples, dtype=np.float64)
    if data.size == 0:
        return 0.0
    return float(np.mean(np.square(data)))


def crash_band_report(
    samples: np.ndarray,
    sample_rate: int,
    band_hz: tuple[float, float] = DEFAULT_BAND_HZ,
) -> dict[str, Any]:
    """Level, band level and band ratio for one input."""

    low, high = band_hz
    effective_high = min(high, sample_rate / 2.0)
    band = band_power(samples, sample_rate, low, effective_high)
    total = total_power(samples)
    return {
        "band_hz": [low, round(effective_high, 3)],
        "nyquist_hz": sample_rate / 2.0,
        "total_rms_dbfs": _db(total),
        "band_rms_dbfs": _db(band),
        "band_to_total_db": (
            round(10.0 * float(np.log10(band / total)), 6) if band > 0 and total > 0 else None
        ),
        "band_fraction": round(band / total, 9) if total > 0 else None,
    }
