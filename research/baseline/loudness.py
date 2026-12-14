#!/usr/bin/env python3
"""Configurable loudness normalisation for transcription input.

The research pipeline must never normalise silently: every call returns the
scaled audio *and* a provenance record describing the requested method, the
method actually applied, the meter, the target and the measured input/output
levels.

Methods
-------
``none``
    Pass the audio through unchanged; the measured level is still recorded.
``rms`` (default)
    Scale the signal so its root-mean-square level equals ``target_dbfs``.
    This is the documented default because it needs no extra dependency and
    was the level proxy used by the mixture-vs-stem diagnosis.
``lufs``
    Scale to an integrated loudness target using an ITU-R BS.1770 meter. This
    is only available when ``pyloudnorm`` is installed; the meter identity is
    recorded in the provenance. It is never silently replaced by RMS.

Nothing here clips or limits the signal. Scaling a quiet stem up can push
samples above full scale; the provenance reports ``clipped_samples`` so a
caller can see it instead of hiding it.
"""

from __future__ import annotations

from typing import Any

import numpy as np

METHODS = ("none", "rms", "lufs")
DEFAULT_METHOD = "rms"
DEFAULT_TARGET_DBFS = -20.0


class NormalizationError(ValueError):
    """Raised when a requested normalisation cannot be applied honestly."""


def _db(value: float) -> float | None:
    return round(20.0 * float(np.log10(value)), 6) if value > 0 else None


def measure_level(samples: np.ndarray) -> dict[str, Any]:
    """RMS and peak level of an array shaped ``(channels, frames)`` or ``(frames,)``."""

    data = np.asarray(samples, dtype=np.float64)
    if data.size == 0:
        return {
            "samples": 0,
            "rms": 0.0,
            "rms_dbfs": None,
            "peak": 0.0,
            "peak_dbfs": None,
        }
    rms = float(np.sqrt(np.mean(np.square(data))))
    peak = float(np.max(np.abs(data)))
    return {
        "samples": int(data.size),
        "rms": round(rms, 9),
        "rms_dbfs": _db(rms),
        "peak": round(peak, 9),
        "peak_dbfs": _db(peak),
    }


def _integrated_loudness(samples: np.ndarray, sample_rate: int) -> float:
    try:
        import pyloudnorm  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise NormalizationError(
            "LUFS normalisation requested but no loudness meter is installed; "
            "install pyloudnorm or use --normalization rms"
        ) from exc
    data = np.asarray(samples, dtype=np.float64)
    if data.ndim == 1:
        data = data[:, None]
    else:
        data = data.T  # pyloudnorm expects (frames, channels)
    meter = pyloudnorm.Meter(sample_rate)
    loudness = float(meter.integrated_loudness(data))
    if not np.isfinite(loudness):
        raise NormalizationError("the LUFS meter returned a non-finite loudness (silent input?)")
    return loudness


def normalize(
    samples: np.ndarray,
    sample_rate: int,
    method: str = DEFAULT_METHOD,
    target_dbfs: float = DEFAULT_TARGET_DBFS,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Return ``(scaled_audio, provenance)`` for the requested normalisation."""

    if method not in METHODS:
        raise NormalizationError(f"unknown normalisation method {method!r}; choose from {METHODS}")
    if method != "none" and not np.isfinite(target_dbfs):
        raise NormalizationError(f"target_dbfs must be finite, got {target_dbfs!r}")

    data = np.asarray(samples)
    before = measure_level(data)
    meter: str | None = None
    measured_loudness: float | None = None
    applied = method
    factor = 1.0

    if method == "none":
        meter = None
    elif method == "rms":
        if before["rms"] <= 0:
            raise NormalizationError("cannot RMS-normalise silence")
        meter = "rms"
        factor = float(10.0 ** (target_dbfs / 20.0) / before["rms"])
    else:  # lufs
        meter = "itu-r-bs.1770-4 (pyloudnorm)"
        measured_loudness = _integrated_loudness(data, sample_rate)
        factor = float(10.0 ** ((target_dbfs - measured_loudness) / 20.0))

    scaled = (data.astype(np.float32) * np.float32(factor)).astype(np.float32, copy=False)
    after = measure_level(scaled)
    provenance: dict[str, Any] = {
        "requested_method": method,
        "applied_method": applied,
        "meter": meter,
        "target_dbfs": target_dbfs if method != "none" else None,
        "measured_loudness_dbfs": (
            round(measured_loudness, 6) if measured_loudness is not None else None
        ),
        "scale_factor": round(factor, 9),
        "scale_factor_db": round(20.0 * float(np.log10(factor)), 6) if factor > 0 else None,
        "input_level": before,
        "output_level": after,
        "clipped_samples": int(np.count_nonzero(np.abs(scaled) > 1.0)),
        "sample_rate": int(sample_rate),
    }
    return scaled, provenance
