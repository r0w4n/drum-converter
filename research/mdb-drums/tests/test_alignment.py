"""Synthetic tests for the MDB alignment helpers.

The signals are generated here with NumPy; no MDB Drums audio is copied into
the repository. They pin the lag convention that the diagnostics rely on:
positive lag means the first signal is delayed relative to the second, and the
paired slices always cover the same samples.
"""

from __future__ import annotations

import numpy as np

from drum_bench.metrics import si_sdr

from run_mdb_baseline import _aligned_si_sdr, _aligned_views, _best_lag


def _delayed(signal: np.ndarray, delay: int) -> np.ndarray:
    """``signal`` delayed by ``delay`` samples, zero-padded and truncated."""

    return np.concatenate([np.zeros(delay), signal])[: signal.size]


def test_positive_lag_means_reference_is_delayed() -> None:
    rng = np.random.default_rng(0)
    estimate = rng.standard_normal(4096)
    reference = _delayed(estimate, 37)
    assert _best_lag(reference, estimate) == 37
    assert _best_lag(estimate, reference) == -37


def test_aligned_views_pair_the_same_samples_when_reference_is_delayed() -> None:
    rng = np.random.default_rng(1)
    estimate = rng.standard_normal(4096)
    reference = _delayed(estimate, 37)

    lag, reference_slice, estimate_slice = _aligned_views(reference, estimate)

    assert lag == 37
    assert reference_slice == slice(37, 4096)
    assert estimate_slice == slice(0, 4096 - 37)
    np.testing.assert_allclose(reference[reference_slice], estimate[estimate_slice])


def test_aligned_views_pair_the_same_samples_when_estimate_is_delayed() -> None:
    rng = np.random.default_rng(2)
    reference = rng.standard_normal(4096)
    estimate = _delayed(reference, 23)

    lag, reference_slice, estimate_slice = _aligned_views(reference, estimate)

    assert lag == -23
    assert reference_slice == slice(0, 4096 - 23)
    assert estimate_slice == slice(23, 4096)
    np.testing.assert_allclose(reference[reference_slice], estimate[estimate_slice])


def test_aligned_si_sdr_improves_for_a_delayed_pair() -> None:
    rng = np.random.default_rng(3)
    clean = rng.standard_normal(8192)
    noisy_delayed = _delayed(clean, 61) + 0.05 * rng.standard_normal(clean.size)

    lag, aligned = _aligned_si_sdr(clean, noisy_delayed)

    assert lag == -61
    assert aligned is not None
    raw = si_sdr(clean, noisy_delayed)
    assert aligned > raw + 10.0
