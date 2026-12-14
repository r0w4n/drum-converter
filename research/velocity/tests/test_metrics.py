"""Hand-computed tests for velocity metrics."""

from __future__ import annotations

import numpy as np
import pytest

from velocity_metrics import HISTOGRAM_EDGES, evaluate_predictions, instrument_metrics


def test_mae_rmse_pearson_hand_computed():
    truth = np.array([90.0, 100.0, 110.0])
    pred = np.array([95.0, 100.0, 105.0])
    metrics = instrument_metrics(truth, pred)
    assert metrics["support"] == 3
    assert metrics["mae"] == pytest.approx(10.0 / 3.0)
    assert metrics["rmse"] == pytest.approx(np.sqrt(50.0 / 3.0))
    assert metrics["pearson"] == pytest.approx(1.0)
    assert metrics["bias"] == pytest.approx(0.0)


def test_empty_support_is_null_not_zero():
    metrics = instrument_metrics(np.array([]), np.array([]))
    assert metrics["support"] == 0
    assert metrics["mae"] is None
    assert metrics["rmse"] is None
    assert metrics["pearson"] is None


def test_constant_prediction_has_no_correlation():
    metrics = instrument_metrics(np.array([80.0, 100.0, 120.0]), np.array([100.0, 100.0, 100.0]))
    assert metrics["pearson"] is None
    assert metrics["mae"] == pytest.approx(40.0 / 3.0)


def test_histogram_counts_all_errors():
    metrics = instrument_metrics(np.array([100.0, 100.0]), np.array([95.0, 130.0]))
    total = sum(metrics["histogram"].values())
    assert total == 2


def test_histogram_covers_errors_beyond_sixty():
    # Errors of +/-126 are possible because both sides are clipped to 1-127.
    assert HISTOGRAM_EDGES[0] == -126
    assert HISTOGRAM_EDGES[-1] == 126
    truth = np.array([1.0, 127.0, 100.0])
    pred = np.array([127.0, 1.0, 145.0])  # +126, -126, +45
    metrics = instrument_metrics(truth, pred)
    assert sum(metrics["histogram"].values()) == 3
    assert metrics["histogram"]["-126..-60"] == 1
    assert metrics["histogram"]["40..60"] == 1
    assert metrics["histogram"]["60..126"] == 1


def test_summary_is_support_weighted():
    truth = {"kick": [100, 100], "snare": [50]}
    pred = {"kick": [90.0, 90.0], "snare": [50.0]}
    result = evaluate_predictions(truth, pred)
    assert result["summary"]["support"] == 3
    assert result["summary"]["mae"] == pytest.approx((10.0 * 2 + 0.0) / 3.0)
