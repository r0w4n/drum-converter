"""Per-instrument velocity metrics: MAE, RMSE, Pearson r, support, histograms."""

from __future__ import annotations

import numpy as np

# Error histogram edges in MIDI velocity units (prediction - truth). Both sides
# are clipped to 1-127, so the error is bounded by -126..126; the outer edges
# cover that whole range instead of silently dropping large errors.
HISTOGRAM_EDGES: tuple[int, ...] = (-126, -60, -40, -30, -20, -10, -5, 0, 5, 10, 20, 30, 40, 60, 126)


def _pearson(truth: np.ndarray, pred: np.ndarray) -> float | None:
    if len(truth) < 2:
        return None
    t = truth - truth.mean()
    p = pred - pred.mean()
    denom = float(np.sqrt((t * t).sum() * (p * p).sum()))
    if denom == 0.0:
        return None
    return float((t * p).sum() / denom)


def instrument_metrics(truth: np.ndarray, pred: np.ndarray) -> dict[str, object]:
    """Metrics for one instrument. Empty input yields explicit nulls."""

    truth = np.asarray(truth, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    support = int(len(truth))
    if support == 0:
        return {
            "support": 0,
            "mae": None,
            "rmse": None,
            "pearson": None,
            "bias": None,
            "histogram": {},
        }
    error = pred - truth
    counts, _ = np.histogram(error, bins=HISTOGRAM_EDGES)
    histogram = {
        f"{HISTOGRAM_EDGES[i]}..{HISTOGRAM_EDGES[i + 1]}": int(counts[i])
        for i in range(len(counts))
        if counts[i]
    }
    return {
        "support": support,
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(error ** 2))),
        "pearson": _pearson(truth, pred),
        "bias": float(np.mean(error)),
        "histogram": histogram,
    }


def evaluate_predictions(
    instrument_truth: dict[str, list[int]],
    instrument_pred: dict[str, list[float]],
) -> dict[str, object]:
    """Evaluate per instrument and with a support-weighted macro summary."""

    instruments = sorted(set(instrument_truth) | set(instrument_pred))
    per_instrument = {
        name: instrument_metrics(
            np.asarray(instrument_truth.get(name, []), dtype=np.float64),
            np.asarray(instrument_pred.get(name, []), dtype=np.float64),
        )
        for name in instruments
    }
    supported = [m for m in per_instrument.values() if m["support"] > 0]
    total_support = sum(int(m["support"]) for m in supported)
    summary: dict[str, object] = {"support": total_support}
    if total_support:
        summary["mae"] = float(
            sum(float(m["mae"]) * int(m["support"]) for m in supported) / total_support
        )
        summary["rmse"] = float(
            np.sqrt(sum(float(m["rmse"]) ** 2 * int(m["support"]) for m in supported) / total_support)
        )
        with_corr = [m for m in supported if m["pearson"] is not None]
        summary["macro_pearson"] = (
            float(np.mean([float(m["pearson"]) for m in with_corr])) if with_corr else None
        )
    else:
        summary.update({"mae": None, "rmse": None, "macro_pearson": None})
    return {"summary": summary, "per_instrument": per_instrument}
