"""Transcription and separation metrics with documented edge cases.

All metrics are deterministic and unit-tested against hand-computed values.
Instrument matching is one-to-one within a configurable onset tolerance
(default 50 ms), per instrument; unmatched references are misses and unmatched
predictions are false positives.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

from .events import DrumEvent, INSTRUMENTS

DEFAULT_ONSET_TOLERANCE = 0.05
_EPS = 1e-12


def _safe_div(numerator: float, denominator: float) -> float:
    return numerator / denominator if denominator else 0.0


def _match_events(
    predicted: list[DrumEvent], reference: list[DrumEvent], tolerance: float
) -> tuple[list[tuple[DrumEvent, DrumEvent]], list[DrumEvent], list[DrumEvent]]:
    """Greedy nearest one-to-one matching per instrument."""

    matches: list[tuple[DrumEvent, DrumEvent]] = []
    false_positives: list[DrumEvent] = []
    misses: list[DrumEvent] = []
    for instrument in INSTRUMENTS:
        predicted_for = [event for event in predicted if event.instrument == instrument]
        reference_for = [event for event in reference if event.instrument == instrument]
        candidates = sorted(
            (
                (abs(pred.onset - ref.onset), pred_index, ref_index)
                for pred_index, pred in enumerate(predicted_for)
                for ref_index, ref in enumerate(reference_for)
                if abs(pred.onset - ref.onset) <= tolerance
            ),
            key=lambda item: item,
        )
        used_pred: set[int] = set()
        used_ref: set[int] = set()
        for _distance, pred_index, ref_index in candidates:
            if pred_index in used_pred or ref_index in used_ref:
                continue
            used_pred.add(pred_index)
            used_ref.add(ref_index)
            matches.append((predicted_for[pred_index], reference_for[ref_index]))
        false_positives.extend(
            event for index, event in enumerate(predicted_for) if index not in used_pred
        )
        misses.extend(
            event for index, event in enumerate(reference_for) if index not in used_ref
        )
    matches.sort(key=lambda pair: (pair[1].onset, pair[1].instrument))
    false_positives.sort(key=lambda event: (event.onset, event.instrument))
    misses.sort(key=lambda event: (event.onset, event.instrument))
    return matches, false_positives, misses


@dataclass
class InstrumentScore:
    instrument: str
    support: int
    predicted: int
    true_positives: int
    false_positives: int
    misses: int
    precision: float
    recall: float
    f1: float

    def to_dict(self) -> dict[str, object]:
        return {
            "instrument": self.instrument,
            "support": self.support,
            "predicted": self.predicted,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "misses": self.misses,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }


@dataclass
class TranscriptionMetrics:
    tolerance: float
    per_instrument: dict[str, InstrumentScore]
    macro_f1: float
    onset_abs_error_median: float | None
    onset_abs_error_p95: float | None
    false_positives: int
    misses: int
    true_positives: int
    velocity_mae: float | None
    velocity_source: str | None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "onset_tolerance_seconds": self.tolerance,
            "macro_f1": self.macro_f1,
            "onset_abs_error_median": self.onset_abs_error_median,
            "onset_abs_error_p95": self.onset_abs_error_p95,
            "true_positives": self.true_positives,
            "false_positives": self.false_positives,
            "misses": self.misses,
            "velocity_mae": self.velocity_mae,
            "velocity_source": self.velocity_source,
            "per_instrument": {
                name: score.to_dict() for name, score in sorted(self.per_instrument.items())
            },
            "notes": self.notes,
        }
        if self.velocity_source is None:
            payload["velocity_unavailable_reason"] = "no reliable velocity ground truth for this dataset"
        return payload


def evaluate_transcription(
    predicted: list[DrumEvent],
    reference: list[DrumEvent],
    tolerance: float = DEFAULT_ONSET_TOLERANCE,
    velocity_truth_available: bool = False,
) -> TranscriptionMetrics:
    if tolerance < 0:
        raise ValueError("tolerance must be non-negative")
    matches, false_positives, misses = _match_events(predicted, reference, tolerance)

    per_instrument: dict[str, InstrumentScore] = {}
    for instrument in INSTRUMENTS:
        support = sum(1 for event in reference if event.instrument == instrument)
        predicted_count = sum(1 for event in predicted if event.instrument == instrument)
        tp = sum(1 for pred, ref in matches if pred.instrument == instrument)
        fp = sum(1 for event in false_positives if event.instrument == instrument)
        fn = sum(1 for event in misses if event.instrument == instrument)
        precision = _safe_div(tp, tp + fp)
        recall = _safe_div(tp, tp + fn)
        f1 = _safe_div(2 * precision * recall, precision + recall)
        if support or predicted_count:
            per_instrument[instrument] = InstrumentScore(
                instrument=instrument,
                support=support,
                predicted=predicted_count,
                true_positives=tp,
                false_positives=fp,
                misses=fn,
                precision=precision,
                recall=recall,
                f1=f1,
            )

    if per_instrument:
        macro_f1 = float(np.mean([score.f1 for score in per_instrument.values()]))
    else:
        macro_f1 = 1.0 if not predicted and not reference else 0.0

    errors = np.array([abs(pred.onset - ref.onset) for pred, ref in matches], dtype=float)
    median = float(np.median(errors)) if errors.size else None
    p95 = float(np.percentile(errors, 95)) if errors.size else None

    velocity_mae: float | None = None
    velocity_source: str | None = None
    notes: list[str] = []
    if velocity_truth_available:
        paired = [
            (pred.velocity, ref.velocity)
            for pred, ref in matches
            if pred.velocity is not None and ref.velocity is not None
        ]
        if paired:
            velocity_mae = float(np.mean([abs(pred - ref) for pred, ref in paired]))
            velocity_source = "midi-derived"
        else:
            notes.append("velocity truth exists but no matched pair carried velocity")
    else:
        notes.append("velocity error not reported: dataset has no reliable velocity truth")

    return TranscriptionMetrics(
        tolerance=tolerance,
        per_instrument=per_instrument,
        macro_f1=macro_f1,
        onset_abs_error_median=median,
        onset_abs_error_p95=p95,
        false_positives=len(false_positives),
        misses=len(misses),
        true_positives=len(matches),
        velocity_mae=velocity_mae,
        velocity_source=velocity_source,
        notes=notes,
    )


def _flatten(signal: np.ndarray) -> np.ndarray:
    array = np.asarray(signal, dtype=np.float64)
    return array.reshape(-1)


def si_sdr(reference: np.ndarray, estimate: np.ndarray) -> float | None:
    """Scale-invariant SDR in dB, or ``None`` for silent reference."""

    reference = _flatten(reference)
    estimate = _flatten(estimate)
    if reference.shape != estimate.shape:
        raise ValueError(f"shape mismatch: {reference.shape} vs {estimate.shape}")
    reference_energy = float(np.dot(reference, reference))
    if reference_energy <= _EPS:
        return None
    alpha = float(np.dot(estimate, reference)) / reference_energy
    target = alpha * reference
    noise = estimate - target
    target_energy = float(np.dot(target, target))
    noise_energy = float(np.dot(noise, noise))
    # Check the degenerate target first: an all-zero estimate has both energies
    # zero and must score as worst, not as a perfect (noise-free) estimate.
    if target_energy <= _EPS:
        return float("-inf")
    if noise_energy <= _EPS:
        return float("inf")
    return float(10.0 * math.log10(target_energy / noise_energy))


def sdr(reference: np.ndarray, estimate: np.ndarray) -> float | None:
    reference = _flatten(reference)
    estimate = _flatten(estimate)
    reference_energy = float(np.dot(reference, reference))
    error_energy = float(np.dot(reference - estimate, reference - estimate))
    if reference_energy <= _EPS:
        return None
    if error_energy <= _EPS:
        return float("inf")
    return float(10.0 * math.log10(reference_energy / error_energy))


def residual_drum_energy_db(drumless_estimate: np.ndarray, drums_reference: np.ndarray) -> float | None:
    """Energy of the drum component left in a drumless estimate, in dB.

    The drumless estimate is projected onto the true drum signal; the result is
    ``10 log10(||projection||^2 / ||true drums||^2)``. More negative is better.
    """

    drumless = _flatten(drumless_estimate)
    drums = _flatten(drums_reference)
    reference_energy = float(np.dot(drums, drums))
    if reference_energy <= _EPS:
        return None
    alpha = float(np.dot(drumless, drums)) / reference_energy
    residual = alpha * drums
    residual_energy = float(np.dot(residual, residual))
    if residual_energy <= _EPS:
        return float("-inf")
    return float(10.0 * math.log10(residual_energy / reference_energy))


def log_spectral_distance(reference: np.ndarray, estimate: np.ndarray, frame_size: int = 1024, hop: int = 256) -> float | None:
    """Symmetric log-spectral distance in dB (a non-drum damage guard)."""

    reference = _flatten(reference)
    estimate = _flatten(estimate)
    if reference.size != estimate.size:
        raise ValueError("reference and estimate must have the same length")
    if reference.size < frame_size:
        reference = np.pad(reference, (0, frame_size - reference.size))
        estimate = np.pad(estimate, (0, frame_size - estimate.size))
    window = np.hanning(frame_size)
    frames = 1 + (reference.size - frame_size) // hop
    distances: list[float] = []
    for index in range(frames):
        start = index * hop
        ref_mag = np.abs(np.fft.rfft(reference[start : start + frame_size] * window)) + 1e-8
        est_mag = np.abs(np.fft.rfft(estimate[start : start + frame_size] * window)) + 1e-8
        distances.append(float(np.sqrt(np.mean((20 * np.log10(ref_mag) - 20 * np.log10(est_mag)) ** 2))))
    return float(np.mean(distances)) if distances else None


@dataclass
class SeparationMetrics:
    per_stem_si_sdr: dict[str, float | None]
    per_stem_sdr: dict[str, float | None]
    drums_si_sdr: float | None
    drumless_si_sdr: float | None
    residual_drums_db: float | None
    non_drum_damage_si_sdr: float | None
    non_drum_damage_lsd_db: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "per_stem_si_sdr": self.per_stem_si_sdr,
            "per_stem_sdr": self.per_stem_sdr,
            "drums_si_sdr": self.drums_si_sdr,
            "drumless_si_sdr": self.drumless_si_sdr,
            "residual_drums_db": self.residual_drums_db,
            "non_drum_damage_si_sdr": self.non_drum_damage_si_sdr,
            "non_drum_damage_lsd_db": self.non_drum_damage_lsd_db,
        }


def evaluate_separation(
    estimated: dict[str, np.ndarray],
    reference: dict[str, np.ndarray],
    include_sdr: bool = True,
) -> SeparationMetrics:
    """Score stems by name.

    Required reference keys: ``drums``. ``drumless`` and other stems are scored
    when present. Non-drum damage uses the reference ``drumless`` signal when
    supplied, otherwise the sum of non-drum reference stems.
    """

    if "drums" not in reference:
        raise ValueError("reference stems must include 'drums'")
    drums_reference = _flatten(reference["drums"])
    if "drumless" in reference:
        non_drum_reference = _flatten(reference["drumless"])
    else:
        non_drum_reference = sum(
            (_flatten(value) for key, value in reference.items() if key != "drums"),
            np.zeros_like(drums_reference),
        )

    per_stem_si_sdr: dict[str, float | None] = {}
    per_stem_sdr: dict[str, float | None] = {}
    for name, reference_signal in reference.items():
        if name not in estimated:
            continue
        per_stem_si_sdr[name] = si_sdr(reference_signal, estimated[name])
        if include_sdr:
            per_stem_sdr[name] = sdr(reference_signal, estimated[name])

    drums_estimate = estimated.get("drums")
    drumless_estimate = estimated.get("drumless")
    drums_si_sdr = si_sdr(drums_reference, drums_estimate) if drums_estimate is not None else None
    drumless_si_sdr = (
        si_sdr(non_drum_reference, drumless_estimate) if drumless_estimate is not None else None
    )
    residual = (
        residual_drum_energy_db(drumless_estimate, drums_reference)
        if drumless_estimate is not None
        else None
    )
    lsd = (
        log_spectral_distance(non_drum_reference, drumless_estimate)
        if drumless_estimate is not None
        else None
    )
    return SeparationMetrics(
        per_stem_si_sdr=per_stem_si_sdr,
        per_stem_sdr=per_stem_sdr,
        drums_si_sdr=drums_si_sdr,
        drumless_si_sdr=drumless_si_sdr,
        residual_drums_db=residual,
        non_drum_damage_si_sdr=drumless_si_sdr,
        non_drum_damage_lsd_db=lsd,
    )
