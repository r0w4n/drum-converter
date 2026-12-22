#!/usr/bin/env python3
"""Reproducible full-song SCNet comparison against Open-Unmix and backing truth.

The pinned SCNet export is fixed-length (3 s by default), so a full song is
never passed to that graph. ``segmented_separate`` splits the song into
fixed-length windows, pads only the final window, and overlap-adds the
per-source outputs with a positive synthesis window and an explicit weight
normalisation. A separate native-context graph (exported for the song length)
can be supplied for the secondary native-versus-segmented comparison.

The script has two modes:

``fixture``
    Deterministic synthetic fixture. It exercises source order (including a
    deliberately permuted output), stereo layout, gain, padding, overlap-add,
    non-divisible tails, exact output length, native-context comparison,
    mixture reconstruction, backing metrics, clipping, seams and the report
    schema. It needs no model weights or audio files.

``mdb``
    The pinned local MDB-11 command. It reads the committed MDB manifest and
    the licensed audio outside the checkout, runs the fixed-length SCNet ONNX
    graph per segment, optionally compares a native-context graph, and joins
    the result with the unchanged Open-Unmix drums-only baseline JSON. It
    never downloads a dataset or commits audio.

Weights, audio, stems and per-song working files stay outside the checkout.
Only small JSON reports are written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_ROOT = REPO_ROOT / "benchmark"
if str(BENCHMARK_ROOT) not in sys.path:
    sys.path.insert(0, str(BENCHMARK_ROOT))

from drum_bench.audio import Audio, load_wav  # noqa: E402
from drum_bench.datasets import Manifest, sha256_file  # noqa: E402
from drum_bench.metrics import (  # noqa: E402
    evaluate_separation,
    log_spectral_distance,
    residual_drum_energy_db,
    sdr,
    si_sdr,
)

SCHEMA_VERSION = 1
REPORT_KIND = "scnet-full-song-comparison"
FIXTURE_KIND = "scnet-full-song-fixture"
SOURCE_ORDER = ("drums", "bass", "other", "vocals")
DRUMS_INDEX = 0
DEFAULT_METADATA = Path(__file__).resolve().with_name("metadata.json")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_EPS = 1e-12
_ALLOWED_STATUSES = {"ok", "runtime_failure", "unmeasured"}


class ComparisonError(Exception):
    """A contract, input or report-schema failure."""


# ---------------------------------------------------------------------------
# Hashing and canonical JSON
# ---------------------------------------------------------------------------


def sha256_array(array: np.ndarray) -> str:
    """Hash shape, dtype and C-order float32 bytes for a deterministic fixture."""

    value = np.ascontiguousarray(np.asarray(array, dtype="<f4"))
    digest = hashlib.sha256()
    digest.update(json.dumps(list(value.shape)).encode("ascii"))
    digest.update(b"\0")
    digest.update(value.tobytes())
    return digest.hexdigest()


def canonical_float(value: Any, digits: int = 6) -> Any:
    """Round finite floats and replace non-finite JSON values with labels."""

    if value is None:
        return None
    if isinstance(value, (np.floating, float)):
        number = float(value)
        if math.isnan(number):
            return None
        if math.isinf(number):
            return "inf" if number > 0 else "-inf"
        return round(number, digits)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def json_safe(value: Any, digits: int = 6) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item, digits) for item in value]
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist(), digits)
    return canonical_float(value, digits)


def dump_report(report: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(json_safe(report), indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# Metadata and model contract
# ---------------------------------------------------------------------------


def load_metadata(path: Path = DEFAULT_METADATA) -> dict[str, Any]:
    try:
        metadata = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ComparisonError(f"cannot read metadata {path}: {error}") from error
    if metadata.get("schema_version") != 1:
        raise ComparisonError("metadata schema_version must be 1")
    return metadata


def configured_source_order(metadata: dict[str, Any]) -> tuple[str, ...]:
    """Prove the source order used by the report is the pinned config order."""

    sources = tuple(metadata["model"]["sources"])
    if sources != tuple(metadata["model"]["config"]["sources"]):
        raise ComparisonError(
            f"model.sources {sources} differs from model.config.sources "
            f"{tuple(metadata['model']['config']['sources'])}"
        )
    if sources != SOURCE_ORDER:
        raise ComparisonError(
            f"pinned source order {sources} differs from the comparison contract "
            f"{SOURCE_ORDER}"
        )
    if metadata["model"]["audio_channels"] != 2:
        raise ComparisonError("the comparison contract requires stereo input")
    return sources


def model_window_samples(metadata: dict[str, Any]) -> int:
    export = metadata["export"]
    return int(export["fixture_seconds"]) * int(export["sample_rate"])


# ---------------------------------------------------------------------------
# Fixed-window segmentation and overlap-add
# ---------------------------------------------------------------------------


@dataclass
class SegmentPlan:
    window: int
    hop: int
    total: int
    starts: list[int]
    weights: np.ndarray
    padded_tail_samples: int

    @property
    def segments(self) -> int:
        return len(self.starts)

    @property
    def coverage_min(self) -> float:
        return float(self.weights.min())

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_samples": self.window,
            "hop_samples": self.hop,
            "total_samples": self.total,
            "segments": self.segments,
            "starts": self.starts,
            "output_samples": self.total,
            "padded_tail_samples": self.padded_tail_samples,
            "coverage_min": self.coverage_min,
            "coverage_max": float(self.weights.max()),
        }


def synthesis_window(window: int) -> np.ndarray:
    """Positive raised-cosine window with a small floor.

    The floor keeps the normalised overlap-add stable at the first and last
    samples, where a pure Hann taper would divide by a near-zero weight.
    """

    if window <= 0:
        raise ComparisonError("window must be positive")
    index = np.arange(window, dtype=np.float64) + 0.5
    hann = 0.5 - 0.5 * np.cos(2.0 * np.pi * index / window)
    return 0.05 + 0.95 * hann


def plan_segments(total: int, window: int, hop: int | None = None) -> SegmentPlan:
    if total <= 0:
        raise ComparisonError("signal must contain at least one sample")
    if window <= 0:
        raise ComparisonError("window must be positive")
    hop = hop or max(1, window // 2)
    if hop <= 0 or hop > window:
        raise ComparisonError("hop must be in (0, window]")
    if total <= window:
        starts = [0]
    else:
        starts = list(range(0, total - window + 1, hop))
        if starts[-1] != total - window:
            starts.append(total - window)
    weights = np.zeros(total, dtype=np.float64)
    taper = synthesis_window(window)
    for start in starts:
        valid = min(window, total - start)
        weights[start : start + valid] += taper[:valid]
    if not np.all(weights > _EPS):
        raise ComparisonError("overlap-add window leaves uncovered samples")
    padded_tail = max(0, starts[-1] + window - total)
    return SegmentPlan(
        window=window,
        hop=hop,
        total=total,
        starts=starts,
        weights=weights,
        padded_tail_samples=padded_tail,
    )


def extract_segment(samples: np.ndarray, start: int, window: int) -> np.ndarray:
    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 2:
        raise ComparisonError(f"expected (channels, samples), got {samples.shape}")
    segment = np.zeros((samples.shape[0], window), dtype=np.float32)
    valid = min(window, samples.shape[1] - start)
    if valid <= 0:
        raise ComparisonError(f"segment start {start} is outside the signal")
    segment[:, :valid] = samples[:, start : start + valid]
    return segment


def overlap_add(segments: Sequence[np.ndarray], plan: SegmentPlan) -> np.ndarray:
    if len(segments) != plan.segments:
        raise ComparisonError(
            f"expected {plan.segments} segments, got {len(segments)}"
        )
    first = np.asarray(segments[0])
    if first.ndim != 3:
        raise ComparisonError(
            f"segment outputs must be (sources, channels, samples), got {first.shape}"
        )
    sources, channels, _ = first.shape
    output = np.zeros((sources, channels, plan.total), dtype=np.float64)
    taper = synthesis_window(plan.window)
    for start, segment in zip(plan.starts, segments):
        value = np.asarray(segment, dtype=np.float64)
        if value.shape != (sources, channels, plan.window):
            raise ComparisonError(
                f"segment shape {value.shape} != {(sources, channels, plan.window)}"
            )
        valid = min(plan.window, plan.total - start)
        output[:, :, start : start + valid] += value[:, :, :valid] * taper[:valid]
    output /= plan.weights[None, None, :]
    return output.astype(np.float32)


@dataclass
class SegmentedResult:
    stems: np.ndarray
    plan: SegmentPlan
    segment_input_lengths: list[int]

    def to_dict(self) -> dict[str, Any]:
        return self.plan.to_dict() | {
            "input_lengths_unique": sorted(set(self.segment_input_lengths)),
        }


def segmented_separate(
    separator: Callable[[np.ndarray], np.ndarray],
    samples: np.ndarray,
    window_samples: int,
    hop_samples: int | None = None,
) -> SegmentedResult:
    """Run a fixed-window separator over a full song and overlap-add its output.

    ``separator`` receives exactly ``(channels, window_samples)`` and returns
    ``(sources, channels, window_samples)``. It is never given the full song.
    """

    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim != 2:
        raise ComparisonError(f"expected (channels, samples), got {samples.shape}")
    plan = plan_segments(samples.shape[1], window_samples, hop_samples)
    outputs: list[np.ndarray] = []
    lengths: list[int] = []
    for start in plan.starts:
        segment = extract_segment(samples, start, window_samples)
        lengths.append(int(segment.shape[1]))
        result = np.asarray(separator(segment))
        if result.ndim != 3 or result.shape[1:] != (
            samples.shape[0],
            window_samples,
        ):
            raise ComparisonError(
                "separator output must be (sources, channels, window), got "
                f"{result.shape}"
            )
        outputs.append(result)
    return SegmentedResult(overlap_add(outputs, plan), plan, lengths)


def fixed_window_guard(window: int, got: int) -> None:
    if got != window:
        raise ComparisonError(
            f"fixed-length graph expects {window} samples, got {got}; do not feed "
            "a full song directly to a fixed-window graph"
        )


# ---------------------------------------------------------------------------
# Source order, gain, stereo layout and native-context comparison
# ---------------------------------------------------------------------------


def _correlation(reference: np.ndarray, estimate: np.ndarray) -> float | None:
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    estimate = np.asarray(estimate, dtype=np.float64).reshape(-1)
    if reference.size != estimate.size:
        raise ComparisonError("correlation inputs must have the same size")
    reference = reference - reference.mean()
    estimate = estimate - estimate.mean()
    denominator = float(np.linalg.norm(reference) * np.linalg.norm(estimate))
    if denominator <= _EPS:
        return None
    return float(np.dot(reference, estimate) / denominator)


def least_squares_gain(reference: np.ndarray, estimate: np.ndarray) -> float | None:
    reference = np.asarray(reference, dtype=np.float64).reshape(-1)
    estimate = np.asarray(estimate, dtype=np.float64).reshape(-1)
    energy = float(np.dot(reference, reference))
    if energy <= _EPS:
        return None
    return float(np.dot(estimate, reference) / energy)


def source_order_analysis(
    stems: np.ndarray,
    known: np.ndarray,
    source_order: Sequence[str] = SOURCE_ORDER,
) -> dict[str, Any]:
    """Match estimated sources to known signals and check stereo layout.

    Correlation is gain-invariant, so a scaled model output still matches. The
    deliberate permutation in the tests must be detected as a mismatch.
    """

    stems = np.asarray(stems, dtype=np.float64)
    known = np.asarray(known, dtype=np.float64)
    if stems.shape != known.shape:
        raise ComparisonError(f"stems {stems.shape} != known {known.shape}")
    if stems.ndim != 3:
        raise ComparisonError("stems must be (sources, channels, samples)")
    sources = stems.shape[0]
    if sources != len(source_order):
        raise ComparisonError("source count differs from the source order")
    matrix = np.zeros((sources, sources), dtype=np.float64)
    for row in range(sources):
        for column in range(sources):
            value = _correlation(stems[row], known[column])
            matrix[row, column] = np.nan if value is None else value
    best = np.argmax(np.nan_to_num(matrix, nan=-np.inf), axis=1)
    order_ok = len(set(int(index) for index in best)) == sources and all(
        int(best[index]) == index for index in range(sources)
    )
    per_source = []
    for index in range(sources):
        match = int(best[index])
        per_source.append(
            {
                "source": source_order[index],
                "best_match": source_order[match],
                "best_match_index": match,
                "expected_index": index,
                "correlation": matrix[index, match],
                "gain": least_squares_gain(known[index], stems[index]),
                "matches": match == index,
            }
        )
    channels_ok = True
    channel_rows = []
    for index in range(sources):
        same = _correlation(stems[index], known[index])
        swapped = _correlation(stems[index][::-1], known[index])
        if same is None or swapped is None or swapped > same:
            channels_ok = False
        channel_rows.append(
            {
                "source": source_order[index],
                "same_layout_correlation": same,
                "swapped_layout_correlation": swapped,
            }
        )
    return {
        "source_order": list(source_order),
        "correlation_matrix": matrix.tolist(),
        "per_source": per_source,
        "order_ok": bool(order_ok),
        "channel_layout_ok": bool(channels_ok),
        "channel_layout": channel_rows,
    }


def make_order_probe_signals(
    samples: int, sample_rate: int = 8000, amplitude: float = 0.08
) -> np.ndarray:
    """Four distinct stereo probe sources with asymmetric channel content."""

    if samples <= 0:
        raise ComparisonError("probe length must be positive")
    time = np.arange(samples, dtype=np.float64) / float(sample_rate)
    frequencies = (173.0, 251.0, 337.0, 449.0)
    probe = np.zeros((len(SOURCE_ORDER), 2, samples), dtype=np.float64)
    for index, frequency in enumerate(frequencies):
        envelope = 0.55 + 0.45 * np.sin(
            2.0 * np.pi * (0.7 + 0.11 * index) * time + 0.3 * index
        )
        left = amplitude * envelope * np.sin(2.0 * np.pi * frequency * time)
        right = (
            amplitude
            * envelope
            * (0.55 + 0.1 * index)
            * np.sin(2.0 * np.pi * (frequency * 1.013) * time + 0.2 * index)
        )
        probe[index, 0] = left
        probe[index, 1] = right
    return probe


def probe_source_order(
    separator: Callable[[np.ndarray], np.ndarray],
    window_samples: int,
    sample_rate: int = 8000,
    known_signals: np.ndarray | None = None,
) -> dict[str, Any]:
    known = (
        np.asarray(known_signals, dtype=np.float64)
        if known_signals is not None
        else make_order_probe_signals(window_samples, sample_rate)
    )
    if known.shape != (len(SOURCE_ORDER), 2, window_samples):
        raise ComparisonError(
            f"known probe signals must be {(len(SOURCE_ORDER), 2, window_samples)}, "
            f"got {known.shape}"
        )
    mixture = known.sum(axis=0)
    stems = np.asarray(separator(mixture))
    analysis = source_order_analysis(stems, known)
    permuted = stems[[1, 0, 2, 3]]
    permuted_analysis = source_order_analysis(permuted, known)
    return {
        "sample_rate": sample_rate,
        "samples": window_samples,
        "probe_sha256": sha256_array(known),
        "mixture_sha256": sha256_array(mixture),
        "estimated_sha256": sha256_array(stems),
        "analysis": analysis,
        "deliberately_permuted_output": {
            "permutation": [1, 0, 2, 3],
            "order_ok": permuted_analysis["order_ok"],
            "channel_layout_ok": permuted_analysis["channel_layout_ok"],
        },
    }


def compare_native_reference(
    native: np.ndarray,
    segmented: np.ndarray,
    source_order: Sequence[str] = SOURCE_ORDER,
) -> dict[str, Any]:
    native = np.asarray(native, dtype=np.float64)
    segmented = np.asarray(segmented, dtype=np.float64)
    if native.shape != segmented.shape:
        raise ComparisonError(
            f"native {native.shape} and segmented {segmented.shape} differ"
        )
    per_source = {}
    for index, name in enumerate(source_order):
        error = segmented[index] - native[index]
        per_source[name] = {
            "si_sdr": si_sdr(native[index], segmented[index]),
            "sdr": sdr(native[index], segmented[index]),
            "lsd_db": log_spectral_distance(native[index], segmented[index]),
            "max_abs_error": float(np.abs(error).max()),
            "rms_error": float(np.sqrt(np.mean(error**2))),
            "gain_segmented_vs_native": least_squares_gain(
                native[index], segmented[index]
            ),
        }
    return {
        "note": "Secondary diagnostic only: native-context graph versus segmented overlap-add.",
        "per_source": per_source,
        "max_abs_error": float(np.abs(segmented - native).max()),
    }


# ---------------------------------------------------------------------------
# Song metrics
# ---------------------------------------------------------------------------


def _best_lag(reference: np.ndarray, estimate: np.ndarray) -> int:
    """Cross-correlation lag; positive means reference is delayed."""

    n = min(reference.size, estimate.size)
    size = 1 << int(np.ceil(np.log2(max(2, 2 * n - 1))))
    cross = np.fft.irfft(
        np.fft.rfft(reference[:n], size) * np.conj(np.fft.rfft(estimate[:n], size)),
        size,
    )
    lags = np.concatenate([np.arange(0, n), np.arange(-(n - 1), 0)])
    values = np.concatenate([cross[:n], cross[-(n - 1) :]])
    return int(lags[int(np.argmax(values))])


def _alignment_slices(reference_size: int, estimate_size: int, lag: int) -> tuple[slice, slice]:
    n = min(reference_size, estimate_size)
    if lag > 0:
        return slice(lag, n), slice(0, n - lag)
    if lag < 0:
        return slice(0, n + lag), slice(-lag, n)
    return slice(0, n), slice(0, n)


def aligned_metrics(reference: np.ndarray, estimate: np.ndarray) -> dict[str, Any]:
    lag = _best_lag(reference, estimate)
    reference_slice, estimate_slice = _alignment_slices(
        reference.size, estimate.size, lag
    )
    return {
        "lag_samples": lag,
        "aligned_si_sdr": si_sdr(
            reference[reference_slice], estimate[estimate_slice]
        ),
    }


def clipping_stats(signals: dict[str, np.ndarray]) -> dict[str, Any]:
    result = {}
    for name, signal in signals.items():
        values = np.asarray(signal, dtype=np.float64)
        result[name] = {
            "peak_abs": float(np.abs(values).max()),
            "samples_abs_ge_1": int(np.count_nonzero(np.abs(values) >= 1.0)),
            "samples_abs_gt_1": int(np.count_nonzero(np.abs(values) > 1.0)),
        }
    return result


def seam_stats(stems: np.ndarray, plan: SegmentPlan, frame: int = 256) -> dict[str, Any]:
    values = np.asarray(stems, dtype=np.float64)
    if values.ndim != 3:
        raise ComparisonError("stems must be (sources, channels, samples)")
    seams = [start for start in plan.starts[1:] if 0 < start < plan.total]
    if not seams:
        return {"seams": 0, "max_step_ratio_db": None, "mean_step_ratio_db": None}
    ratios = []
    steps = []
    for seam in seams:
        low = max(1, seam - frame)
        high = min(plan.total, seam + frame)
        for source in range(values.shape[0]):
            for channel in range(values.shape[1]):
                signal = values[source, channel]
                step = abs(float(signal[seam] - signal[seam - 1]))
                local = float(np.median(np.abs(np.diff(signal[low:high]))))
                ratio = 20.0 * math.log10((step + _EPS) / (local + _EPS))
                ratios.append(ratio)
                steps.append(step)
    return {
        "seams": len(seams),
        "seam_starts": seams,
        "max_step_ratio_db": float(max(ratios)),
        "mean_step_ratio_db": float(np.mean(ratios)),
        "max_step_abs": float(max(steps)),
        "note": "Step at each segment boundary relative to the local median step.",
    }


def _trim(*signals: np.ndarray) -> list[np.ndarray]:
    length = min(signal.shape[-1] for signal in signals)
    return [signal[..., :length] for signal in signals]


def compute_song_metrics(
    mixture: np.ndarray,
    stems: np.ndarray,
    reference_drums: np.ndarray | None = None,
    plan: SegmentPlan | None = None,
    source_order: Sequence[str] = SOURCE_ORDER,
    sample_rate: int = 44100,
) -> dict[str, Any]:
    mixture = np.asarray(mixture, dtype=np.float32)
    stems = np.asarray(stems, dtype=np.float32)
    if mixture.ndim != 2:
        raise ComparisonError("mixture must be (channels, samples)")
    if stems.ndim != 3 or stems.shape[1] != mixture.shape[0]:
        raise ComparisonError("stems must be (sources, channels, samples)")
    if len(source_order) != stems.shape[0]:
        raise ComparisonError("source order length differs from stem count")
    length = min(mixture.shape[1], stems.shape[2])
    mixture = mixture[:, :length]
    stems = stems[:, :, :length]
    reconstruction = stems.sum(axis=0)
    error = reconstruction - mixture
    mixture_energy = float(np.dot(mixture.reshape(-1), mixture.reshape(-1)))
    error_energy = float(np.dot(error.reshape(-1), error.reshape(-1)))
    drums = stems[DRUMS_INDEX]
    backing_from_sources = stems[1:].sum(axis=0) if stems.shape[0] > 1 else np.zeros_like(drums)
    mixture_minus_drums = mixture - drums

    result: dict[str, Any] = {
        "duration_seconds": length / float(sample_rate),
        "samples": length,
        "source_order": list(source_order),
        "mixture_reconstruction": {
            "estimated_sum_vs_mixture_si_sdr": si_sdr(mixture, reconstruction),
            "gain_sum_vs_mixture": least_squares_gain(mixture, reconstruction),
            "rms_error": float(np.sqrt(np.mean(error**2))),
            "max_abs_error": float(np.abs(error).max()),
            "relative_error_db": (
                10.0 * math.log10(error_energy / mixture_energy)
                if mixture_energy > _EPS
                else None
            ),
        },
        "backing_from_other_sources": {
            "reference": "mixture - estimated drums",
            "estimate": "sum of non-drum estimated sources",
            "si_sdr": si_sdr(mixture_minus_drums, backing_from_sources),
            "sdr": sdr(mixture_minus_drums, backing_from_sources),
            "lsd_db": log_spectral_distance(mixture_minus_drums, backing_from_sources),
            "max_abs_error": float(
                np.abs(backing_from_sources - mixture_minus_drums).max()
            ),
        },
        "clipping": clipping_stats(
            {"mixture": mixture}
            | {name: stems[index] for index, name in enumerate(source_order)}
            | {"reconstruction": reconstruction}
        ),
    }
    if plan is not None:
        result["seams"] = seam_stats(stems, plan)
        result["segmentation"] = plan.to_dict()

    if reference_drums is not None:
        reference = np.asarray(reference_drums, dtype=np.float32)
        if reference.ndim != 2:
            raise ComparisonError("reference drums must be (channels, samples)")
        if reference.shape[0] != mixture.shape[0]:
            if reference.shape[0] == 1:
                reference = np.repeat(reference, mixture.shape[0], axis=0)
            else:
                raise ComparisonError(
                    f"reference has {reference.shape[0]} channels, mixture has "
                    f"{mixture.shape[0]}"
                )
        mixture, drums, reference, backing_estimate, drumless_estimate = _trim(
            mixture, drums, reference, backing_from_sources, mixture_minus_drums
        )
        reference_drumless = mixture - reference
        estimated = {"drums": drums, "drumless": drumless_estimate}
        truth = {"drums": reference, "drumless": reference_drumless}
        separation = evaluate_separation(estimated, truth)
        result["separation"] = separation.to_dict()
        result["separation"]["backing_from_other_sources"] = (
            evaluate_separation(
                {"drumless": backing_estimate}, truth
            ).to_dict()
        )
        mix_mono = mixture.mean(axis=0)
        drums_mono = drums.mean(axis=0)
        ref_mono = reference.mean(axis=0)
        lag = _best_lag(mix_mono, ref_mono)
        mix_slice, drum_slice = _alignment_slices(
            mix_mono.size, ref_mono.size, lag
        )
        aligned_reference_drumless = mix_mono[mix_slice] - ref_mono[drum_slice]
        aligned_estimated_drumless = (mix_mono - drums_mono)[mix_slice]
        aligned_drums = aligned_metrics(ref_mono, drums_mono)
        result["secondary"] = {
            "aligned": {
                "note": "Auxiliary mono alignment only; primary separation keeps the dataset alignment.",
                "mixture_vs_reference_drums_lag_samples": lag,
                "aligned_drums_si_sdr": aligned_drums["aligned_si_sdr"],
                "aligned_drumless_si_sdr": si_sdr(
                    aligned_reference_drumless, aligned_estimated_drumless
                ),
            },
            "mono": {},
        }
        mono = evaluate_separation(
            {"drums": drums_mono, "drumless": mix_mono - drums_mono},
            {"drums": ref_mono, "drumless": mix_mono - ref_mono},
        )
        result["secondary"]["mono"] = {
            "note": "Mono fold-down for comparison with the unchanged Open-Unmix MDB baseline.",
            "separation": mono.to_dict(),
        }
    return result


# ---------------------------------------------------------------------------
# Open-Unmix baseline join and winner selection
# ---------------------------------------------------------------------------


def load_openunmix_baseline(
    path: Path, expected_dataset_commit: str | None = None
) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ComparisonError(f"cannot read Open-Unmix baseline {path}: {error}") from error
    if payload.get("schema_version") != 1:
        raise ComparisonError("Open-Unmix baseline schema_version must be 1")
    if payload.get("kind") != "openunmix-mdb-quality":
        raise ComparisonError(
            f"unexpected Open-Unmix baseline kind {payload.get('kind')!r}"
        )
    configuration = payload.get("configuration", {})
    if configuration.get("targets") != ["drums"]:
        raise ComparisonError(
            "the comparison requires the unchanged drums-only Open-Unmix "
            f"baseline, got targets {configuration.get('targets')!r}"
        )
    if expected_dataset_commit and payload.get("dataset_commit") != expected_dataset_commit:
        raise ComparisonError(
            "Open-Unmix baseline dataset commit differs from the MDB manifest"
        )
    tracks = {}
    for entry in payload.get("tracks", []):
        track_id = entry.get("track")
        if not track_id or track_id in tracks:
            raise ComparisonError("Open-Unmix baseline has missing or duplicate tracks")
        tracks[track_id] = entry
    return {
        "sha256": sha256_file(path),
        "kind": payload["kind"],
        "dataset_commit": payload.get("dataset_commit"),
        "configuration": configuration,
        "tracks": tracks,
    }


_METRIC_KEYS = (
    "drums_si_sdr",
    "drumless_si_sdr",
    "residual_drums_db",
    "non_drum_damage_lsd_db",
)
_LOWER_IS_BETTER = {"residual_drums_db", "non_drum_damage_lsd_db"}


def join_openunmix(
    scnet_mono: dict[str, Any] | None, baseline_entry: dict[str, Any] | None
) -> dict[str, Any]:
    if baseline_entry is None:
        return {"status": "unmeasured", "reason": "no Open-Unmix entry for this track"}
    if scnet_mono is None:
        return {"status": "unmeasured", "reason": "no SCNet mono metrics for this track"}
    openunmix = baseline_entry.get("separation", {})
    scnet = scnet_mono
    deltas = {}
    for key in _METRIC_KEYS:
        left, right = scnet.get(key), openunmix.get(key)
        if left is None or right is None:
            deltas[key] = None
        else:
            deltas[key] = float(left) - float(right)
    return {
        "status": "ok",
        "scnet_mono": {key: scnet.get(key) for key in _METRIC_KEYS},
        "openunmix": {key: openunmix.get(key) for key in _METRIC_KEYS},
        "delta_scnet_minus_openunmix": deltas,
        "note": "Positive SI-SDR delta is better; negative residual/LSD delta is better.",
    }


def select_winner(
    songs: Sequence[dict[str, Any]], complete: bool
) -> dict[str, Any]:
    if not complete:
        return {
            "declared": False,
            "reason": "incomplete run: at least one requested component did not complete",
        }
    scnet_values = []
    openunmix_values = []
    for song in songs:
        joined = song.get("openunmix_comparison", {})
        if joined.get("status") != "ok":
            return {
                "declared": False,
                "reason": f"no Open-Unmix comparison for {song.get('track_id')}",
            }
        scnet = joined["scnet_mono"]["drums_si_sdr"]
        openunmix = joined["openunmix"]["drums_si_sdr"]
        if scnet is None or openunmix is None:
            return {
                "declared": False,
                "reason": f"missing drums SI-SDR for {song.get('track_id')}",
            }
        scnet_values.append(float(scnet))
        openunmix_values.append(float(openunmix))
    if not scnet_values:
        return {"declared": False, "reason": "no scored songs"}
    scnet_mean = float(np.mean(scnet_values))
    openunmix_mean = float(np.mean(openunmix_values))
    if abs(scnet_mean - openunmix_mean) <= 1e-6:
        model = "tie"
    elif scnet_mean > openunmix_mean:
        model = "scnet"
    else:
        model = "openunmix"
    return {
        "declared": True,
        "primary_metric": "mono drums SI-SDR (mean over complete songs)",
        "model": model,
        "scores": {"scnet": scnet_mean, "openunmix": openunmix_mean},
        "tracks": len(scnet_values),
    }


def aggregate_songs(songs: Sequence[dict[str, Any]]) -> dict[str, Any]:
    def mean(values: Iterable[Any]) -> float | None:
        numbers = [float(value) for value in values if value is not None]
        return float(np.mean(numbers)) if numbers else None

    scnet = {
        "drums_si_sdr": mean(
            (song.get("separation") or {}).get("drums_si_sdr") for song in songs
        ),
        "drumless_si_sdr": mean(
            (song.get("separation") or {}).get("drumless_si_sdr") for song in songs
        ),
        "residual_drums_db": mean(
            (song.get("separation") or {}).get("residual_drums_db") for song in songs
        ),
        "non_drum_damage_lsd_db": mean(
            (song.get("separation") or {}).get("non_drum_damage_lsd_db")
            for song in songs
        ),
        "mixture_reconstruction_relative_error_db": mean(
            (song.get("mixture_reconstruction") or {}).get("relative_error_db")
            for song in songs
        ),
        "seam_max_step_ratio_db": mean(
            (song.get("seams") or {}).get("max_step_ratio_db") for song in songs
        ),
    }
    openunmix = {
        key: mean(
            ((song.get("openunmix_comparison") or {}).get("openunmix") or {}).get(
                key
            )
            for song in songs
        )
        for key in _METRIC_KEYS
    }
    return {
        "tracks_total": len(songs),
        "tracks_ok": sum(1 for song in songs if song.get("status") == "ok"),
        "tracks_runtime_failure": sum(
            1 for song in songs if song.get("status") == "runtime_failure"
        ),
        "tracks_unmeasured": sum(
            1 for song in songs if song.get("status") == "unmeasured"
        ),
        "scnet_stereo_primary": scnet,
        "openunmix_drums_only_mono": openunmix,
        "note": "SCNet aggregate is stereo primary; Open-Unmix is the recorded mono baseline.",
    }


# ---------------------------------------------------------------------------
# Report schema
# ---------------------------------------------------------------------------


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ComparisonError(f"report schema: {message}")


def validate_report(report: dict[str, Any]) -> None:
    _require(report.get("schema_version") == SCHEMA_VERSION, "schema_version must be 1")
    _require(report.get("kind") == REPORT_KIND, f"kind must be {REPORT_KIND}")
    for key in ("configuration", "inputs", "songs", "aggregate", "winner", "complete"):
        _require(key in report, f"missing {key}")
    songs = report["songs"]
    _require(isinstance(songs, list), "songs must be a list")
    seen = set()
    for index, song in enumerate(songs):
        _require(isinstance(song, dict), f"songs[{index}] must be an object")
        track_id = song.get("track_id")
        _require(bool(track_id), f"songs[{index}].track_id is required")
        _require(track_id not in seen, f"duplicate track {track_id}")
        seen.add(track_id)
        status = song.get("status")
        _require(status in _ALLOWED_STATUSES, f"{track_id}: invalid status {status}")
        failure = song.get("failure")
        if status == "runtime_failure":
            _require(isinstance(failure, dict), f"{track_id}: runtime failure needs details")
            _require(failure.get("kind") == "runtime", f"{track_id}: failure kind must be runtime")
        else:
            _require(failure is None, f"{track_id}: only runtime failures carry failure details")
        hashes = song.get("input_hashes", {})
        _require(isinstance(hashes, dict), f"{track_id}: input_hashes must be an object")
        for role, digest in hashes.items():
            _require(
                isinstance(digest, str) and _SHA256_RE.match(digest) is not None,
                f"{track_id}: invalid {role} hash",
            )
        if status == "ok":
            _require(
                song.get("segmentation", {}).get("output_samples")
                == song.get("samples"),
                f"{track_id}: output length must equal the input length",
            )
    complete = report["complete"]
    _require(isinstance(complete, bool), "complete must be a boolean")
    _require(
        complete == all(song.get("status") == "ok" for song in songs),
        "complete must be true only when every song is ok",
    )
    winner = report["winner"]
    _require(isinstance(winner, dict), "winner must be an object")
    if winner.get("declared"):
        _require(complete, "an incomplete run cannot declare a winner")
    input_songs = report["inputs"].get("songs")
    _require(isinstance(input_songs, dict), "inputs.songs must be an object")
    for song in songs:
        track_id = song["track_id"]
        _require(track_id in input_songs, f"inputs.songs is missing {track_id}")
        _require(
            input_songs[track_id] == song.get("input_hashes"),
            f"input hashes differ for {track_id}",
        )


# ---------------------------------------------------------------------------
# ONNX separator
# ---------------------------------------------------------------------------


class OnnxSeparator:
    """A fixed-length ONNX graph with an explicit window contract."""

    def __init__(
        self,
        path: Path,
        expected_window: int,
        source_order: Sequence[str] = SOURCE_ORDER,
        channels: int = 2,
        input_name: str | None = None,
        output_name: str | None = None,
    ) -> None:
        import onnxruntime  # noqa: PLC0415

        if not Path(path).is_file():
            raise ComparisonError(f"ONNX model not found: {path}")
        self.path = Path(path)
        self.window = int(expected_window)
        self.source_order = tuple(source_order)
        self.channels = int(channels)
        self.session = onnxruntime.InferenceSession(
            str(path), providers=["CPUExecutionProvider"]
        )
        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ComparisonError("the SCNet graph must have one input and one output")
        self.input_name = input_name or inputs[0].name
        self.output_name = output_name or outputs[0].name
        shape = list(inputs[0].shape)
        if (
            len(shape) != 3
            or not isinstance(shape[-1], int)
            or shape[-1] != self.window
        ):
            raise ComparisonError(
                f"graph input {shape} does not match the fixed window {self.window}"
            )

    def __call__(self, segment: np.ndarray) -> np.ndarray:
        segment = np.asarray(segment, dtype=np.float32)
        if segment.ndim != 2 or segment.shape[0] != self.channels:
            raise ComparisonError(f"unexpected segment shape {segment.shape}")
        fixed_window_guard(self.window, segment.shape[1])
        output = self.session.run(
            None, {self.input_name: segment[None, :, :]}
        )[0]
        expected = (
            1,
            len(self.source_order),
            self.channels,
            self.window,
        )
        if tuple(output.shape) != expected:
            raise ComparisonError(
                f"graph output {output.shape} != expected {expected}"
            )
        if not np.all(np.isfinite(output)):
            raise ComparisonError("graph output contains non-finite values")
        return output[0]

    def run_native(self, samples: np.ndarray) -> np.ndarray:
        samples = np.asarray(samples, dtype=np.float32)
        if samples.shape[-1] != self.window:
            raise ComparisonError(
                f"native-context graph is {self.window} samples, song is "
                f"{samples.shape[-1]}; export it for this song length"
            )
        output = self.session.run(None, {self.input_name: samples[None]})[0]
        expected = (
            1,
            len(self.source_order),
            self.channels,
            self.window,
        )
        if tuple(output.shape) != expected:
            raise ComparisonError(
                f"native graph output {output.shape} != expected {expected}"
            )
        return output[0]


# ---------------------------------------------------------------------------
# Report assembly
# ---------------------------------------------------------------------------


def build_report(
    configuration: dict[str, Any],
    inputs: dict[str, Any],
    songs: list[dict[str, Any]],
) -> dict[str, Any]:
    complete = all(song.get("status") == "ok" for song in songs)
    report = {
        "schema_version": SCHEMA_VERSION,
        "kind": REPORT_KIND,
        "configuration": configuration,
        "inputs": inputs,
        "songs": songs,
        "complete": complete,
        "aggregate": aggregate_songs(songs),
        "winner": select_winner(songs, complete),
        "limitations": [
            "One deterministic run per input; no confidence interval or listening test.",
            "The synthetic fixture validates the harness, not SCNet separation quality.",
            "Native-context comparison is secondary and requires a graph exported for the song length.",
            "MDB Drums is gated, non-commercial research data; no audio is committed.",
            "Open-Unmix values are the recorded drums-only baseline, not a rerun in this task.",
        ],
    }
    validate_report(report)
    return report


# ---------------------------------------------------------------------------
# Deterministic fixture
# ---------------------------------------------------------------------------


def make_fixture_song(
    total_samples: int = 5000,
    window: int = 2048,
    sample_rate: int = 8000,
) -> dict[str, Any]:
    """Deterministic additive stereo song with drums and a backing bus."""

    time = np.arange(total_samples, dtype=np.float64) / float(sample_rate)
    drums = np.zeros((2, total_samples), dtype=np.float64)
    backing = np.zeros((2, total_samples), dtype=np.float64)
    for index, onset in enumerate((0.05, 0.3, 0.55)):
        start = int(onset * sample_rate)
        length = min(int(0.08 * sample_rate), total_samples - start)
        if length <= 0:
            continue
        t = np.arange(length) / float(sample_rate)
        envelope = np.exp(-t * 40.0)
        hit = np.sin(2.0 * np.pi * (90.0 + 20.0 * index) * t) * envelope
        drums[0, start : start + length] += 0.5 * hit
        drums[1, start : start + length] += 0.35 * hit
    backing[0] = 0.18 * np.sin(2.0 * np.pi * 220.0 * time)
    backing[1] = 0.14 * np.sin(2.0 * np.pi * 330.0 * time + 0.4)
    backing[0] += 0.05 * np.sin(2.0 * np.pi * 55.0 * time)
    backing[1] += 0.04 * np.sin(2.0 * np.pi * 55.0 * time)
    mixture = (drums + backing).astype(np.float32)
    sources = np.stack(
        [drums, backing * 0.6, backing * 0.4, np.zeros_like(backing)]
    ).astype(np.float32)
    return {
        "sample_rate": sample_rate,
        "window": window,
        "mixture": mixture,
        "reference_drums": drums.astype(np.float32),
        "sources": sources,
        "true_backing": backing.astype(np.float32),
    }


def fixture_report() -> dict[str, Any]:
    fixture = make_fixture_song()
    mixture = fixture["mixture"]
    window = fixture["window"]
    plan = plan_segments(mixture.shape[1], window, window // 2)

    def fixture_separator(segment: np.ndarray) -> np.ndarray:
        # Deterministic, context-free stand-in with four labelled sources.
        return np.stack(
            [
                segment * 0.5,
                segment * 0.25,
                segment * 0.15,
                segment * 0.10,
            ]
        )

    result = segmented_separate(fixture_separator, mixture, window, window // 2)
    probe_known = make_order_probe_signals(window, fixture["sample_rate"])
    order = probe_source_order(
        lambda segment: 1.3 * probe_known,
        window,
        fixture["sample_rate"],
        known_signals=probe_known,
    )

    def native_separator(samples: np.ndarray) -> np.ndarray:
        # Deliberately context-dependent: each channel gets a slow gain ramp.
        ramp = 1.0 + 0.25 * np.linspace(0.0, 1.0, samples.shape[-1])
        return np.stack([samples * ramp for _ in range(4)])

    native = native_separator(mixture)
    metrics = compute_song_metrics(
        mixture,
        result.stems,
        fixture["reference_drums"],
        result.plan,
        sample_rate=fixture["sample_rate"],
    )
    song = {
        "track_id": "fixture",
        "status": "ok",
        "failure": None,
        "samples": int(mixture.shape[1]),
        "duration_seconds": mixture.shape[1] / fixture["sample_rate"],
        "input_hashes": {
            "mixture": sha256_array(mixture),
            "reference_drums": sha256_array(fixture["reference_drums"]),
            "sources": sha256_array(fixture["sources"]),
        },
        "segmentation": result.to_dict(),
        "source_order": order,
        "native_context": compare_native_reference(native, result.stems),
        "mixture_reconstruction": metrics["mixture_reconstruction"],
        "backing_from_other_sources": metrics["backing_from_other_sources"],
        "separation": metrics["separation"],
        "secondary": metrics["secondary"],
        "clipping": metrics["clipping"],
        "seams": metrics["seams"],
        "openunmix_comparison": {
            "status": "unmeasured",
            "reason": "the deterministic fixture does not run Open-Unmix",
        },
    }
    configuration = {
        "mode": "fixture",
        "sample_rate": fixture["sample_rate"],
        "window_samples": window,
        "hop_samples": window // 2,
        "source_order": list(SOURCE_ORDER),
        "model_sha256": None,
        "openunmix_baseline_sha256": None,
        "note": "Deterministic synthetic fixture; no model weights or audio files.",
    }
    inputs = {
        "model": None,
        "openunmix_baseline": None,
        "songs": {song["track_id"]: song["input_hashes"]},
    }
    return build_report(configuration, inputs, [song])


# ---------------------------------------------------------------------------
# MDB run
# ---------------------------------------------------------------------------


def _track_hashes(track) -> dict[str, str]:
    hashes = {}
    for role in ("mixture", "drums"):
        path = track.path(role)
        hashes[role] = sha256_file(path)
    return hashes


def run_mdb(args: argparse.Namespace) -> dict[str, Any]:
    metadata = load_metadata(args.metadata)
    source_order = configured_source_order(metadata)
    window = model_window_samples(metadata)
    if args.hop_samples <= 0 or args.hop_samples > window:
        raise ComparisonError("--hop-samples must be in (0, window]")
    manifest = Manifest.load(args.manifest, root=args.root)
    wanted = set(args.track or [])
    tracks = [
        track
        for track in manifest.tracks
        if not wanted or track.track_id in wanted
    ]
    missing = wanted - {track.track_id for track in tracks}
    if missing:
        raise ComparisonError(f"tracks not in manifest: {sorted(missing)}")
    if not tracks:
        raise ComparisonError("no tracks selected")

    model_path = Path(args.model)
    model_hash = sha256_file(model_path)
    separator = OnnxSeparator(
        model_path,
        expected_window=window,
        source_order=source_order,
        input_name=metadata["export"]["input_name"],
        output_name=metadata["export"]["output_name"],
    )
    native_path = Path(args.native_model) if args.native_model else None
    native_hash = sha256_file(native_path) if native_path else None

    baseline = None
    if args.openunmix_baseline:
        baseline = load_openunmix_baseline(
            Path(args.openunmix_baseline), manifest_payload_commit(args.manifest)
        )

    songs: list[dict[str, Any]] = []
    for track in tracks:
        hashes: dict[str, str] = {}
        try:
            track.verify()
            mixture = load_wav(track.path("mixture"))
            reference = load_wav(track.path("drums"))
            if mixture.sample_rate != metadata["export"]["sample_rate"]:
                raise ComparisonError(
                    f"{track.track_id}: {mixture.sample_rate} Hz input, model "
                    f"expects {metadata['export']['sample_rate']} Hz"
                )
            if mixture.channels != 2:
                raise ComparisonError(
                    f"{track.track_id}: expected stereo mixture, got {mixture.channels}"
                )
            hashes = _track_hashes(track)
            result = segmented_separate(
                separator, mixture.samples, window, args.hop_samples
            )
            metrics = compute_song_metrics(
                mixture.samples,
                result.stems,
                reference.samples,
                result.plan,
                source_order,
            )
            mono = (
                metrics.get("secondary", {})
                .get("mono", {})
                .get("separation")
            )
            baseline_entry = (
                baseline["tracks"].get(track.track_id) if baseline else None
            )
            joined = join_openunmix(mono, baseline_entry)
            song: dict[str, Any] = {
                "track_id": track.track_id,
                "status": "ok",
                "failure": None,
                "samples": int(mixture.frames),
                "duration_seconds": mixture.duration,
                "sample_rate": mixture.sample_rate,
                "input_hashes": hashes,
                "segmentation": result.to_dict(),
                "mixture_reconstruction": metrics["mixture_reconstruction"],
                "backing_from_other_sources": metrics["backing_from_other_sources"],
                "separation": metrics.get("separation"),
                "secondary": metrics.get("secondary"),
                "clipping": metrics["clipping"],
                "seams": metrics["seams"],
                "openunmix_comparison": joined,
            }
            if native_path is not None:
                try:
                    native = OnnxSeparator(
                        native_path,
                        expected_window=mixture.frames,
                        source_order=source_order,
                        input_name=metadata["export"]["input_name"],
                        output_name=metadata["export"]["output_name"],
                    )
                    native_stems = native.run_native(mixture.samples)
                    song["native_context"] = {
                        "status": "ok",
                        "comparison": compare_native_reference(
                            native_stems, result.stems, source_order
                        ),
                    }
                except Exception as error:  # noqa: BLE001 - recorded, not hidden
                    song["native_context"] = {
                        "status": "runtime_failure",
                        "failure": {
                            "kind": "runtime",
                            "type": type(error).__name__,
                            "message": str(error),
                        },
                    }
                    song["status"] = "unmeasured"
            songs.append(song)
        except Exception as error:  # noqa: BLE001 - a runtime failure is evidence
            songs.append(
                {
                    "track_id": track.track_id,
                    "status": "runtime_failure",
                    "failure": {
                        "kind": "runtime",
                        "type": type(error).__name__,
                        "message": str(error),
                    },
                    "input_hashes": hashes,
                    "samples": 0,
                    "duration_seconds": None,
                    "segmentation": {"output_samples": 0},
                }
            )
    if any(song.get("status") != "ok" for song in songs):
        # A native-context failure is recorded as unmeasured; keep it incomplete.
        pass
    try:
        order_probe = probe_source_order(
            separator, window, metadata["export"]["sample_rate"]
        )
    except Exception as error:  # noqa: BLE001 - diagnostic evidence, not hidden
        order_probe = {
            "status": "runtime_failure",
            "failure": {
                "kind": "runtime",
                "type": type(error).__name__,
                "message": str(error),
            },
        }
    configuration = {
        "mode": "mdb",
        "dataset_commit": manifest_payload_commit(args.manifest),
        "source_order_probe": order_probe,
        "sample_rate": metadata["export"]["sample_rate"],
        "window_samples": window,
        "hop_samples": args.hop_samples,
        "source_order": list(source_order),
        "model_sha256": model_hash,
        "native_model_sha256": native_hash,
        "openunmix_baseline_sha256": baseline["sha256"] if baseline else None,
        "openunmix_configuration": baseline["configuration"] if baseline else None,
        "tracks_requested": len(tracks),
    }
    inputs = {
        "model": {"sha256": model_hash},
        "native_model": {"sha256": native_hash} if native_hash else None,
        "openunmix_baseline": (
            {"sha256": baseline["sha256"]} if baseline else None
        ),
        "songs": {
            song["track_id"]: song.get("input_hashes", {}) for song in songs
        },
    }
    return build_report(configuration, inputs, songs)


def manifest_payload_commit(path: Path | str) -> str | None:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload.get("dataset_commit")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    fixture = sub.add_parser("fixture", help="write the deterministic CI fixture")
    fixture.add_argument("--json-out", type=Path, required=True)

    mdb = sub.add_parser("mdb", help="run the pinned MDB-11 comparison")
    mdb.add_argument("--manifest", type=Path, required=True)
    mdb.add_argument("--root", type=Path, required=True)
    mdb.add_argument("--model", type=Path, required=True)
    mdb.add_argument("--native-model", type=Path)
    mdb.add_argument("--openunmix-baseline", type=Path)
    mdb.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    mdb.add_argument("--track", action="append", default=[])
    mdb.add_argument("--hop-samples", type=int, default=132300 // 2)
    mdb.add_argument("--json-out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.command == "fixture":
        report = fixture_report()
    else:
        report = run_mdb(args)
    dump_report(report, args.json_out)
    print(
        json.dumps(
            {
                "json_out": str(args.json_out),
                "complete": report["complete"],
                "winner": report["winner"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ComparisonError as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1)
