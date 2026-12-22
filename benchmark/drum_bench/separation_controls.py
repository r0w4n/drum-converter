"""Ground-truth controls for the separation metrics.

The benchmark's separation metrics are only meaningful if they reward a
genuinely correct backing and reject plausible impostors. This module builds a
deterministic stereo fixture whose drum and non-drum buses are known exactly,
sums them into a mixture, and scores a fixed set of estimates:

* the original mixture (nothing separated);
* the true backing and the true drums;
* silence (an all-zero estimate);
* drums left in the backing but delayed;
* a 1.1x over-subtraction;
* a backing whose bass has been removed;
* a backing with anti-phase channel damage;
* a backing with a single-sample seam click.

Every case reports the existing benchmark metrics unchanged under
``benchmark_metrics`` (so prior metric keys are preserved) plus explicit
control values: raw-drums and backing SI-SDR, residual projection, non-drum
spectral distance, peak/clipping, seam step and channel damage. A mono
fold-down is reported alongside the stereo result because a fold-down can hide
channel damage.

Zero-denominator cases are explicit: a silent reference or estimate is
reported as ``None`` with a reason and ``zero_denominator: true`` rather than a
fabricated number. Time-aligned numbers are auxiliary only and never drive an
assertion.

The generator is seeded and deterministic; it records its parameters and the
identities it guarantees (for example ``mixture == drums + backing`` exactly).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import Any, Mapping, Sequence

import numpy as np

from .metrics import (
    SeparationMetrics,
    evaluate_separation,
    log_spectral_distance,
    residual_drum_energy_db,
    si_sdr,
)

CONTROL_SCHEMA_VERSION = 1
CONTROL_NAME = "dc07-additive-ground-truth"

# BLAS reductions (dot products) can reorder with the CPU or thread count and
# move the last bits of a float. The report keeps six decimals so the committed
# copy and a fresh run stay exactly comparable on any machine without weakening
# an assertion: every meaningful metric difference is far above this precision.
REPORT_DECIMALS = 6

DEFAULT_SEED = 20261222
SAMPLE_RATE = 22050
DURATION_SECONDS = 4.0

BASS_HZ = 55.0
HARMONIC_HZ = 110.0
SHARED_TRANSIENT_HZ = 180.0
SHARED_TRANSIENT_TIME = 1.30
IMPULSE_TIMES = (0.20, 0.55, 0.90, 1.30, 1.70, 2.15, 2.60, 3.05, 3.40)
IMPULSE_HZ = (70.0, 180.0, 260.0, 420.0, 640.0, 900.0, 120.0, 300.0, 520.0)
SILENCE_START = 2.80
SILENCE_END = 3.00
SEAM_TIME = 1.00
DELAY_SAMPLES = 211
OVER_SUBTRACTION_GAIN = 1.1

# Control thresholds. These are fixture guards, not product gates.
RESIDUAL_PASS_DB = -12.0
BACKING_SI_SDR_PASS_DB = 40.0
MONO_CONCEALMENT_MARGIN_DB = 20.0
SEAM_DAMAGE_DB = 20.0

_EPS = 1e-12


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------


def _flatten(signal: np.ndarray) -> np.ndarray:
    return np.asarray(signal, dtype=np.float64).reshape(-1)


def _energy(signal: np.ndarray) -> float:
    flat = _flatten(signal)
    return float(np.dot(flat, flat))


def explicit_si_sdr(
    reference: np.ndarray, estimate: np.ndarray
) -> tuple[float | None, str | None]:
    """SI-SDR that refuses a zero denominator instead of returning a number.

    The existing :func:`drum_bench.metrics.si_sdr` returns ``None`` for a silent
    reference but ``+inf`` for a silent estimate, because both the target and
    the noise energy are zero. A control must not treat silence as perfect
    separation, so either silent side is reported as unscored here.
    """

    reference_flat = _flatten(reference)
    estimate_flat = _flatten(estimate)
    if reference_flat.shape != estimate_flat.shape:
        raise ValueError(
            f"shape mismatch: {reference_flat.shape} vs {estimate_flat.shape}"
        )
    if _energy(reference_flat) <= _EPS:
        return None, "silent reference (zero denominator)"
    if _energy(estimate_flat) <= _EPS:
        return None, "silent estimate (zero denominator)"
    return si_sdr(reference_flat, estimate_flat), None


def json_safe(value: Any) -> Any:
    """Convert ``inf``/``-inf``/``nan`` and NumPy scalars to strict JSON values."""

    if isinstance(value, Mapping):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, float):
        if math.isnan(value):
            return None
        if math.isinf(value):
            return "inf" if value > 0 else "-inf"
        return value
    return value


def _round_floats(value: Any, decimals: int = REPORT_DECIMALS) -> Any:
    """Round every float in a JSON-safe tree to a stable decimal precision."""

    if isinstance(value, Mapping):
        return {str(key): _round_floats(item, decimals) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_floats(item, decimals) for item in value]
    if isinstance(value, float):
        rounded = round(value, decimals)
        return 0.0 if rounded == 0.0 else rounded
    return value


def _numeric(value: Any) -> float | None:
    """Inverse of :func:`json_safe` for comparison (``None`` stays missing)."""

    if value == "inf":
        return math.inf
    if value == "-inf":
        return -math.inf
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return None


def _difference(left: Any, right: Any) -> float | None:
    left_value = _numeric(left)
    right_value = _numeric(right)
    if left_value is None or right_value is None:
        return None
    result = left_value - right_value
    return None if math.isnan(result) else result


# ---------------------------------------------------------------------------
# Deterministic fixture generation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ControlMix:
    """A stereo mixture whose drum and non-drum buses are known exactly."""

    sample_rate: int
    seed: int
    drums: np.ndarray
    backing: np.ndarray
    parameters: dict[str, Any]
    identities: dict[str, Any]

    @property
    def mixture(self) -> np.ndarray:
        return self.drums + self.backing

    @property
    def frames(self) -> int:
        return int(self.drums.shape[1])


def _decaying_burst(
    frequency: float, length: int, sample_rate: int, decay_seconds: float
) -> np.ndarray:
    index = np.arange(length, dtype=np.float64)
    envelope = np.exp(-index / (decay_seconds * sample_rate))
    return envelope * np.sin(2.0 * np.pi * frequency * index / sample_rate)


def generate_control_mix(
    seed: int = DEFAULT_SEED,
    sample_rate: int = SAMPLE_RATE,
    duration: float = DURATION_SECONDS,
) -> ControlMix:
    """Build the additive stereo fixture with impulses, bass, shared content.

    The two buses deliberately share a transient frequency and have asymmetric
    channels, quiet tails and an exact silent gap.
    """

    frames = int(round(duration * sample_rate))
    time = np.arange(frames, dtype=np.float64) / sample_rate
    rng = np.random.default_rng(seed)

    drums = np.zeros((2, frames), dtype=np.float64)
    backing = np.zeros((2, frames), dtype=np.float64)
    burst_length = int(round(0.08 * sample_rate))

    for index, (onset, frequency) in enumerate(zip(IMPULSE_TIMES, IMPULSE_HZ)):
        start = int(round(onset * sample_rate))
        stop = min(frames, start + burst_length)
        if start >= frames:
            continue
        burst = _decaying_burst(frequency, stop - start, sample_rate, 0.012)
        # Channel asymmetry: different amplitude and polarity per channel.
        left_gain = 0.38 + 0.04 * math.sin(index)
        right_gain = 0.30 + 0.05 * math.cos(index)
        drums[0, start:stop] += left_gain * burst
        drums[1, start:stop] += right_gain * burst
        if index % 3 == 1:
            noise = rng.standard_normal(stop - start) * np.exp(
                -np.arange(stop - start) / (0.006 * sample_rate)
            )
            drums[1, start:stop] += 0.10 * noise

    # Sustained bass plus a harmonic, with deliberate channel asymmetry.
    tremolo = 0.8 + 0.2 * np.sin(2.0 * np.pi * 0.5 * time)
    bass = 0.20 * np.sin(2.0 * np.pi * BASS_HZ * time)
    harmonic = 0.08 * np.sin(2.0 * np.pi * HARMONIC_HZ * time + 0.3)
    backing[0] += (bass + harmonic) * tremolo
    backing[1] += (0.85 * bass + 0.05 * np.sin(2.0 * np.pi * 220.0 * time)) * tremolo

    # A shared transient frequency appears in both buses at the same instant.
    shared_start = int(round(SHARED_TRANSIENT_TIME * sample_rate))
    shared_stop = min(frames, shared_start + burst_length)
    shared = _decaying_burst(
        SHARED_TRANSIENT_HZ, shared_stop - shared_start, sample_rate, 0.015
    )
    drums[:, shared_start:shared_stop] += 0.12 * shared
    backing[:, shared_start:shared_stop] += 0.18 * shared

    # Quiet tail after the last event: fade the musical buses out, then leave a
    # low-level noise tail, followed by an exact silent gap.
    tail_start = int(round(3.55 * sample_rate))
    tail_fade = np.ones(frames, dtype=np.float64)
    fade_length = int(round(0.20 * sample_rate))
    fade_stop = min(frames, tail_start + fade_length)
    tail_fade[tail_start:fade_stop] = 0.5 * (
        1.0 + np.cos(np.linspace(0.0, math.pi, fade_stop - tail_start))
    )
    tail_fade[fade_stop:] = 0.0
    drums *= tail_fade
    backing *= tail_fade
    quiet_start = min(frames, tail_start + fade_length)
    tail = rng.standard_normal(frames - quiet_start) * 1e-4
    backing[:, quiet_start:] += tail
    backing[:, quiet_start:] += np.roll(tail, 7) * 0.5
    silence = np.ones(frames, dtype=np.float64)
    gap_start = int(round(SILENCE_START * sample_rate))
    gap_stop = int(round(SILENCE_END * sample_rate))
    fade = int(round(0.005 * sample_rate))
    silence[gap_start:gap_stop] = 0.0
    for offset in range(fade):
        weight = 0.5 * (1.0 + math.cos(math.pi * (offset + 1) / (fade + 1)))
        silence[gap_start - fade + offset] *= weight
        silence[gap_stop + offset] *= weight
    drums *= silence
    backing *= silence

    mixture = drums + backing
    parameters: dict[str, Any] = {
        "seed": seed,
        "sample_rate": sample_rate,
        "duration_seconds": duration,
        "frames": frames,
        "impulse_times_seconds": list(IMPULSE_TIMES),
        "impulse_frequencies_hz": list(IMPULSE_HZ),
        "bass_hz": BASS_HZ,
        "harmonic_hz": HARMONIC_HZ,
        "shared_transient_hz": SHARED_TRANSIENT_HZ,
        "shared_transient_time_seconds": SHARED_TRANSIENT_TIME,
        "silence_seconds": [SILENCE_START, SILENCE_END],
        "seam_time_seconds": SEAM_TIME,
        "delay_samples": DELAY_SAMPLES,
        "over_subtraction_gain": OVER_SUBTRACTION_GAIN,
        "channel_asymmetry": "drums and bass gains differ per channel",
    }
    identities: dict[str, Any] = {
        "mixture_equals_drums_plus_backing": True,
        "mixture_identity_max_abs_error": float(
            np.max(np.abs(mixture - (drums + backing)))
        ),
        "drums_energy": _energy(drums),
        "backing_energy": _energy(backing),
        "mixture_energy": _energy(mixture),
        "drums_channels_differ": bool(
            np.max(np.abs(drums[0] - drums[1])) > 0.0
        ),
        "backing_channels_differ": bool(
            np.max(np.abs(backing[0] - backing[1])) > 0.0
        ),
        "silent_gap_exact_zero": bool(
            np.all(drums[:, gap_start + fade : gap_stop - fade] == 0.0)
            and np.all(backing[:, gap_start + fade : gap_stop - fade] == 0.0)
        ),
        "quiet_tail_peak": float(np.max(np.abs(backing[:, quiet_start:]))),
        "parameter_sha256": _parameters_digest(parameters),
    }
    return ControlMix(
        sample_rate=sample_rate,
        seed=seed,
        drums=drums,
        backing=backing,
        parameters=parameters,
        identities=identities,
    )


def _parameters_digest(parameters: Mapping[str, Any]) -> str:
    import hashlib

    payload = json.dumps(json_safe(dict(parameters)), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Estimates under test
# ---------------------------------------------------------------------------


@dataclass
class ControlCase:
    name: str
    description: str
    drums_estimate: np.ndarray
    backing_estimate: np.ndarray
    auxiliary: dict[str, Any] = field(default_factory=dict)


def _shift(signal: np.ndarray, samples: int) -> np.ndarray:
    shifted = np.zeros_like(signal)
    if samples == 0:
        return signal.copy()
    if abs(samples) >= signal.shape[1]:
        return shifted
    if samples > 0:
        shifted[:, samples:] = signal[:, :-samples]
    else:
        shifted[:, :samples] = signal[:, -samples:]
    return shifted


def _low_frequency_component(
    signal: np.ndarray, cutoff_hz: float, sample_rate: int
) -> np.ndarray:
    frames = signal.shape[1]
    frequencies = np.fft.rfftfreq(frames, d=1.0 / sample_rate)
    spectrum = np.fft.rfft(signal, axis=1)
    spectrum[:, frequencies >= cutoff_hz] = 0.0
    return np.fft.irfft(spectrum, n=frames, axis=1)


def build_cases(control: ControlMix) -> list[ControlCase]:
    """The fixed estimate set, including the impostors a single metric misses."""

    drums = control.drums
    backing = control.backing
    mixture = control.mixture
    zeros = np.zeros_like(backing)
    delayed = _shift(drums, DELAY_SAMPLES)
    frames = control.frames
    seam = int(round(SEAM_TIME * control.sample_rate))
    time = np.arange(frames, dtype=np.float64) / control.sample_rate

    damaged_bass = backing - 0.8 * _low_frequency_component(
        backing, 200.0, control.sample_rate
    )

    anti_phase = (
        0.20
        * np.sin(2.0 * np.pi * 300.0 * time)
        * np.exp(-np.abs(time - 1.6) / 0.8)
    )
    channel_damaged = backing.copy()
    channel_damaged[0] += anti_phase
    channel_damaged[1] -= anti_phase

    seam_clicked = backing.copy()
    if 0 < seam < frames:
        seam_clicked[:, seam] += 0.5

    return [
        ControlCase(
            "original_mix",
            "No separation: both estimates are the mixture.",
            mixture,
            mixture,
        ),
        ControlCase(
            "true_backing",
            "Oracle separation: the exact drum and backing buses.",
            drums,
            backing,
        ),
        ControlCase(
            "silence",
            "All-zero estimate: a zero denominator, never a perfect score.",
            zeros,
            zeros,
        ),
        ControlCase(
            "delayed_drums",
            "Drums remain in the backing but shifted in time.",
            delayed,
            backing + delayed,
            auxiliary={
                "note": (
                    "auxiliary only: the drums estimate is shifted back by the "
                    "known delay before scoring; it never decides an assertion"
                ),
                "unaligned_drums_si_sdr": explicit_si_sdr(drums, delayed)[0],
                "time_aligned_drums_si_sdr": explicit_si_sdr(
                    drums, _shift(delayed, -DELAY_SAMPLES)
                )[0],
            },
        ),
        ControlCase(
            "gain_1_1_over_subtraction",
            "The drums are over-subtracted by 10%.",
            OVER_SUBTRACTION_GAIN * drums,
            backing - (OVER_SUBTRACTION_GAIN - 1.0) * drums,
        ),
        ControlCase(
            "damaged_bass",
            "The backing keeps its drums but loses most of its bass.",
            drums,
            damaged_bass,
        ),
        ControlCase(
            "channel_damage",
            "Anti-phase damage: audible in stereo, cancelled by a mono fold.",
            drums,
            channel_damaged,
        ),
        ControlCase(
            "seam_click",
            "A single-sample click at the seam sample.",
            drums,
            seam_clicked,
        ),
    ]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def seam_report(
    reference: np.ndarray, estimate: np.ndarray, seam_index: int
) -> dict[str, Any]:
    """Discontinuity at a seam relative to the local step size."""

    reference = np.atleast_2d(np.asarray(reference, dtype=np.float64))
    estimate = np.atleast_2d(np.asarray(estimate, dtype=np.float64))
    frames = estimate.shape[1]
    index = int(min(max(seam_index, 1), frames - 1))
    steps = np.abs(np.diff(estimate, axis=1))
    step = float(np.max(np.abs(estimate[:, index] - estimate[:, index - 1])))
    window = steps[:, max(0, index - 9) : min(steps.shape[1], index + 8)]
    local = float(np.median(window)) if window.size else 0.0
    ratio = 20.0 * math.log10((step + _EPS) / (local + _EPS))
    reference_step = float(
        np.max(np.abs(reference[:, index] - reference[:, index - 1]))
    )
    return {
        "index": index,
        "step_abs": step,
        "reference_step_abs": reference_step,
        "local_step_median_abs": local,
        "step_ratio_db": ratio,
        "damaged": bool(ratio > SEAM_DAMAGE_DB),
    }


def channel_report(
    reference: np.ndarray, estimate: np.ndarray
) -> dict[str, Any]:
    """Per-channel, stereo, mono-fold and side-signal damage."""

    reference = np.atleast_2d(np.asarray(reference, dtype=np.float64))
    estimate = np.atleast_2d(np.asarray(estimate, dtype=np.float64))
    if reference.shape[0] != estimate.shape[0]:
        raise ValueError("channel counts differ")
    left, left_reason = explicit_si_sdr(reference[0], estimate[0])
    right, right_reason = explicit_si_sdr(reference[1], estimate[1])
    stereo, stereo_reason = explicit_si_sdr(
        reference.reshape(-1), estimate.reshape(-1)
    )
    mono, mono_reason = explicit_si_sdr(
        reference.mean(axis=0), estimate.mean(axis=0)
    )
    side, side_reason = explicit_si_sdr(
        reference[0] - reference[1], estimate[0] - estimate[1]
    )
    return {
        "channels": int(reference.shape[0]),
        "left_si_sdr": left,
        "left_reason": left_reason,
        "right_si_sdr": right,
        "right_reason": right_reason,
        "stereo_si_sdr": stereo,
        "stereo_reason": stereo_reason,
        "mono_fold_si_sdr": mono,
        "mono_fold_reason": mono_reason,
        "side_si_sdr": side,
        "side_reason": side_reason,
        "mono_minus_stereo_db": _difference(mono, stereo),
    }


def _clipping(estimate: np.ndarray) -> dict[str, Any]:
    peak = float(np.max(np.abs(estimate))) if np.size(estimate) else 0.0
    clipped = int(np.count_nonzero(np.abs(estimate) > 1.0))
    return {
        "peak_abs": peak,
        "clipped_samples": clipped,
        "clipping": bool(clipped > 0),
    }


def _benchmark_metrics(
    control: ControlMix, case: ControlCase
) -> SeparationMetrics:
    return evaluate_separation(
        {
            "drums": case.drums_estimate,
            "drumless": case.backing_estimate,
        },
        {
            "drums": control.drums,
            "drumless": control.backing,
        },
    )


def score_case(control: ControlMix, case: ControlCase) -> dict[str, Any]:
    drums_value, drums_reason = explicit_si_sdr(control.drums, case.drums_estimate)
    backing_value, backing_reason = explicit_si_sdr(
        control.backing, case.backing_estimate
    )
    legacy = _benchmark_metrics(control, case)
    zero_denominator = drums_reason is not None or backing_reason is not None
    seam = int(round(SEAM_TIME * control.sample_rate))
    return json_safe(
        {
            "name": case.name,
            "description": case.description,
            # Existing metric keys are reported unchanged for every case.
            "benchmark_metrics": legacy.to_dict(),
            "drums_si_sdr": drums_value,
            "drums_si_sdr_reason": drums_reason,
            "backing_si_sdr": backing_value,
            "backing_si_sdr_reason": backing_reason,
            "residual_drums_db": residual_drum_energy_db(
                case.backing_estimate, control.drums
            ),
            "non_drum_damage_si_sdr": backing_value,
            "non_drum_damage_lsd_db": log_spectral_distance(
                control.backing, case.backing_estimate
            ),
            "zero_denominator": zero_denominator,
            "peak_and_clipping": _clipping(case.backing_estimate),
            "seam": seam_report(control.backing, case.backing_estimate, seam),
            "channel": channel_report(control.backing, case.backing_estimate),
            "auxiliary": dict(case.auxiliary),
        }
    )


# ---------------------------------------------------------------------------
# Assertions and report
# ---------------------------------------------------------------------------


def _case(cases: Sequence[Mapping[str, Any]], name: str) -> Mapping[str, Any]:
    for case in cases:
        if case["name"] == name:
            return case
    raise KeyError(f"unknown control case {name!r}")


def _rank(value: Any) -> float:
    numeric = _numeric(value)
    return -math.inf if numeric is None else numeric


def _assertion(name: str, passed: bool, detail: str) -> dict[str, Any]:
    return {"name": name, "passed": bool(passed), "detail": detail}


def _evaluate_assertions(cases: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    true_backing = _case(cases, "true_backing")
    silence = _case(cases, "silence")
    delayed = _case(cases, "delayed_drums")
    over = _case(cases, "gain_1_1_over_subtraction")
    damaged = _case(cases, "damaged_bass")
    channel = _case(cases, "channel_damage")
    seam = _case(cases, "seam_click")

    best_backing = max(_rank(case["backing_si_sdr"]) for case in cases)
    finite_lsd = [
        _numeric(case["non_drum_damage_lsd_db"])
        for case in cases
        if _numeric(case["non_drum_damage_lsd_db"]) is not None
    ]
    true_lsd = _numeric(true_backing["non_drum_damage_lsd_db"])

    def low_residual(case: Mapping[str, Any]) -> bool:
        residual = _numeric(case["residual_drums_db"])
        return residual is not None and residual <= RESIDUAL_PASS_DB

    def weak_backing(case: Mapping[str, Any]) -> bool:
        backing = _numeric(case["backing_si_sdr"])
        return backing is None or backing < BACKING_SI_SDR_PASS_DB

    mono_value = _numeric(channel["channel"]["mono_fold_si_sdr"])
    stereo_value = _numeric(channel["channel"]["stereo_si_sdr"])
    mono_conceals = (
        mono_value is not None
        and (math.isinf(mono_value) or stereo_value is None
             or mono_value - stereo_value >= MONO_CONCEALMENT_MARGIN_DB)
    )

    return [
        _assertion(
            "true_backing_wins",
            _rank(true_backing["backing_si_sdr"]) == best_backing
            and true_lsd is not None
            and true_lsd <= min(finite_lsd),
            "the oracle backing has the best backing SI-SDR and the lowest LSD",
        ),
        _assertion(
            "silence_is_explicit",
            silence["backing_si_sdr"] is None
            and silence["drums_si_sdr"] is None
            and silence["zero_denominator"] is True,
            "silence is unscored with a stated zero denominator, not a number",
        ),
        _assertion(
            "delayed_cannot_pass_on_residual_alone",
            low_residual(delayed) and weak_backing(delayed),
            "delayed drums look acceptable by residual projection but fail backing SI-SDR",
        ),
        _assertion(
            "over_subtraction_cannot_pass_on_residual_alone",
            low_residual(over) and weak_backing(over),
            "1.1x over-subtraction leaves a low residual but fails backing SI-SDR",
        ),
        _assertion(
            "damaged_bass_cannot_pass_on_residual_alone",
            low_residual(damaged) and weak_backing(damaged),
            "bass damage is invisible to residual drums but fails backing SI-SDR",
        ),
        _assertion(
            "mono_fold_conceals_channel_damage",
            stereo_value is not None
            and stereo_value < BACKING_SI_SDR_PASS_DB
            and mono_conceals,
            "anti-phase damage lowers stereo SI-SDR while the mono fold stays clean",
        ),
        _assertion(
            "seam_click_is_detected",
            seam["seam"]["damaged"] is True
            and true_backing["seam"]["damaged"] is False,
            "a one-sample seam click is flagged and the clean backing is not",
        ),
    ]


def run_controls(
    control: ControlMix | None = None,
    *,
    raise_on_failure: bool = False,
) -> dict[str, Any]:
    """Score every control case and return a strict-JSON report."""

    control = control or generate_control_mix()
    cases = [score_case(control, case) for case in build_cases(control)]
    assertions = _evaluate_assertions(cases)
    report = _round_floats(
        json_safe(
            {
                "control_schema_version": CONTROL_SCHEMA_VERSION,
                "control": CONTROL_NAME,
                "fixture": {
                    "seed": control.seed,
                    "sample_rate": control.sample_rate,
                    "frames": control.frames,
                    "parameters": control.parameters,
                    "identities": control.identities,
                },
                "thresholds": {
                    "residual_pass_db": RESIDUAL_PASS_DB,
                    "backing_si_sdr_pass_db": BACKING_SI_SDR_PASS_DB,
                    "mono_concealment_margin_db": MONO_CONCEALMENT_MARGIN_DB,
                    "seam_damage_db": SEAM_DAMAGE_DB,
                },
                "cases": cases,
                "assertions": assertions,
                "passed": all(item["passed"] for item in assertions),
                "limitations": [
                    "Synthetic fixture only: it validates metric behaviour, not separation quality.",
                    "The existing benchmark si_sdr returns +inf for an all-zero estimate; the control layer reports that case as unscored (None) and keeps the legacy value under benchmark_metrics.",
                    "Mono fold-down is a concealment check, not a substitute for stereo evaluation.",
                    "Time-aligned values are auxiliary and never decide an assertion.",
                ],
            }
        )
    )
    if raise_on_failure and not report["passed"]:
        failed = [item["name"] for item in assertions if not item["passed"]]
        raise AssertionError(f"separation controls failed: {failed}")
    return report


def main(argv: Sequence[str] | None = None) -> int:
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--check", action="store_true", help="exit 1 on a failed assertion")
    args = parser.parse_args(argv)
    report = run_controls(raise_on_failure=args.check)
    payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding="utf-8")
    else:
        print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
