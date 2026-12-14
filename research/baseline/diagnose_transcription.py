#!/usr/bin/env python3
"""Diagnose the mixture-vs-Demucs-stem ADTOF transcription drop.

For each manifest track this orchestrator prepares ADTOF inputs under one
fixed, explicit loudness normalisation:

- ``mixture`` / ``demucs`` / ``oracle``: the mixture, the htdemucs drum stem and
  the ground-truth drum stem, each normalised with the same method and target;
- ``*_raw``: the same three inputs unnormalised, for comparison;
- with ``--roundtrip-hypothesis``: ``mixture_roundtrip`` and
  ``oracle_roundtrip`` (resampled 16 kHz -> 44.1 kHz -> 16 kHz) and
  ``demucs_44k`` (the stem kept at Demucs' native 44.1 kHz rate), each
  normalised the same way. This changes one variable at a time to test whether
  the 16 kHz round trip explains the cymbal activation loss.

It runs the pinned ADTOF checkpoint once per track (model loaded once) while
dumping the full activation matrices, then reports per-class activation
statistics, crash-band energy, a per-class threshold sweep over a small
documented grid and the native/collapsed transcription metrics. The normalisation
provenance (requested method, applied method, meter, target, scale factor and
output level) is recorded per variant and per track. Thresholds are reported for
diagnosis only; nothing is adopted here.

Run inside the pinned ADTOF environment (see research/baseline/README.md).

Usage:
    python diagnose_transcription.py --manifest /cache/babyslakh-manifest.json \
        --root /cache/babyslakh_16k \
        --demucs-python /cache/venv-demucs/bin/python \
        --adtof-python /cache/venv-adtof/bin/python \
        --adtof-root /cache/ADTOF --work-dir /cache/work-diag \
        --normalization rms --target-dbfs -20 --roundtrip-hypothesis \
        --output research/baseline/output/babyslakh-transcription-diagnosis.json \
        --markdown research/baseline/output/babyslakh-transcription-diagnosis.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np
import soundfile as sf

from drum_bench.audio import Audio, load_wav, save_wav
from drum_bench.datasets import Manifest, get_adapter
from drum_bench.events import DrumEvent
from drum_bench.metrics import DEFAULT_ONSET_TOLERANCE, evaluate_transcription, si_sdr
from drum_bench.results import get_git_sha

from crash_band import crash_band_report
from loudness import DEFAULT_METHOD, DEFAULT_TARGET_DBFS, normalize


# ADTOF's five GM classes in the order used by its activation columns.
CLASSES = [
    {"index": 0, "label": "BD", "pitch": 35, "instrument": "kick"},
    {"index": 1, "label": "SD", "pitch": 38, "instrument": "snare"},
    {"index": 2, "label": "TT", "pitch": 47, "instrument": "tom"},
    {"index": 3, "label": "HH", "pitch": 42, "instrument": "hihat"},
    {"index": 4, "label": "CY+RD", "pitch": 49, "instrument": "crash"},
]
PUBLISHED_THRESHOLDS = [0.22, 0.24, 0.32, 0.22, 0.30]
SWEEP_GRID = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]
PRIMARY_VARIANTS = ("mixture", "demucs", "oracle")
RAW_VARIANTS = ("mixture_raw", "demucs_raw", "oracle_raw")
HYPOTHESIS_VARIANTS = ("mixture_roundtrip", "demucs_44k", "oracle_roundtrip")
BASE_VARIANTS = PRIMARY_VARIANTS + RAW_VARIANTS
# The crash-band proxy and the CY+RD activation column used to judge cymbal loss.
CYMBAL_LABEL = "CY+RD"
# One common band for every input so the round-trip comparison changes one
# variable only: 4-8 kHz is available at BabySlakh's 16 kHz rate.
CRASH_BAND_HZ = (4000.0, 8000.0)
HYPOTHESIS_RECOVERY_F1 = 0.05
HYPOTHESIS_RECOVERY_FRAMES = 2.0


def _variant_names(hypothesis: bool) -> tuple[str, ...]:
    return BASE_VARIANTS + (HYPOTHESIS_VARIANTS if hypothesis else ())


def _load_audio(path: Path) -> Audio:
    samples, sample_rate = sf.read(path, always_2d=True, dtype="float32")
    return Audio(samples.T, sample_rate)


def _write_float(path: Path, audio: Audio) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, audio.samples.T, audio.sample_rate, subtype="FLOAT")


def _rms(array: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(array, dtype=np.float64))))


def _peak(array: np.ndarray) -> float:
    return float(np.max(np.abs(array)))


def _db(value: float) -> float | None:
    return round(20.0 * float(np.log10(value)), 3) if value > 0 else None


def _resample(audio: Audio, sample_rate: int) -> Audio:
    import soxr

    if audio.sample_rate == sample_rate:
        return audio
    samples = soxr.resample(audio.samples.T, audio.sample_rate, sample_rate)
    return Audio(np.ascontiguousarray(samples.T, dtype=np.float32), sample_rate)


def _roundtrip(audio: Audio, intermediate_rate: int = 44100) -> Audio:
    """Resample up to the model rate and back, keeping the original rate."""

    return _resample(_resample(audio, intermediate_rate), audio.sample_rate)


def _normalised(
    audio: Audio, method: str, target_dbfs: float
) -> tuple[Audio, dict]:
    samples, provenance = normalize(audio.samples, audio.sample_rate, method, target_dbfs)
    return Audio(samples, audio.sample_rate), provenance


def _run(command: list[str], label: str) -> None:
    completed = subprocess.run(command, text=True, capture_output=True)
    if completed.returncode != 0:
        tail = "\n".join((completed.stdout + completed.stderr).splitlines()[-40:])
        raise SystemExit(f"{label} failed with exit {completed.returncode}:\n{tail}")


def _events_from_run(run: dict) -> list[DrumEvent]:
    return [
        DrumEvent(onset=float(event["onset"]), instrument=str(event["instrument"]))
        for event in run["events"]
    ]


def _collapse_cymbals(events: list[DrumEvent]) -> list[DrumEvent]:
    return [
        DrumEvent(onset=event.onset, instrument="crash", velocity=event.velocity)
        if event.instrument == "ride"
        else event
        for event in events
    ]


def _activation_stats(activations: np.ndarray, thresholds: list[float]) -> dict[str, dict[str, float]]:
    stats: dict[str, dict[str, float]] = {}
    for entry in CLASSES:
        values = np.asarray(activations)[:, entry["index"]]
        threshold = thresholds[entry["index"]]
        stats[entry["label"]] = {
            "max": round(float(values.max()), 6),
            "mean": round(float(values.mean()), 6),
            "p50": round(float(np.percentile(values, 50)), 6),
            "p90": round(float(np.percentile(values, 90)), 6),
            "p95": round(float(np.percentile(values, 95)), 6),
            "p99": round(float(np.percentile(values, 99)), 6),
            "published_threshold": threshold,
            "frames_above_threshold": int((values > threshold).sum()),
        }
    return stats


def _instrument_score(
    onsets: list[float],
    instrument: str,
    reference: list[DrumEvent],
    tolerance: float,
    collapse: bool = False,
) -> dict[str, object]:
    predicted = [DrumEvent(onset=onset, instrument=instrument) for onset in onsets]
    if collapse and instrument == "crash":
        reference_for = [event for event in reference if event.instrument in ("crash", "ride")]
    else:
        reference_for = [event for event in reference if event.instrument == instrument]
    metrics = evaluate_transcription(predicted, reference_for, tolerance=tolerance)
    score = metrics.per_instrument.get(instrument)
    return {
        "support": len(reference_for),
        "predicted": len(predicted),
        "true_positives": score.true_positives if score else 0,
        "false_positives": score.false_positives if score else len(predicted),
        "misses": score.misses if score else len(reference_for),
        "f1": round(score.f1, 6) if score else 0.0,
        "precision": round(score.precision, 6) if score else 0.0,
        "recall": round(score.recall, 6) if score else 0.0,
    }


def _sweep(
    activations: np.ndarray,
    peak_picking,
    reference: list[DrumEvent],
    tolerance: float,
) -> dict[str, dict[str, object]]:
    """Sweep one class at a time over SWEEP_GRID, holding the others at published values."""

    result: dict[str, dict[str, object]] = {}
    for entry in CLASSES:
        curve: dict[str, dict[str, object]] = {}
        thresholds_to_run = sorted(set(SWEEP_GRID) | {PUBLISHED_THRESHOLDS[entry["index"]]})
        for threshold in thresholds_to_run:
            thresholds = list(PUBLISHED_THRESHOLDS)
            thresholds[entry["index"]] = threshold
            peak_picking.setParameters(thresholds)
            onsets = peak_picking.predict([activations])[0]
            native = _instrument_score(
                onsets[entry["pitch"]], entry["instrument"], reference, tolerance
            )
            collapsed = _instrument_score(
                onsets[entry["pitch"]], entry["instrument"], reference, tolerance, collapse=True
            )
            curve[f"{threshold:.2f}"] = {
                "native_f1": native["f1"],
                "collapsed_f1": collapsed["f1"],
                "predicted": native["predicted"],
            }
        result[entry["label"]] = {
            "instrument": entry["instrument"],
            "curve": curve,
            "default_threshold": PUBLISHED_THRESHOLDS[entry["index"]],
        }
    return result


def _summarise_sweep(per_track: list[dict]) -> dict[str, dict[str, object]]:
    """Average each class/threshold F1 across tracks and pick the default/best points."""

    summary: dict[str, dict[str, object]] = {}
    for entry in CLASSES:
        curve: dict[str, dict[str, float]] = {}
        thresholds_to_run = sorted(set(SWEEP_GRID) | {PUBLISHED_THRESHOLDS[entry["index"]]})
        for threshold in thresholds_to_run:
            key = f"{threshold:.2f}"
            native = [track[entry["label"]]["curve"][key]["native_f1"] for track in per_track]
            collapsed = [track[entry["label"]]["curve"][key]["collapsed_f1"] for track in per_track]
            predicted = [track[entry["label"]]["curve"][key]["predicted"] for track in per_track]
            curve[key] = {
                "native_f1": round(float(np.mean(native)), 6),
                "collapsed_f1": round(float(np.mean(collapsed)), 6),
                "predicted": int(sum(predicted)),
            }
        default_key = f"{PUBLISHED_THRESHOLDS[entry['index']]:.2f}"
        best_native = max(curve.items(), key=lambda item: item[1]["native_f1"])
        best_collapsed = max(curve.items(), key=lambda item: item[1]["collapsed_f1"])
        summary[entry["label"]] = {
            "instrument": entry["instrument"],
            "curve": curve,
            "default_threshold": PUBLISHED_THRESHOLDS[entry["index"]],
            "default_native_f1": curve[default_key]["native_f1"],
            "default_collapsed_f1": curve[default_key]["collapsed_f1"],
            "best_native_f1": best_native[1]["native_f1"],
            "best_native_threshold": float(best_native[0]),
            "best_collapsed_f1": best_collapsed[1]["collapsed_f1"],
            "best_collapsed_threshold": float(best_collapsed[0]),
        }
    return summary


def _metrics(predicted: list[DrumEvent], reference: list[DrumEvent], tolerance: float) -> dict[str, object]:
    metrics = evaluate_transcription(predicted, reference, tolerance=tolerance)
    return {
        "macro_f1": round(metrics.macro_f1, 6),
        "true_positives": metrics.true_positives,
        "false_positives": metrics.false_positives,
        "misses": metrics.misses,
        "onset_abs_error_median": metrics.onset_abs_error_median,
        "per_instrument": {
            name: {
                "support": score.support,
                "predicted": score.predicted,
                "true_positives": score.true_positives,
                "false_positives": score.false_positives,
                "misses": score.misses,
                "precision": round(score.precision, 6),
                "recall": round(score.recall, 6),
                "f1": round(score.f1, 6),
            }
            for name, score in sorted(metrics.per_instrument.items())
        },
    }


def _pooled_per_class(per_track: dict[str, list[dict]]) -> dict[str, dict[str, dict]]:
    pooled: dict[str, dict[str, dict]] = {}
    for name, tracks in per_track.items():
        pooled[name] = {}
        for entry in CLASSES:
            sums = {"support": 0, "predicted": 0, "tp": 0, "fp": 0, "fn": 0}
            for track in tracks:
                score = track["per_instrument"].get(entry["instrument"])
                if score is None:
                    continue
                sums["support"] += score["support"]
                sums["predicted"] += score["predicted"]
                sums["tp"] += score["true_positives"]
                sums["fp"] += score["false_positives"]
                sums["fn"] += score["misses"]
            precision = sums["tp"] / (sums["tp"] + sums["fp"]) if sums["tp"] + sums["fp"] else 0.0
            recall = sums["tp"] / (sums["tp"] + sums["fn"]) if sums["tp"] + sums["fn"] else 0.0
            f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
            pooled[name][entry["label"]] = {
                "native_f1": round(f1, 6),
                "precision": round(precision, 6),
                "recall": round(recall, 6),
                "support": sums["support"],
                "predicted": sums["predicted"],
            }
    return pooled


def _markdown(result: dict) -> str:
    normalization = result["normalization"]
    primary_meter = normalization["applied_by_variant"][PRIMARY_VARIANTS[0]]["meter"]
    displayed = list(PRIMARY_VARIANTS)
    if result["parameters"]["roundtrip_hypothesis"]:
        displayed += list(HYPOTHESIS_VARIANTS)
    lines = [
        "# BabySlakh transcription diagnosis: normalised mixture vs Demucs stem",
        "",
        f"- Generated: {result['generated_at']}",
        f"- Git SHA: `{result['git_sha']}`",
        f"- Tracks: {', '.join(track['track_id'] for track in result['tracks'])}",
        f"- Threshold grid: {', '.join(f'{value:.2f}' for value in SWEEP_GRID)}",
        f"- Normalisation: {normalization['requested_method']} "
        f"(meter: {primary_meter}), target {normalization['target_dbfs']} dBFS",
        f"- Crash band: {result['parameters']['crash_band_hz'][0]}-"
        f"{result['parameters']['crash_band_hz'][1]} Hz",
        "",
        "## Input level and macro F1",
        "",
        "| Input | Mean RMS dBFS | Mean peak dBFS | Native macro F1 | Collapsed macro F1 | Onset median (s) |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, data in result["aggregate"]["variants"].items():
        lines.append(
            f"| {name} | {data['level']['rms_dbfs']} | {data['level']['peak_dbfs']} | "
            f"{data['native']['macro_f1']} | {data['collapsed']['macro_f1']} | "
            f"{data['onset_abs_error_median']['native']} |"
        )
    lines += ["", "## Per-class F1 (default thresholds, pooled counts)", ""]
    header = "| Input | " + " | ".join(entry["label"] for entry in CLASSES) + " |"
    lines += [header, "|" + " --- |" * (len(CLASSES) + 1)]
    for name in displayed:
        scores = result["aggregate"]["per_class_default"][name]
        lines.append(
            f"| {name} | "
            + " | ".join(f"{scores[entry['label']]['native_f1']:.3f}" for entry in CLASSES)
            + " |"
        )
    lines += ["", "## Crash-band energy (common band, mean across tracks)", ""]
    lines += [
        "| Input | Band Hz | Band RMS dBFS | Band/total dB | Band fraction |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in displayed:
        band = result["aggregate"]["crash_band"][name]
        lines.append(
            f"| {name} | {band['band_hz'][0]}-{band['band_hz'][1]} | {band['band_rms_dbfs']} | "
            f"{band['band_to_total_db']} | {band['band_fraction']} |"
        )
    lines += ["", "## Per-class activation statistics", ""]
    for name in displayed:
        lines += [
            f"### {name}",
            "",
            "| Class | max | mean | p95 | p99 | threshold | frames above |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for entry in CLASSES:
            stats = result["activation_stats"][name][entry["label"]]
            lines.append(
                f"| {entry['label']} | {stats['max']} | {stats['mean']} | {stats['p95']} | "
                f"{stats['p99']} | {stats['published_threshold']} | {stats['frames_above_threshold']} |"
            )
        lines.append("")
    snare = result["aggregate"]["snare_residual"]
    lines += [
        "## Snare residual",
        "",
        f"- Classification: **{snare['classification']}**",
        f"- {snare['explanation']}",
        f"- Snare F1: mixture {snare['snare_f1']['mixture']}, Demucs {snare['snare_f1']['demucs']}, "
        f"oracle {snare['snare_f1']['oracle']}",
    ]
    hypothesis = result["aggregate"]["hypothesis"]
    if hypothesis is not None:
        lines += [
            "",
            "## Controlled cymbal-loss hypothesis",
            "",
            "| Control | Treatment | Variable | CY+RD F1 | Frames above | Band/total delta dB | Recovered |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
        for pair in hypothesis["pairs"]:
            lines.append(
                f"| {pair['control']} | {pair['treatment']} | {pair['variable']} | "
                f"{pair['cy_rd_f1']['control']} -> {pair['cy_rd_f1']['treatment']} | "
                f"{pair['cy_rd_frames_above_threshold']['control']} -> "
                f"{pair['cy_rd_frames_above_threshold']['treatment']} | "
                f"{pair['crash_band_to_total_db']['delta']} | {pair['recovered']} |"
            )
        lines += ["", f"**Conclusion:** {hypothesis['conclusion']}"]
    lines += ["", "## Threshold sweep (mean F1 across tracks; diagnosis only, not adopted)", ""]
    lines += [
        "| Input | Class | default F1 | best F1 | best threshold |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name in PRIMARY_VARIANTS:
        sweep = result["sweep"][name]
        for entry in CLASSES:
            data = sweep[entry["label"]]
            lines.append(
                f"| {name} | {entry['label']} | {data['default_native_f1']} | "
                f"{data['best_native_f1']} | {data['best_native_threshold']} |"
            )
    lines += ["", "## Limitations", ""]
    lines += [f"- {item}" for item in result["limitations"]]
    lines.append("")
    return "\n".join(lines)


def _mean_of(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return round(float(np.mean(present)), 6) if present else None


def _aggregate_crash_band(per_track: list[dict], names: tuple[str, ...]) -> dict[str, dict]:
    aggregate: dict[str, dict] = {}
    for name in names:
        reports = [track["crash_band"][name] for track in per_track]
        aggregate[name] = {
            "band_hz": reports[0]["band_hz"],
            "band_rms_dbfs": _mean_of([report["band_rms_dbfs"] for report in reports]),
            "band_to_total_db": _mean_of([report["band_to_total_db"] for report in reports]),
            "band_fraction": _mean_of([report["band_fraction"] for report in reports]),
        }
    return aggregate


def _snare_residual(per_class: dict, activation: dict, band: dict) -> dict:
    """Classify the remaining snare gap after level normalisation."""

    f1 = {name: per_class[name]["SD"]["native_f1"] for name in PRIMARY_VARIANTS}
    frames = {
        name: activation[name]["SD"]["frames_above_threshold"] for name in PRIMARY_VARIANTS
    }
    demucs_to_oracle = f1["oracle"] - f1["demucs"]
    demucs_to_mixture = f1["mixture"] - f1["demucs"]
    if demucs_to_oracle <= 0.01:
        classification = "no residual separation damage beyond level/taxonomy"
        explanation = (
            "Under fixed normalisation the Demucs snare F1 is within 0.01 of the "
            "oracle stem, so the earlier snare gap is explained by input level."
        )
    else:
        classification = "separation damage remains"
        if demucs_to_mixture <= 0.01:
            explanation = (
                f"The Demucs snare F1 trails the oracle stem by {demucs_to_oracle:.3f} "
                f"while being within 0.01 of the mixture: both mixture and stem are "
                "equally weak, so this is partly a model limitation on this material, "
                "but separation does not recover the oracle headroom."
            )
        elif demucs_to_mixture < 0:
            explanation = (
                f"The Demucs snare F1 is {abs(demucs_to_mixture):.3f} below the mixture "
                f"and {demucs_to_oracle:.3f} below the oracle stem, so separation damage remains."
            )
        else:
            explanation = (
                f"The Demucs snare F1 improves on the mixture by {demucs_to_mixture:.3f} "
                f"but still trails the oracle stem by {demucs_to_oracle:.3f}."
            )
    return {
        "snare_f1": f1,
        "snare_frames_above_threshold": frames,
        "snare_band_to_total_db": {
            name: band[name]["band_to_total_db"] for name in PRIMARY_VARIANTS
        },
        "demucs_minus_oracle": round(-demucs_to_oracle, 6),
        "demucs_minus_mixture": round(-demucs_to_mixture, 6),
        "classification": classification,
        "explanation": explanation,
    }


def _hypothesis_summary(per_class: dict, activation: dict, band: dict) -> dict:
    """One-variable round-trip test for the cymbal activation loss."""

    rows = []
    for control, treatment in (
        ("mixture", "mixture_roundtrip"),
        ("demucs", "demucs_44k"),
        ("oracle", "oracle_roundtrip"),
    ):
        control_frames = activation[control][CYMBAL_LABEL]["frames_above_threshold"]
        treatment_frames = activation[treatment][CYMBAL_LABEL]["frames_above_threshold"]
        control_f1 = per_class[control][CYMBAL_LABEL]["native_f1"]
        treatment_f1 = per_class[treatment][CYMBAL_LABEL]["native_f1"]
        control_band = band[control]["band_to_total_db"]
        treatment_band = band[treatment]["band_to_total_db"]
        recovered = (treatment_f1 - control_f1 >= HYPOTHESIS_RECOVERY_F1) or (
            treatment_frames >= max(1, control_frames) * HYPOTHESIS_RECOVERY_FRAMES
        )
        rows.append(
            {
                "control": control,
                "treatment": treatment,
                "variable": (
                    "16 kHz -> 44.1 kHz -> 16 kHz round trip"
                    if control != "demucs"
                    else "keep the separated stem at the model's 44.1 kHz rate"
                ),
                "cy_rd_f1": {"control": control_f1, "treatment": treatment_f1},
                "cy_rd_frames_above_threshold": {
                    "control": control_frames,
                    "treatment": treatment_frames,
                },
                "crash_band_to_total_db": {
                    "control": control_band,
                    "treatment": treatment_band,
                    "delta": (
                        round(treatment_band - control_band, 6)
                        if treatment_band is not None and control_band is not None
                        else None
                    ),
                },
                "recovered": recovered,
            }
        )
    recovered_pairs = [row["treatment"] for row in rows if row["recovered"]]
    if not recovered_pairs:
        conclusion = (
            "The 16 kHz <-> 44.1 kHz round trip does not explain the cymbal activation loss "
            "on this subset: neither resampling the mixture/oracle up and back nor keeping "
            "the Demucs stem at 44.1 kHz recovers CY+RD F1 or doubles its activations. "
            "Separation (or the model's cymbal response) remains the leading explanation."
        )
    elif "demucs_44k" in recovered_pairs:
        conclusion = (
            "Keeping the Demucs stem at the model rate recovers CY+RD activation, so the "
            "16 kHz write-back of the separated stem contributes to the cymbal loss."
        )
    else:
        conclusion = (
            "The round trip changes the mixture/oracle inputs but not the Demucs stem, so it "
            "is not sufficient to explain the stem-specific cymbal loss."
        )
    return {
        "recovery_rule": {
            "f1_gain_at_least": HYPOTHESIS_RECOVERY_F1,
            "or_frames_multiplier_at_least": HYPOTHESIS_RECOVERY_FRAMES,
        },
        "pairs": rows,
        "conclusion": conclusion,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--split", default="development", choices=["development", "validation", "held-out"])
    parser.add_argument("--track", action="append", default=None)
    parser.add_argument("--demucs-python", required=True)
    parser.add_argument("--adtof-python", required=True)
    parser.add_argument("--adtof-root", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown", default=None)
    parser.add_argument("--tolerance", type=float, default=DEFAULT_ONSET_TOLERANCE)
    parser.add_argument("--demucs-threads", type=int, default=4)
    parser.add_argument("--overlap", type=float, default=0.1)
    parser.add_argument(
        "--normalization",
        choices=["none", "rms", "lufs"],
        default=DEFAULT_METHOD,
        help="loudness normalisation applied to every primary input (default: rms)",
    )
    parser.add_argument(
        "--target-dbfs",
        type=float,
        default=DEFAULT_TARGET_DBFS,
        help="normalisation target in dBFS (RMS or LUFS depending on --normalization)",
    )
    parser.add_argument(
        "--roundtrip-hypothesis",
        action="store_true",
        help=(
            "also test the 16 kHz <-> 44.1 kHz round-trip hypothesis: mixture/oracle resampled "
            "up and back, and the Demucs stem kept at the model rate"
        ),
    )
    parser.add_argument("--reuse-cache", action="store_true")
    args = parser.parse_args()

    repository = Path(__file__).resolve().parents[2]
    scratch = Path(args.work_dir).resolve()
    scratch.mkdir(parents=True, exist_ok=True)
    manifest = Manifest.load(args.manifest, root=args.root)
    adapter = get_adapter(manifest)
    wanted = set(args.track or [])
    tracks = [
        track
        for track in manifest.tracks_for_split(args.split)
        if not wanted or track.track_id in wanted
    ]
    if not tracks:
        raise SystemExit(f"no tracks selected for split {args.split!r}")

    sys.path.insert(0, str(Path(args.adtof_root).resolve()))
    from adtof.model.peakPicking import PeakPicking  # noqa: E402

    track_results: list[dict] = []
    per_variant_native: dict[str, list[dict]] = {}
    per_variant_collapsed: dict[str, list[dict]] = {}
    sweep_by_track: dict[str, list[dict]] = {}
    activation_frames: dict[str, list[np.ndarray]] = {}
    level_by_track: dict[str, list[dict]] = {}
    total_start = time.perf_counter()

    for track in tracks:
        track_start = time.perf_counter()
        track_work = scratch / track.track_id
        track_work.mkdir(parents=True, exist_ok=True)
        loaded = adapter.load_track(track)
        if loaded.mixture is None or "drums" not in loaded.stems:
            raise SystemExit(f"{track.track_id}: manifest needs mixture and drums audio")
        mixture_path = track_work / "mixture.wav"
        if not mixture_path.is_file():
            save_wav(mixture_path, loaded.mixture)

        separated = track_work / "separated"
        keep_model_rate = bool(args.roundtrip_hypothesis)
        separation_ready = (separated / "separation-stats.json").is_file()
        if keep_model_rate and not (separated / "drums-model-rate.wav").is_file():
            separation_ready = False
        if not (args.reuse_cache and separation_ready):
            command = [
                args.demucs_python,
                str(Path(__file__).with_name("separate_demucs.py")),
                "--mixture",
                str(mixture_path),
                "--output-dir",
                str(separated),
                "--threads",
                str(args.demucs_threads),
                "--overlap",
                str(args.overlap),
            ]
            if keep_model_rate:
                command.append("--keep-model-rate")
            _run(command, "Demucs separation")
        separation_stats = json.loads((separated / "separation-stats.json").read_text())

        mixture = load_wav(mixture_path)
        demucs = _load_audio(separated / "drums.wav")
        oracle = loaded.stems["drums"]
        variant_names = _variant_names(args.roundtrip_hypothesis)
        variants: dict[str, Audio] = {}
        normalization: dict[str, dict] = {}
        for name, audio in (("mixture", mixture), ("demucs", demucs), ("oracle", oracle)):
            variants[f"{name}_raw"] = audio
            normalised, provenance = _normalised(audio, args.normalization, args.target_dbfs)
            variants[name] = normalised
            normalization[name] = provenance
        if args.roundtrip_hypothesis:
            hypothesis_inputs = {
                "mixture_roundtrip": _roundtrip(mixture),
                "demucs_44k": _load_audio(separated / "drums-model-rate.wav"),
                "oracle_roundtrip": _roundtrip(oracle),
            }
            for name, audio in hypothesis_inputs.items():
                normalised, provenance = _normalised(audio, args.normalization, args.target_dbfs)
                variants[name] = normalised
                normalization[name] = provenance
        input_paths: dict[str, Path] = {}
        for name in variant_names:
            path = track_work / "inputs" / f"{name}.wav"
            _write_float(path, variants[name])
            input_paths[name] = path
        crash_band = {
            name: crash_band_report(
                variants[name].samples, variants[name].sample_rate, band_hz=CRASH_BAND_HZ
            )
            for name in variant_names
        }

        adtof_output = track_work / "adtof-diagnosis.json"
        activation_dump = track_work / "activations.npz"
        cache_ok = args.reuse_cache and adtof_output.is_file() and activation_dump.is_file()
        if cache_ok:
            cached_runs = {run["label"] for run in json.loads(adtof_output.read_text())["runs"]}
            cache_ok = set(variant_names) <= cached_runs
        if not cache_ok:
            command = [
                args.adtof_python,
                str(Path(__file__).with_name("transcribe_adtof.py")),
                "--adtof-root",
                args.adtof_root,
                "--output",
                str(adtof_output),
                "--activation-dump",
                str(activation_dump),
            ]
            for name, path in input_paths.items():
                command += ["--audio", f"{name}={path}"]
            _run(command, "ADTOF transcription")
        adtof_stats = json.loads(adtof_output.read_text())
        runs = {run["label"]: run for run in adtof_stats["runs"]}
        activations = np.load(activation_dump)

        reference = list(loaded.events)
        collapsed_reference = _collapse_cymbals(reference)
        peak_picking = PeakPicking()
        track_native: dict[str, dict] = {}
        track_collapsed: dict[str, dict] = {}
        track_sweep: dict[str, dict] = {}
        for name in variant_names:
            predicted = _events_from_run(runs[name])
            native = _metrics(predicted, reference, args.tolerance)
            collapsed = _metrics(predicted, collapsed_reference, args.tolerance)
            track_native[name] = native
            track_collapsed[name] = collapsed
            per_variant_native.setdefault(name, []).append(native)
            per_variant_collapsed.setdefault(name, []).append(collapsed)
            track_sweep[name] = _sweep(activations[name], peak_picking, reference, args.tolerance)
            sweep_by_track.setdefault(name, []).append(track_sweep[name])
            activation_frames.setdefault(name, []).append(np.asarray(activations[name]))
        track_level = {
            name: {
                "rms_dbfs": _db(_rms(variants[name].samples)),
                "peak_dbfs": _db(_peak(variants[name].samples)),
                "sample_rate": variants[name].sample_rate,
            }
            for name in variant_names
        }
        for name, level in track_level.items():
            level_by_track.setdefault(name, []).append(level)

        drums_si_sdr = si_sdr(oracle.as_mono_array(), demucs.as_mono_array())
        track_results.append(
            {
                "track_id": track.track_id,
                "duration_seconds": round(mixture.duration, 3),
                "reference_events": len(reference),
                "separation": {
                    "drums_si_sdr": round(drums_si_sdr, 3) if drums_si_sdr is not None else None,
                    "separation_seconds": separation_stats.get("separation_seconds"),
                    "overlap": separation_stats.get("overlap"),
                },
                "level": track_level,
                "normalization": normalization,
                "crash_band": crash_band,
                "native": {name: track_native[name]["macro_f1"] for name in variant_names},
                "collapsed": {name: track_collapsed[name]["macro_f1"] for name in variant_names},
                "onset_abs_error_median": {
                    name: {
                        "native": track_native[name]["onset_abs_error_median"],
                        "collapsed": track_collapsed[name]["onset_abs_error_median"],
                    }
                    for name in variant_names
                },
                "per_class_native": {
                    name: {
                        entry["label"]: track_native[name]["per_instrument"].get(entry["instrument"])
                        for entry in CLASSES
                    }
                    for name in variant_names
                },
                "timings_seconds": {
                    "separation": separation_stats.get("separation_seconds"),
                    "transcription": {name: runs[name]["predict_seconds"] for name in variant_names},
                    "track_total": round(time.perf_counter() - track_start, 3),
                },
            }
        )
        print(f"{track.track_id}: done in {track_results[-1]['timings_seconds']['track_total']} s", file=sys.stderr)

    def _pool(runs: dict[str, list[dict]]) -> dict[str, dict]:
        pooled = {}
        for name, entries in runs.items():
            pooled[name] = {
                "macro_f1": round(float(np.mean([entry["macro_f1"] for entry in entries])), 6),
                "true_positives": sum(entry["true_positives"] for entry in entries),
                "false_positives": sum(entry["false_positives"] for entry in entries),
                "misses": sum(entry["misses"] for entry in entries),
            }
        return pooled

    native_pooled = _pool(per_variant_native)
    collapsed_pooled = _pool(per_variant_collapsed)
    variant_names_run = tuple(level_by_track)
    aggregate_level = {
        name: {
            "rms_dbfs": round(float(np.mean([value["rms_dbfs"] for value in levels])), 3),
            "peak_dbfs": round(float(np.mean([value["peak_dbfs"] for value in levels])), 3),
        }
        for name, levels in level_by_track.items()
    }
    aggregate_variants = {
        name: {
            "level": aggregate_level[name],
            "native": native_pooled[name],
            "collapsed": collapsed_pooled[name],
            "onset_abs_error_median": {
                mode: _mean_of(
                    [track["onset_abs_error_median"][name][mode] for track in track_results]
                )
                for mode in ("native", "collapsed")
            },
        }
        for name in variant_names_run
    }
    crash_band_aggregate = _aggregate_crash_band(track_results, variant_names_run)
    activation_summary = {
        name: _activation_stats(np.concatenate(frames), PUBLISHED_THRESHOLDS)
        for name, frames in activation_frames.items()
    }
    per_class_default = _pooled_per_class(per_variant_native)
    snare_residual = _snare_residual(per_class_default, activation_summary, crash_band_aggregate)
    hypothesis = (
        _hypothesis_summary(per_class_default, activation_summary, crash_band_aggregate)
        if args.roundtrip_hypothesis
        else None
    )
    self_rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    result = {
        "schema_version": 1,
        "kind": "babyslakh-transcription-diagnosis",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_sha": get_git_sha(repository),
        "split": args.split,
        "tolerance_seconds": args.tolerance,
        "dataset": {
            "name": manifest.dataset.name,
            "version": manifest.dataset.version,
            "source_url": manifest.dataset.source_url,
            "licence": manifest.dataset.licence,
            "manifest": str(Path(args.manifest).name),
            "tracks": [{"id": track.track_id, "checksums": track.checksums} for track in tracks],
        },
        "models": {
            "separation": json.loads(
                (scratch / tracks[0].track_id / "separated" / "separation-stats.json").read_text()
            )["weights"],
            "transcription": "ADTOF Frame_RNN / adtofAll / fold 0",
        },
        "normalization": {
            "requested_method": args.normalization,
            "target_dbfs": args.target_dbfs if args.normalization != "none" else None,
            "applied_by_variant": {
                name: {
                    "applied_method": provenance["applied_method"],
                    "meter": provenance["meter"],
                    "scale_factor_db": provenance["scale_factor_db"],
                    "output_rms_dbfs": provenance["output_level"]["rms_dbfs"],
                    "clipped_samples": provenance["clipped_samples"],
                }
                for name, provenance in track_results[0]["normalization"].items()
            },
            "per_track_provenance": "tracks[].normalization",
        },
        "parameters": {
            "published_thresholds": PUBLISHED_THRESHOLDS,
            "sweep_grid": SWEEP_GRID,
            "class_order": [entry["label"] for entry in CLASSES],
            "overlap": args.overlap,
            "variants": list(variant_names_run),
            "roundtrip_hypothesis": args.roundtrip_hypothesis,
            "crash_band_hz": list(CRASH_BAND_HZ),
        },
        "aggregate": {
            "variants": aggregate_variants,
            "per_class_default": per_class_default,
            "crash_band": crash_band_aggregate,
            "snare_residual": snare_residual,
            "hypothesis": hypothesis,
        },
        "activation_stats": activation_summary,
        "sweep": {name: _summarise_sweep(entries) for name, entries in sweep_by_track.items()},
        "tracks": track_results,
        "peak_rss_mib": {"orchestrator": self_rss},
        "timings_seconds": {"total_wall": round(time.perf_counter() - total_start, 3)},
        "limitations": [
            "The subset is synthesized BabySlakh audio; the numbers are directional, not real-acoustic evidence.",
            "Activation statistics and the threshold sweep are diagnostic only; no threshold or model is adopted.",
            "The sweep changes one class threshold at a time while the other classes stay at their published values.",
            "Sweep F1 is the mean of per-track F1, while default per-class F1 pools counts across tracks.",
            "ADTOF predicts five GM classes and merges ride into its CY+RD class; the native six-class view penalises that taxonomy.",
            "BabySlakh is 16 kHz while ADTOF operates at 44.1 kHz, so all inputs are resampled up before inference.",
            "ADTOF is CC BY-NC-SA 4.0 and is used here for research evidence only, not product adoption.",
            "Normalisation is a fixed gain per input; it does not change the model or peak-picking thresholds.",
            "Crash-band energy is a fixed high-frequency band proxy, not a crash-specific detector.",
            "The round-trip hypothesis changes one stage at a time; it cannot prove where energy was lost inside Demucs.",
        ],
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    if args.markdown:
        markdown = Path(args.markdown)
        markdown.parent.mkdir(parents=True, exist_ok=True)
        markdown.write_text(_markdown(result))
    print(f"wrote {output}" + (f" and {args.markdown}" if args.markdown else ""), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
