#!/usr/bin/env python3
"""Diagnose the mixture-vs-Demucs-stem ADTOF transcription drop.

For each manifest track this orchestrator prepares several ADTOF inputs:

- ``mixture``: the original 16-bit mixture written exactly as the baseline did;
- ``demucs``: the htdemucs drum stem from ``separate_demucs.py``;
- ``demucs_rms``: the same stem scaled to the mixture RMS level;
- ``mixture_peak`` / ``demucs_peak``: each input peak-normalised separately;
- ``oracle``: the ground-truth drum stem;
- ``oracle_rms``: the ground-truth stem scaled to the mixture RMS level.

It runs the pinned ADTOF checkpoint once per track (model loaded once) while
dumping the full activation matrices, then reports per-class activation
statistics, a per-class threshold sweep over a small documented grid and the
native/collapsed transcription metrics. Thresholds are reported for diagnosis
only; nothing is adopted here.

Run inside the pinned ADTOF environment (see research/baseline/README.md).

Usage:
    python diagnose_transcription.py --manifest /cache/babyslakh-manifest.json \
        --root /cache/babyslakh_16k \
        --demucs-python /cache/venv-demucs/bin/python \
        --adtof-python /cache/venv-adtof/bin/python \
        --adtof-root /cache/ADTOF --work-dir /cache/work-diag \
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
VARIANT_NAMES = (
    "mixture",
    "demucs",
    "demucs_rms",
    "mixture_peak",
    "demucs_peak",
    "oracle",
    "oracle_rms",
)
PRIMARY_VARIANTS = ("mixture", "demucs", "oracle")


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


def _scaled(audio: Audio, factor: float) -> Audio:
    return Audio(audio.samples * np.float32(factor), audio.sample_rate)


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
    lines = [
        "# BabySlakh transcription diagnosis: mixture vs Demucs stem",
        "",
        f"- Generated: {result['generated_at']}",
        f"- Git SHA: `{result['git_sha']}`",
        f"- Tracks: {', '.join(track['track_id'] for track in result['tracks'])}",
        f"- Threshold grid: {', '.join(f'{value:.2f}' for value in SWEEP_GRID)}",
        "",
        "## Input level and macro F1",
        "",
        "| Input | Mean RMS dBFS | Mean peak dBFS | Native macro F1 | Collapsed macro F1 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, data in result["aggregate"]["variants"].items():
        lines.append(
            f"| {name} | {data['level']['rms_dbfs']} | {data['level']['peak_dbfs']} | "
            f"{data['native']['macro_f1']} | {data['collapsed']['macro_f1']} |"
        )
    lines += ["", "## Per-class F1 (default thresholds, pooled counts)", ""]
    header = "| Input | " + " | ".join(entry["label"] for entry in CLASSES) + " |"
    lines += [header, "|" + " --- |" * (len(CLASSES) + 1)]
    for name in PRIMARY_VARIANTS:
        scores = result["aggregate"]["per_class_default"][name]
        lines.append(
            f"| {name} | "
            + " | ".join(f"{scores[entry['label']]['native_f1']:.3f}" for entry in CLASSES)
            + " |"
        )
    lines += ["", "## Per-class activation statistics (primary inputs)", ""]
    for name in PRIMARY_VARIANTS:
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
    lines += ["## Threshold sweep (mean F1 across tracks; diagnosis only, not adopted)", ""]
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
        if not (args.reuse_cache and (separated / "separation-stats.json").is_file()):
            _run(
                [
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
                ],
                "Demucs separation",
            )
        separation_stats = json.loads((separated / "separation-stats.json").read_text())

        mixture = load_wav(mixture_path)
        demucs = _load_audio(separated / "drums.wav")
        oracle = loaded.stems["drums"]
        mixture_rms = _rms(mixture.samples)
        variants = {
            "mixture": mixture,
            "demucs": demucs,
            "demucs_rms": _scaled(demucs, mixture_rms / _rms(demucs.samples)),
            "mixture_peak": _scaled(mixture, 1.0 / _peak(mixture.samples)),
            "demucs_peak": _scaled(demucs, 1.0 / _peak(demucs.samples)),
            "oracle": oracle,
            "oracle_rms": _scaled(oracle, mixture_rms / _rms(oracle.samples)),
        }
        input_paths: dict[str, Path] = {}
        for name, audio in variants.items():
            path = track_work / "inputs" / f"{name}.wav"
            _write_float(path, audio)
            input_paths[name] = path

        adtof_output = track_work / "adtof-diagnosis.json"
        activation_dump = track_work / "activations.npz"
        if not (args.reuse_cache and adtof_output.is_file() and activation_dump.is_file()):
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
        for name in VARIANT_NAMES:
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
            }
            for name in VARIANT_NAMES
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
                "native": {name: track_native[name]["macro_f1"] for name in VARIANT_NAMES},
                "collapsed": {name: track_collapsed[name]["macro_f1"] for name in VARIANT_NAMES},
                "per_class_native": {
                    name: {
                        entry["label"]: track_native[name]["per_instrument"].get(entry["instrument"])
                        for entry in CLASSES
                    }
                    for name in PRIMARY_VARIANTS
                },
                "timings_seconds": {
                    "separation": separation_stats.get("separation_seconds"),
                    "transcription": {name: runs[name]["predict_seconds"] for name in VARIANT_NAMES},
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
        }
        for name in VARIANT_NAMES
    }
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
        "parameters": {
            "published_thresholds": PUBLISHED_THRESHOLDS,
            "sweep_grid": SWEEP_GRID,
            "class_order": [entry["label"] for entry in CLASSES],
            "overlap": args.overlap,
            "variants": list(VARIANT_NAMES),
        },
        "aggregate": {
            "variants": aggregate_variants,
            "per_class_default": _pooled_per_class(per_variant_native),
        },
        "activation_stats": {
            name: _activation_stats(np.concatenate(frames), PUBLISHED_THRESHOLDS)
            for name, frames in activation_frames.items()
        },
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
