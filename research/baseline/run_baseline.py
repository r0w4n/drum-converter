#!/usr/bin/env python3
"""First reproducible BabySlakh separation + transcription baseline.

For each manifest track this orchestrator:

1. loads the mixture, the ground-truth drum stem and the aligned drum MIDI
   through the merged benchmark dataset adapter;
2. runs the real Demucs ``htdemucs`` model in its pinned environment;
3. runs the pinned ADTOF ``Frame_RNN`` checkpoint on both the original mixture
   and the Demucs-separated drum stem;
4. scores separation and transcription with the merged benchmark metrics.

All heavy artefacts live in ``--work-dir`` outside the checkout. The small JSON
and Markdown outputs are the only files intended to be kept.

Usage:
    python run_baseline.py --manifest /cache/baseline/babyslakh-manifest.json \
        --root /cache/babyslakh_16k \
        --demucs-python /cache/venv-demucs/bin/python \
        --adtof-python /cache/venv-adtof/bin/python \
        --adtof-root /cache/ADTOF \
        --work-dir /cache/baseline/work \
        --output research/baseline/output/babyslakh-baseline.json \
        --markdown research/baseline/output/babyslakh-baseline.md
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone

import numpy as np

from drum_bench.audio import Audio, save_wav
from drum_bench.datasets import Manifest, get_adapter
from drum_bench.events import DrumEvent, INSTRUMENTS
from drum_bench.metrics import (
    DEFAULT_ONSET_TOLERANCE,
    TranscriptionMetrics,
    _match_events,
    evaluate_separation,
    evaluate_transcription,
)
from drum_bench.pipeline import TrackEvaluation, aggregate_evaluations
from drum_bench.results import get_git_sha


def _load_audio(path: Path) -> Audio:
    """Read any soundfile-supported WAV, including 32-bit float."""

    import soundfile as sf

    samples, sample_rate = sf.read(path, always_2d=True, dtype="float32")
    return Audio(samples.T, sample_rate)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _run(command: list[str], label: str) -> None:
    completed = subprocess.run(command, text=True, capture_output=True)
    if completed.returncode != 0:
        tail = "\n".join((completed.stdout + completed.stderr).splitlines()[-40:])
        raise SystemExit(f"{label} failed with exit {completed.returncode}:\n{tail}")


def _events_from_adtof(run: dict) -> list[DrumEvent]:
    return [
        DrumEvent(onset=float(event["onset"]), instrument=str(event["instrument"]))
        for event in run["events"]
    ]


def _collapse_cymbals(events: list[DrumEvent]) -> list[DrumEvent]:
    """Project ride onto crash to match ADTOF's merged CY+RD class."""

    return [
        DrumEvent(onset=event.onset, instrument="crash", velocity=event.velocity)
        if event.instrument == "ride"
        else event
        for event in events
    ]


def _pooled_transcription(
    runs: list[tuple[TranscriptionMetrics, list[DrumEvent], list[DrumEvent]]],
    tolerance: float,
) -> dict[str, object]:
    """Micro-aggregate per-instrument counts and pool matched onset errors."""

    counts = {
        instrument: {"support": 0, "predicted": 0, "tp": 0, "fp": 0, "fn": 0}
        for instrument in INSTRUMENTS
    }
    errors: list[float] = []
    for metrics, predicted, reference in runs:
        for instrument, score in metrics.per_instrument.items():
            entry = counts[instrument]
            entry["support"] += score.support
            entry["predicted"] += score.predicted
            entry["tp"] += score.true_positives
            entry["fp"] += score.false_positives
            entry["fn"] += score.misses
        matches, _, _ = _match_events(predicted, reference, tolerance)
        errors.extend(abs(pred.onset - ref.onset) for pred, ref in matches)

    per_instrument: dict[str, object] = {}
    f1_values: list[float] = []
    for instrument, entry in counts.items():
        if not (entry["support"] or entry["predicted"]):
            continue
        precision = entry["tp"] / (entry["tp"] + entry["fp"]) if entry["tp"] + entry["fp"] else 0.0
        recall = entry["tp"] / (entry["tp"] + entry["fn"]) if entry["tp"] + entry["fn"] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        f1_values.append(f1)
        per_instrument[instrument] = entry | {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    array = np.asarray(errors, dtype=float)
    return {
        "per_instrument": per_instrument,
        "macro_f1": float(np.mean(f1_values)) if f1_values else None,
        "onset_abs_error_median": float(np.median(array)) if array.size else None,
        "onset_abs_error_p95": float(np.percentile(array, 95)) if array.size else None,
        "true_positives": sum(entry["tp"] for entry in counts.values()),
        "false_positives": sum(entry["fp"] for entry in counts.values()),
        "misses": sum(entry["fn"] for entry in counts.values()),
        "velocity_mae": None,
        "velocity_unavailable_reason": "ADTOF predicts class activations only; no velocity head",
    }


def _markdown(result: dict) -> str:
    lines = [
        "# BabySlakh separation + transcription baseline",
        "",
        f"- Generated: {result['generated_at']}",
        f"- Git SHA: `{result['git_sha']}`",
        f"- Split: `{result['split']}`",
        f"- Tracks: {', '.join(track['track_id'] for track in result['metrics']['tracks'])}",
        "",
        "## Aggregate",
        "",
        "| Metric | Mixture | Demucs drums stem |",
        "| --- | --- | --- |",
    ]
    aggregate = result["metrics"]["aggregate"]
    for key in ("macro_f1", "onset_abs_error_median", "false_positives", "misses"):
        lines.append(
            f"| transcription {key} | {aggregate['transcription_mixture'][key]} | "
            f"{aggregate['transcription_drums'][key]} |"
        )
    separation = aggregate["separation"]
    lines += [
        "",
        "| Separation metric | Value |",
        "| --- | --- |",
    ]
    for key, value in separation.items():
        lines.append(f"| {key} | {value} |")
    lines += [
        "",
        "## Per track",
        "",
        "| Track | Mixture macro F1 | Demucs-stem macro F1 | Drums SI-SDR (dB) | Drumless SI-SDR (dB) | Residual drums (dB) | LSD (dB) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for track in result["metrics"]["tracks"]:
        separation = track["separation"]
        lines.append(
            f"| {track['track_id']} | {track['transcription_mixture']['macro_f1']:.4f} | "
            f"{track['transcription_drums']['macro_f1']:.4f} | "
            f"{separation['drums_si_sdr']:.2f} | {separation['drumless_si_sdr']:.2f} | "
            f"{separation['residual_drums_db']:.2f} | {separation['non_drum_damage_lsd_db']:.2f} |"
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
    parser.add_argument("--track", action="append", default=None, help="track id; may be repeated")
    parser.add_argument("--demucs-python", required=True)
    parser.add_argument("--adtof-python", required=True)
    parser.add_argument("--adtof-root", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--markdown", default=None)
    parser.add_argument("--tolerance", type=float, default=DEFAULT_ONSET_TOLERANCE)
    parser.add_argument("--demucs-threads", type=int, default=4)
    parser.add_argument("--overlap", type=float, default=0.25)
    parser.add_argument(
        "--reuse-cache",
        action="store_true",
        help="reuse existing separation/ADTOF outputs in --work-dir (debugging only)",
    )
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

    adtof_models = Path(args.adtof_root) / "adtof" / "models"
    adtof_checkpoints = {
        path.name: {"sha256": _sha256(path), "bytes": path.stat().st_size}
        for path in sorted(adtof_models.glob("Frame_RNN_adtofAll_0*"))
    }

    track_results: list[dict] = []
    native_runs = {"mixture": [], "drums": []}
    collapsed_runs = {"mixture": [], "drums": []}
    evaluations: list[TrackEvaluation] = []
    total_start = time.perf_counter()
    stage_timings: dict[str, float] = {}
    stage_rss: dict[str, float] = {}

    for track in tracks:
        track_start = time.perf_counter()
        track_work = scratch / track.track_id
        track_work.mkdir(parents=True, exist_ok=True)

        load_start = time.perf_counter()
        loaded = adapter.load_track(track)
        load_seconds = time.perf_counter() - load_start
        if loaded.mixture is None or "drums" not in loaded.stems:
            raise SystemExit(f"{track.track_id}: manifest needs mixture and drums audio")
        mixture = loaded.mixture
        reference_drums = loaded.stems["drums"]

        mixture_path = track_work / "mixture.wav"
        save_wav(mixture_path, mixture)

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
        estimated_drums = _load_audio(separated / "drums.wav")
        estimated_drumless = _load_audio(separated / "drumless.wav")

        reference = {
            "drums": reference_drums.as_mono_array(),
            "drumless": mixture.as_mono_array() - reference_drums.as_mono_array(),
        }
        estimated = {
            "drums": estimated_drums.as_mono_array(),
            "drumless": estimated_drumless.as_mono_array(),
        }
        separation_metrics = evaluate_separation(estimated, reference)

        adtof_output = track_work / "adtof.json"
        if not (args.reuse_cache and adtof_output.is_file()):
            _run(
                [
                    args.adtof_python,
                    str(Path(__file__).with_name("transcribe_adtof.py")),
                    "--adtof-root",
                    args.adtof_root,
                    "--audio",
                    f"mixture={mixture_path}",
                    "--audio",
                    f"drums={separated / 'drums.wav'}",
                    "--output",
                    str(adtof_output),
                ],
                "ADTOF transcription",
            )
        adtof_stats = json.loads(adtof_output.read_text())
        adtof_runs = {run["label"]: run for run in adtof_stats["runs"]}

        reference_events = list(loaded.events)
        collapsed_reference = _collapse_cymbals(reference_events)
        metrics = {}
        for mode, label, reference_for_mode in (
            ("mixture", "mixture", reference_events),
            ("drums", "drums", reference_events),
            ("mixture_collapsed", "mixture", collapsed_reference),
            ("drums_collapsed", "drums", collapsed_reference),
        ):
            predicted = _events_from_adtof(adtof_runs[label])
            metrics[mode] = evaluate_transcription(
                predicted,
                reference_for_mode,
                tolerance=args.tolerance,
                velocity_truth_available=True,
            )
            if mode.endswith("_collapsed"):
                collapsed_runs[mode.removesuffix("_collapsed")].append(
                    (metrics[mode], predicted, reference_for_mode)
                )
            else:
                native_runs[mode].append((metrics[mode], predicted, reference_for_mode))

        timings = {
            "dataset_preprocessing": round(load_seconds, 3),
            "separation": separation_stats["separation_seconds"],
            "transcription_mixture": adtof_runs["mixture"]["predict_seconds"],
            "transcription_drums": adtof_runs["drums"]["predict_seconds"],
            "adtof_model_load": adtof_stats["model_load_seconds"],
            "demucs_model_load": separation_stats["model_load_seconds"],
            "track_total": round(time.perf_counter() - track_start, 3),
        }
        for key, value in timings.items():
            stage_timings[key] = stage_timings.get(key, 0.0) + float(value)
        for key, value in {
            "demucs": separation_stats["peak_rss_mib"],
            "adtof": adtof_stats["peak_rss_mib"],
        }.items():
            stage_rss[key] = max(stage_rss.get(key, 0.0), float(value))

        evaluation = TrackEvaluation(
            track_id=track.track_id,
            split=track.split,
            transcription_mixture=metrics["mixture"],
            transcription_drums=metrics["drums"],
            separation=separation_metrics,
            timings_seconds=timings,
        )
        evaluations.append(evaluation)
        track_results.append(
            {
                "track_id": track.track_id,
                "split": track.split,
                "duration_seconds": round(mixture.duration, 3),
                "sample_rate": mixture.sample_rate,
                "reference_events": len(reference_events),
                "ignored_midi_keys": loaded.ignored_midi_keys,
                "separation": separation_metrics.to_dict(),
                "transcription_mixture": metrics["mixture"].to_dict(),
                "transcription_drums": metrics["drums"].to_dict(),
                "transcription_mixture_cymbal_collapsed": metrics["mixture_collapsed"].to_dict(),
                "transcription_drums_cymbal_collapsed": metrics["drums_collapsed"].to_dict(),
                "timings_seconds": timings,
                "peak_rss_mib": {
                    "demucs": separation_stats["peak_rss_mib"],
                    "adtof": adtof_stats["peak_rss_mib"],
                },
            }
        )
        print(f"{track.track_id}: done in {timings['track_total']} s", file=sys.stderr)

    aggregate = aggregate_evaluations(evaluations)
    self_rss = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    result = {
        "schema_version": 1,
        "kind": "babyslakh-separation-transcription-baseline",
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
            "archive": manifest.download,
            "tracks": [
                {"id": track.track_id, "checksums": track.checksums}
                for track in tracks
            ],
        },
        "models": {
            "separation": {
                "id": "demucs-htdemucs",
                "weights": json.loads(
                    (scratch / tracks[0].track_id / "separated" / "separation-stats.json").read_text()
                )["weights"],
            },
            "transcription": {
                "id": "adtof-Frame_RNN-adtofAll-fold0",
                "checkpoints": adtof_checkpoints,
            },
        },
        "taxonomy_mapping": {
            "adtof_gm_classes": {"35": "kick", "38": "snare", "47": "tom", "42": "hihat", "49": "crash"},
            "note": (
                "ADTOF's CY+RD class merges ride and crash. The native comparison keeps the "
                "BabySlakh taxonomy; the *_cymbal_collapsed entries additionally project "
                "reference ride events onto crash as an auxiliary taxonomy projection."
            ),
        },
        "metrics": {
            "aggregate": aggregate,
            "aggregate_pooled_transcription": {
                "mixture": _pooled_transcription(native_runs["mixture"], args.tolerance),
                "drums": _pooled_transcription(native_runs["drums"], args.tolerance),
                "mixture_cymbal_collapsed": _pooled_transcription(collapsed_runs["mixture"], args.tolerance),
                "drums_cymbal_collapsed": _pooled_transcription(collapsed_runs["drums"], args.tolerance),
            },
            "tracks": track_results,
        },
        "timings_seconds": {
            "total_wall": round(time.perf_counter() - total_start, 3),
            "summed_stages": {key: round(value, 3) for key, value in stage_timings.items()},
        },
        "peak_rss_mib": stage_rss | {"orchestrator": self_rss, "overall": max([self_rss, *stage_rss.values()])},
        "environment": {
            "python": sys.version.split()[0],
            "packages": {
                name: _version(name)
                for name in ("drum-bench", "numpy", "demucs", "torch", "torchaudio", "tensorflow", "madmom")
            },
        },
        "limitations": [
            "Only three BabySlakh tracks were run; this is a bounded subset, not a population estimate.",
            "BabySlakh audio is synthesized from MIDI sound-font rendering, so this is not real-acoustic evidence.",
            "ADTOF emits five GM classes (BD, SD, TT, HH, CY+RD) and no velocity; velocity error is not reported.",
            "ADTOF's CY+RD class merges ride and crash; the native six-class comparison penalises that taxonomy mismatch.",
            "Demucs separates at 44.1 kHz while BabySlakh is 16 kHz, so the audio is resampled up and back down.",
            "ADTOF is CC BY-NC-SA 4.0 and is used here for research evidence only, not product adoption.",
            "CI CPU timings are not user-hardware or browser measurements.",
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
