#!/usr/bin/env python3
"""Run Demucs + ADTOF on the bounded MDB Drums subset and score with drum_bench.

This mirrors ``research/baseline/run_baseline.py`` (BabySlakh) but reads real
acoustic MDB Drums material through the local adapter. Demucs separates each
full mix; ADTOF transcribes both the original mixture and the Demucs drum stem.
The merged benchmark package supplies matching and metrics; this script adds no
metric definition of its own.

Run inside the pinned Demucs environment (see ``research/mdb-drums/README.md``).
Heavy artefacts stay in ``--work-dir`` outside the checkout; only small JSON and
Markdown outputs are written.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np

from drum_bench.audio import save_wav
from drum_bench.datasets import Manifest
from drum_bench.metrics import DEFAULT_ONSET_TOLERANCE, evaluate_separation, evaluate_transcription
from drum_bench.pipeline import TrackEvaluation, aggregate_evaluations
from drum_bench.results import get_git_sha

# Reuse the audited BabySlakh baseline helpers instead of redefining them.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "baseline"))
import run_baseline as baseline_helpers  # noqa: E402

from mdb_adapter import MDBDrumsAdapter  # noqa: E402


def _best_lag(reference: np.ndarray, estimate: np.ndarray) -> int:
    """Sample lag maximising cross-correlation.

    Positive means ``reference`` is delayed relative to ``estimate``; the pair
    is aligned by dropping the first ``lag`` samples of the delayed signal.
    """

    n = min(reference.size, estimate.size)
    size = 1 << int(np.ceil(np.log2(2 * n - 1)))
    cross = np.fft.irfft(
        np.fft.rfft(reference[:n], size) * np.conj(np.fft.rfft(estimate[:n], size)), size
    )
    lags = np.concatenate([np.arange(0, n), np.arange(-(n - 1), 0)])
    values = np.concatenate([cross[:n], cross[-(n - 1):]])
    return int(lags[int(np.argmax(values))])


def _aligned_si_sdr(reference: np.ndarray, estimate: np.ndarray) -> tuple[int, float | None]:
    from drum_bench.metrics import si_sdr

    lag = _best_lag(reference, estimate)
    if lag > 0:
        reference, estimate = reference[lag:], estimate[: reference.size - lag]
    elif lag < 0:
        reference, estimate = reference[: lag], estimate[-lag:]
    return lag, si_sdr(reference, estimate)



def _markdown(result: dict) -> str:
    aggregate = result["metrics"]["aggregate"]
    lines = [
        "# MDB Drums separation + transcription baseline",
        "",
        f"- Generated: {result['generated_at']}",
        f"- Git SHA: `{result['git_sha']}`",
        f"- Dataset: {result['dataset']['name']} `{result['dataset']['version']}`",
        f"- Split: `{result['split']}` (MIREX 2017 test only)",
        f"- Tracks: {', '.join(track['track_id'] for track in result['metrics']['tracks'])}",
        "",
        "## Aggregate",
        "",
        "| Metric | Mixture | Demucs drums stem |",
        "| --- | --- | --- |",
    ]
    for key in ("macro_f1", "onset_abs_error_median", "false_positives", "misses"):
        lines.append(
            f"| transcription {key} | {aggregate['transcription_mixture'][key]} | "
            f"{aggregate['transcription_drums'][key]} |"
        )
    separation = aggregate["separation"]
    lines += ["", "| Separation metric | Value |", "| --- | --- |"]
    for key, value in separation.items():
        lines.append(f"| {key} | {value} |")
    lines += [
        "",
        "## Per track",
        "",
        "| Track | Duration (s) | Mixture macro F1 | Demucs-stem macro F1 | Drums SI-SDR (dB) | Drumless SI-SDR (dB) | Residual drums (dB) | LSD (dB) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for track in result["metrics"]["tracks"]:
        separation = track["separation"]
        lines.append(
            f"| {track['track_id']} | {track['duration_seconds']} | "
            f"{track['transcription_mixture']['macro_f1']:.4f} | "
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
    parser.add_argument("--split", default="validation", choices=["development", "validation", "held-out"])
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
    adapter = MDBDrumsAdapter(manifest)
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
        path.name: {"sha256": baseline_helpers._sha256(path), "bytes": path.stat().st_size}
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
            baseline_helpers._run(
                [
                    args.demucs_python,
                    str(Path(__file__).resolve().parents[1] / "baseline" / "separate_demucs.py"),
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
        estimated_drums = baseline_helpers._load_audio(separated / "drums.wav")
        estimated_drumless = baseline_helpers._load_audio(separated / "drumless.wav")

        reference = {
            "drums": reference_drums.as_mono_array(),
            "drumless": mixture.as_mono_array() - reference_drums.as_mono_array(),
        }
        estimated = {
            "drums": estimated_drums.as_mono_array(),
            "drumless": estimated_drumless.as_mono_array(),
        }
        separation_metrics = evaluate_separation(estimated, reference)
        # Auxiliary only: the MDB drum-only stem is not sample-aligned with the
        # full mix on every track, which penalises SI-SDR. The primary metrics
        # above keep the dataset's own alignment; this quantifies the offset.
        stem_lag = _best_lag(reference["drums"], estimated["drums"])
        aligned_lag, aligned_drums_si_sdr = _aligned_si_sdr(reference["drums"], estimated["drums"])

        adtof_output = track_work / "adtof.json"
        if not (args.reuse_cache and adtof_output.is_file()):
            baseline_helpers._run(
                [
                    args.adtof_python,
                    str(Path(__file__).resolve().parents[1] / "baseline" / "transcribe_adtof.py"),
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
        collapsed_reference = baseline_helpers._collapse_cymbals(reference_events)
        metrics = {}
        for mode, label, reference_for_mode in (
            ("mixture", "mixture", reference_events),
            ("drums", "drums", reference_events),
            ("mixture_collapsed", "mixture", collapsed_reference),
            ("drums_collapsed", "drums", collapsed_reference),
        ):
            predicted = baseline_helpers._events_from_adtof(adtof_runs[label])
            metrics[mode] = evaluate_transcription(
                predicted,
                reference_for_mode,
                tolerance=args.tolerance,
                velocity_truth_available=False,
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
                "mirex_2017_split": track.metadata.get("mirex_2017_split"),
                "duration_seconds": round(mixture.duration, 3),
                "sample_rate": mixture.sample_rate,
                "reference_events": len(reference_events),
                "annotation_diagnostics": loaded.metadata.get("annotation_diagnostics"),
                "separation": separation_metrics.to_dict(),
                "separation_alignment_aux": {
                    "mixture_vs_reference_drums_lag_samples": _best_lag(
                        mixture.as_mono_array(), reference_drums.as_mono_array()
                    ),
                    "estimate_vs_reference_drums_lag_samples": stem_lag,
                    "aligned_drums_si_sdr": aligned_drums_si_sdr,
                    "note": (
                        "Auxiliary diagnostic only. Positive lag means the first signal is "
                        "delayed relative to the second. The primary separation metrics keep "
                        "the dataset's own stem alignment."
                    ),
                },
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
        "kind": "mdb-drums-separation-transcription-baseline",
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
            "commit": json.loads(Path(args.manifest).read_text()).get("dataset_commit"),
            "selection": {
                "policy": (
                    "MIREX 2017 test split only; sorted by full-mix duration ascending then name; first N"
                ),
                "tracks": len(tracks),
            },
            "tracks": [
                {
                    "id": track.track_id,
                    "duration_seconds": track.metadata.get("duration_seconds"),
                    "mirex_2017_split": track.metadata.get("mirex_2017_split"),
                    "checksums": track.checksums,
                }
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
            "source": "research/datasets/instrument-taxonomy.yaml (MDB subclass level)",
            "benchmark_instruments": ["kick", "snare", "hihat", "tom", "ride", "crash"],
            "adtof_gm_classes": {"35": "kick", "38": "snare", "47": "tom", "42": "hihat", "49": "crash"},
            "note": (
                "MDB subclass labels are mapped through the merged taxonomy proposal and rolled up "
                "to the benchmark's coarse instruments; non-scoring classes are dropped. ADTOF's "
                "CY+RD class merges ride and crash, so the native comparison penalises it on ride; "
                "the *_cymbal_collapsed entries project reference ride onto crash as an auxiliary view."
            ),
        },
        "metrics": {
            "aggregate": aggregate,
            "aggregate_pooled_transcription": {
                "mixture": baseline_helpers._pooled_transcription(native_runs["mixture"], args.tolerance),
                "drums": baseline_helpers._pooled_transcription(native_runs["drums"], args.tolerance),
                "mixture_cymbal_collapsed": baseline_helpers._pooled_transcription(
                    collapsed_runs["mixture"], args.tolerance
                ),
                "drums_cymbal_collapsed": baseline_helpers._pooled_transcription(
                    collapsed_runs["drums"], args.tolerance
                ),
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
                name: baseline_helpers._version(name)
                for name in ("drum-bench", "numpy", "demucs", "torch", "torchaudio", "tensorflow", "madmom")
            },
        },
        "limitations": [
            f"Only {len(tracks)} MDB Drums tracks were run; this is a bounded, directional subset, not a population estimate.",
            "All tracks come from the MIREX 2017 test split of a 23-track MedleyDB subset, so genre coverage is narrow.",
            "MDB Drums has no velocity ground truth; ADTOF also predicts no velocity, so velocity error is not reported.",
            "ADTOF emits five GM classes (BD, SD, TT, HH, CY+RD); ride is merged into its crash class in the native comparison.",
            "The reference drumless signal is the mono mixture minus the mono drum stem, not an independently mastered drumless mix.",
            "MDB Drums is CC BY-NC-SA 4.0 and is used for non-commercial research evidence only; no audio or annotations are committed.",
            "ADTOF is CC BY-NC-SA 4.0 and is used for research evidence only, not product adoption.",
            "Demucs runs with overlap 0.1 (below its 0.25 default) to keep CPU runtime bounded.",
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
